"""The neural network experiment: a small convolutional network that gets
generation t and predicts generation t+1, cell by cell.

Input: the grid in one-hot form, one channel per state, shape (states, rows,
cols). Output: for every cell, a score for each state (softmax gives the
probability of each next state). The network is

    conv 3x3 (states -> hidden)  - sees the cell and its 8 neighbours
    conv 1x1 (hidden -> hidden)  - combines what it saw, per cell
    conv 1x1 (hidden -> states)

so, like the automaton, it only looks at the 3x3 neighbourhood of a cell and
applies the same weights everywhere; the same network works on any grid size.
With border "wrap" the padding is circular, otherwise zeros (outside the grid
no state is on, as for the simulation's fixed border).

It is compared with two baselines that need no training of weights:
  * copy:   generation t+1 = generation t (nothing changes);
  * lookup: a table from every 3x3 neighbourhood seen in training to the next
            state seen most often for it (unseen neighbourhoods keep their
            state). It is the best possible predictor for neighbourhoods it
            has seen, but it cannot generalise to new ones.

Requires PyTorch (pip install torch).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import build_dataset, describe, load_dataset, resized, save_dataset, split_by_run
from .simulation import _condition_mask, neighbour_counts, step


class NextGeneration(nn.Module):
    def __init__(self, states: int, hidden: int = 32, border: str = "fixed"):
        super().__init__()
        self.states = states
        self.net = nn.Sequential(
            nn.Conv2d(states, hidden, 3, padding=1, padding_mode="circular" if border == "wrap" else "zeros"),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, states, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def one_hot(grids: np.ndarray, states: int) -> torch.Tensor:
    """(N, rows, cols) state indices -> (N, states, rows, cols) float tensor."""
    t = torch.from_numpy(np.ascontiguousarray(grids)).long()
    return nn.functional.one_hot(t, states).permute(0, 3, 1, 2).float()


def train(data: dict, hidden: int = 32, epochs: int = 30, batch_size: int = 32, lr: float = 3e-3,
          seed: int = 0, log=print, min_steps: int = 1500) -> NextGeneration:
    """With few pairs an epoch is only a few batches, so there are at least
    min_steps updates of the weights whatever `epochs` says."""
    model = data["model"]
    epochs = max(epochs, -(-min_steps // -(-len(data["inputs"]) // batch_size)))
    states = len(model["states"])
    torch.manual_seed(seed)
    net = NextGeneration(states, hidden, model.get("border", "fixed"))
    x = one_hot(data["inputs"], states)
    y = torch.from_numpy(data["targets"]).long()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        net.train()
        total, start = 0.0, time.perf_counter()
        for batch in torch.randperm(len(x), generator=generator).split(batch_size):
            optimizer.zero_grad()
            loss = loss_fn(net(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        scheduler.step()
        if log:
            log(f"  epoch {epoch:2d}/{epochs}: loss {total / len(x):.4f} ({time.perf_counter() - start:.1f}s)")
    net.eval()
    return net


@torch.no_grad()
def probabilities(net: NextGeneration, grids: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """(N, states, rows, cols) probability of each next state."""
    out = [torch.softmax(net(one_hot(grids[i:i + batch_size], net.states)), dim=1).numpy()
           for i in range(0, len(grids), batch_size)]
    return np.concatenate(out)


def predict(net: NextGeneration, grids: np.ndarray) -> np.ndarray:
    return probabilities(net, grids).argmax(axis=1).astype(np.uint8)


# --- lookup baseline ---------------------------------------------------------

def neighbourhood_codes(grids: np.ndarray, states: int, border: str) -> np.ndarray:
    """One integer per cell that identifies its 3x3 neighbourhood (cells
    outside a fixed border get the extra value `states`)."""
    if border == "wrap":
        padded = np.pad(grids.astype(np.int64), ((0, 0), (1, 1), (1, 1)), mode="wrap")
    else:
        padded = np.pad(grids.astype(np.int64), ((0, 0), (1, 1), (1, 1)), constant_values=states)
    rows, cols = grids.shape[1:]
    code = np.zeros(grids.shape, dtype=np.int64)
    for dr in range(3):
        for dc in range(3):
            code = code * (states + 1) + padded[:, dr:dr + rows, dc:dc + cols]
    return code


class Lookup:
    def __init__(self, data: dict):
        model = data["model"]
        self.states, self.border = len(model["states"]), model.get("border", "fixed")
        codes = neighbourhood_codes(data["inputs"], self.states, self.border).ravel()
        pairs, counts = np.unique(codes * self.states + data["targets"].ravel(), return_counts=True)
        # for every code keep the target seen most often
        order = np.lexsort((-counts, pairs // self.states))
        pairs = pairs[order]
        first = np.unique(pairs // self.states, return_index=True)[1]
        self.codes = pairs[first] // self.states
        self.next = (pairs[first] % self.states).astype(np.uint8)

    def predict(self, grids: np.ndarray) -> np.ndarray:
        codes = neighbourhood_codes(grids, self.states, self.border)
        pos = np.clip(np.searchsorted(self.codes, codes), 0, len(self.codes) - 1)
        seen = self.codes[pos] == codes
        return np.where(seen, self.next[pos], grids).astype(np.uint8), seen.mean()


# --- evaluation --------------------------------------------------------------

def scores(inputs: np.ndarray, targets: np.ndarray, predicted: np.ndarray) -> dict:
    changed = inputs != targets
    right = predicted == targets
    return {
        "cells": float(right.mean()),
        "changed_cells": float(right[changed].mean()) if changed.any() else float("nan"),
        "whole_grids": float(right.all(axis=(1, 2)).mean()),
    }


def rollout(net: NextGeneration, data: dict, steps=(1, 5, 10, 20, 50)) -> dict:
    """Start from generation 0 of every run in data, let the network predict
    one generation after the other from its own predictions and compare with
    the simulator. Only meaningful for deterministic automata."""
    model = data["model"]
    grid = data["inputs"][data["generation"] == 0]
    real = grid.copy()
    found = {}
    for t in range(1, max(steps) + 1):
        grid = predict(net, grid)
        real = np.stack([step(g, model) for g in real])
        if t in steps:
            found[t] = {"cells": float((grid == real).mean()),
                        "whole_grids": float((grid == real).all(axis=(1, 2)).mean())}
    return found


def learned_probabilities(net: NextGeneration, data: dict) -> list[dict]:
    """For every rule with a probability: on the test cells where the rule
    applies, the average probability the network gives to the rule's result."""
    model = data["model"]
    states = model["states"]
    probs = None
    found = []
    for rule in model.get("rules", []):
        if "prob" not in rule:
            continue
        if probs is None:
            probs = probabilities(net, data["inputs"])
        mask = data["inputs"] == states.index(rule["state"])
        if "if" in rule:
            counts = np.stack([neighbour_counts(g, states.index(rule["if"][0]), model.get("neighbours", 8),
                                                model.get("border", "fixed")) for g in data["inputs"]])
            mask &= _condition_mask(rule["if"], counts)
        if mask.any():
            found.append({"rule": rule, "real": rule["prob"],
                          "network": float(probs[:, states.index(rule["next"])][mask].mean()),
                          "cells": int(mask.sum())})
    return found


def experiment(data: dict, extra_test: dict | None = None, hidden: int = 32, epochs: int = 30,
               seed: int = 0, log=print) -> dict:
    """Train on 80% of the runs, evaluate on the other 20% (and on extra_test,
    e.g. the same automaton on a bigger grid). Returns all the numbers."""
    train_set, test_set = split_by_run(data, 0.2, seed)
    model = data["model"]
    deterministic = not any("prob" in r for r in model.get("rules", []))
    result = {"train_pairs": len(train_set["inputs"]), "test_pairs": len(test_set["inputs"]),
              "deterministic": deterministic}

    start = time.perf_counter()
    net = train(train_set, hidden, epochs, seed=seed, log=log)
    result["train_seconds"] = time.perf_counter() - start
    result["parameters"] = sum(p.numel() for p in net.parameters())
    lookup = Lookup(train_set)

    def evaluate(part):
        lookup_pred, seen = lookup.predict(part["inputs"])
        return {"copy": scores(part["inputs"], part["targets"], part["inputs"]),
                "lookup": scores(part["inputs"], part["targets"], lookup_pred),
                "lookup_seen": float(seen),
                "cnn": scores(part["inputs"], part["targets"], predict(net, part["inputs"]))}

    result["test"] = evaluate(test_set)
    if extra_test is not None:
        result["bigger_grid"] = evaluate(extra_test)
        result["bigger_grid"]["size"] = extra_test["inputs"].shape[1:]
    if deterministic:
        result["rollout"] = rollout(net, test_set)
    else:
        result["probabilities"] = learned_probabilities(net, test_set)
    result["net"] = net
    return result


def report(result: dict) -> str:
    lines = [f"train {result['train_pairs']} pairs, test {result['test_pairs']} pairs, "
             f"{result['parameters']} weights, trained in {result['train_seconds']:.0f}s"]

    def table(title, part):
        lines.append(f"{title}:  (lookup knew {part['lookup_seen']:.1%} of the neighbourhoods)")
        lines.append(f"  {'':8}{'cells':>10}{'changed':>10}{'grids':>10}")
        for name in ("copy", "lookup", "cnn"):
            s = part[name]
            lines.append(f"  {name:8}{s['cells']:>10.2%}{s['changed_cells']:>10.2%}{s['whole_grids']:>10.2%}")

    table("test", result["test"])
    if "bigger_grid" in result:
        rows, cols = result["bigger_grid"]["size"]
        table(f"test on a {rows}x{cols} grid", result["bigger_grid"])
    if "rollout" in result:
        lines.append("network alone for k steps, compared with the simulator:")
        for k, s in result["rollout"].items():
            lines.append(f"  k={k:<3} cells {s['cells']:.2%}, whole grids {s['whole_grids']:.2%}")
    for p in result.get("probabilities", []):
        rule = p["rule"]
        cond = f" if {' '.join(map(str, rule['if']))}" if "if" in rule else ""
        lines.append(f"  {rule['state']} -> {rule['next']}{cond}: real probability {p['real']:.2f}, "
                     f"network {p['network']:.3f} ({p['cells']} cells)")
    return "\n".join(lines)


MIN_PAIRS = 1000      # build more runs until the dataset has at least this many pairs
MAX_RUNS = 1000
SMALL_GRID = 20 * 20  # a 2D grid smaller than this gives too little data, train on DEFAULT_SIZE
DEFAULT_SIZE = (30, 30)


def dataset_for(model: dict, runs: int = 50, generations: int = 50, size=None, seed: int = 0,
                log=print) -> tuple[dict, dict]:
    """The dataset for any automaton (e.g. one we get on the spot) and a
    second one on a grid twice as big to test on. A 2D grid smaller than
    20x20 is enlarged to 30x30 (the rules are local, so it is the same
    automaton) and runs are added while there are fewer than MIN_PAIRS pairs
    (a fire that burns out in 5 steps gives 5 pairs per run)."""
    if size is None and model["rows"] > 1 and model["rows"] * model["cols"] < SMALL_GRID:
        size = DEFAULT_SIZE
        if log:
            log(f"the {model['rows']}x{model['cols']} grid is small, the network is trained on "
                f"{size[0]}x{size[1]} (use --size to choose)")
    if size is not None:
        model = resized(model, *size)
    data = build_dataset(model, runs, generations, seed)
    while len(data["inputs"]) < MIN_PAIRS and runs < MAX_RUNS:
        runs = min(MAX_RUNS, max(runs + 1, int(runs * MIN_PAIRS / len(data["inputs"]) * 1.2)))
        data = build_dataset(model, runs, generations, seed)
    big_model = resized(model, model["rows"] if model["rows"] == 1 else 2 * model["rows"], 2 * model["cols"])
    big = build_dataset(big_model, max(2, runs // 5), generations, seed + 1000)
    if log:
        log(describe(data))
    return data, big


def _read_automaton(path: Path | None) -> dict:
    from . import load_description, load_model
    from .__main__ import _type_description

    if path is None:
        return load_description(_type_description())
    if path.suffix.lower() == ".json":
        return load_model(path)
    return load_description(path.read_text(encoding="utf-8-sig"))


def main(argv=None) -> int:
    from . import CelLabError

    ap = argparse.ArgumentParser(
        prog="python -m cellab.nn",
        description="Train the CNN that predicts the next generation and print how well it does. "
                    "The input can be any automaton: a description (.txt), a saved model (.json), "
                    "a dataset from python -m cellab.dataset (.npz) or, without a file, "
                    "a description typed in the terminal.")
    ap.add_argument("input", type=Path, nargs="?", help=".txt description, .json model or .npz dataset")
    ap.add_argument("--bigger", type=Path, help="with a .npz: a second dataset (e.g. a bigger grid) to test on")
    ap.add_argument("--runs", type=int, default=50, help="simulations for the dataset (default 50, more if needed)")
    ap.add_argument("--generations", type=int, default=50, help="steps per simulation (default 50)")
    ap.add_argument("--size", metavar="ROWSxCOLS", help="grid size for the dataset (default: the description's)")
    ap.add_argument("--save-data", type=Path, metavar="FILE", help="also save the dataset (.npz)")
    ap.add_argument("--hidden", type=int, default=32, help="channels in the hidden layers (default 32)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true", help="do not print the loss of every epoch")
    ap.add_argument("--save", type=Path, help="save the trained network here (.pt)")
    args = ap.parse_args(argv)
    log = None if args.quiet else print

    try:
        if args.input is not None and args.input.suffix.lower() == ".npz":
            data = load_dataset(args.input)
            extra = load_dataset(args.bigger) if args.bigger else None
        else:
            model = _read_automaton(args.input)
            size = tuple(int(x) for x in args.size.lower().split("x")) if args.size else None
            data, extra = dataset_for(model, args.runs, args.generations, size, args.seed, log=print)
            if args.save_data:
                print(f"dataset saved to {save_dataset(data, args.save_data)}")
    except CelLabError as err:
        print(f"{type(err).__name__}:", *(f"  - {p}" for p in err.problems), sep="\n", file=sys.stderr)
        return 1
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    result = experiment(data, extra, args.hidden, args.epochs, args.seed, log=log)
    print(report(result))
    if args.save:
        torch.save({"state_dict": result["net"].state_dict(), "model": data["model"], "hidden": args.hidden},
                   args.save)
        print(f"network saved to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
