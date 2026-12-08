"""A dataset of generations for the neural network: pairs (generation t,
generation t+1) taken from many simulations of the same automaton.

Every run starts from a different grid:
  * with init="mixed" (the default) the even runs start as the description
    says (its percentages, with a different seed each time) and the odd runs
    from a random grid where the proportion of each state is random too, so
    the network also sees very empty and very full grids;
  * init="model" / init="random" use only one of the two.
A model without percentages (Forest Fire, Rule 30) would always start from the
same grid, so there every run is random.

With stop_when_still=True a run stops after the first generation that is the
same as the one before (a Game of Life that died out would otherwise give
hundreds of identical pairs).

The file (.npz) holds:
  inputs, targets  (N, rows, cols) state indices, targets[i] = step(inputs[i])
  run, generation  (N,) which run each pair comes from and the t of the pair
  model            the model as JSON text
The train/test split is done by run (split_by_run), so the test set has no
generation of a simulation the network was trained on.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .simulation import initial_grid, step

INIT = ("mixed", "model", "random")


def random_grid(model: dict, rng: np.random.Generator) -> np.ndarray:
    """A grid where the proportion of each state is itself random."""
    states = len(model["states"])
    proportions = rng.dirichlet(np.ones(states))
    return rng.choice(states, size=(model["rows"], model["cols"]), p=proportions).astype(np.uint8)


def resized(model: dict, rows: int, cols: int) -> dict:
    """The same automaton on a grid of another size."""
    return {**model, "rows": rows, "cols": cols}


def build_dataset(model: dict, runs: int = 50, generations: int = 50, seed: int = 0,
                  init: str = "mixed", stop_when_still: bool = True) -> dict:
    """Simulate `runs` runs of at most `generations` steps and return the
    pairs as a dict of arrays (the same keys as in the .npz file)."""
    if init not in INIT:
        raise ValueError(f"init must be one of {INIT}, not {init!r}")
    if runs < 1 or generations < 1:
        raise ValueError("runs and generations must be at least 1")

    inputs, targets, run_ids, gens = [], [], [], []
    for run, run_seed in enumerate(np.random.SeedSequence(seed).spawn(runs)):
        rng = np.random.default_rng(run_seed)
        from_model = model.get("initial") and (init == "model" or (init == "mixed" and run % 2 == 0))
        grid = initial_grid(model, rng) if from_model else random_grid(model, rng)
        for t in range(generations):
            new = step(grid, model, rng)
            inputs.append(grid)
            targets.append(new)
            run_ids.append(run)
            gens.append(t)
            if stop_when_still and np.array_equal(new, grid):
                break
            grid = new

    return {
        "inputs": np.stack(inputs).astype(np.uint8),
        "targets": np.stack(targets).astype(np.uint8),
        "run": np.array(run_ids, dtype=np.int32),
        "generation": np.array(gens, dtype=np.int32),
        "model": model,
    }


def save_dataset(data: dict, path) -> Path:
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, inputs=data["inputs"], targets=data["targets"], run=data["run"],
                        generation=data["generation"], model=np.array(json.dumps(data["model"])))
    return path


def load_dataset(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        data = {key: f[key] for key in ("inputs", "targets", "run", "generation")}
        data["model"] = json.loads(str(f["model"]))
    return data


def split_by_run(data: dict, test_fraction: float = 0.2, seed: int = 0) -> tuple[dict, dict]:
    """Split into (train, test) so that each run is entirely in one of them."""
    runs = np.unique(data["run"])
    if len(runs) < 2:
        raise ValueError("at least 2 runs are needed to have both a train and a test set")
    rng = np.random.default_rng(seed)
    n_test = min(max(1, round(len(runs) * test_fraction)), len(runs) - 1)
    test_runs = rng.choice(runs, size=n_test, replace=False)
    in_test = np.isin(data["run"], test_runs)

    def take(mask):
        part = {key: data[key][mask] for key in ("inputs", "targets", "run", "generation")}
        part["model"] = data["model"]
        return part

    return take(~in_test), take(in_test)


def describe(data: dict) -> str:
    n, rows, cols = data["inputs"].shape
    changed = (data["inputs"] != data["targets"]).mean()
    states = data["model"]["states"]
    share = np.bincount(data["inputs"].ravel(), minlength=len(states)) / data["inputs"].size
    parts = ", ".join(f"{s} {p:.0%}" for s, p in zip(states, share))
    return (f"{n} pairs from {len(np.unique(data['run']))} runs, grid {rows}x{cols}; "
            f"{changed:.1%} of the cells change from t to t+1; cells: {parts}")


def main(argv=None) -> int:
    from . import CelLabError, load_description

    ap = argparse.ArgumentParser(prog="python -m cellab.dataset",
                                 description="Build a dataset of (generation t, generation t+1) pairs.")
    ap.add_argument("description", type=Path, help="text file with the automaton description")
    ap.add_argument("-o", "--output", type=Path, required=True, help="where to write the .npz")
    ap.add_argument("--runs", type=int, default=50, help="number of simulations (default 50)")
    ap.add_argument("--generations", type=int, default=50, help="steps per simulation (default 50)")
    ap.add_argument("--size", metavar="ROWSxCOLS", help="use another grid size than the description")
    ap.add_argument("--init", choices=INIT, default="mixed", help="how runs start (default mixed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-still", action="store_true",
                    help="do not stop a run when the grid stops changing")
    args = ap.parse_args(argv)

    try:
        model = load_description(args.description.read_text(encoding="utf-8"))
        if args.size:
            rows, cols = (int(x) for x in args.size.lower().split("x"))
            model = resized(model, rows, cols)
        data = build_dataset(model, args.runs, args.generations, args.seed, args.init,
                             stop_when_still=not args.keep_still)
    except CelLabError as err:
        print(f"{type(err).__name__}:", *(f"  - {p}" for p in err.problems), sep="\n", file=sys.stderr)
        return 1
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    path = save_dataset(data, args.output)
    print(f"{path}: {describe(data)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
