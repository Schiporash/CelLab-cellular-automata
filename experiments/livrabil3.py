"""Experimentul pentru Livrabilul 3, pe toate cele 5 automate.

    python experiments/livrabil3.py            # tot (câteva minute pe CPU)
    python experiments/livrabil3.py --quick    # mai puține date, doar ca să vezi că merge

Pentru fiecare automat: construiește setul de date (data/<nume>.npz), antrenează
rețeaua cu 3 seed-uri, o compară cu cele două referințe (copy, lookup), o testează
pe o grilă de două ori mai mare și, la automatele deterministe, o lasă să
simuleze singură. La final face curba de învățare (câte rulări de antrenament îi
trebuie rețelei față de tabel). Rezultatele ajung în docs/livrabil3_rezultate.md.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cellab import load_description  # noqa: E402
from cellab.dataset import build_dataset, describe, resized, save_dataset, split_by_run  # noqa: E402
from cellab.nn import Lookup, predict, scores, train, experiment  # noqa: E402

# nume, fișier, câte rulări, câți pași, grila (None = cea din descriere)
AUTOMATA = [
    ("Game of Life", "game_of_life", 50, 50, None),
    ("Forest Fire", "forest_fire", 200, 50, (30, 30)),
    ("Cyclic (4 stări)", "cyclic", 50, 50, None),
    ("S-I-R", "sir_epidemic", 50, 50, None),
    ("Rule 30", "rule30", 50, 50, None),
]
SEEDS = (0, 1, 2)
CURVE_RUNS = (1, 2, 5, 10, 40)
MIN_STEPS = 1500


def pct(x):
    return "–" if x != x else f"{100 * x:.2f}%"  # x != x: NaN


def descriere(data):
    n, rows, cols = data["inputs"].shape
    changed = (data["inputs"] != data["targets"]).mean()
    states = data["model"]["states"]
    share = np.bincount(data["inputs"].ravel(), minlength=len(states)) / data["inputs"].size
    stari = ", ".join(f"{s} {100 * p:.0f}%" for s, p in zip(states, share))
    return (f"{n} perechi din {len(np.unique(data['run']))} de rulări, grila {rows}x{cols}; "
            f"{100 * changed:.1f}% din celule se schimbă de la t la t+1; celulele: {stari}")


def bigger(model):
    rows, cols = model["rows"], model["cols"]
    return resized(model, rows if rows == 1 else 2 * rows, 2 * cols)


def learning_curve(data, runs_list, epochs, log):
    """Train on the first n runs of the training part, test on the same test part."""
    train_set, test_set = split_by_run(data, 0.2, 0)
    runs = np.unique(train_set["run"])
    rows = []
    for n in runs_list:
        if n > len(runs):
            continue
        keep = np.isin(train_set["run"], runs[:n])
        part = {k: train_set[k][keep] for k in ("inputs", "targets", "run", "generation")}
        part["model"] = data["model"]
        net = train(part, epochs=epochs, seed=0, log=None, min_steps=MIN_STEPS)
        lookup_pred, seen = Lookup(part).predict(test_set["inputs"])
        cnn = scores(test_set["inputs"], test_set["targets"], predict(net, test_set["inputs"]))
        lk = scores(test_set["inputs"], test_set["targets"], lookup_pred)
        rows.append((n, int(keep.sum()), cnn, lk, seen))
        log(f"    {n} runs: cnn {pct(cnn['cells'])}, lookup {pct(lk['cells'])}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="mai puține date și epoci")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "livrabil3_rezultate.md")
    args = ap.parse_args()
    epochs = 5 if args.quick else 30
    scale = 0.2 if args.quick else 1
    (ROOT / "data").mkdir(exist_ok=True)

    md = ["# Livrabilul 3 – rezultate", "",
          f"Generat de `experiments/livrabil3.py` pe {time.strftime('%Y-%m-%d')}"
          f"{' (varianta --quick)' if args.quick else ''}. Rețeaua: conv 3x3 → conv 1x1 → conv 1x1, "
          f"32 de canale ascunse, Adam, {epochs} epoci. 80% din rulări pentru antrenare, 20% pentru test.", ""]
    summary = ["| Automat | Perechi (train/test) | Copy | Lookup | CNN | CNN pe celulele care se schimbă | CNN, grile întregi | CNN pe grila mare |",
               "|---|---|---|---|---|---|---|---|"]
    details = []
    datasets = {}

    for title, name, runs, gens, size in AUTOMATA:
        print(f"== {title}")
        model = load_description((ROOT / "examples" / f"{name}.txt").read_text(encoding="utf-8"))
        if size:
            model = resized(model, *size)
        data = build_dataset(model, max(5, int(runs * scale)), gens, seed=0)
        big = build_dataset(bigger(model), max(2, int(10 * scale)), gens, seed=1000)
        save_dataset(data, ROOT / "data" / name)
        datasets[name] = data
        print("  " + describe(data))

        results = [experiment(data, big, epochs=epochs, seed=s, log=None) for s in SEEDS]
        r = results[0]
        cnn_cells = [x["test"]["cnn"]["cells"] for x in results]
        t = r["test"]
        spread = f" ({pct(min(cnn_cells))}–{pct(max(cnn_cells))})" if max(cnn_cells) - min(cnn_cells) > 5e-5 else ""
        big_size = "x".join(map(str, r["bigger_grid"]["size"]))
        summary.append(f"| {title} | {r['train_pairs']}/{r['test_pairs']} | {pct(t['copy']['cells'])} | "
                       f"{pct(t['lookup']['cells'])} | {pct(t['cnn']['cells'])}{spread} | "
                       f"{pct(t['cnn']['changed_cells'])} | {pct(t['cnn']['whole_grids'])} | "
                       f"{pct(r['bigger_grid']['cnn']['cells'])} ({big_size}) |")
        print(f"  cnn {pct(t['cnn']['cells'])}, lookup {pct(t['lookup']['cells'])}, copy {pct(t['copy']['cells'])}")

        d = [f"### {title}", "", f"Set de date: {descriere(data)}.", "",
             f"Rețeaua are {r['parameters']} de ponderi și s-a antrenat în {r['train_seconds']:.0f} s. "
             f"Acuratețea pe celule cu seed-urile {', '.join(map(str, SEEDS))}: "
             f"{', '.join(pct(c) for c in cnn_cells)}. Tabelul (lookup) a văzut în antrenare "
             f"{pct(t['lookup_seen'])} din vecinătățile din test.", ""]
        if "rollout" in r:
            d += ["Rețeaua simulează singură (fiecare generație e prezisă din cea prezisă înainte), "
                  "pornind de la generația 0 a rulărilor de test:", "",
                  "| Pași | Celule corecte | Grile identice cu simulatorul |", "|---|---|---|"]
            d += [f"| {k} | {pct(s['cells'])} | {pct(s['whole_grids'])} |" for k, s in r["rollout"].items()]
        for p in r.get("probabilities", []):
            rule = p["rule"]
            cond = f" dacă {' '.join(map(str, rule['if']))}" if "if" in rule else ""
            d.append(f"- {rule['state']} → {rule['next']}{cond}: probabilitatea reală {p['real']:.2f}, "
                     f"rețeaua dă în medie {p['network']:.3f} ({p['cells']} celule din test)")
        details += d + [""]

    md += ["## Acuratețea pe setul de test", "", *summary, "",
           "Copy = „nimic nu se schimbă”, lookup = tabelul cu vecinătățile 3x3 văzute în antrenare. "
           "Între paranteze, la CNN: cel mai slab și cel mai bun dintre cele 3 seed-uri, dacă diferă.", "",
           "## Pe automate", "", *details]

    print("== curba de învățare")
    md += ["## Curba de învățare", "",
           "Antrenare doar pe primele n rulări, test pe aceleași rulări de test ca mai sus "
           f"(acuratețea pe celule). Cu puține date rețeaua primește mai multe epoci, "
           f"ca să facă cel puțin {MIN_STEPS} de pași de antrenare.", ""]
    for title, name in (("Cyclic (4 stări)", "cyclic"), ("Forest Fire", "forest_fire"), ("Game of Life", "game_of_life")):
        print(f"  {title}")
        rows = learning_curve(datasets[name], CURVE_RUNS, epochs, print)
        md += [f"**{title}**", "", "| Rulări | Perechi | CNN | Lookup | Vecinătăți cunoscute |", "|---|---|---|---|---|"]
        md += [f"| {n} | {pairs} | {pct(c['cells'])} | {pct(lk['cells'])} | {pct(seen)} |" for n, pairs, c, lk, seen in rows]
        md.append("")

    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"rezultatele sunt în {args.out}")


if __name__ == "__main__":
    main()
