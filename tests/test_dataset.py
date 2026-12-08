import numpy as np
import pytest

from cellab import load_description, step
from cellab.dataset import build_dataset, load_dataset, random_grid, resized, save_dataset, split_by_run
from conftest import EXAMPLES


def example(name):
    return load_description((EXAMPLES / f"{name}.txt").read_text())


def test_pairs_are_one_step_apart():
    model = example("game_of_life")
    data = build_dataset(model, runs=4, generations=10)
    assert data["inputs"].shape == data["targets"].shape
    assert data["inputs"].shape[1:] == (20, 20)
    for x, y in zip(data["inputs"], data["targets"]):
        assert np.array_equal(step(x, model), y)


def test_consecutive_pairs_of_a_run_follow_each_other():
    data = build_dataset(example("cyclic"), runs=3, generations=8)
    for i in range(len(data["run"]) - 1):
        if data["run"][i] == data["run"][i + 1]:
            assert data["generation"][i + 1] == data["generation"][i] + 1
            assert np.array_equal(data["targets"][i], data["inputs"][i + 1])


def test_runs_start_differently_and_same_seed_gives_same_data():
    model = example("game_of_life")
    a = build_dataset(model, runs=4, generations=5, seed=3)
    b = build_dataset(model, runs=4, generations=5, seed=3)
    assert np.array_equal(a["inputs"], b["inputs"])
    starts = a["inputs"][a["generation"] == 0]
    assert len({s.tobytes() for s in starts}) == 4


def test_run_stops_when_grid_is_still():
    # a single FIRE in a 5x5 forest burns out in a few steps
    model = example("forest_fire")
    data = build_dataset(model, runs=1, generations=100, init="random")
    assert len(data["inputs"]) < 100
    assert np.array_equal(data["inputs"][-1], data["targets"][-1])
    kept = build_dataset(model, runs=1, generations=30, init="random", stop_when_still=False)
    assert len(kept["inputs"]) == 30


def test_probabilistic_model_and_rule30():
    sir = build_dataset(example("sir_epidemic"), runs=2, generations=5)
    assert sir["inputs"].max() < 3
    r30 = build_dataset(example("rule30"), runs=2, generations=5)
    assert r30["inputs"].shape[1:] == (1, 61)


def test_random_grid_and_resize():
    model = resized(example("cyclic"), 12, 7)
    grid = random_grid(model, np.random.default_rng(0))
    assert grid.shape == (12, 7) and grid.max() < 4


def test_split_keeps_runs_together():
    data = build_dataset(example("game_of_life"), runs=10, generations=5)
    train, test = split_by_run(data, 0.2)
    assert not set(train["run"]) & set(test["run"])
    assert len(set(test["run"])) == 2
    assert len(train["inputs"]) + len(test["inputs"]) == len(data["inputs"])


def test_save_and_load(tmp_path):
    data = build_dataset(example("sir_epidemic"), runs=2, generations=3)
    path = save_dataset(data, tmp_path / "sir")
    back = load_dataset(path)
    assert back["model"] == data["model"]
    for key in ("inputs", "targets", "run", "generation"):
        assert np.array_equal(back[key], data[key])


def test_bad_arguments():
    with pytest.raises(ValueError):
        build_dataset(example("cyclic"), init="nope")
    with pytest.raises(ValueError):
        split_by_run(build_dataset(example("cyclic"), runs=1, generations=2))


def test_command_line(tmp_path, capsys):
    from cellab.dataset import main
    out = tmp_path / "ff.npz"
    assert main([str(EXAMPLES / "forest_fire.txt"), "-o", str(out), "--runs", "3", "--size", "10x10"]) == 0
    assert load_dataset(out)["inputs"].shape[1:] == (10, 10)
    assert "pairs from 3 runs" in capsys.readouterr().out
