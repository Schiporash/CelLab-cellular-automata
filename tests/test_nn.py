import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cellab import load_description  # noqa: E402
from cellab.dataset import build_dataset, resized  # noqa: E402
from cellab.nn import Lookup, NextGeneration, experiment, neighbourhood_codes, one_hot, predict, scores  # noqa: E402
from conftest import EXAMPLES  # noqa: E402


def example(name):
    return load_description((EXAMPLES / f"{name}.txt").read_text())


def test_one_hot_and_network_shapes():
    grids = np.array([[[0, 1, 2], [2, 1, 0]]], dtype=np.uint8)
    x = one_hot(grids, 3)
    assert x.shape == (1, 3, 2, 3)
    assert x.sum(dim=1).eq(1).all()
    net = NextGeneration(3, hidden=8, border="wrap")
    assert net(x).shape == (1, 3, 2, 3)
    # the same network works on another grid size
    assert predict(net, np.zeros((2, 7, 5), dtype=np.uint8)).shape == (2, 7, 5)


def test_neighbourhood_codes_differ_only_by_neighbourhood():
    grid = np.zeros((1, 5, 5), dtype=np.uint8)
    grid[0, 2, 2] = 1
    wrap = neighbourhood_codes(grid, 2, "wrap")
    assert len(np.unique(wrap)) == 10   # 9 cells see the 1 in a different place + all the others
    fixed = neighbourhood_codes(np.zeros((1, 3, 3), dtype=np.uint8), 2, "fixed")
    assert len(np.unique(fixed)) == 9   # corners, edges and the middle all see the border differently


def test_lookup_is_perfect_on_the_training_data_of_a_deterministic_automaton():
    data = build_dataset(example("game_of_life"), runs=3, generations=10)
    predicted, seen = Lookup(data).predict(data["inputs"])
    assert seen == 1
    assert np.array_equal(predicted, data["targets"])


def test_scores():
    inputs = np.array([[[0, 0], [1, 1]]])
    targets = np.array([[[0, 1], [1, 0]]])
    s = scores(inputs, targets, inputs)
    assert s["cells"] == 0.5 and s["changed_cells"] == 0 and s["whole_grids"] == 0
    assert scores(inputs, targets, targets)["whole_grids"] == 1


def test_network_learns_rule30():
    data = build_dataset(example("rule30"), runs=10, generations=30)
    result = experiment(data, epochs=15, log=None)
    assert result["test"]["cnn"]["cells"] > 0.99
    assert result["rollout"][5]["cells"] > 0.99


def test_network_learns_game_of_life_and_works_on_a_bigger_grid():
    model = example("game_of_life")
    data = build_dataset(model, runs=20, generations=50)
    big = build_dataset(resized(model, 40, 40), runs=2, generations=10, seed=5)
    result = experiment(data, big, epochs=40, log=None)
    assert result["test"]["cnn"]["cells"] > 0.99
    assert result["bigger_grid"]["cnn"]["cells"] > 0.99


def test_network_learns_the_probabilities_of_sir():
    model = resized(example("sir_epidemic"), 20, 20)
    data = build_dataset(model, runs=30, generations=50)
    result = experiment(data, epochs=30, log=None)
    found = {p["rule"]["next"]: p["network"] for p in result["probabilities"]}
    assert abs(found["INFECTED"] - 0.3) < 0.05
    assert abs(found["RECOVERED"] - 0.1) < 0.03


def test_small_grid_is_enlarged_and_runs_are_added():
    from cellab.nn import MIN_PAIRS, dataset_for
    data, big = dataset_for(example("forest_fire"), log=None)   # 5x5, burns out in a few steps
    assert data["inputs"].shape[1:] == (30, 30)
    assert big["inputs"].shape[1:] == (60, 60)
    assert len(data["inputs"]) >= MIN_PAIRS


def test_command_line_takes_a_description_a_model_or_a_dataset(tmp_path, capsys):
    from cellab import save_model
    from cellab.dataset import save_dataset
    from cellab.nn import main
    text = tmp_path / "rule.txt"
    text.write_text("The world is a 1x40 grid. Use rule 90.\n")
    assert main([str(text), "--quiet", "--runs", "10", "--generations", "20", "--epochs", "5",
                 "--save-data", str(tmp_path / "r90")]) == 0
    assert "cnn" in capsys.readouterr().out
    assert main([str(tmp_path / "r90.npz"), "--quiet", "--epochs", "1"]) == 0

    model = example("rule30")
    save_model(model, tmp_path / "r30.json")
    assert main([str(tmp_path / "r30.json"), "--quiet", "--size", "1x30", "--runs", "5", "--epochs", "1"]) == 0

    (tmp_path / "bad.txt").write_text("bla bla\n")
    assert main([str(tmp_path / "bad.txt")]) == 1
    assert "DescriptionError" in capsys.readouterr().err
