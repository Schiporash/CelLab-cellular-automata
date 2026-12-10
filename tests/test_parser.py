import pytest

from cellab import DescriptionError, parse_description, wolfram_table
from conftest import EXAMPLES


def parse(text):
    return parse_description(text)


def rules_of(text):
    return parse("The world is a 3x3 grid. Cells can be A, B or C. " + text)["rules"]


def test_forest_fire_matches_deliverable_1():
    model = parse((EXAMPLES / "forest_fire.txt").read_text())
    assert model == {
        "rows": 5, "cols": 5, "neighbours": 8, "border": "fixed",
        "states": ["TREE", "FIRE", "EMPTY"],
        "rules": [
            {"state": "FIRE", "next": "EMPTY"},
            {"state": "TREE", "next": "FIRE", "if": ["FIRE", ">=", 1]},
            {"state": "EMPTY", "next": "EMPTY"},
        ],
    }


@pytest.mark.parametrize("sentence, expected", [
    ("A A cell becomes B if at least 2 neighbours are C.", ["C", ">=", 2]),
    ("A A cell becomes B if at most 2 neighbours are C.", ["C", "<=", 2]),
    ("A A cell becomes B if exactly 3 neighbours are C.", ["C", "==", 3]),
    ("A A cell becomes B if 3 neighbours are C.", ["C", "==", 3]),
    ("A A cell becomes B if more than 3 neighbours are C.", ["C", ">", 3]),
    ("A A cell becomes B if greater than 3 neighbours are C.", ["C", ">", 3]),
    ("A A cell becomes B if fewer than 2 neighbours are C.", ["C", "<", 2]),
    ("A A cell becomes B if less than 2 neighbors are C.", ["C", "<", 2]),
    ("A A cell becomes B if 2, 3 or 6 neighbours are C.", ["C", "in", [2, 3, 6]]),
    ("A A cell becomes B if between 2 and 4 neighbours are C.", ["C", "in", [2, 3, 4]]),
    ("A A cell becomes B if no neighbours are C.", ["C", "==", 0]),
    ("A A cell becomes B if any neighbour is C.", ["C", ">=", 1]),
    ("A A cell becomes B if at least two neighbours are C.", ["C", ">=", 2]),
])
def test_conditions(sentence, expected):
    assert rules_of(sentence) == [{"state": "A", "next": "B", "if": expected}]


@pytest.mark.parametrize("verb", ["becomes", "turns into", "changes to", "changes into", "turns", "transforms into"])
def test_becomes_synonyms(verb):
    assert rules_of(f"A A cell {verb} B.") == [{"state": "A", "next": "B"}]


@pytest.mark.parametrize("sentence", [
    "A B cell stays B.", "A B cell remains B.", "A B cell stays the same.", "A B cell is unchanged.", "A B cell stays.",
])
def test_stays(sentence):
    assert rules_of(sentence) == [{"state": "B", "next": "B"}]


@pytest.mark.parametrize("sentence, prob", [
    ("A A cell becomes B with probability 0.25.", 0.25),
    ("A A cell becomes B with probability 25%.", 0.25),
    ("A A cell becomes B with 25% probability.", 0.25),
    ("A A cell becomes B with probability 1.", 1),
])
def test_probability(sentence, prob):
    assert rules_of(sentence) == [{"state": "A", "next": "B", "prob": prob}]


def test_probability_and_condition_in_any_order():
    a = rules_of("A A cell becomes B with probability 0.5 if any neighbour is C.")
    b = rules_of("A A cell becomes B if any neighbour is C with probability 0.5.")
    assert a == b == [{"state": "A", "next": "B", "prob": 0.5, "if": ["C", ">=", 1]}]


def test_case_insensitive_and_lowercase_states():
    model = parse("the world is a 2 by 3 grid. cells can be alive or dead. "
                  "a dead cell becomes alive if 3 neighbours are alive.")
    assert (model["rows"], model["cols"]) == (2, 3)
    assert model["states"] == ["ALIVE", "DEAD"]
    assert model["rules"][0]["state"] == "DEAD"


@pytest.mark.parametrize("sentence", [
    "Cells can be TREE, FIRE or EMPTY.",
    "A cell can be TREE, FIRE or EMPTY.",
    "Each cell can be TREE, FIRE or EMPTY.",
    "Every cell can be TREE, FIRE, or EMPTY.",
    "The states are TREE, FIRE and EMPTY.",
    "The possible states are TREE, FIRE and EMPTY.",
])
def test_states_spellings(sentence):
    assert parse("The world is a 3x3 grid. " + sentence)["states"] == ["TREE", "FIRE", "EMPTY"]


@pytest.mark.parametrize("size",["5x7", "5 x 7", "5×7", "5 by 7"])
def test_world_size_spellings(size):
    model = parse(f"The world is a {size} grid. Cells can be A or B.")
    assert (model["rows"], model["cols"]) == (5, 7)


@pytest.mark.parametrize("sentence, neighbours", [
    ("Each cell has 4 neighbours.", 4),
    ("Cells have 8 neighbors.", 8),
    ("The neighbourhood is von Neumann.", 4),
    ("The neighborhood is Moore.", 8),
])
def test_neighbourhood(sentence, neighbours):
    assert parse("The world is a 3x3 grid. Cells can be A or B. " + sentence)["neighbours"] == neighbours


@pytest.mark.parametrize("sentence, border", [
    ("The grid wraps around.", "wrap"),
    ("The border is toroidal.", "wrap"),
    ("The edges are periodic.", "wrap"),
    ("The border is fixed.", "fixed"),
    ("The edges are closed.", "fixed"),
])
def test_border(sentence, border):
    assert parse("The world is a 3x3 grid. Cells can be A or B. " + sentence)["border"] == border


def test_defaults():
    model = parse("The world is a 3x3 grid. Cells can be A or B.")
    assert model["neighbours"] == 8 and model["border"] == "fixed" and model["rules"] == []


def test_experiment_parameters():
    model = parse("The world is a 3x3 grid. Cells can be A, B or C. The seed is 42. Run for 50 generations. "
                  "Initially 60% of cells are A, 10% are B and 5% are C.")
    assert model["seed"] == 42
    assert model["generations"] == 50
    assert model["initial"] == {"A": 60, "B": 10, "C": 5}


def test_sentences_on_separate_lines_without_periods():
    model = parse("The world is a 3x3 grid\nCells can be A or B\nA A cell becomes B")
    assert model["rules"] == [{"state": "A", "next": "B"}]


def test_comments_are_ignored():
    model = parse("# a comment. with dots.\nThe world is a 3x3 grid. Cells can be A or B.  # trailing")
    assert model["states"] == ["A", "B"]


def test_wolfram_table():
    assert wolfram_table(30) == {"111": 0, "110": 0, "101": 0, "100": 1,
                                 "011": 1, "010": 1, "001": 1, "000": 0}
    assert wolfram_table(110) == {"111": 0, "110": 1, "101": 1, "100": 0,
                                  "011": 1, "010": 1, "001": 1, "000": 0}


def test_rule_30_by_number_and_by_table_agree():
    by_number = parse((EXAMPLES / "rule30.txt").read_text())
    by_table = parse((EXAMPLES / "rule30_table.txt").read_text())
    assert by_number["table"] == by_table["table"] == wolfram_table(30)
    assert by_table["states"] == ["OFF", "ON"]  # default states for 1D automata


def test_pattern_overrides_rule_number():
    model = parse("The world is a 1x9 grid. Use rule 30. Pattern 000 becomes 1.")
    assert model["table"]["000"] == 1 and model["wolfram"] == 30


# --- errors ----------------------------------------------------------------

def test_unknown_sentence_is_reported_with_its_text_and_line():
    with pytest.raises(DescriptionError) as exc:
        parse("The world is a 3x3 grid.\nCells can be A or B.\nA A cell explodes loudly.")
    [problem] = exc.value.problems
    assert problem.sentence == "A A cell explodes loudly"
    assert problem.line == 3
    assert "explodes" in problem.message


def test_all_bad_sentences_are_reported():
    with pytest.raises(DescriptionError) as exc:
        parse("The world is a 3x3 grid. Hello there. Cells can be A or B. The sky is blue.")
    assert [p.sentence for p in exc.value.problems] == ["Hello there", "The sky is blue"]


def test_incomplete_sentence():
    with pytest.raises(DescriptionError) as exc:
        parse("The world is a 3x3 grid. A A cell becomes B if at least")
    assert "too early" in exc.value.problems[0].message


def test_world_given_twice():
    with pytest.raises(DescriptionError, match="more than once"):
        parse("The world is a 3x3 grid. The world is a 4x4 grid.")


def test_two_probabilities_in_one_rule():
    with pytest.raises(DescriptionError, match="only one"):
        rules_of("A A cell becomes B with probability 0.5 with probability 0.2.")


def test_bad_between_order():
    with pytest.raises(DescriptionError, match="smaller"):
        rules_of("A A cell becomes B if between 5 and 2 neighbours are C.")


def test_bad_pattern():
    with pytest.raises(DescriptionError, match="three bits"):
        parse("The world is a 1x9 grid. Pattern 121 becomes 1.")


# --- free phrasing (the professor writes the automaton in her own words) ----

import json  # noqa: E402

ONOFF = "The world is a 10x10 grid. Cells can be ON or OFF. "
SIZE_ONLY = "Cells can be ON or OFF. "
STATES_ONLY = "The world is a 10x10 grid. "


@pytest.mark.parametrize("name", json.loads((EXAMPLES.parent / "tests" / "example_models.json")
                                            .read_text(encoding="utf-8")))
def test_examples_give_the_same_model_as_before(name):
    before = json.loads((EXAMPLES.parent / "tests" / "example_models.json").read_text(encoding="utf-8"))
    assert parse((EXAMPLES / name).read_text(encoding="utf-8")) == before[name]


@pytest.mark.parametrize("prefix, sentence, expected", [
    (SIZE_ONLY, "The grid is 10x12.", {"rows": 10, "cols": 12}),
    (SIZE_ONLY, "The grid has 10 rows and 12 columns.", {"rows": 10, "cols": 12}),
    (SIZE_ONLY, "A 10x12 grid.", {"rows": 10, "cols": 12}),
    (STATES_ONLY, "There are two states: ON and OFF.", {"states": ["ON", "OFF"]}),
    (STATES_ONLY, "Each cell is either ON or OFF.", {"states": ["ON", "OFF"]}),
    (ONOFF, "We use the Moore neighbourhood.", {"neighbours": 8}),
    (ONOFF, "We use the von Neumann neighbourhood.", {"neighbours": 4}),
    (ONOFF, "Initially 20% of the cells are ON.", {"initial": {"ON": 20}}),
    (ONOFF, "Start with 20% ON cells.", {"initial": {"ON": 20}}),
    (ONOFF, "20% of the cells are ON initially.", {"initial": {"ON": 20}}),
    (ONOFF, "At the start, 20% of cells are ON.", {"initial": {"ON": 20}}),
    (ONOFF, "Run 50 generations.", {"generations": 50}),
    (ONOFF, "Simulate for 50 generations.", {"generations": 50}),
    (ONOFF, "Run the simulation for 50 steps.", {"generations": 50}),
    (ONOFF, "Seed: 42.", {"seed": 42}),
    (ONOFF, "Use random seed 42.", {"seed": 42}),
])
def test_free_phrasing(prefix, sentence, expected):
    model = parse(prefix + sentence)
    assert {k: model[k] for k in expected} == expected


RULE_A_B_3C = {"state": "A", "next": "B", "if": ["C", "==", 3]}


@pytest.mark.parametrize("sentence, rule", [
    ("An A cell becomes B when exactly 3 neighbours are C.", RULE_A_B_3C),
    ("A cells become B if exactly 3 neighbours are C.", RULE_A_B_3C),
    ("A cells turn into B if exactly 3 neighbours are C.", RULE_A_B_3C),
    ("A cells change to B if exactly 3 neighbours are C.", RULE_A_B_3C),
    ("An A cell with exactly 3 C neighbours becomes B.", RULE_A_B_3C),
    ("If an A cell has exactly 3 C neighbours, it becomes B.", RULE_A_B_3C),
    ("An A cell becomes B if it has exactly 3 neighbours that are C.", RULE_A_B_3C),
    ("An A cell becomes B if it has exactly 3 C neighbours.", RULE_A_B_3C),
    ("An A cell becomes B if 3 of its neighbours are C.", RULE_A_B_3C),
    ("An A cell becomes B if 3 or more neighbours are C.", {"state": "A", "next": "B", "if": ["C", ">=", 3]}),
    ("An A cell becomes B if 3 or fewer neighbours are C.", {"state": "A", "next": "B", "if": ["C", "<=", 3]}),
    ("An A cell becomes B if 3 or less neighbours are C.", {"state": "A", "next": "B", "if": ["C", "<=", 3]}),
    ("An A cell with 3 or more C neighbours becomes B.", {"state": "A", "next": "B", "if": ["C", ">=", 3]}),
    ("An A cell becomes B if 2 to 4 neighbours are C.", {"state": "A", "next": "B", "if": ["C", "in", [2, 3, 4]]}),
    ("An A cell becomes B with a probability of 0.1.", {"state": "A", "next": "B", "prob": 0.1}),
])
def test_free_rule_phrasing(sentence, rule):
    assert rules_of(sentence) == [rule]


@pytest.mark.parametrize("sentence, rule", [
    ("An OFF cell becomes ON if exactly 2 neighbours are ON.", {"state": "OFF", "next": "ON", "if": ["ON", "==", 2]}),
    ("An OFF cell with exactly 2 ON neighbours becomes ON.", {"state": "OFF", "next": "ON", "if": ["ON", "==", 2]}),
    ("An ON cell stays the same.", {"state": "ON", "next": "ON"}),
])
def test_on_off_state_names_still_work(sentence, rule):
    assert parse(ONOFF + sentence)["rules"] == [rule]


def test_state_names_containing_rewritten_words():
    model = parse("The world is a 3x3 grid. Cells can be WHEN_X, DEAD_TREE or STEPS. "
                  "A WHEN_X cell becomes DEAD_TREE if at least 1 neighbour is STEPS.")
    assert model["states"] == ["WHEN_X", "DEAD_TREE", "STEPS"]
    assert model["rules"] == [{"state": "WHEN_X", "next": "DEAD_TREE", "if": ["STEPS", ">=", 1]}]


# --- "dies" / "is born": the target state is chosen by its name ------------

@pytest.mark.parametrize("states", ["ALIVE or DEAD", "DEAD or ALIVE"])
@pytest.mark.parametrize("sentence, state, target", [
    ("An ALIVE cell dies if fewer than 2 neighbours are ALIVE.", "ALIVE", "DEAD"),
    ("A DEAD cell is born if exactly 3 neighbours are ALIVE.", "DEAD", "ALIVE"),
    ("A DEAD cell comes alive if exactly 3 neighbours are ALIVE.", "DEAD", "ALIVE"),
    ("A DEAD cell comes to life if exactly 3 neighbours are ALIVE.", "DEAD", "ALIVE"),
    ("ALIVE cells die if more than 3 neighbours are ALIVE.", "ALIVE", "DEAD"),
])
def test_dies_and_born_do_not_depend_on_state_order(states, sentence, state, target):
    rule, = parse(f"The world is a 3x3 grid. Cells can be {states}. {sentence}")["rules"]
    assert (rule["state"], rule["next"]) == (state, target)


def test_dies_with_on_off_states():
    rule, = parse(ONOFF + "An ON cell dies.")["rules"]
    assert rule == {"state": "ON", "next": "OFF"}


@pytest.mark.parametrize("states, sentence", [
    ("LIVE or GONE", "A LIVE cell dies."),
    ("ON, OFF or EMPTY", "An ON cell dies."),
    ("TREE or EMPTY", "An EMPTY cell is born."),
])
def test_dies_or_born_without_a_single_matching_state_is_an_error(states, sentence):
    with pytest.raises(DescriptionError) as err:
        parse(f"The world is a 3x3 grid. Cells can be {states}. {sentence}")
    assert "becomes" in str(err.value) and sentence.rstrip(".") in str(err.value)


# --- "otherwise": a rule for every case the earlier rules leave out ----------

LIFE = "The world is a 3x3 grid. Cells can be ALIVE or DEAD. "


@pytest.mark.parametrize("sentence", [
    "Otherwise it dies.",
    "Otherwise, it becomes DEAD.",
    "Otherwise the cell becomes DEAD.",
    "An ALIVE cell becomes DEAD otherwise.",
    "Otherwise an ALIVE cell dies.",
])
def test_otherwise_game_of_life(sentence):
    rules = parse(LIFE + "An ALIVE cell stays ALIVE if 2 or 3 neighbours are ALIVE. " + sentence)["rules"]
    assert rules == [{"state": "ALIVE", "next": "ALIVE", "if": ["ALIVE", "in", [2, 3]]},
                     {"state": "ALIVE", "next": "DEAD", "if": ["ALIVE", "in", [0, 1, 4, 5, 6, 7, 8]]}]


def test_otherwise_uses_the_neighbourhood_size():
    rules = parse(LIFE + "Each cell has 4 neighbours. An ALIVE cell stays ALIVE if 2 or 3 neighbours are ALIVE. "
                         "Otherwise it dies.")["rules"]
    assert rules[1]["if"] == ["ALIVE", "in", [0, 1, 4]]


def test_otherwise_complements_all_earlier_rules_of_that_state():
    rules = parse(LIFE + "A DEAD cell becomes ALIVE if exactly 3 neighbours are ALIVE. "
                         "An ALIVE cell stays ALIVE if exactly 2 neighbours are ALIVE. "
                         "An ALIVE cell stays ALIVE if exactly 3 neighbours are ALIVE. Otherwise it dies.")["rules"]
    assert rules[-1] == {"state": "ALIVE", "next": "DEAD", "if": ["ALIVE", "in", [0, 1, 4, 5, 6, 7, 8]]}


@pytest.mark.parametrize("sentence", ["Otherwise it stays DEAD.", "Otherwise it remains the same.",
                                      "Otherwise it stays."])
def test_otherwise_stays_adds_no_rule(sentence):
    rules = parse(LIFE + "A DEAD cell becomes ALIVE if exactly 3 neighbours are ALIVE. " + sentence)["rules"]
    assert rules == [{"state": "DEAD", "next": "ALIVE", "if": ["ALIVE", "==", 3]}]


def test_otherwise_with_probability_on_itself():
    rules = parse(LIFE + "A DEAD cell becomes ALIVE if exactly 3 neighbours are ALIVE. "
                         "Otherwise it becomes ALIVE with probability 0.01.")["rules"]
    assert rules[1] == {"state": "DEAD", "next": "ALIVE", "if": ["ALIVE", "in", [0, 1, 2, 4, 5, 6, 7, 8]],
                        "prob": 0.01}


TWO_KINDS = ("An ALIVE cell becomes DEAD if exactly 2 neighbours are ALIVE. "
             "An ALIVE cell becomes DEAD if exactly 3 neighbours are DEAD. ")


@pytest.mark.parametrize("text, words", [
    ("Otherwise it dies.", "otherwise"),
    (TWO_KINDS + "Otherwise it becomes DEAD.", "otherwise"),
    ("An ALIVE cell becomes DEAD if exactly 1 neighbour is ALIVE with probability 0.5. "
     "Otherwise it becomes DEAD.", "probability"),
    ("An ALIVE cell stays ALIVE if 2 neighbours are ALIVE. Otherwise it dies if 3 neighbours are DEAD.",
     "otherwise"),
])
def test_otherwise_errors(text, words):
    with pytest.raises(DescriptionError) as err:
        parse(LIFE + text)
    assert words in str(err.value).lower()


@pytest.mark.parametrize("text", [TWO_KINDS, "An ALIVE cell becomes DEAD with probability 0.5. "])
def test_otherwise_stays_is_never_an_error(text):
    parse(LIFE + text + "Otherwise it stays ALIVE.")


def test_free_game_of_life_simulates_like_the_example():
    from cellab import Simulation
    free = """
        A 20x20 grid. The edges wrap around.
        There are two states: ALIVE and DEAD.
        A DEAD cell is born when it has exactly three ALIVE neighbours.
        An ALIVE cell with two or three ALIVE neighbours stays alive.
        Otherwise it dies.
        At the start, 30% of the cells are ALIVE.
        Simulate 100 generations. Seed: 66.
    """
    example = parse((EXAMPLES / "game_of_life.txt").read_text(encoding="utf-8"))
    sims = [Simulation(parse(free)), Simulation(example)]
    for sim in sims:
        for _ in range(20):
            sim.step()
    assert (sims[0].grid == sims[1].grid).all()


# --- when a sentence is still not understood, show a form that works --------

@pytest.mark.parametrize("sentence, hint", [
    ("An A cell flips to B if C is near.", "becomes"),
    ("The grid measures ten cells.", "grid"),
    ("The cells may be A, B and C sometimes.", "cells can be"),
    ("About 30% of the grid is A.", "initially"),
    ("Pick seed number 4.", "seed is"),
    ("Go on for 10 generations please.", "run for"),
])
def test_error_suggests_a_form_that_works(sentence, hint):
    with pytest.raises(DescriptionError) as err:
        rules_of(sentence)
    message = str(err.value).lower()
    assert "try:" in message and hint in message


def test_error_without_keywords_has_no_suggestion():
    with pytest.raises(DescriptionError) as err:
        rules_of("Hello there.")
    assert "try:" not in str(err.value).lower()


# --- found in review ---------------------------------------------------------

@pytest.mark.parametrize("name", ["WHEN", "WHENEVER", "DIE", "TURN", "MIN"])
def test_state_names_in_capitals_are_not_rewritten(name):
    model = parse(f"The world is a 3x3 grid. Cells can be {name} or B. A {name} cell becomes B "
                  f"when at least 1 neighbour is {name}.")
    assert model["states"] == [name, "B"]
    assert model["rules"] == [{"state": name, "next": "B", "if": [name, ">=", 1]}]


ALIVE_THEN_DEAD = ("An ALIVE cell stays ALIVE if 2 or 3 neighbours are ALIVE. "
                   "A DEAD cell is born if exactly 3 neighbours are ALIVE. ")


@pytest.mark.parametrize("last", ["Otherwise it dies.", "Otherwise it becomes DEAD."])
def test_otherwise_it_that_changes_nothing_is_an_error(last):
    # "it" is the DEAD cell of the rule just before, so "dies" would change nothing:
    # the ALIVE cells would never die and nobody would notice
    with pytest.raises(DescriptionError) as err:
        parse(LIFE + ALIVE_THEN_DEAD + last)
    assert "otherwise" in str(err.value).lower() and "DEAD" in str(err.value)


def test_otherwise_it_refers_to_the_rule_just_before():
    rules = parse(LIFE + ALIVE_THEN_DEAD + "Otherwise it becomes ALIVE with probability 0.01.")["rules"]
    assert rules[-1]["state"] == "DEAD" and rules[-1]["next"] == "ALIVE"
