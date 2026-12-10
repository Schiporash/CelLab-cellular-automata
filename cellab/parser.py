"""English description -> automaton model (a JSON-serialisable dict).

Every sentence is parsed on its own with the Lark grammar in grammar.lark,
so that when something is not understood we can tell the user exactly which
sentence it was. The pieces are then merged into a single model:

    {"rows": 5, "cols": 5, "neighbours": 8, "border": "fixed",
     "states": ["TREE", "FIRE", "EMPTY"],
     "rules": [
       {"state": "FIRE", "next": "EMPTY"},
       {"state": "TREE", "next": "FIRE", "if": ["FIRE", ">=", 1]}
     ]}

Optional keys: "prob" on a rule, "table" / "wolfram" for elementary (1D)
automata, "seed", "generations" and "initial" (percent per state).
"""

import re
from pathlib import Path

from lark import Lark, Transformer, v_args
from lark.exceptions import UnexpectedInput, VisitError

from .errors import DescriptionError, Problem
from .normalize import split_sentences
from .validation import satisfying_counts

_GRAMMAR = (Path(__file__).parent / "grammar.lark").read_text(encoding="utf-8")
_lark = Lark(_GRAMMAR, parser="earley", ambiguity="resolve")

DEFAULTS = {"neighbours": 8, "border": "fixed"}
DIES, BORN = "<DIES>", "<BORN>"
# the states a cell can die into / be born into, looked up by name
NAMED_TARGETS = {DIES: ("DEAD", "OFF", "EMPTY"), BORN: ("ALIVE", "ON")}
ELEMENTARY_STATES = ["OFF", "ON"]


class _SentenceError(Exception):
    pass


class _Stays:
    """The action "stays [X]", kept apart from "becomes X" so that an "otherwise"
    rule knows whether "the cell does not change" was really what was written."""
    def __init__(self, target):
        self.target = target


@v_args(inline=True)
class _ToModel(Transformer):
    """Turns the parse tree of one sentence into a (kind, value) pair."""

    def INT(self, tok):
        return int(tok)

    def DECIMAL(self, tok):
        return float(tok)

    def NAME(self, tok):
        return str(tok).upper()

    # --- world -----------------------------------------------------------
    def world(self, rows, cols):
        return "size", (rows, cols)

    @v_args(inline=False)
    def name_list(self, names):
        return names

    def states(self, *args):
        return "states", args[-1]  # "There are 2 states: ..." also gives the count

    def neighbourhood(self, value):
        if isinstance(value, int):
            return "neighbours", value
        return "neighbours", 8 if value == "moore" else 4

    def border(self, kind):
        return "border", str(kind)

    # --- rules -----------------------------------------------------------
    def becomes(self, target):
        return target

    def stays(self, target=None):
        return _Stays(target)  # target None = the cell keeps its own state

    # "dies" / "is born": the state is found by its name once all states are known
    def dies(self):
        return DIES

    def born(self):
        return BORN

    def prob_decimal(self, p):
        return "prob", p

    def prob_percent(self, p):
        return "prob", p / 100

    def condition(self, count, state):
        op, value = count
        return "if", [state, op, value]

    def cond_none(self, state):
        return "if", [state, "==", 0]

    def cond_any(self, state):
        return "if", [state, ">=", 1]

    def ge(self, n): return ">=", n
    def le(self, n): return "<=", n
    def eq(self, n): return "==", n
    def gt(self, n): return ">", n
    def lt(self, n): return "<", n

    @v_args(inline=False)
    def one_of(self, values):
        return "in", sorted(set(values))

    def between(self, lo, hi):
        if lo > hi:
            raise _SentenceError(f"'between {lo} and {hi}': the first number must be the smaller one")
        return "in", list(range(lo, hi + 1))

    def cond_passthrough(self, cond):
        return cond

    def with_condition(self, cond):
        return cond

    def rule(self, state, *parts):
        # parts: the target (a state name, or None for "stays") and the
        # ("if" | "prob", value) modifiers, which can come before or after it
        action = next(p for p in parts if not isinstance(p, tuple))
        stays = isinstance(action, _Stays)
        target = action.target if stays else action
        modifiers = [p for p in parts if isinstance(p, tuple)]
        rule = {"state": state, "next": target or state}
        for key, value in modifiers:
            if key in rule:
                raise _SentenceError(f"a rule can have only one '{'if' if key == 'if' else key}' part")
            rule[key] = value
        if "otherwise" in rule:
            rule["otherwise"] = "stays" if stays else "changes"
        return "rule", rule

    def rule_otherwise(self, state, *parts):
        return self.rule(state, *parts, ("otherwise", True))

    def rule_otherwise_it(self, *parts):
        return self.rule(None, *parts, ("otherwise", True))  # the state of the rule before

    def rule_if_first(self, state, cond, *parts):
        return self.rule(state, cond, *parts)

    # --- elementary (1D) automata ----------------------------------------
    def elementary(self, number):
        return "wolfram", number

    def pattern(self, bits, value):
        bits = str(bits).zfill(3)
        if len(bits) != 3 or set(bits) - {"0", "1"} or value not in (0, 1):
            raise _SentenceError("a pattern looks like 'Pattern 110 becomes 1' (three bits -> 0 or 1)")
        return "pattern", (bits, value)

    # --- experiment parameters -------------------------------------------
    def seed(self, value):
        return "seed", value

    def generations(self, value):
        return "generations", value

    def percent_state(self, percent, state):
        return state, percent

    @v_args(inline=False)
    def initial(self, pairs):
        return "initial", dict(pairs)


_transformer = _ToModel()


def wolfram_table(number: int) -> dict[str, int]:
    """Rule number (0-255) -> {"111": b7, "110": b6, ..., "000": b0}."""
    return {format(i, "03b"): (number >> i) & 1 for i in range(7, -1, -1)}


def _resolve_named_targets(rules: list[dict], sentences: list, states: list[str]) -> list[Problem]:
    """Replace the "dies" / "is born" markers with the state of that name
    (DEAD, OFF or EMPTY / ALIVE or ON), whatever order the states were declared in."""
    problems = []
    for rule, sentence in zip(rules, sentences):
        if rule["next"] not in NAMED_TARGETS:
            continue
        names = NAMED_TARGETS[rule["next"]]
        found = [s for s in names if s in states]
        if len(found) == 1:
            rule["next"] = found[0]
        else:
            word = "dies" if rule["next"] == DIES else "is born"
            which = f"there are several ({', '.join(found)})" if found else f"none of {', '.join(names)} is a state"
            problems.append(Problem(f"I don't know which state '{word}' means ({which}), "
                                    f"write it as 'becomes X'", sentence.text, sentence.line))
    return problems


def _expand_otherwise(rules: list[dict], sentences: list, neighbours: int) -> list[Problem]:
    """Turn every "otherwise" rule into a normal one, for the neighbour counts
    that the earlier rules of the same state do not cover (Game of Life: stays
    ALIVE with 2 or 3, otherwise dies -> dies with 0, 1, 4..8). Works when those
    rules all count the same neighbour state. Changes rules in place."""
    problems = []
    kept, kept_sentences = [], []
    for rule, sentence in zip(rules, sentences):
        kind = rule.pop("otherwise", None)
        if kind is None:
            kept.append(rule)
            kept_sentences.append(sentence)
            continue

        def fail(message):
            problems.append(Problem(message, sentence.text, sentence.line))

        guessed = rule["state"] is None
        if guessed:  # "Otherwise it ...": the state of the rule before
            if not kept:
                fail("'otherwise' needs a rule before it, for the same kind of cell")
                continue
            rule["state"] = kept[-1]["state"]
            rule["next"] = rule["next"] or rule["state"]
        if "if" in rule:
            fail("an 'otherwise' rule cannot have its own 'if' part")
            continue
        if rule["next"] == rule["state"]:
            if kind == "stays" or not guessed:
                continue  # "otherwise it stays": a cell no rule applies to stays anyway
            # "Otherwise it dies" right after a DEAD rule: it would change nothing,
            # the writer surely meant another kind of cell
            fail(f"'otherwise it ...' refers to {rule['state']} cells (the rule just before), "
                 f"and for them it changes nothing; write 'Otherwise an X cell ...' with the kind of cell "
                 f"you mean, or put it right after that cell's rule")
            continue
        before = [r for r in kept if r["state"] == rule["state"]]
        if not before:
            fail(f"'otherwise' needs a rule before it for {rule['state']} cells")
            continue
        if any("prob" in r for r in before):
            fail(f"'otherwise' cannot follow a rule with a probability ({rule['state']} cells), "
                 "write the cases out")
            continue
        counted = {r["if"][0] for r in before if "if" in r}
        if any("if" not in r for r in before) or len(counted) != 1:
            fail(f"'otherwise' works only when the earlier {rule['state']} rules all count the same "
                 "kind of neighbour, write the cases out")
            continue
        neighbour_state = counted.pop()
        covered = set().union(*(satisfying_counts(r["if"], neighbours) for r in before))
        rest = sorted(set(range(neighbours + 1)) - covered)
        if rest:
            rule["if"] = [neighbour_state, "in", rest]
            # keep the key order of the other rules: state, next, if, prob
            if "prob" in rule:
                rule["prob"] = rule.pop("prob")
            kept.append(rule)
            kept_sentences.append(sentence)
    rules[:] = kept
    sentences[:] = kept_sentences
    return problems


# (words that tell what the sentence was meant to be, an example of a form that works);
# checked in this order, so "30% of the grid" is about the start, not the size
_SUGGESTIONS = [
    (r"%", "Initially 30% of cells are ALIVE"),
    (r"\bseed\b", "The seed is 42"),
    (r"\b(generations|steps|run|simulate)\b", "Run for 100 generations"),
    (r"\bcell\b.*\b(becomes|stays|dies|born|if|neighbours?)\b",
     "An X cell becomes Y if at least 1 neighbour is Z"),
    (r"\b(grid|world|rows|columns)\b", "The world is a 20x20 grid"),
    (r"\b(states|cells|either)\b", "Cells can be ALIVE or DEAD"),
    (r"\bneighbourhood\b", "Each cell has 8 neighbours"),
]


def _suggest(normalized: str) -> str | None:
    for pattern, example in _SUGGESTIONS:
        if re.search(pattern, normalized):
            return example
    return None


def _describe_parse_error(err: UnexpectedInput, text: str) -> str:
    if hasattr(err, "char"):
        near = text[max(0, err.column - 1):].split(" ")[0] if err.column else ""
        message = f"I don't understand the part starting at '{near}'" if near else "sentence not recognised"
    else:
        message = "the sentence ends too early"
    example = _suggest(text)
    return f'{message}; try: "{example}"' if example else message


def parse_description(description: str) -> dict:
    """Parse a whole description. Raises DescriptionError listing every
    sentence that was not understood (not only the first one)."""
    problems: list[Problem] = []
    model: dict = {}
    rules: list[dict] = []
    rule_sentences = []
    patterns: dict[str, int] = {}

    for sentence in split_sentences(description):
        try:
            kind, value = _transformer.transform(_lark.parse(sentence.normalized))
        except UnexpectedInput as err:
            problems.append(Problem(_describe_parse_error(err, sentence.normalized), sentence.text, sentence.line))
            continue
        except VisitError as err:
            problems.append(Problem(str(err.orig_exc), sentence.text, sentence.line))
            continue

        if kind == "rule":
            rules.append(value)
            rule_sentences.append(sentence)
        elif kind == "pattern":
            patterns[value[0]] = value[1]
        elif kind in model or (kind == "size" and "rows" in model):
            problems.append(Problem(f"'{kind}' is given more than once", sentence.text, sentence.line))
        elif kind == "size":
            model["rows"], model["cols"] = value
        else:
            model[kind] = value

    problems += _resolve_named_targets(rules, rule_sentences, model.get("states", []))
    if problems:
        raise DescriptionError(problems)

    for key, value in DEFAULTS.items():
        model.setdefault(key, value)
    problems += _expand_otherwise(rules, rule_sentences, model["neighbours"])
    if problems:
        raise DescriptionError(problems)
    model["rules"] = rules

    if "wolfram" in model or patterns:
        table = wolfram_table(model["wolfram"]) if "wolfram" in model else {}
        table.update(patterns)
        model["table"] = table
        model.setdefault("states", ELEMENTARY_STATES)
    return _ordered(model)


_KEY_ORDER = ["rows", "cols", "neighbours", "border", "states", "rules",
              "wolfram", "table", "seed", "generations", "initial"]


def _ordered(model: dict) -> dict:
    return {k: model[k] for k in _KEY_ORDER if k in model}
