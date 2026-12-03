"""Specification for testgen/ga_inputs.py. Make these pass.

No LLM: the code under test is a tiny function (TOY) whose 14 mutants come from
mutmut's own API, and for search_suite a hand-made set of fake mutants.
All randomness is seeded, so every test is deterministic.
"""

import ast
import math
import random
import subprocess
import sys

import pandas as pd
import pytest

from testgen.ga import Gene
from testgen.ga_inputs import (
    Found,
    Target,
    compile_function,
    kills,
    literal_constants,
    load_mutants,
    make_fitness,
    outcome,
    plain,
    render_args,
    render_test,
    search_suite,
    with_series,
)

TOY = '''def classify(p, buy=0.55, sell=0.45):
    if not 0 <= sell < buy <= 1:
        raise ValueError("thresholds must satisfy 0 <= sell < buy <= 1")
    if p >= buy:
        return "buy"
    if p <= sell:
        return "sell"
    return "hold"
'''

ORIGINAL = compile_function(TOY, "classify")
MUTANTS = {m.index: compile_function(m.source, "classify") for m in load_mutants(TOY, "toy.py")}
P_ONLY = Target("classify", "toy", [Gene(0.0, 1.0)], lambda ind: {"p": round(ind[0], 2)})


# --- given helpers (these pass already) ----------------------------------------------


def test_toy_has_14_mutants():
    assert sorted(MUTANTS) == list(range(14))


def test_render_args_and_with_series():
    assert render_args({"p": 0.5, "xs": [1, 2]}, ["xs"]) == "p=0.5, xs=pd.Series([1, 2])"
    first = with_series(lambda xs: xs.iloc[0], ["xs"])
    assert first(xs=[7, 8]) == 7


def test_plain_makes_nan_comparable():
    assert plain(pd.Series([1.0, float("nan")])) == [1.0, None]
    assert plain(pd.DataFrame({"a": [1, 2]})) == {"a": [1, 2]}


# --- literal_constants -------------------------------------------------------------


def test_literal_constants_of_toy():
    assert literal_constants(TOY) == [0, 0.45, 0.55, 1]


def test_literal_constants_skips_bools_and_strings():
    assert literal_constants("x = True\ny = 'a'\nz = 3\nw = 2.5\nv = 3\n") == [2.5, 3]


# --- outcome -------------------------------------------------------------------------


def test_outcome_of_a_normal_return():
    assert outcome(ORIGINAL, {"p": 0.9}) == ("ok", "buy")


def test_outcome_of_an_exception_is_its_class_name():
    assert outcome(ORIGINAL, {"p": 0.5, "buy": 0.4, "sell": 0.6}) == ("raise", "ValueError")


def test_outcome_uses_plain():
    nan_series = compile_function("import pandas as pd\ndef f():\n    return pd.Series([float('nan')])\n", "f")
    assert outcome(nan_series, {}) == ("ok", [None])


# --- kills ---------------------------------------------------------------------------


def test_boundary_value_kills_the_off_by_one_mutant():
    # mutants 0-3 break the threshold check (e.g. buy=1.55), so every input kills them.
    # mutant 9 is `p > buy` instead of `p >= buy`: only p == 0.55 exactly tells them apart
    assert 9 in kills(ORIGINAL, MUTANTS, {"p": 0.55})
    assert 9 not in kills(ORIGINAL, MUTANTS, {"p": 0.56})


def test_changed_error_message_is_not_killed():
    # mutant 8 only changes the ValueError text; we compare the exception class
    assert 8 not in kills(ORIGINAL, MUTANTS, {"p": 0.5, "buy": 0.4, "sell": 0.6})


# --- make_fitness: this is the hand-solved example (report / Thursday) -----------------


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (0.20, 5.0),  # sell:  mutants 0, 1, 2, 3, 12
        (0.50, 5.0),  # hold:  mutants 0, 1, 2, 3, 13
        (0.55, 6.0),  # buy at the boundary: mutants 0, 1, 2, 3, 9, 10
        (0.90, 5.0),  # buy:   mutants 0, 1, 2, 3, 10
    ],
)
def test_hand_example_fitness(p, expected):
    fitness = make_fitness(ORIGINAL, MUTANTS, P_ONLY.decode, already_killed=set())
    assert fitness([p]) == expected


def test_fitness_ignores_already_killed_mutants():
    fitness = make_fitness(ORIGINAL, MUTANTS, P_ONLY.decode, already_killed={0, 1, 2, 3})
    assert fitness([0.55]) == 2.0  # only 9 and 10 are new
    assert isinstance(fitness([0.55]), float)


# --- search_suite (fake mutants: easy to reason about) -------------------------------

FAKE_ORIGINAL = lambda x: x > 5  # noqa: E731
FAKE_MUTANTS = {
    0: lambda x: x >= 5,  # killed only by x == 5
    1: lambda x: x > 6,  # killed only by x == 6
    2: lambda x: 5 < x,  # equivalent: can never be killed
}
FAKE = Target("f", "fake", [Gene(0, 10, integer=True)], lambda ind: {"x": ind[0]})
START = [[0], [2], [8], [10]]  # none of these kills anything yet


def test_search_finds_both_boundaries():
    result = search_suite(FAKE_ORIGINAL, FAKE_MUTANTS, FAKE, START, random.Random(0))
    assert result.killed == {0, 1}
    assert sorted(f.kwargs["x"] for f in result.found) == [5, 6]
    assert result.score == pytest.approx(2 / 3)


def test_search_records_expected_output_and_new_kills():
    result = search_suite(FAKE_ORIGINAL, FAKE_MUTANTS, FAKE, START, random.Random(0))
    by_x = {f.kwargs["x"]: f for f in result.found}
    assert by_x[5] == Found({"x": 5}, ("ok", False), frozenset({0}))
    assert by_x[6] == Found({"x": 6}, ("ok", True), frozenset({1}))


def test_search_stops_at_max_tests():
    result = search_suite(FAKE_ORIGINAL, FAKE_MUTANTS, FAKE, START, random.Random(0), max_tests=1)
    assert len(result.found) == 1


def test_search_skips_already_killed():
    result = search_suite(FAKE_ORIGINAL, FAKE_MUTANTS, FAKE, START, random.Random(0), already_killed={0})
    assert [f.kwargs["x"] for f in result.found] == [6]
    assert result.killed == {0, 1}


def test_search_is_repeatable_with_the_same_seed():
    a = search_suite(ORIGINAL, MUTANTS, P_ONLY, [[0.1], [0.3], [0.7], [0.9]], random.Random(3))
    b = search_suite(ORIGINAL, MUTANTS, P_ONLY, [[0.1], [0.3], [0.7], [0.9]], random.Random(3))
    assert a.found == b.found
    assert a.evaluations > 0


@pytest.mark.parametrize("seed", range(10))
def test_search_on_toy_kills_every_killable_mutant(seed):
    # With only p as input, 9 of the 14 mutants can be killed; 4-8 need other thresholds
    # or are equivalent. Seeding with the constants of the code makes this reliable
    # (without them about 1 seed in 10 misses a boundary).
    initial = [[c] for c in literal_constants(TOY)] + [[0.25], [0.5], [0.75]]
    result = search_suite(ORIGINAL, MUTANTS, P_ONLY, initial, random.Random(seed))
    assert result.killed == {0, 1, 2, 3, 9, 10, 11, 12, 13}


# --- render_test ---------------------------------------------------------------------


def test_rendered_file_runs_green_against_the_original(tmp_path):
    found = [
        Found({"p": 0.55}, ("ok", "buy"), frozenset({0, 9, 10})),
        Found({"p": 0.5, "buy": 0.4, "sell": 0.6}, ("raise", "ValueError"), frozenset({2})),
    ]
    code = render_test(found, P_ONLY)
    ast.parse(code)
    assert "def test_ga_1" in code and "def test_ga_2" in code

    (tmp_path / "toy.py").write_text(TOY)
    (tmp_path / "test_toy_ga.py").write_text(code)
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_toy_ga.py"],
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout
    assert "2 passed" in run.stdout


def test_rendered_file_fails_against_a_mutant(tmp_path):
    found = [Found({"p": 0.55}, ("ok", "buy"), frozenset({9}))]
    (tmp_path / "toy.py").write_text(TOY.replace("p >= buy", "p > buy"))  # mutant 9
    (tmp_path / "test_toy_ga.py").write_text(render_test(found, P_ONLY))
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_toy_ga.py"],
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 1


def test_rendered_file_passes_series_arguments(tmp_path):
    source = "def first(xs):\n    return xs.iloc[0]\n"
    target = Target("first", "series_mod", [Gene(0, 9)], lambda ind: {"xs": ind}, series_args=("xs",))
    code = render_test([Found({"xs": [3, 4]}, ("ok", 3), frozenset())], target)
    assert "pd.Series([3, 4])" in code

    (tmp_path / "series_mod.py").write_text(source)
    (tmp_path / "test_series_ga.py").write_text(code)
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_series_ga.py"],
                         cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


# --- hand-solved example: one generation (docs/ga_el_ornegi.md) -----------------------


def test_hand_example_one_generation():
    # Population and fitness from test_hand_example_fitness; elite=1, k=2, Random(2).
    from testgen.ga import next_generation

    population = [[0.20], [0.50], [0.55], [0.90]]
    fitness = [5.0, 5.0, 6.0, 5.0]
    new = next_generation(population, fitness, P_ONLY.genes, random.Random(2),
                          elite=1, k=2, crossover_rate=0.7, mutation_rate=1.0)
    assert [round(ind[0], 4) for ind in new] == [0.55, 0.1585, 0.4749, 0.1037]
    # the child of C (0.55) moved between the thresholds ("hold") and kills mutant 13
    assert 13 in kills(ORIGINAL, MUTANTS, P_ONLY.decode(new[2]))
