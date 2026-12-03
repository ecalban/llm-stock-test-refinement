"""Step 7 of the test layer: let the GA (testgen/ga.py) find test inputs that kill mutants.

Why: the LLM often guesses the wrong expected value, and those tests are deleted by
keep_valid. Here the GA only chooses INPUTS; the expected value comes from running
the original code, so it is always right (no oracle problem).

    source --load_mutants--> mutants (in memory, via mutmut 2.5.1's own API)
    individual --target.decode--> kwargs
    kwargs --kills--> which mutants behave differently from the original
    fitness = number of NEW mutants an input kills
    search_suite: evolve -> keep the best input -> mark its mutants killed -> repeat
    render_test: every kept input becomes a pytest test with the original's output

testgen/ must not import prediction/: the code under test is read as a file and run
with exec(), and the Target (which function, which genes) is defined by the caller
(scripts/run_ga.py).

tests/test_ga_inputs.py describes what each function must do. Fill in the TODOs in
this order: literal_constants -> outcome -> kills -> make_fitness -> search_suite -> render_test.
load_mutants, compile_function and plain are given.
"""

from __future__ import annotations

import ast
import inspect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from joblib.testing import raises
from mutmut import Context, list_mutations, mutate
from sklearn.utils.multiclass import type_of_target

from testgen.ga import Gene, Individual, evolve

Outcome = tuple[str, Any]  # ("ok", plain value) or ("raise", exception class name)


# --- given ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mutant:
    """One mutant of the code under test, kept in memory."""

    index: int  # 0-based position in mutmut's list for this file
    line: int  # 1-based line number of the change
    source: str  # the whole mutated file


def load_mutants(source: str, filename: str) -> list[Mutant]:
    """All mutants mutmut would make for this file. Given.

    Uses mutmut's library functions, so no subprocess and no file is changed on disk.
    """
    mutants = []
    for index, mutation_id in enumerate(list_mutations(Context(source=source, filename=filename))):
        mutated, count = mutate(Context(source=source, filename=filename, mutation_id=mutation_id))
        if count:
            mutants.append(Mutant(index, _first_changed_line(source, mutated), mutated))
    return mutants


def _first_changed_line(a: str, b: str) -> int:
    for number, (x, y) in enumerate(zip(a.splitlines(), b.splitlines()), start=1):
        if x != y:
            return number
    return 0


def compile_function(source: str, func_name: str, module_name: str = "target_under_test") -> Callable:
    """Run `source` as a fresh module and return its function `func_name`. Given.

    A mutant whose source does not even run gets a function that raises the same error,
    so it is simply "killed" by any input.
    """
    module = ModuleType(module_name)
    try:
        exec(compile(source, module_name, "exec"), module.__dict__)
        return getattr(module, func_name)
    except Exception as error:  # noqa: BLE001 - a broken mutant is still a mutant
        def broken(*_args, _error=error, **_kwargs):
            raise _error
        return broken


def plain(value):
    """Turn a result into plain Python data that == can compare. Given.

    pandas/numpy objects -> lists/dicts, NaN -> None (because nan != nan),
    tuples -> lists. This exact function is also copied into the generated test file,
    which is why it has no type hints (they would need imports there).
    """
    if hasattr(value, "to_dict") and hasattr(value, "columns"):  # DataFrame
        return {str(c): plain(value[c]) for c in value.columns}
    if hasattr(value, "tolist"):  # Series, ndarray, numpy scalar
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@dataclass(frozen=True)
class Target:
    """What the GA tests: one function, the genes of an input, and how genes become arguments."""

    func_name: str
    module_import: str  # used in the generated test: from <module_import> import <func_name>
    genes: Sequence[Gene]
    decode: Callable[[Individual], dict[str, Any]]  # individual -> keyword arguments (plain data)
    series_args: tuple[str, ...] = ()  # arguments that must be passed as pd.Series, not a list


def with_series(fn: Callable, series_args: Sequence[str]) -> Callable:
    """Wrap fn so the arguments named in series_args are turned into pd.Series first. Given.

    decode() returns plain lists (so they can be written into a test file); functions
    that call Series methods on an argument (e.g. actions.isin) need this wrapper.
    """
    if not series_args:
        return fn

    def wrapped(**kwargs):
        import pandas as pd
        return fn(**{k: pd.Series(v) if k in series_args else v for k, v in kwargs.items()})
    return wrapped


def render_args(kwargs: dict[str, Any], series_args: Sequence[str] = ()) -> str:
    """Keyword arguments as source code. Given.

    render_args({"p": 0.5, "xs": [1, 2]}, ["xs"]) == "p=0.5, xs=pd.Series([1, 2])"
    """
    parts = []
    for name, value in kwargs.items():
        text = repr(value)
        parts.append(f"{name}=pd.Series({text})" if name in series_args else f"{name}={text}")
    return ", ".join(parts)


@dataclass(frozen=True)
class Found:
    """One input the GA kept, and the mutants it kills that nothing before it killed."""

    kwargs: dict[str, Any]
    expected: Outcome  # what the ORIGINAL code does with kwargs
    new_kills: frozenset[int]


@dataclass
class SuiteResult:
    found: list[Found] = field(default_factory=list)
    killed: set[int] = field(default_factory=set)
    total: int = 0
    evaluations: int = 0

    @property
    def score(self) -> float:
        return len(self.killed) / self.total if self.total else 0.0


def literal_constants(source: str) -> list[float]:
    values = set()                      # unique values
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Constant)            # a literal in the code
            and isinstance(node.value, (int, float))  # a number...
            and not isinstance(node.value, bool)      # ...but not True/False
        ):
            values.add(node.value)
    return sorted(values)               # new ascending list                      # sorted, as a list


def outcome(fn: Callable, kwargs: dict[str, Any]) -> Outcome:
    """Call fn(**kwargs).

    - it returns  -> ("ok", plain(result))
    - it raises   -> ("raise", type(error).__name__)   (catch Exception, not BaseException)
    """
    try:
        result = fn(**kwargs)
        return ("ok", plain(result))
    except Exception as error:
        return ('raise', type(error).__name__)


def kills(original, mutants, kwargs):
    expected = outcome(original, kwargs)            # the original's outcome, computed ONCE
    killed = set()
    for index, value in mutants.items():
        if outcome(value, kwargs) != expected:
            killed.add(index)
    return killed


def make_fitness(original, mutants, decode, already_killed):
    def fitness(individual):
        kwargs = decode(individual)
        new = kills(original,mutants,kwargs) - already_killed
        return float(len(new))
    return fitness

def search_suite(
    original: Callable,
    mutants: dict[int, Callable],
    target: Target,
    initial: Sequence[Individual],
    rng: random.Random,
    *,
    max_tests: int = 10,
    generations: int = 20,
    already_killed: set[int] | None = None,
    **operators,
) -> SuiteResult:
    result = SuiteResult(killed=set(already_killed or ()), total=len(mutants))
    for _ in range(max_tests):
        # 1. fitness that ignores what is already killed
        fitness = make_fitness(original, mutants, target.decode, result.killed)
        # 2. run the GA; stop early if it kills everything still alive
        run = evolve(fitness, initial, target.genes, generations=generations,
                     rng=rng, target= result.total - len(result.killed) , **operators)
        result.evaluations += run.evaluations
        # 3. nothing new can be killed -> stop
        if run.best_fitness == 0:
            break
        # 4. keep the best input as a test
        kwargs = target.decode(run.best)
        new = kills(original, mutants, kwargs) - result.killed

        result.found.append(Found(kwargs, outcome(original, kwargs), frozenset(new)))
        result.killed |= new
        # 5. everything killed -> stop
        if len(result.killed) == result.total:
            break
    return result

def render_test(found: Sequence[Found], target: Target) -> str:
    lines = [
        "import math",
        "import pandas as pd",
        "import pytest",
        f"from {target.module_import} import {target.func_name}",
        "",
        "",
        inspect.getsource(plain),
    ]
    for number, f in enumerate(found, start=1):
        call = f"{target.func_name}({render_args(f.kwargs, target.series_args)})"
        kind, value = f.expected
        lines.append("")
        lines.append(f"def test_ga_{number}():")
        if kind == "ok":
            lines.append(f"    assert plain({call}) == {value!r}")
        else:
            lines.append(f"    with pytest.raises({value}):")
            lines.append(f"        {call}")
    return "\n".join(lines) + "\n"
