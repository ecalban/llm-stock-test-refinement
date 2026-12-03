"""Let the GA write tests for one module, optionally on top of the LLM's tests.

Usage (from the repository root):
    python -m scripts.run_ga prediction/signals.py
    python -m scripts.run_ga prediction/indicators.py --seed 1 --generations 30
    python -m scripts.run_ga prediction/signals.py --merge tests/generated/signals/<run>/line/test_signals.py

1. all mutants of the module are made in memory (testgen.ga_inputs.load_mutants)
2. for every function listed in TARGETS[module] the GA searches inputs; functions of
   the same file share the set of killed mutants, so later ones only chase new mutants
3. the inputs become tests/generated/ga/test_<module>_ga.py (expected values from the
   original code)
4. with --merge the GA tests are added to an LLM test file (feedback.merge_tests) and
   mutmut measures the LLM file alone and the merged file: "LLM" vs "LLM + GA"
5. one row per run goes to results/ga.csv

The GA itself never calls an LLM, so a run costs no tokens. This script is given;
the work is in testgen/ga_inputs.py.

Targets live here, not in testgen/, because they name prediction/ functions
(testgen/ must stay independent of prediction/).
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from testgen.feedback import merge_tests
from testgen.ga import Gene, Individual
from testgen.ga_inputs import (
    Target,
    compile_function,
    literal_constants,
    load_mutants,
    render_test,
    search_suite,
    with_series,
)
from testgen.mutation import run_mutmut

# --- input encodings -----------------------------------------------------------------
# Values are rounded to 2 decimals so the GA can land exactly on a boundary like 0.55.

PROB = Gene(-0.2, 1.2)  # a little outside [0, 1]: the code must reject those values
PRICE = Gene(0.0, 100.0)  # 0 is allowed on purpose: the code must reject it
N_PRICES = 6


def _r(values: Individual) -> list[float]:
    return [round(v, 2) for v in values]


def _signals(ind: Individual) -> dict:
    *probs, buy, sell = _r(ind)
    return {"probabilities": probs, "buy_threshold": buy, "sell_threshold": sell}


def _signals_defaults(ind: Individual) -> dict:
    return {"probabilities": _r(ind)}  # default thresholds: their mutants need this call


ACTIONS = ["buy", "sell", "hold", "short"]  # "short" is invalid on purpose


def _actions(ind: Individual) -> dict:
    return {"actions": [ACTIONS[int(v)] for v in ind]}


def _prices_window(name: str):
    def decode(ind: Individual) -> dict:
        return {"prices": _r(ind[:N_PRICES]), "window": int(ind[N_PRICES])}
    return Target(name, "prediction.indicators", [PRICE] * N_PRICES + [Gene(0, 8, integer=True)], decode)


def _macd(ind: Individual) -> dict:
    fast, slow, signal = (int(v) for v in ind[N_PRICES:])
    return {"prices": _r(ind[:N_PRICES]), "fast": fast, "slow": slow, "signal": signal}


def _bollinger(ind: Individual) -> dict:
    return {"prices": _r(ind[:N_PRICES]), "window": int(ind[N_PRICES]), "num_std": round(ind[N_PRICES + 1], 2)}


WINDOW = Gene(0, 8, integer=True)
TARGETS: dict[str, list[Target]] = {
    "prediction/signals.py": [
        Target("generate_signals", "prediction.signals", [PROB] * 5, _signals),
        Target("generate_signals", "prediction.signals", [PROB] * 3, _signals_defaults),
        Target("target_positions", "prediction.signals", [Gene(0, 3, integer=True)] * 4, _actions,
               series_args=("actions",)),
    ],
    "prediction/indicators.py": [
        _prices_window("sma"),
        _prices_window("ema"),
        _prices_window("rsi"),
        Target("macd", "prediction.indicators", [PRICE] * N_PRICES + [WINDOW] * 3, _macd),
        Target("bollinger_bands", "prediction.indicators",
               [PRICE] * N_PRICES + [WINDOW, Gene(0.0, 4.0)], _bollinger),
    ],
}

CSV_COLUMNS = [
    "started_at", "target", "seed", "generations", "population", "mutants_total",
    "ga_tests", "ga_killed", "ga_score_inprocess", "evaluations", "ga_seconds",
    "merge_file", "llm_score", "llm_ga_score", "error",
]


def seeded_population(constants: list[float], genes: list[Gene], size: int,
                      rng: random.Random) -> list[Individual]:
    """First population: one individual per constant of the code (every gene set to
    that constant, clipped to its range), the rest uniform random."""
    population = [[g.clip(c) for g in genes] for c in constants][:size]
    while len(population) < size:
        population.append([g.clip(rng.uniform(g.lo, g.hi)) for g in genes])
    return population


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="e.g. prediction/signals.py")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--max-tests", type=int, default=15, help="per function")
    parser.add_argument("--merge", type=Path, help="an LLM test file to add the GA tests to")
    parser.add_argument("--out", type=Path, default=Path("results/ga.csv"))
    args = parser.parse_args(argv)

    key = args.target.as_posix()
    if key not in TARGETS:
        sys.exit(f"no GA targets for {key}; known: {', '.join(TARGETS)}")

    source = args.target.read_text(encoding="utf-8")
    mutants = load_mutants(source, key)
    constants = literal_constants(source)
    rng = random.Random(args.seed)
    started = time.perf_counter()

    killed: set[int] = set()
    found, evaluations = [], 0
    code = ""
    for target in TARGETS[key]:
        original = with_series(compile_function(source, target.func_name), target.series_args)
        compiled = {m.index: with_series(compile_function(m.source, target.func_name), target.series_args)
                    for m in mutants}
        initial = seeded_population(constants, list(target.genes), args.population, rng)
        result = search_suite(original, compiled, target, initial, rng,
                              max_tests=args.max_tests, generations=args.generations,
                              already_killed=killed)
        killed, evaluations = result.killed, evaluations + result.evaluations
        found += result.found
        part = render_test(result.found, target)
        code = merge_tests(code, part) if code else part
        print(f"{target.func_name}: {len(result.found)} tests, killed so far "
              f"{len(killed)}/{len(mutants)}", flush=True)
    seconds = time.perf_counter() - started

    out_dir = Path("tests/generated/ga")
    out_dir.mkdir(parents=True, exist_ok=True)
    ga_file = out_dir / f"test_{args.target.stem}_ga.py"
    ga_file.write_text(code, encoding="utf-8")
    print(f"wrote {ga_file} ({len(found)} tests, in-process score "
          f"{len(killed) / len(mutants):.3f}, {seconds:.1f}s)")

    llm_score = llm_ga_score = ""
    error = ""
    if args.merge:
        merged = out_dir / f"test_{args.target.stem}_llm_ga.py"
        merged.write_text(merge_tests(args.merge.read_text(encoding="utf-8"), code), encoding="utf-8")
        before, after = run_mutmut(args.target, args.merge), run_mutmut(args.target, merged)
        error = before.error or after.error
        llm_score, llm_ga_score = round(before.score, 4), round(after.score, 4)
        print(f"mutmut: LLM {llm_score}  ->  LLM + GA {llm_ga_score}  {error[:80]}")

    row = {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": key, "seed": args.seed, "generations": args.generations,
        "population": args.population, "mutants_total": len(mutants),
        "ga_tests": len(found), "ga_killed": len(killed),
        "ga_score_inprocess": round(len(killed) / len(mutants), 4) if mutants else 0,
        "evaluations": evaluations, "ga_seconds": round(seconds, 1),
        "merge_file": args.merge.as_posix() if args.merge else "",
        "llm_score": llm_score, "llm_ga_score": llm_ga_score, "error": error[:200],
    }
    is_new = not args.out.exists()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows([row])


if __name__ == "__main__":
    main(sys.argv[1:])
