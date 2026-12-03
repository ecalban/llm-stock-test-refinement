"""Read-only access to committed experiment result tables."""

import csv
from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/api/research", tags=["saved research"])
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _read_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS_DIR / name
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


@router.get("/results")
def saved_results() -> dict[str, list[dict[str, str]]]:
    return {
        "summary": _read_csv("summary.csv"),
        "experiments": _read_csv("experiments.csv"),
        "ga": _read_csv("ga.csv"),
    }
