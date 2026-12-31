"""validation과 holdout을 실행한 기록. 점수를 볼 때마다 그 묶음에 조금씩 맞춰지므로 횟수를 제한한다."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from experiments.search_lab.harness.schema import Contract
from experiments.search_lab.harness_v2.dataset import Split

LEDGER = Path(__file__).parent / "runs.jsonl"
LIMITS: dict[Split, int] = {"validation": 20, "holdout": 1}  # 문제은행 한 벌(한 라운드)마다


class Run(Contract):
    at: str
    split: Split
    dataset_sha256: str
    strategy: str
    params: dict[str, object]
    engine: str
    total_score: float
    passed: bool


def runs(split: Split, dataset_sha256: str) -> list[Run]:
    if not LEDGER.exists():
        return []
    every = [Run.model_validate_json(x) for x in LEDGER.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in every if (r.split, r.dataset_sha256) == (split, dataset_sha256)]


def left(split: Split, dataset_sha256: str) -> int:
    return LIMITS[split] - len(runs(split, dataset_sha256))


def write(run: Run) -> None:
    with LEDGER.open("a", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(run.model_dump(mode="json"), ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
