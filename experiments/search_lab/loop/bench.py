"""심판을 그대로 쓰되 Stockfish의 답을 파일에 남겨, 같은 물음을 다시 계산하지 않는다.

심판의 엔진은 깊이만 정하고 매번 해시를 비우므로 같은 물음에는 늘 같은 답이 나온다. 호출 수는 심판이 전략의
물음마다 세므로 캐시를 써도 줄지 않는다. 실제로 걸린 시간은 처음 물었을 때 재어 함께 남긴다.
"""

from __future__ import annotations

import importlib
import json
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from experiments.search_lab.harness import dataset
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.run_eval import evaluate, load_strategy
from experiments.search_lab.harness.schema import EngineLine
from experiments.search_lab.harness.scorer import CaseScore, Metrics, summarize

LAB = Path(__file__).parent.parent
REPORTS = LAB / "reports"
CACHE = Path(__file__).parent / "cache"
SPLIT: dataset.Split = "dev"  # 이 고리는 holdout을 열지 않는다
V1, V2 = "harness", "harness_v2"  # 심판의 판. 토너먼트 리포트의 점수는 모두 V1의 68문항으로 잰 것이다

_PLACE = "experiments.search_lab.strategies."
ROOTS = {
    "R1": _PLACE + "r1_forward_trajectory:R1ForwardTrajectory",
    "R2": _PLACE + "r2_local_counterfactual:R2LocalCounterfactual",
    "R3": _PLACE + "r3_static_delta_radar:R3StaticDeltaRadar",
    "R4": _PLACE + "r4_hybrid_dynamic_static_cf:R4HybridDynamicStaticCF",
    "R5": _PLACE + "r5_hybrid_trajectory_delta_radar:R5HybridTrajectoryDeltaRadar",
    "R6": _PLACE + "r6_evolved:R6Evolved",
    "R7": _PLACE + "r7_evolved:R7Evolved",
}


class RememberingEngine(Engine):
    """물음과 답, 걸린 시간을 남기는 엔진."""

    def __init__(self) -> None:
        super().__init__()
        self._file = CACHE / f"{self.name.replace(' ', '_')}.json"
        self._known: dict[str, dict[str, Any]] = (
            json.loads(self._file.read_text(encoding="utf-8")) if self._file.exists() else {}
        )
        self._new = 0
        self.asked_ms: list[float] = []

    def lines(self, fen: str, *, depth: int, multipv: int = 1) -> list[EngineLine]:
        key = f"{fen}|{depth}|{multipv}"
        if key not in self._known:
            began = time.perf_counter()
            found = super().lines(fen, depth=depth, multipv=multipv)
            spent = (time.perf_counter() - began) * 1000
            self._known[key] = {"ms": round(spent, 2), "lines": [x.model_dump() for x in found]}
            self._new += 1
        self.asked_ms.append(self._known[key]["ms"])
        return [EngineLine(**x) for x in self._known[key]["lines"]]

    def save(self) -> None:
        """여럿이 함께 돌 때 서로의 답을 지우지 않도록, 파일에 있던 답과 합쳐 한 번에 바꿔 놓는다."""
        if not self._new:
            return
        CACHE.mkdir(parents=True, exist_ok=True)
        if self._file.exists():
            self._known = json.loads(self._file.read_text(encoding="utf-8")) | self._known
        draft = self._file.with_suffix(f".{os.getpid()}.tmp")
        draft.write_text(json.dumps(self._known), encoding="utf-8")
        draft.replace(self._file)
        self._new = 0


@dataclass(frozen=True)
class Run:
    root: str
    params: dict[str, Any]
    scores: list[CaseScore]
    metrics: Metrics
    engine_ms: float  # 문항마다 Stockfish를 기다린 시간의 평균

    def interval(self, rounds: int = 2000) -> tuple[float, float]:
        """문항을 다시 뽑아 본 총점의 95% 범위. 유형별 문항 수는 그대로 둔다."""
        picker = random.Random(0)
        groups: dict[str, list[float]] = {}
        for s in self.scores:
            groups.setdefault(s.category.value, []).append(s.points)
        totals = sorted(
            sum(sum(picker.choices(g, k=len(g))) for g in groups.values()) for _ in range(rounds)
        )
        return totals[int(rounds * 0.025)], totals[int(rounds * 0.975)]

    def dump(self) -> dict[str, Any]:
        low, high = self.interval()
        by_kind: dict[str, float] = {}
        for s in self.scores:
            by_kind[s.category.value] = by_kind.get(s.category.value, 0.0) + s.points
        return {
            "root": self.root,
            "strategy": ROOTS[self.root],
            "params": self.params,
            "metrics": self.metrics.dump(),
            "points_by_category": by_kind,
            "total_score_95": [low, high],
            "avg_engine_wait_ms": round(self.engine_ms, 1),
            "cases": [
                {
                    "id": s.case_id,
                    "category": s.category.value,
                    "outcome": s.outcome.value,
                    "points": s.points,
                    "detail": s.detail,
                    "explained_ply": s.explained_ply,
                }
                for s in self.scores
            ],
        }


def questions(edition: str) -> Sequence[dataset.Case]:
    found: Sequence[dataset.Case] = importlib.import_module(f"experiments.search_lab.{edition}.dataset").load(SPLIT)
    return found


def even_calls(scores: Sequence[CaseScore]) -> float:
    """네 유형에 같은 비중을 두어 잰 Stockfish 호출 수. 새 연습 문항에는 함정이 적어, 그냥 평균 내면 모의고사보다 높게 나온다."""
    kinds = sorted({s.category for s in scores})
    return fmean(fmean(s.usage.sf_calls for s in scores if s.category == k) for k in kinds)


def run(root: str, params: dict[str, Any], engine: RememberingEngine, edition: str = V1) -> Run:
    engine.asked_ms.clear()
    cases = questions(edition)
    scores = evaluate(load_strategy(ROOTS[root]), cases, params, engine)
    return Run(root, params, scores, summarize(scores), sum(engine.asked_ms) / len(cases))
