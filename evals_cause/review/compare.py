"""사용자가 매긴 납득 정도와 복기 채점기의 점수가 같은 순서인지 견준다.

    python -m evals_cause.review.compare ratings.json

ratings.json은 {"a1": {"rate": 0~3}, ...}이다. 합격 기준은 평가를 받기 전에 정했다. 셋 다 맞아야 루프를 돌린다.
- 순위 상관(스피어만)이 0.5 이상
- 채점기가 75점 이상 준 답의 평균 평가가, 25점 이하를 준 답보다 1단계 이상 높음
- 같은 실수에 붙은 답끼리 견줄 때, 채점기가 25점 넘게 벌린 쌍의 70% 이상에서 사용자도 같은 쪽을 높게 봄
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, ConfigDict

from evals_cause.compare import spearman
from evals_cause.review.grade import grade
from evals_cause.review.ratings.source import Ratings

ANSWERS = Path(__file__).parent / "ratings" / "answers.json"
MIN_RHO, MIN_GAP, MIN_PAIRS = 0.5, 1.0, 0.7
HIGH, LOW, APART = 75, 25, 25


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    mistake: str
    kind: str
    score: int
    rate: int


class Agreement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int
    rho: float
    gap: float | None
    pairs: tuple[int, int]  # 같은 쪽을 높게 본 쌍, 견준 쌍. 사용자가 같게 매긴 쌍은 견준 쌍에만 센다

    @property
    def is_enough(self) -> bool:
        same, total = self.pairs
        return self.rho >= MIN_RHO and self.gap is not None and self.gap >= MIN_GAP and same >= MIN_PAIRS * max(1, total)


def rows(found: Ratings, rates: Mapping[str, int]) -> list[Row]:
    facts = {f.mistake.id: f for f in found.facts}
    return [
        Row(id=a.id, mistake=a.mistake, kind=a.kind, score=grade(facts[a.mistake], a.review).total, rate=rates[a.id])
        for a in found.answers
        if a.id in rates
    ]


def agreement(given: Sequence[Row]) -> Agreement:
    high, low = [r.rate for r in given if r.score >= HIGH], [r.rate for r in given if r.score <= LOW]
    pairs = [
        (a.rate - b.rate) * (a.score - b.score) > 0
        for a, b in combinations(given, 2)
        if a.mistake == b.mistake and abs(a.score - b.score) > APART
    ]
    return Agreement(
        count=len(given),
        rho=round(spearman([r.score for r in given], [r.rate for r in given]), 2),
        gap=round(mean(high) - mean(low), 2) if high and low else None,
        pairs=(sum(pairs), len(pairs)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path)
    given = json.loads(parser.parse_args().ratings.read_text(encoding="utf-8"))
    found = Ratings.model_validate_json(ANSWERS.read_text(encoding="utf-8"))
    table = rows(found, {k: v["rate"] for k, v in given.items() if v.get("rate") is not None})
    for row in sorted(table, key=lambda r: (r.score, r.rate)):
        print(f"{row.score:>4}점  평가 {row.rate}  {row.id}  {row.kind}")
    got = agreement(table)
    print(f"{got.count}개, 순위 상관 {got.rho}, 높은 답과 낮은 답의 차이 {got.gap}, 같은 실수끼리 {got.pairs[0]}/{got.pairs[1]}")
    print("루프를 시작해도 됩니다." if got.is_enough else "아직 맞지 않습니다. 어긋난 답부터 살펴봅니다.")


if __name__ == "__main__":
    main()
