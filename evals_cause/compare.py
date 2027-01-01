"""사용자가 매긴 납득 정도와 채점기의 점수가 같은 순서인지 견준다.

    python -m evals_cause.compare --ratings ratings.json --answers reports/5ac4d29_answers.json

ratings.json은 {"문항": {"rate": 0~3}}이다. 합격 기준은 평가를 받기 전에 정했다.
- 순위 상관(스피어만)이 MIN_RHO 이상이다. 20개일 때 우연으로 나올 가망이 100에 3쯤인 값이다.
- 채점기가 75점 이상 준 답의 평균 평가가, 0점 이하를 준 답보다 MIN_GAP단계 이상 높다.
둘 다 맞아야 채점기로 루프를 돌린다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean

from evals_cause.coach import ANSWERS
from evals_cause.measure import Record
from evals_cause.score import practice, score

MIN_RHO, MIN_GAP = 0.5, 1.0
HIGH, LOW = 75, 0


class Row(Record):
    id: str
    label: str
    score: int
    rate: int


class Agreement(Record):
    count: int
    rho: float
    high: float | None  # 채점기가 높게 본 답의 평균 평가
    low: float | None

    @property
    def is_enough(self) -> bool:
        return self.rho >= MIN_RHO and self.high is not None and self.low is not None and self.high - self.low >= MIN_GAP


def ranks(values: Sequence[float]) -> list[float]:
    """같은 값에는 가운데 순위를 준다."""
    order = sorted(values)
    return [order.index(v) + (order.count(v) - 1) / 2 for v in values]


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = ranks(a), ranks(b)
    mx, my = mean(x), mean(y)
    top = sum((p - mx) * (q - my) for p, q in zip(x, y, strict=True))
    size = (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5
    return top / size if size else 0.0


def agreement(rows: Sequence[Row]) -> Agreement:
    high = [r.rate for r in rows if r.score >= HIGH]
    low = [r.rate for r in rows if r.score <= LOW]
    return Agreement(
        count=len(rows),
        rho=round(spearman([r.score for r in rows], [r.rate for r in rows]), 2),
        high=round(mean(high), 2) if high else None,
        low=round(mean(low), 2) if low else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args()
    result = score(practice(), ANSWERS.validate_json(args.answers.read_bytes()))
    graded = {g.id: (g.label.value, g.score) for g in result.positions.graded}
    graded |= {t.id: (t.label.value, t.score) for t in result.tactics.graded}
    ratings = json.loads(args.ratings.read_text(encoding="utf-8"))
    rows = [
        Row(id=name, label=graded[name][0], score=graded[name][1], rate=given["rate"])
        for name, given in ratings.items()
        if given.get("rate") is not None
    ]
    for row in sorted(rows, key=lambda r: (r.score, r.rate)):
        print(f"{row.score:>4}점  평가 {row.rate}  {row.id}  {row.label}")
    found = agreement(rows)
    print(f"{found.count}개, 순위 상관 {found.rho}, 높게 본 답 {found.high}, 낮게 본 답 {found.low}")
    print("루프를 시작해도 됩니다." if found.is_enough else "아직 맞지 않습니다. 어긋난 답부터 살펴봅니다.")


if __name__ == "__main__":
    main()
