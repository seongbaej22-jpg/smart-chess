"""사용자가 매긴 납득 정도와 구도 채점기의 점수가 같은 순서인지 견준다.

    python -m evals_cause.outlook.compare ratings.json

기준은 복기 때와 같고, 평가를 받기 전에 정했다(review/compare.py). 셋 다 맞아야 루프에 쓴다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import TypeAdapter

from evals_cause.outlook.bank import load_practice
from evals_cause.outlook.contract import Frozen, Outlook
from evals_cause.outlook.grade import grade
from evals_cause.review.compare import Row, agreement

ANSWERS = Path(__file__).parent / "ratings.json"


class Beat(Frozen):
    text: str
    moves: tuple[str, ...] = ()  # 말하면서 판에서 보여 준 수(UCI). 한쪽이 잇달아 둘 수도 있다


class Answer(Frozen):
    id: str
    position: str
    kind: str  # 어떻게 쓴 글인지. 평가하는 동안에는 보여 주지 않는다
    beats: tuple[Beat, ...]

    @property
    def said(self) -> Outlook:
        return Outlook(text=" ".join(b.text for b in self.beats))


def answers() -> list[Answer]:
    return TypeAdapter(list[Answer]).validate_json(ANSWERS.read_bytes())


def rows(rates: Mapping[str, int]) -> list[Row]:
    facts = {f.position.id: f for f in load_practice()}
    return [
        Row(id=a.id, mistake=a.position, kind=a.kind, score=grade(facts[a.position], a.said).total, rate=rates[a.id])
        for a in answers()
        if a.id in rates
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path)
    given = json.loads(parser.parse_args().ratings.read_text(encoding="utf-8"))
    table = rows({k: v["rate"] for k, v in given.items() if v.get("rate") is not None})
    for row in sorted(table, key=lambda r: (r.score, r.rate)):
        print(f"{row.score:>4}점  평가 {row.rate}  {row.id}  {row.kind}")
    got = agreement(table)
    print(f"{got.count}개, 순위 상관 {got.rho}, 높은 답과 낮은 답의 차이 {got.gap}, 같은 판끼리 {got.pairs[0]}/{got.pairs[1]}")
    print("채점기를 루프에 써도 됩니다." if got.is_enough else "아직 맞지 않습니다. 어긋난 답부터 살펴봅니다.")


if __name__ == "__main__":
    main()
