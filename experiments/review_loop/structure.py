"""칸마다 부품 하나씩을 골라 수치를 정하면 구조 하나가 된다. 구조는 실수 하나를 받아 복기 한 편을 쓴다."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.analyzer.stockfish_engine import StockfishEngine
from evals_cause.review.contract import Mistake, Review
from experiments.review_loop.evidence import Evidence
import experiments.review_loop.parts_place  # noqa: F401  (자리의 아이디어를 말하는 부품을 등록한다)
from experiments.review_loop.parts import PARTS, Draft, Part, Range, Slot

COMMON: dict[str, Range] = {"depth": (10, 14, 1)}
COMMON_START = {"depth": 12}


class Structure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parts: dict[Slot, str]
    params: dict[str, float] = {}  # "칸.수치"나 "계산.수치" → 값. 빠진 것은 부품의 처음 값을 쓴다

    @property
    def key(self) -> str:
        """부품과 수치가 같으면 같은 구조다."""
        text = json.dumps([self.parts, self.full()], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:10]

    @property
    def shape(self) -> str:
        """수치를 뺀 모양."""
        return " ".join(f"{slot}={self.parts[slot]}" for slot in Slot)

    def chosen(self) -> list[Part]:
        return [PARTS[slot][self.parts[slot]] for slot in Slot]

    def full(self) -> dict[str, float]:
        found: dict[str, float] = dict(COMMON_START)
        for part in self.chosen():
            found |= {f"{part.family}.{name}": value for name, value in part.start.items()}
        return found | self.params

    def space(self) -> dict[str, Range]:
        found = dict(COMMON)
        for part in self.chosen():
            found |= {f"{part.family}.{name}": span for name, span in part.space.items()}
        return found

    def swapped(self, slot: Slot, name: str) -> Structure:
        """한 칸의 부품만 바꾼 구조. 다른 칸에서 찾아 둔 수치는 그대로 물려받는다."""
        kept = {k: v for k, v in self.params.items() if not k.startswith(f"{slot}.")}
        return Structure(parts={**self.parts, slot: name}, params=kept)


# 사용자가 말한 "기존의 구조". PR 7의 MoveReasoner가 찾은 까닭을 네 칸에 나눠 담는다
EXISTING = Structure(
    parts={Slot.IDEA: "contrast", Slot.BEST: "engine", Slot.MISTAKE: "contrast", Slot.ANSWER: "contrast", Slot.GAIN: "contrast"}
)


async def write(structure: Structure, mistake: Mistake, engine: StockfishEngine) -> Review:
    values = structure.full()
    evidence = Evidence(engine, mistake, int(values["depth"]))
    draft = Draft(best=(await evidence.root())[0].move)
    for part in structure.chosen():
        params: Mapping[str, Any] = {name: values[f"{part.family}.{name}"] for name in part.space}
        draft.cells[part.slot] = await part.work(evidence, draft, params)
    cells = {str(slot): draft.cells.get(slot) for slot in Slot if slot is not Slot.BEST}
    return Review(best=draft.best, **cells)
