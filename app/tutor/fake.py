"""키와 사용료 없이 2층을 끝까지 돌려 보는 가짜 모델.

질문을 이해하지 못한다. 진짜 모델이 하는 순서(엔진에 묻기 → 수순과 말 보내기)만 그대로 따라 하고, 답에도 가짜라고
밝힌다.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

from app.tutor.models import History, ModelTurn, ToolCall, ToolResult, ToolSpec

INTRO = "지금은 연습용 가짜 모델이라 질문을 이해하지 못해요."


class FakeModel:
    name = "가짜 모델"

    def __init__(self, delay_s: float = 0.0) -> None:
        self._delay_s = delay_s  # 진짜 모델을 기다리는 느낌을 낸다

    def open(self, system: str, tools: Sequence[ToolSpec]) -> FakeTalk:
        return FakeTalk(self._delay_s)

    async def close(self) -> None:
        return None


class FakeTalk(History):
    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self._delay_s = delay_s

    async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
        await asyncio.sleep(self._delay_s)
        if text:
            turn = ModelTurn(calls=(ToolCall("1", "best_moves", {"start": "now", "moves": []}),))
        else:
            turn = ModelTurn(calls=(ToolCall("2", "show_on_board", self._show(results[-1])),))
        self.messages += [(text, tuple(results)), turn]
        return turn

    @staticmethod
    def _show(result: ToolResult) -> dict[str, Any]:
        found = {} if result.failed else json.loads(result.content)
        lines = found.get("best_lines", [])
        steps: list[dict[str, Any]] = [{"say": INTRO, "start": "now", "moves": [], "squares": []}]
        if lines:
            steps.append(
                {
                    "say": "진짜 모델을 연결하면 이렇게 판에서 수순을 보여 주며 답해요.",
                    "start": "now",
                    "moves": lines[0]["moves"][:2],
                    "squares": [],
                }
            )
        return {"steps": steps}
