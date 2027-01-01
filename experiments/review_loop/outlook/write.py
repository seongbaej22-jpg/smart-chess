"""채점하는 쪽이 부르는 곳. (Position, 설정) → Outlook.

python -m evals_cause.outlook.run --writer experiments.review_loop.outlook.write:write --config experiments/review_loop/reports/outlook.json
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evals_cause.outlook.contract import Outlook, Position
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.outlook.frame import Part, frame, spoken
from experiments.review_loop.outlook.measure import look
from experiments.review_loop.outlook.tell import tell

START: dict[str, float] = {
    "depth": 14, "scan": 10, "confirm": 2, "even": 30, "again": 0, "worse": 50,  # 재기
    "share": 0.5, "over": 0.05, "least": 0.35, "rare": 0.5, "both": 0.2, "tactic": 2.5, "single": 0.15, "spot": 0.5, "near": 0.6, "reasons": 2,  # 까닭 고르기
    "facts": 2, "worth": 0.9, "plans": 2, "ahead": 8,  # 말할 것
    "calm": 0.25, "hurry": 0.5, "hangs": 250, "alone": 0.8,  # 새 틀(frame): 서두를 쪽과 약점 고르기
}  # fmt: skip


async def outlook(engine: RememberingEngine, fen: str, config: Mapping[str, float]) -> Outlook:
    p = {**START, **config}
    scene = await look(engine, fen, p)
    return Outlook() if scene is None else tell(scene, p)


async def framed(engine: RememberingEngine, fen: str, config: Mapping[str, float]) -> list[Part]:
    """약점, 공략, 상대의 대응, 서두를 쪽의 차례로 쓴 글."""
    p = {**START, "ahead": 10, **config}
    scene = await look(engine, fen, p)
    return [] if scene is None else await frame(engine, scene, p)


def write(position: Position, config: Mapping[str, Any]) -> Outlook:
    """봉인된 문항의 국면이 디스크에 남지 않도록, 따로 정하지 않으면 메모리에만 기억한다."""
    store = os.environ.get("OUTLOOK_STORE")

    async def once() -> Outlook:
        async with RememberingEngine(Path(store or ":memory:")) as engine:
            if config.get("frame"):
                return spoken(await framed(engine, position.fen, config))
            return await outlook(engine, position.fen, config)

    return asyncio.run(once())
