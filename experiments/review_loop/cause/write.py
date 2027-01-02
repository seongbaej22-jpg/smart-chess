"""채점기와 사람이 부르는 곳.

python -m evals_cause.worth.run outer experiments.review_loop.cause.write:explain
python -m experiments.review_loop.cause.write "FEN"
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.cause.future import later
from experiments.review_loop.cause.say import Said, say, speaks
from experiments.review_loop.cause.weigh import Params, weigh
from experiments.review_loop.engine import RememberingEngine


async def told(engine: StockfishEngine, board: chess.Board, p: Params | None = None) -> Said:
    w = await weigh(engine, board, p, speaks)
    if w is None:
        return Said("어느 쪽도 뚜렷이 좋지 않은 판이에요.", ())
    return say(w, await later(engine, w, w.causes[0]) if w.causes else None)


def explain(board: chess.Board) -> dict[str, Any]:
    """봉인된 판이 디스크에 남지 않도록, 따로 정하지 않으면 메모리에만 기억한다."""

    async def once() -> Said:
        async with RememberingEngine(Path(os.environ.get("CAUSE_STORE", ":memory:"))) as engine:
            return await told(engine, board)

    said = asyncio.run(once())
    return {"text": said.text, "reasons": list(said.reasons)}


if __name__ == "__main__":
    print(explain(chess.Board(sys.argv[1]))["text"])
