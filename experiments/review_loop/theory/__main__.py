"""python -m experiments.review_loop.theory "e4 c6"  또는  "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1" """

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import chess

from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.theory.ending import explain
from experiments.review_loop.theory.opening import tell


async def main(text: str) -> str:
    if "/" in text:
        account = explain(chess.Board(text))
        return account.words() if account else "이 판의 정답은 끝까지 확인하지 못했어요."
    async with RememberingEngine(Path("theory.sqlite")) as engine:
        return (await tell(engine, text)).words()


if __name__ == "__main__":
    print(asyncio.run(main(" ".join(sys.argv[1:]))))
