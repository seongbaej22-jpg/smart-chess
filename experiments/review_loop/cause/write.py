"""채점기와 사람이 부르는 곳.

python -m evals_cause.worth.run outer experiments.review_loop.cause.write:explain
python -m experiments.review_loop.cause.write "FEN"
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import IO, Any

import chess

from app.analyzer.stockfish_engine import StockfishEngine, find_stockfish
from experiments.review_loop.cause.born import Born, born, plan
from experiments.review_loop.cause.future import later
from experiments.review_loop.cause.say import Said, denied, say, speaks
from experiments.review_loop.cause.weigh import START, Cause, Params, Weighed, weigh
from experiments.review_loop.engine import RememberingEngine


async def told(engine: StockfishEngine, board: chess.Board, p: Params | None = None) -> Said:
    w = await weigh(engine, board, p, speaks)
    if w is None:
        return Said("어느 쪽도 뚜렷이 좋지 않은 판이에요.", ())
    if not w.causes:
        return say(w)
    found: list[tuple[Cause, Born | None]] = []
    for cause in w.causes[:2]:  # 셋째 까닭은 짧게만 말한다
        said = [u for _, b in found if b is not None for u in b.line]
        found.append(await born(engine, w, cause, _wanted(w, cause), said))
    w = replace(w, causes=(*(c for c, _ in found), *w.causes[2:]))
    return say(w, await later(engine, w, w.causes[0]), [b for _, b in found], await plan(engine, w))


def _wanted(w: Weighed, cause: Cause) -> list[chess.Square]:
    thing = cause.thing
    return denied(w.board, thing.squares[0], w.good)[:4] if thing.kind in ("piece", "pawn") and thing.side == w.good else []


def _engine() -> RememberingEngine:
    """봉인된 판이 디스크에 남지 않도록, 따로 정하지 않으면 메모리에만 기억한다.

    CAUSE_ENGINE은 까닭을 찾는 엔진이다. 채점하는 엔진(STOCKFISH_PATH)과 다르게 두어야 제 답을 제가 채점하지 않는다.
    """
    return RememberingEngine(Path(os.environ.get("CAUSE_STORE", ":memory:")), os.environ.get("CAUSE_ENGINE"))


def explain(board: chess.Board) -> dict[str, Any]:
    async def once() -> Said:
        async with _engine() as engine:
            return await told(engine, board)

    said = asyncio.run(once())
    return {"text": said.text, "reasons": list(said.reasons)}


@cache
def _quick() -> tuple[IO[str], IO[str]]:
    """수천 판을 이어서 물을 때 판마다 엔진을 새로 켜지 않는다. 이 프로그램이 끝나면 입력이 닫혀 엔진도 끝난다."""
    engine = subprocess.Popen([os.environ.get("CAUSE_ENGINE") or str(find_stockfish())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert engine.stdin is not None and engine.stdout is not None
    return engine.stdin, engine.stdout


def value(board: chess.Board) -> float:
    """안에서 쓰는 자가 읽은 판의 점수. 백이 볼 때의 폰 단위."""
    ask, answer = _quick()
    ask.write(f"ucinewgame\nposition fen {board.fen()}\ngo depth {int(START['scan'])}\n")
    ask.flush()
    cp = 0
    for line in answer:
        if found := re.search(r" score (cp|mate) (-?\d+)", line):
            much = int(found[2])
            cp = much if found[1] == "cp" else (10000 if much > 0 else -10000)
        if line.startswith("bestmove"):
            break
    return (cp if board.turn else -cp) / 100


if __name__ == "__main__":
    print(explain(chess.Board(sys.argv[1]))["text"])
