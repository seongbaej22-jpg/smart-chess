"""제품 코치에게 사용자처럼 물어 답을 받아 온다. 제품 코드를 부르는 곳은 이 파일뿐이다.

    python -m evals_cause.coach --items evals_cause/items.json --out answers.json --workers 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter

from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.llm_client import LlmClient, LlmConfig
from app.coach.schemas import SessionMode
from app.core.schemas import BeatStarted, Event, Location, MotionFinished, MoveAction, PieceSymbol
from app.hardware.hand_board import HandBoard
from app.hardware.virtual_board import VirtualBoard
from app.orchestrator.session_manager import SessionConfig, SessionManager
from app.plugins.voice_tts import MockSpeech
from evals_cause.engine import engine_path
from evals_cause.reading import Said

DEPTH = 14  # 사용자 PC의 서버가 쓰는 깊이
WHY = "왜 유리해?"
MORE = "그게 왜 문제야?"
TIMEOUT_S = 120.0


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fen: str
    base: tuple[Said, ...]
    more: tuple[Said, ...]


ANSWERS = TypeAdapter(dict[str, Answer])


async def ask(fen: str) -> Answer:
    asyncio.get_running_loop().set_exception_handler(_quiet)
    board = VirtualBoard(HandBoard().placement(), time_scale=0)

    async def arrange(placement: Mapping[Location, PieceSymbol]) -> None:
        board.set_up(placement)

    config = SessionConfig(analysis_depth=DEPTH)
    async with StockfishEngine() as engine, LlmClient(LlmConfig(mode="mock")) as llm:
        session = SessionManager(board, MockSpeech(time_scale=0), engine, llm=llm, config=config)
        events = session.bus.subscribe(Event, maxsize=5000)
        await session.start()
        try:
            await session.load_position(fen, arrange)
            await session.set_mode(SessionMode.REVIEW)
            turns, now = [], fen
            for question in (WHY, MORE):
                events._items.clear()
                async with asyncio.timeout(TIMEOUT_S):
                    await session.handle_utterance(question)
                said, now = _follow(now, list(events._items))
                if not said:  # 엔진이 없거나 제품이 멈춘 것을 '기권'으로 채점하지 않는다
                    raise RuntimeError(f"코치가 답하지 않았습니다: {question} {fen}")
                turns.append(said)
            return Answer(fen=fen, base=turns[0], more=turns[1])
        finally:
            await session.close()


def _follow(fen: str, events: Sequence[Event]) -> tuple[tuple[Said, ...], str]:
    said = []
    for event in events:
        match event:
            case BeatStarted(beat=beat) if beat.speak.strip():
                lit = tuple(map(str, beat.highlight.squares)) if beat.highlight is not None else ()
                moved = isinstance(beat.board_action, MoveAction)
                said.append(Said(text=beat.speak.strip(), fen=fen, lit=lit, moved=moved))
            case MotionFinished(fen=after):
                fen = after
    return tuple(said), fen


def _quiet(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """세션이 배경 분석을 취소할 때 python-chess가 남기는 무해한 오류만 화면에서 뺀다."""
    if not isinstance(context.get("exception"), asyncio.InvalidStateError):
        loop.default_exception_handler(context)


def _ask(fen: str) -> Answer:
    return asyncio.run(ask(fen))


def collect(fens: Mapping[str, str], workers: int) -> dict[str, Answer]:
    os.environ.setdefault("STOCKFISH_PATH", engine_path())
    with ProcessPoolExecutor(workers) as pool:
        return dict(zip(fens, pool.map(_ask, fens.values()), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    fens = {item["id"]: item["fen"] for item in json.loads(args.items.read_text(encoding="utf-8"))}
    answers = collect(fens, args.workers)
    args.out.write_bytes(ANSWERS.dump_json(answers, indent=1))


if __name__ == "__main__":
    main()
