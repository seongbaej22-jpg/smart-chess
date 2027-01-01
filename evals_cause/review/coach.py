"""지금 코치에게 복기 세 가지를 차례로 묻고, 답을 네 칸에 옮긴다.

코치에는 네 칸이라는 형식이 없다. 상대 수의 까닭을 물은 답을 첫 칸, 내 수가 왜 나쁜지 물은 답을 둘째 칸에 넣고,
어떻게 둘지 물은 답은 대응과 얻는 것 두 칸에서 모두 읽는다.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.llm_client import LlmClient, LlmConfig
from app.coach.schemas import SessionMode
from app.core.schemas import BeatStarted, Event, Location, MoveAction, PieceSymbol
from app.hardware.hand_board import HandBoard
from app.hardware.virtual_board import VirtualBoard
from app.orchestrator.session_manager import SessionConfig, SessionManager
from app.plugins.voice_tts import MockSpeech
from evals_cause.coach import DEPTH, TIMEOUT_S, _quiet
from evals_cause.engine import engine_path
from evals_cause.review.contract import Cell, Mistake, Review

THEIRS = "상대는 이 수를 왜 뒀어?"
MINE = "내 수가 왜 안 좋아?"
BETTER = "어떻게 둬야 해?"


class Heard(Cell):
    """text를 이루는 말과, 그 말을 하며 둔 수."""

    beats: tuple[tuple[str, str | None], ...] = ()


async def hear(fen: str, played: tuple[str, ...], question: str) -> Heard:
    """played를 본선에서 둔 뒤 복기로 바꾸어 묻는다. 한 물음이 다음 물음에 영향을 주지 않게 판을 새로 차린다."""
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
            view = chess.Board(fen)
            for uci in played:
                await session.handle_utterance(f"{uci[:2]}에서 {uci[2:4]}로 확정")
                view.push_uci(uci)
                if session.fen.split()[0] != view.fen().split()[0]:
                    raise RuntimeError(f"수를 두지 못했습니다: {fen} {uci} {session.fen}")
            await session.set_mode(SessionMode.REVIEW)
            events._items.clear()
            async with asyncio.timeout(TIMEOUT_S):
                await session.handle_utterance(question)
            beats = tuple(
                (e.beat.speak.strip(), e.beat.board_action.uci if isinstance(e.beat.board_action, MoveAction) else None)
                for e in events._items
                if isinstance(e, BeatStarted) and e.beat.speak.strip()
            )
            if not beats:
                raise RuntimeError(f"코치가 답하지 않았습니다: {question} {fen}")
            text, line = " ".join(t for t, _ in beats), tuple(move for _, move in beats if move)
            return Heard(text=text, line=line, beats=beats)
        finally:
            await session.close()


async def hear_all(mistake: Mistake) -> tuple[Heard, Heard, Heard]:
    return (
        await hear(mistake.fen, (mistake.theirs,), THEIRS),
        await hear(mistake.fen, (mistake.theirs, mistake.mine), MINE),
        await hear(mistake.fen, (mistake.theirs,), BETTER),
    )


def arrange_cells(idea: Heard, mine: Heard, better: Heard) -> Review:
    said = Cell(text=better.text, line=better.line)
    best = better.line[0] if better.line else None
    return Review(
        idea=Cell(text=idea.text), mistake=Cell(text=mine.text, line=mine.line), answer=said, gain=said, best=best
    )


def write(mistake: Mistake, _: Mapping[str, Any]) -> Review:
    os.environ.setdefault("STOCKFISH_PATH", engine_path())
    return arrange_cells(*asyncio.run(hear_all(mistake)))
