"""코치 테스트가 함께 쓰는 도우미: 가상 판과 세션을 묶은 Table."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.llm_client import LlmClient, LlmConfig
from app.coach.schemas import (
    CoachScript,
    HandMove,
    RouterDecision,
    RouterInput,
    ScriptPrepared,
    SessionMode,
)
from app.core.schemas import Event, Location, PieceSymbol, Side
from app.hardware.hand_board import HandBoard
from app.hardware.virtual_board import VirtualBoard
from app.orchestrator.session_manager import SessionConfig, SessionManager
from app.plugins.voice_tts import MockSpeech, SpeechOutput

DEPTH = 8
MOCK_LLM = LlmConfig(mode="mock")


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Table:
    """세션과 가상 판을 함께 들고, 사람이 하는 동작을 흉내 낸다."""

    def __init__(self, session: SessionManager, hardware: VirtualBoard, clock: Clock) -> None:
        self.session = session
        self.hardware = hardware
        self.clock = clock
        self.events = session.bus.subscribe(Event, maxsize=2000)

    async def move(self, src: str, dst: str) -> None:
        await self.session.settle_for_hand(src, dst)
        self.hardware.human_move(self.session.board.hand_transfers(src, dst))

    async def say(self, text: str) -> RouterDecision:
        return await self.session.handle_utterance(text)

    def seen(self, kind: type[Event]) -> list[Any]:
        return [event for event in self.events._items if isinstance(event, kind)]

    def last_script(self) -> CoachScript:
        script = self.seen(ScriptPrepared)[-1].script
        assert isinstance(script, CoachScript)
        return script

    def assert_in_sync(self) -> None:
        assert self.hardware.placement == self.session.board.placement()


@asynccontextmanager
async def open_table(
    fen: str = chess.STARTING_FEN,
    mode: SessionMode = SessionMode.PLAY,
    *,
    speech: SpeechOutput | None = None,
    hardware: VirtualBoard | None = None,
    llm: LlmClient | None = None,
) -> AsyncIterator[Table]:
    clock = Clock()
    board = hardware or VirtualBoard(HandBoard().placement(), time_scale=0)
    async with StockfishEngine() as engine:
        session = SessionManager(
            board,
            speech or MockSpeech(time_scale=0),
            engine,
            llm=llm or LlmClient(MOCK_LLM),
            config=SessionConfig(analysis_depth=DEPTH, eval_depth=4),
            clock=clock,
        )
        await session.start()
        if fen != chess.STARTING_FEN:

            async def arrange(placement: Mapping[Location, PieceSymbol]) -> None:
                board.set_up(placement)

            await session.load_position(fen, arrange)
        await session.set_mode(mode)
        try:
            yield Table(session, board, clock)
        finally:
            await session.close()


def ask(
    text: str,
    mode: SessionMode = SessionMode.REVIEW,
    hand: HandMove | None = None,
    fen: str = chess.STARTING_FEN,
) -> RouterInput:
    turn = Side.WHITE if chess.Board(fen).turn else Side.BLACK
    return RouterInput(
        mode=mode,
        turn=turn,
        utterance_text=text,
        recent_hand_move=hand,
        current_board_fen=fen,
    )


def as_slots(speaks: Sequence[str]) -> str:
    """LLM이 문장을 돌려주는 형식: {"s1": 첫 문장, "s2": 둘째 문장, ...}"""
    return json.dumps({f"s{n}": text for n, text in enumerate(speaks, 1)}, ensure_ascii=False)
