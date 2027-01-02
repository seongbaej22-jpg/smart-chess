"""판 하나를 놓고 모델과 이어 가는 대화. 화면과 시험이 함께 쓴다."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import chess

from app.core.schemas import Event, Side
from app.tutor.connect import TutorSettings, connect
from app.tutor.desk import SHOW, Desk, ShownStep, Start
from app.tutor.models import TutorError
from app.tutor.tutor import TutorAnswer, TutorChecked, TutorConfig, TutorScene
from experiments.review_loop.ask.desk import VERDICTS, ClaimDesk, Weighed, guide
from experiments.review_loop.ask.weigh import Gauge
from experiments.review_loop.engine import RememberingEngine

DEFAULT_MODEL = "gemini-3.8-flash"  # 2027-01 기준 무료로도 쓸 수 있는 가장 새로운 안정판


@dataclass(frozen=True)
class Spot:
    """이야기할 판. 사용자가 평가하며 물음을 남긴 판들이다."""

    title: str
    fen: str
    side: str  # 사용자가 잡은 쪽


SPOTS = {
    "c6": Spot("뒤처진 c6 폰", "r1bqk2r/5ppp/p1p1pn2/3p4/3P1P2/5N2/PP1N1PPP/R2Q1RK1 b kq - 0 11", "white"),
    "late": Spot("캐슬링이 늦은 흑 킹", "r3k2r/ppp1qppp/3p4/b1nPp3/4B1b1/2P2N1P/PP1P1PP1/R1BQR1K1 b kq - 0 12", "white"),
    "dark": Spot("서로 공격하는 중앙", "r1bqk2r/ppp3pp/5p2/2bp1n2/5Q2/1P1PP1P1/PB1N1PBP/R4RK1 b kq - 0 12", "white"),
    "king": Spot("퀸이 없는 판", "3r3r/p1p1k3/b1pb1n1p/4p1p1/4Pp2/P1N2P2/1PP2NPP/R1B1K2R w KQ - 0 17", "black"),
    "file": Spot("열린 e파일", "r2qk2r/p1p2pp1/b1pbp2p/8/3P4/2P2N1P/PP3PP1/R1BQR1K1 w kq - 0 13", "white"),
}


class Room:
    """모델은 질문마다 새 창구를 쓰지만, 잰 주장은 판이 바뀔 때까지 함께 기억한다."""

    def __init__(self, engine: RememberingEngine, settings: TutorSettings, gauge: Gauge | None = None) -> None:
        self._gauge = gauge or Gauge()
        self._note: Callable[[str], None] = lambda text: None
        self._desk: ClaimDesk | None = None
        self._past: dict[str, Weighed] = {}
        self.tutor, self.problem = connect(
            settings, engine, config=TutorConfig(max_rounds=8, timeout_s=240.0, depth=self._gauge.depth), guide=guide(self._make)
        )
        self.open(SPOTS["c6"].fen, "white")

    def _make(self, *args: Any, **named: Any) -> Desk:
        self._desk = ClaimDesk(*args, **named, gauge=self._gauge, past=self._past, note=lambda text: self._note(text))
        return self._desk

    def open(self, fen: str, side: str) -> None:
        """다른 판을 연다. 둘 수 없는 판이면 ValueError."""
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("둘 수 없는 판입니다")
        self.scene, self.side = board.fen(), Side.WHITE if side == "white" else Side.BLACK
        self.moves: list[str] = []
        self._past.clear()
        if self.tutor is not None:
            self.tutor.forget()

    @property
    def board(self) -> chess.Board:
        board = chess.Board(self.scene)
        for uci in self.moves:
            board.push_uci(uci)
        return board

    def play(self, uci: str) -> None:
        move = chess.Move.from_uci(uci)
        if move not in self.board.legal_moves:
            raise ValueError("둘 수 없는 수입니다")
        self.moves.append(uci)

    def back(self, ply: int) -> None:
        del self.moves[max(0, ply):]

    async def ask(self, text: str, note: Callable[[str], None] = lambda text: None) -> dict[str, Any]:
        """답을 화면에 보일 모양으로. 답하지 못하면 TutorError."""
        if self.tutor is None:
            raise TutorError(self.problem or "모델을 정하지 않았습니다. TUTOR=gemini로 켜 주세요.")
        self._note, self._desk = note, None
        sent_back: list[str] = []

        def tell(event: Event) -> None:
            if isinstance(event, TutorChecked) and not event.ok:
                sent_back.append(event.detail)
                if event.tool == SHOW:
                    note("답을 판과 맞춰 고치는 중")

        now = self.board.fen()
        notes = (f"사용자가 scene에서 차례로 두어 본 수: {' '.join(self.moves)}",) if self.moves else ()
        answer = await self.tutor.answer(text, TutorScene(now=now, user=self.side, scene=self.scene, notes=notes), tell)
        desk: ClaimDesk | None = self._desk
        weighed = desk.weighed if desk is not None else []
        used = {one.id for one in (desk.used if desk is not None else ())}
        shown = {one.id: one for one in [*(desk.used if desk is not None else ()), *weighed]}
        return {
            "steps": _frames(answer.steps, now, self.scene),
            "claims": [_told(one, one.id in used) for one in sorted(shown.values(), key=lambda o: int(o.id))],
            "sent_back": sent_back, "cost": _cost(answer),
        }  # fmt: skip


def _told(one: Weighed, used: bool) -> dict[str, Any]:
    return {"id": one.id, "claim": one.named, "code": one.code, "link": int(one.sheet.broken), "means": VERDICTS[one.sheet.broken][1], "used": used, "filled": one.claim.move}


def _cost(answer: TutorAnswer) -> dict[str, Any]:
    used = answer.usage
    return {"rounds": answer.rounds, "input": used.input_tokens, "cached": used.cached_tokens, "output": used.output_tokens, "seconds": round(answer.elapsed_ms / 1000, 1)}


def _frames(steps: tuple[ShownStep, ...], now: str, scene: str) -> list[dict[str, Any]]:
    """단계마다 보여 줄 판을 차례로. 화면은 이것을 넘기기만 한다."""
    told, board = [], chess.Board(now)
    for step in steps:
        if step.start is not Start.CONTINUE:
            board = chess.Board(now if step.start is Start.NOW else scene)
        if step.pass_first:
            board.push(chess.Move.null())
            board = chess.Board(board.fen())
        frames = [{"fen": board.fen(), "move": None}]
        for uci in step.moves:
            board.push_uci(uci)
            frames.append({"fen": board.fen(), "move": uci})
        told.append({"say": step.say, "squares": list(step.squares), "passed": step.pass_first, "frames": frames})
    return told


def settings(model: str = "") -> TutorSettings:
    """환경변수를 따르되, 아무것도 정하지 않았으면 Gemini를 쓴다. 키는 GEMINI_API_KEY에서만 읽는다."""
    os.environ.setdefault("TUTOR", "gemini")
    found = TutorSettings.from_env()
    return replace(found, model=model or found.model or (DEFAULT_MODEL if found.kind == "gemini" else ""))


__all__ = ["DEFAULT_MODEL", "SPOTS", "Room", "Spot", "settings"]
