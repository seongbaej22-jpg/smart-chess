"""판 하나를 놓고 모델과 이어 가는 대화. 화면과 시험이 함께 쓴다."""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import chess
import chess.pgn

from app.core.schemas import Event, Side
from app.tutor.connect import TutorSettings, connect
from app.tutor.desk import SHOW, Desk, ShownStep, Start
from app.tutor.models import TutorError
from app.tutor.tutor import TutorAnswer, TutorChecked, TutorConfig, TutorScene
from experiments.review_loop.ask.desk import VERDICTS, ClaimDesk, Weighed, guide
from experiments.review_loop.ask.weigh import Gauge
from experiments.review_loop.engine import RememberingEngine

# 깊이 18과 견주어 시간은 절반이고, 깊이 20의 판정과 맞는 정도는 거의 같다(README의 "대화의 속도")
LIVE = Gauge(depth=16)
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
        self._engine, self._gauge = engine, gauge or LIVE
        self._note: Callable[[str], None] = lambda text: None
        self._desk: ClaimDesk | None = None
        self._past: dict[str, Weighed] = {}
        self._asked = ""
        self.tutor, self.problem = connect(
            settings, engine, config=TutorConfig(max_rounds=8, timeout_s=240.0, depth=self._gauge.depth), guide=guide(self._make)
        )
        self.open(SPOTS["c6"].fen, "white")

    def _make(self, *args: Any, **named: Any) -> Desk:
        self._desk = ClaimDesk(*args, **named, gauge=self._gauge, past=self._past, asked=self._asked, note=lambda text: self._note(text))
        return self._desk

    def open(self, fen: str, side: str) -> None:
        """다른 판을 연다. 둘 수 없는 판이면 ValueError."""
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("둘 수 없는 판입니다")
        self.scene, self.side = board.fen(), Side.WHITE if side == "white" else Side.BLACK
        self.moves: list[str] = []
        self.game: tuple[str, ...] = ()  # 불러온 대국의 수. 없으면 빈 것
        self.start, self.ply = self.scene, 0
        self._past.clear()
        if self.tutor is not None:
            self.tutor.forget()

    def load(self, pgn: str, side: str) -> None:
        """기보를 불러와 첫 판에 선다. 읽을 수 없으면 ValueError."""
        found = chess.pgn.read_game(io.StringIO(pgn))
        if found is None or found.errors or not found.variations or type(found.board()) is not chess.Board:
            raise ValueError("기보를 읽을 수 없습니다")
        self.open(found.board().fen(), side)
        self.game = tuple(m.uci() for m in found.mainline_moves())

    def go(self, ply: int) -> None:
        """대국의 ply수째 판으로 간다. 같은 대국이므로 나눈 이야기는 이어진다."""
        self.ply = max(0, min(ply, len(self.game)))
        board = chess.Board(self.start)
        for uci in self.game[: self.ply]:
            board.push_uci(uci)
        self.scene, self.moves = board.fen(), []

    def sans(self) -> list[str]:
        board = chess.Board(self.start)
        return [board.san_and_push(chess.Move.from_uci(uci)) for uci in self.game]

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

    async def warm(self) -> None:
        """질문마다 가장 먼저 필요한 수순을, 사용자가 판을 보는 동안 미리 본다. 엔진이 기억해 두어 물을 때는 바로 나온다."""
        for fen in dict.fromkeys((self.board.fen(), self.scene)):
            if any(chess.Board(fen).legal_moves):
                await self._engine.analyze_position(fen, 3, depth=self._gauge.depth)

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
        notes: tuple[str, ...] = (f"사용자가 scene에서 차례로 두어 본 수: {' '.join(self.moves)}",) if self.moves else ()
        if self.game:
            played = f"실제 대국에서는 여기서 {self.game[self.ply]}로 두었다" if self.ply < len(self.game) else "대국은 여기서 끝났다"
            notes = (f"scene은 사용자가 불러온 대국의 {self.ply}수째 판이다. {played}.", *notes)
        self._asked = text
        answer = await self.tutor.answer(text, TutorScene(now=now, user=self.side, scene=self.scene, notes=notes), tell)
        desk: ClaimDesk | None = self._desk
        weighed = desk.weighed if desk is not None else []
        used = {one.id for one in (desk.used if desk is not None else ())}
        shown = {one.id: one for one in [*(desk.used if desk is not None else ()), *weighed]}
        return {
            "steps": _frames(answer.steps, now, self.scene, desk.used if desk is not None else ()),
            "claims": [_told(one, one.id in used) for one in sorted(shown.values(), key=lambda o: int(o.id))],
            "checked": desk is None or bool(desk.used) or desk.looked, "sent_back": sent_back, "cost": _cost(answer),
        }  # fmt: skip


def _told(one: Weighed, used: bool) -> dict[str, Any]:
    return {"id": one.id, "claim": one.named, "code": one.code, "link": int(one.sheet.broken), "means": VERDICTS[one.sheet.broken][1], "used": used, "filled": one.claim.move}


def _cost(answer: TutorAnswer) -> dict[str, Any]:
    used = answer.usage
    return {"rounds": answer.rounds, "input": used.input_tokens, "cached": used.cached_tokens, "output": used.output_tokens, "seconds": round(answer.elapsed_ms / 1000, 1)}


def _aims(board: chess.Board, uci: str, used: tuple[Weighed, ...]) -> list[str]:
    """방금 둔 수로 겨누게 된 칸. 근거로 쓴 주장에서, 그 기물이 정말 겨누고 있을 때만."""
    to = chess.Move.from_uci(uci).to_square
    squares = [w.claim.effect.square for w in used if w.claim.move == uci and w.claim.effect is not None and not w.claim.effect.never]
    return [uci[2:4] + chess.square_name(s) for s in dict.fromkeys(squares) if s is not None and s in board.attacks(to)]


def _frames(steps: tuple[ShownStep, ...], now: str, scene: str, used: tuple[Weighed, ...] = ()) -> list[dict[str, Any]]:
    """단계마다 보여 줄 판을 차례로. 화면은 이것을 넘기기만 한다."""
    told, board = [], chess.Board(now)
    for step in steps:
        if step.start is not Start.CONTINUE:
            board = chess.Board(now if step.start is Start.NOW else scene)
        if step.pass_first:
            board.push(chess.Move.null())
            board = chess.Board(board.fen())
        frames: list[dict[str, Any]] = [{"fen": board.fen(), "move": None, "aims": []}]
        for uci in step.moves:
            board.push_uci(uci)
            frames.append({"fen": board.fen(), "move": uci, "aims": _aims(board, uci, used)})
        told.append({"say": step.say, "squares": list(step.squares), "passed": step.pass_first, "frames": frames})
    return told


def settings(model: str = "") -> TutorSettings:
    """환경변수를 따르되, 아무것도 정하지 않았으면 Gemini를 쓴다. 키는 GEMINI_API_KEY에서만 읽는다."""
    os.environ.setdefault("TUTOR", "gemini")
    found = TutorSettings.from_env()
    return replace(found, model=model or found.model or (DEFAULT_MODEL if found.kind == "gemini" else ""))


__all__ = ["DEFAULT_MODEL", "SPOTS", "Room", "Spot", "settings"]
