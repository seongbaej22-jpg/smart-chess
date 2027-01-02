"""모델이 체스 사실을 묻는 창구이자, 판으로 나가는 말과 수순을 검사하는 문지기.

- 모델은 여기 있는 도구로만 엔진에 묻는다.
- 엔진이 보지 않은 수순은 판에서 보여 주지 않는다. 그런 수순을 보내면 엔진의 평가를 돌려주고 다시 쓰게 한다.
- 둘 수 없는 수, 판에 없는 기물을 말한 문장도 돌려보낸다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

import chess
from pydantic import Field, ValidationError

from app.analyzer.fact_extractor import FactExtractor, grade_move
from app.analyzer.stockfish_engine import EngineError, StockfishEngine
from app.coach import utterance as speech
from app.coach.moves import as_noun, view_move
from app.core.schemas import EngineLine, IllegalMoveFact, MoveGrade, Schema, Side, Square, UciMove
from app.tutor.models import ToolSpec

T = TypeVar("T", bound=Schema)

MAX_LINE = 8
MAX_STEPS = 6
MAX_SPOKEN = 500  # 한 번에 하는 말의 길이. 소리로 들으면 1분쯤이다


class Start(StrEnum):
    NOW = "now"  # 지금 판
    SCENE = "scene"  # 복기하는 장면. 내가 둘 차례
    CONTINUE = "continue"  # 바로 앞 단계가 끝난 판


class ShownStep(Schema):
    """말 한마디와, 그 말을 하며 판에서 보여 줄 것."""

    say: str = Field(pattern=r"\S", max_length=300)
    start: Start = Start.NOW
    pass_first: bool = False  # 둘 차례인 쪽이 한 수 쉬었다고 치고 시작한다. 상대가 노리는 것을 보일 때 쓴다
    moves: tuple[UciMove, ...] = Field(default=(), max_length=MAX_LINE)
    squares: tuple[Square, ...] = Field(default=(), max_length=8)


class _Show(Schema):
    steps: tuple[ShownStep, ...] = Field(min_length=1, max_length=MAX_STEPS)


class _Look(Schema):
    start: Start = Start.NOW
    pass_first: bool = False
    moves: tuple[UciMove, ...] = Field(default=(), max_length=MAX_LINE)


_MOVES = {
    "type": "array",
    "items": {"type": "string"},
    "description": '차례로 둘 수. "g1f3"처럼 출발 칸과 도착 칸을 붙여 쓴다. 없으면 []',
}
_START = {
    "type": "string",
    "enum": ["now", "scene"],
    "description": "now는 지금 판, scene은 복기하는 장면(사용자가 둘 차례)",
}
_PASS = {
    "type": "boolean",
    "description": "true면 둘 차례인 쪽이 한 수 쉬었다고 친다. 상대가 무엇을 노리는지 볼 때 쓴다",
}


def _object(**fields: Any) -> dict[str, Any]:
    return {
        "type": "object", "properties": fields, "required": list(fields), "additionalProperties": False,
    }  # fmt: skip


SHOW = "show_on_board"
TOOLS = (
    ToolSpec(
        "best_moves",
        "start의 판에서 moves를 둔 뒤, 엔진이 보는 가장 좋은 수순 세 개를 알려 준다.",
        _object(start=_START, pass_first=_PASS, moves=_MOVES),
    ),
    ToolSpec(
        "try_line",
        "start의 판에서 moves를 한 수씩 두어 보고, 수마다 좋은 수인지와 얼마나 손해인지, 마지막에 상대의 가장 좋은 "
        "대답을 알려 준다. 사용자가 말한 수나 네가 떠올린 수를 확인할 때 쓴다.",
        _object(start=_START, pass_first=_PASS, moves=_MOVES),
    ),
    ToolSpec(
        SHOW,
        "답을 끝낸다. 단계마다 say를 소리 내어 말하면서 판의 기물로 moves를 둔다. 엔진이 확인한 수순만 쓸 수 있다. "
        "판은 단계마다 start로 되돌아가서 시작한다. now로 시작하는 단계를 scene보다 먼저 둔다. 말만 할 단계는 moves를 []로 둔다.",
        _object(
            steps={
                "type": "array",
                "items": _object(
                    say={"type": "string", "description": "소리 내어 말할 한두 문장"},
                    start={
                        "type": "string",
                        "enum": ["now", "scene", "continue"],
                        "description": "now와 scene은 위와 같고, continue는 앞 단계가 끝난 판에서 이어 둔다",
                    },
                    pass_first=_PASS,
                    moves=_MOVES,
                    squares={
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "말하는 동안 불을 켤 칸. 없으면 []",
                    },
                ),
            }
        ),
    ),
)

_PIECE_AT = re.compile(
    r"(?<![A-Za-z0-9])([a-h][1-8])(?:의|에\s?있는)?\s?(?:(백|흑)(?:의)?\s?)?(폰|나이트|비숍|룩|퀸|킹)(?!\s?(?:사이드|쪽))"
)
_NOTATION = re.compile(
    r"(?<![A-Za-z])(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8]|[a-h][1-8][a-h][1-8]|[Oo0]-[Oo0])"
)
_KINDS = {name: kind for kind, name in speech.KIND_KO.items()}


class Rejected(ValueError):
    """모델에게 돌려줄 까닭."""


@dataclass(frozen=True)
class KnownLine:
    """1층이 이미 확인한 수순."""

    fen: str
    moves: tuple[UciMove, ...]


class Desk:
    def __init__(
        self,
        engine: StockfishEngine,
        now: str,
        scene: str | None,
        user: Side,
        *,
        known: Sequence[KnownLine] = (),
        depth: int | None = None,
    ) -> None:
        self._engine = engine
        self._extractor = FactExtractor(engine)
        self._depth = depth
        self._boards = {Start.NOW: chess.Board(now), Start.SCENE: chess.Board(scene or now)}
        self._same = scene is None or scene == now
        self._user = chess.WHITE if user is Side.WHITE else chess.BLACK
        self._checked: set[tuple[str, str]] = set()  # 엔진이 본 (국면, 수)
        self._stood: set[tuple[str, chess.PieceType, chess.Color]] = set()  # 본 판마다 기물이 선 칸
        for board in self._boards.values():
            self._see(board)
        for line in known:
            self._learn(chess.Board(line.fen), line.moves)

    async def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        """도구를 부르고 결과를 JSON으로 돌려준다. 할 수 없는 일이면 Rejected."""
        look = _read(_Look, arguments)
        if look.start is Start.CONTINUE:
            raise Rejected("start는 now나 scene이어야 합니다")
        board = self._open(look.start, look.pass_first)
        try:
            if name == "best_moves":
                found = await self._best_moves(board, look.moves)
            elif name == "try_line":
                found = await self._try_line(board, look.moves)
            else:
                raise Rejected(f"없는 도구입니다: {name}")
        except EngineError as exc:
            raise Rejected("엔진이 답하지 못했습니다") from exc
        return json.dumps(found, ensure_ascii=False, separators=(",", ":"))

    async def glance(self, start: str) -> str:
        """질문마다 모델에게 미리 알려 주는 것."""
        return await self.call("best_moves", {"start": start})

    async def admit(self, arguments: Mapping[str, Any]) -> tuple[ShownStep, ...]:
        """판으로 내보내도 되는 답이면 돌려주고, 아니면 고칠 것을 모두 적어 Rejected."""
        steps = _read(_Show, arguments).steps
        problems: list[str] = []
        board: chess.Board | None = None
        moved_to_scene = False
        for number, step in enumerate(steps, start=1):
            if step.start is Start.CONTINUE and board is None:
                raise Rejected(f"{number}단계: 앞 단계가 없는데 continue로 시작했습니다")
            if step.start is Start.NOW and moved_to_scene and not self._same:
                raise Rejected(f"{number}단계: now로 시작하는 단계는 scene으로 시작하는 단계보다 앞에 두세요")
            moved_to_scene = moved_to_scene or step.start is Start.SCENE
            if step.start is not Start.CONTINUE or board is None:
                board = self._open(step.start, False)
            if step.pass_first:
                board = _passed(board)
            begun = board.copy(stack=False)
            fresh = False
            for uci in step.moves:
                await self._require_legal(board, uci, f"{number}단계: ")
                fresh = fresh or (board.fen(), uci) not in self._checked
                board.push_uci(uci)
            if fresh:
                seen = await self._try_line(begun, step.moves)
                problems.append(
                    f"{number}단계의 수순은 엔진이 아직 보지 않았습니다. 엔진의 평가는 이렇습니다: "
                    f"{json.dumps(seen, ensure_ascii=False)}. 말이 이 평가와 맞으면 그대로 다시 보내고, 아니면 고치세요."
                )
        for number, step in enumerate(steps, start=1):
            problems += [f"{number}단계: {found}" for found in self.false_claims(step.say)]
        if sum(len(step.say) for step in steps) > MAX_SPOKEN:
            problems.append(f"말이 너무 깁니다. 모두 합쳐 {MAX_SPOKEN}자 안으로 줄이세요.")
        if problems:
            raise Rejected("\n".join(problems))
        return steps

    def false_claims(self, text: str) -> list[str]:
        """어느 판에서도 그 칸에 없던 기물과, 소리로 읽을 수 없는 기보."""
        found = []
        for square, color, name in _PIECE_AT.findall(text):
            sides = [color == "백"] if color else [chess.WHITE, chess.BLACK]
            if not any((square, _KINDS[name], side) in self._stood for side in sides):
                found.append(f"{square}에 {color}{' ' if color else ''}{name}이(가) 있던 적이 없습니다.")
        if notation := _NOTATION.search(text):
            found.append(f"{notation[0]} 같은 기보 대신 '나이트를 f3으로'처럼 말로 쓰세요.")
        return found

    # --- 엔진에 묻기 ---

    async def _best_moves(self, board: chess.Board, moves: Sequence[UciMove]) -> dict[str, Any]:
        for uci in moves:
            await self._require_legal(board, uci)
            board.push_uci(uci)
        self._see(board)
        if not any(board.legal_moves):
            return {"fen": board.fen(), "game_over": "체크메이트" if board.is_checkmate() else "비김"}
        found = await self._engine.analyze_position(board.fen(), 3, depth=self._depth)
        return {
            "fen": board.fen(),
            "to_move": _side(board.turn),
            "best_lines": [self._tell(board, line) for line in found.lines],
        }

    async def _try_line(self, board: chess.Board, moves: Sequence[UciMove]) -> dict[str, Any]:
        if not moves:
            raise Rejected("moves가 비어 있습니다")
        board = board.copy(stack=False)
        tried = []
        for uci in moves:
            await self._require_legal(board, uci)
            judged = await self._engine.evaluate_move(board.fen(), uci, depth=self._depth)
            best = judged.before.lines[0]
            grade = grade_move(best, judged.played)
            told: dict[str, Any] = {
                "move": uci,
                "meaning": as_noun(view_move(board, uci)),
                "verdict": _VERDICTS[grade],
            }
            if grade not in (MoveGrade.BEST, MoveGrade.GOOD):
                told["better"] = self._tell(board, best)
            tried.append(told)
            self._learn(board, (uci, *judged.played.pv[1:]))
            last = judged.played
            board.push_uci(uci)
        result: dict[str, Any] = {"moves": tried, "after": self._score(not board.turn, last)}
        if board.is_checkmate():
            result["after"] = "체크메이트"
        elif len(last.pv) > 1:
            result["then"] = [_named(board, last.pv[1:5])]
        return result

    def _tell(self, board: chess.Board, line: EngineLine) -> dict[str, Any]:
        self._learn(board, line.pv[:MAX_LINE])
        return {
            "moves": list(line.pv[:MAX_LINE]),
            "meaning": _named(board, line.pv[:5]),
            "score": self._score(board.turn, line),
        }

    def _score(self, mover: chess.Color, line: EngineLine) -> str:
        """사용자 쪽에서 본 형세."""
        sign = 1 if mover == self._user else -1
        if line.mate_in is not None:
            winner = "사용자" if line.mate_in * sign > 0 else "상대"
            return f"{winner}가 {abs(line.mate_in)}수 안에 메이트"
        return f"사용자 쪽에서 {sign * line.score_cp / 100:+.1f}폰"

    # --- 판 ---

    def _open(self, start: Start, pass_first: bool) -> chess.Board:
        board = self._boards[start].copy(stack=False)
        return _passed(board) if pass_first else board

    async def _require_legal(self, board: chess.Board, uci: UciMove, where: str = "") -> None:
        if chess.Move.from_uci(uci) in board.legal_moves:
            return
        why = f"{uci}는 이 판에서 둘 수 없습니다"
        if any(board.legal_moves):
            fact = await self._extractor.extract(board.fen(), uci, depth=1)
            if isinstance(fact, IllegalMoveFact):
                why = f"{uci}는 둘 수 없습니다. {fact.description}"
        raise Rejected(f"{where}{why} (그때의 판: {board.fen()})")

    def _learn(self, board: chess.Board, moves: Sequence[UciMove]) -> None:
        board = board.copy(stack=False)
        self._see(board)
        for uci in moves:
            if chess.Move.from_uci(uci) not in board.legal_moves:
                return
            self._checked.add((board.fen(), uci))
            board.push_uci(uci)
            self._see(board)

    def _see(self, board: chess.Board) -> None:
        for square, piece in board.piece_map().items():
            self._stood.add((chess.square_name(square), piece.piece_type, piece.color))


_VERDICTS = {
    MoveGrade.BEST: "가장 좋은 수",
    MoveGrade.GOOD: "괜찮은 수",
    MoveGrade.INACCURACY: "조금 아쉬운 수",
    MoveGrade.MISTAKE: "실수",
    MoveGrade.BLUNDER: "큰 실수",
}


def _read(schema: type[T], arguments: Mapping[str, Any]) -> T:
    try:
        return schema.model_validate_json(json.dumps(dict(arguments)))
    except (ValidationError, TypeError) as exc:
        if isinstance(exc, ValidationError):
            first = exc.errors()[0]
            raise Rejected(f"{'.'.join(map(str, first['loc']))}: {first['msg']}") from exc
        raise Rejected("입력을 읽을 수 없습니다") from exc


def _passed(board: chess.Board) -> chess.Board:
    if board.is_check():
        raise Rejected("체크를 받고 있어 한 수 쉴 수 없습니다")
    board = board.copy(stack=False)
    board.push(chess.Move.null())
    return chess.Board(board.fen())


def _side(color: chess.Color) -> str:
    return "백" if color == chess.WHITE else "흑"


def _named(board: chess.Board, moves: Sequence[UciMove]) -> str:
    board, names = board.copy(stack=False), []
    for uci in moves:
        view = view_move(board, uci)
        names.append(as_noun(view) + ("(체크)" if view.gives_check else ""))
        board = view.after
    return ", ".join(names)
