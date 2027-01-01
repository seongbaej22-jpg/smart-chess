"""실수 하나에 대해 엔진에게 물어볼 것과, 그 수순에서 누가 무엇을 얻는지 읽는 법.

상대의 아이디어는 "내가 한 수 쉬면 상대가 하는 일"로 본다. 그 일이 내 수 뒤에도 통하는지, 추천 수 뒤에는 통하지 않는지를
같은 수를 다시 두어 보고 잰다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import chess

from app.analyzer.fact_extractor import find_pins, fork_targets
from app.analyzer.move_reasons import MoveReasoner, MoveReasons, balance, is_calm, track
from app.analyzer.position_factors import Factor, FactorKind, position_factors, side_of
from app.analyzer.stockfish_engine import StockfishEngine
from app.core.schemas import EngineLine, Side
from experiments.review_loop.contract import Mistake

MATE_CP = 9_000


class Prize(StrEnum):
    """수순 끝에 얻는 것."""

    MATE = "mate"
    MATERIAL = "material"
    FACTOR = "factor"  # 기물은 그대로지만 판의 모양이 좋아졌다


@dataclass(frozen=True)
class Haul:
    """수순 하나에서 한쪽이 얻은 것. 칸은 수순이 시작되는 판에서 본 자리다."""

    prize: Prize
    side: chess.Color
    amount: int  # 기물 가치(cp). FACTOR이면 요소의 어림 크기
    target: chess.Square | None = None  # 잡히는 기물이나 킹이 지금 선 칸
    taken: chess.PieceType | None = None
    at: int = 0  # 몇 번째 수에서 얻나(1부터)
    hunter: chess.Square | None = None  # 그것을 잡는 기물이 지금 선 칸
    fork: bool = False
    pin: bool = False
    factor: Factor | None = None


@dataclass(frozen=True)
class Reply:
    """어떤 판에서 한쪽이 둔 수순과, 그쪽에서 본 점수."""

    board: chess.Board
    move: str
    line: tuple[str, ...]
    cp: int


class Evidence:
    """같은 물음은 한 번만 엔진에 넘긴다."""

    def __init__(self, engine: StockfishEngine, mistake: Mistake, depth: int = 12, width: int = 4) -> None:
        self.mistake, self.depth, self.width = mistake, depth, width
        self._engine = engine
        self.before = chess.Board(mistake.fen)
        self.board = after(self.before, mistake.theirs)
        self.me = self.board.turn
        self._replies: dict[tuple[str, str | None], Reply | None] = {}
        self._root: tuple[EngineLine, ...] | None = None
        self._why: dict[str, MoveReasons] = {}

    async def root(self) -> tuple[EngineLine, ...]:
        if self._root is None:
            found = await self._engine.analyze_position(self.board.fen(), self.width, depth=self.depth)
            self._root = found.lines
        return self._root

    async def reply(self, board: chess.Board, move: str | None = None) -> Reply | None:
        """둘 차례인 쪽의 최선. move를 주면 그 수를 두게 하고 잰다. 둘 수 없으면 None."""
        key = board.fen(), move
        if key not in self._replies:
            self._replies[key] = await self._ask(board, move)
        return self._replies[key]

    async def _ask(self, board: chess.Board, move: str | None) -> Reply | None:
        if move is not None and chess.Move.from_uci(move) not in board.legal_moves:
            return None
        only = [move] if move is not None else None
        found = await self._engine.analyze_position(board.fen(), 1, depth=self.depth, only=only)
        if not found.lines:
            return None
        line = found.lines[0]
        return Reply(board, line.move, line.pv, line.score_cp)

    async def threat(self) -> Reply | None:
        """내가 한 수 쉬면 상대가 두는 수순. 체크를 받고 있으면 쉴 수 없다."""
        passed = skip(self.board)
        return None if passed is None else await self.reply(passed)

    async def why(self, reasoner: MoveReasoner, move: str) -> MoveReasons:
        """move가 내가 둔 수보다 왜 좋은지, 두 수의 미래를 견줘 찾은 까닭."""
        if move not in self._why:
            self._why[move] = await reasoner.explain(self.board.fen(), move, self.mistake.mine)
        return self._why[move]


def after(board: chess.Board, move: str) -> chess.Board:
    found = chess.Board(board.fen())
    found.push_uci(move)
    return chess.Board(found.fen())


def skip(board: chess.Board) -> chess.Board | None:
    if board.is_check():
        return None
    passed = board.copy(stack=False)
    passed.push(chess.Move.null())
    passed = chess.Board(passed.fen())
    return passed if any(passed.legal_moves) else None


def haul(board: chess.Board, line: Sequence[str], side: chess.Color, max_plies: int = 8, min_cp: int = 100,
         min_factor: int = 30) -> Haul | None:  # fmt: skip
    """수순 끝에 side가 얻은 것 하나. 메이트, 기물, 판의 모양 순서로 본다. 얻은 것이 없으면 None."""
    now, sign = board.copy(stack=False), 1 if side else -1
    start = sign * balance(now)
    origins = {square: square for square in chess.SquareSet(now.occupied)}
    calm: tuple[int, chess.Board] | None = None
    catches: list[tuple[int, chess.Square, chess.PieceType, chess.Square]] = []
    forked: set[chess.Square] = set()
    for ply, uci in enumerate(line[:max_plies], start=1):
        move = chess.Move.from_uci(uci)
        mover = now.turn
        prey = now.piece_type_at(move.to_square)
        if mover == side and prey is not None and move.to_square in origins:
            hunter = origins.get(move.from_square, move.from_square)
            catches.append((ply, origins[move.to_square], prey, hunter))
        origins = _follow(now, move, origins)
        now.push(move)
        if now.is_checkmate() and mover == side:
            king = now.king(not side)
            hunter = origins.get(move.to_square, move.from_square)
            return Haul(Prize.MATE, side, MATE_CP, origins.get(king or 0), chess.KING, ply, hunter)
        if mover == side:
            forked |= {origins.get(chess.parse_square(t.square), 64) for t in fork_targets(now, move.to_square)}
        if is_calm(now) and (now.turn == side or ply == len(line[:max_plies]) or ply >= 2):
            calm = ply, now.copy(stack=False)
    if calm is None:
        return None
    ply, end = calm
    gain = sign * balance(end) - start
    if gain >= min_cp:
        mine = [c for c in catches if c[0] <= ply]
        if not mine:  # 승격처럼 잡지 않고 얻은 것
            return Haul(Prize.MATERIAL, side, gain, at=ply)
        # 가장 값진 것을 주된 표적으로 본다. 값이 같으면 먼저 잡은 것
        first = max(mine, key=lambda c: (_VALUE[c[2]], -c[0]))
        pins = {p.pinned.square for p in find_pins(board) if p.pinner.side is side_of(side)}
        return Haul(Prize.MATERIAL, side, gain, first[1], first[2], first[0], first[3],
                    fork=first[1] in forked, pin=chess.square_name(first[1]) in pins)  # fmt: skip
    if gain <= -min_cp:
        return None
    return _shape(board, end, line[:ply], side, ply, min_factor)


_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
# 자리를 조금 옮기기만 해도 생겼다 사라지는 것은 "얻었다"고 말하지 않는다
_FLEETING = {FactorKind.MATERIAL, FactorKind.MOBILITY, FactorKind.DEVELOPMENT, FactorKind.PRESSURE_POINT}


def _shape(
    board: chess.Board, end: chess.Board, line: Sequence[str], side: chess.Color, ply: int, least: int
) -> Haul | None:
    """처음 판에는 없었고 끝 판에는 있는, side에게 이로운 요소 가운데 가장 큰 것."""
    places = {now: first for first, now in track(board.fen(), line).items()}
    who = side_of(side)

    def name(factor: Factor, at: dict[str, str] | None) -> tuple[object, ...]:
        squares = sorted(at.get(p.square, p.square) if at else p.square for p in factor.pieces)
        return factor.kind, factor.side, factor.good, tuple(squares)

    old = {name(f, None) for f in position_factors(board)}
    new = [
        f
        for f in position_factors(end)
        if f.favors is who and f.kind not in _FLEETING and f.weight_cp >= least and name(f, places) not in old
    ]
    if not new:
        return None
    best = max(new, key=lambda f: f.weight_cp)
    ref = next(iter(best.pieces), None)
    square = chess.parse_square(places.get(ref.square, ref.square)) if ref is not None else None
    ours = ref is not None and ref.side is who
    return Haul(Prize.FACTOR, side, best.weight_cp, None if ours else square, None, ply, square if ours else None,
                factor=best)  # fmt: skip


def _follow(board: chess.Board, move: chess.Move, origins: dict[int, int]) -> dict[int, int]:
    """한 수를 둔 뒤, 기물마다 처음 선 칸."""
    found = dict(origins)
    if board.is_en_passant(move):
        found.pop(chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)), None)
    if board.is_castling(move):
        rank, short = chess.square_rank(move.from_square), board.is_kingside_castling(move)
        corner, inside = (7, 5) if short else (0, 3)
        if (rook := found.pop(chess.square(corner, rank), None)) is not None:
            found[chess.square(inside, rank)] = rook
    first = found.pop(move.from_square, None)
    found.pop(move.to_square, None)
    if first is not None:
        found[move.to_square] = first
    return found


def same_prize(one: Haul | None, other: Haul | None, share: float = 0.5) -> bool:
    """other가 one과 같은 것을 얻는가. 기물은 값이 share 이상이면 같다고 본다."""
    if one is None or other is None or one.side != other.side:
        return False
    if one.prize is Prize.MATE or one.prize is Prize.MATERIAL:
        return other.prize is Prize.MATE or (other.prize is Prize.MATERIAL and other.amount >= share * min(one.amount, 900))
    if other.prize is not Prize.FACTOR:
        return True  # 모양 대신 기물을 얻었다면 더 크게 얻은 것이다
    assert one.factor is not None and other.factor is not None
    return one.factor.kind is other.factor.kind


def mover_side(board: chess.Board) -> Side:
    return side_of(board.turn)
