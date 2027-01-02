"""실수 하나에 대해 엔진에게 물어볼 것과, 그 수순에서 누가 무엇을 얻는지 읽는 법.

상대의 아이디어는 "내가 한 수 쉬면 상대가 하는 일"로 본다. 그 일이 내 수 뒤에도 통하는지, 추천 수 뒤에는 통하지 않는지를
같은 수를 다시 두어 보고 잰다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, find_pins, fork_targets
from app.analyzer.move_advice import AdviceConfig, MoveAdvisor
from app.analyzer.move_reasons import ContrastConfig, MoveReasoner, MoveReasons, balance, is_calm, track
from app.analyzer.position_factors import Factor, FactorKind, position_factors, side_of
from app.analyzer.stockfish_engine import StockfishEngine
from app.core.schemas import EngineLine, PieceRef
from evals_cause.review.contract import Mistake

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
    factor: Factor | None = None  # 끝 판에서 본 모습
    other: chess.Square | None = None  # FACTOR에서 함께 말할 상대 기물이 지금 선 칸
    until: int = 0  # 몇 번째 수까지 보고 센 이득인가
    prey: tuple[chess.Square, ...] = ()  # 맞바꾼 것을 빼고 잡는 기물이 지금 선 칸. 차례대로
    paid: tuple[chess.PieceType, ...] = ()  # 맞바꾼 것을 빼고 대신 내주는 기물
    swapped: tuple[tuple[chess.PieceType, chess.PieceType], ...] = ()  # 값이 같은 것끼리 맞바꾼 쌍(잡은 것, 내준 것)
    alone: bool = False  # 잡는 기물이 모두 hunter 하나에게 잡히는가

    @property
    def settled(self) -> bool:
        """주고받은 것을 모두 대면 이득과 맞아떨어지나. 아니면 무엇을 잃고 얻는지 낱낱이 말하지 않는다."""
        return bool(self.prey)


@dataclass(frozen=True)
class Reply:
    """어떤 판에서 한쪽이 둔 수순과, 그쪽에서 본 점수."""

    board: chess.Board
    move: str
    line: tuple[str, ...]
    cp: int

    @property
    def win(self) -> float:
        return win(self.cp)


def win(cp: int) -> float:
    """이길 가망(%). 이미 크게 기운 판에서는 같은 점수 차이도 작게 친다(Lichess의 식)."""
    return 100 / (1 + math.exp(-0.00368208 * cp))


class Evidence:
    """같은 물음은 한 번만 엔진에 넘긴다."""

    def __init__(self, engine: StockfishEngine, mistake: Mistake, depth: int = 12, width: int = 4) -> None:
        self.mistake, self.depth, self.width = mistake, depth, width
        self._engine = engine
        self.before = chess.Board(mistake.fen)
        self.board = after(self.before, mistake.theirs)
        self.me = self.board.turn
        self._replies: dict[tuple[str, str | None], Reply | None] = {}
        self._roots: dict[int, tuple[EngineLine, ...]] = {}
        self._why: dict[tuple[ContrastConfig, str], MoveReasons] = {}

    async def since(self) -> int:
        """내 차례에 서로의 이득을 세기 시작하는 기물 차이. 상대가 방금 잡았고 내가 되잡을 차례면 그 전부터 센다."""
        answer = (await self.root())[0].move
        taken = self.before.is_capture(chess.Move.from_uci(self.mistake.theirs))
        return balance(self.before if taken and answer[2:4] == self.mistake.theirs[2:4] else self.board)

    async def owed(self) -> chess.PieceType | None:
        """상대가 방금 잡았고 내가 되잡을 차례일 때, 그 잡힌 내 기물."""
        if await self.since() == balance(self.board):
            return None
        return self.before.piece_type_at(chess.parse_square(self.mistake.theirs[2:4]))

    async def root(self, extra: int = 0) -> tuple[EngineLine, ...]:
        """내 차례의 좋은 수들. extra는 이 국면만 그만큼 더 깊이 본다."""
        depth = self.depth + extra
        if depth not in self._roots:
            found = await self._engine.analyze_position(self.board.fen(), self.width, depth=depth)
            self._roots[depth] = found.lines
        return self._roots[depth]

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

    async def reply_without(self, board: chess.Board, move: str) -> Reply | None:
        """move만 못 둔다고 칠 때의 최선. 그 수 하나가 얼마나 중요한지 보려고 잰다."""
        key = board.fen(), f"-{move}"
        if key not in self._replies:
            rest = [m.uci() for m in board.legal_moves if m.uci() != move]
            found = await self._engine.analyze_position(board.fen(), 1, depth=self.depth, only=rest) if rest else None
            first = found.lines[0] if found is not None and found.lines else None
            self._replies[key] = None if first is None else Reply(board, first.move, first.pv, first.score_cp)
        return self._replies[key]

    async def threat(self) -> Reply | None:
        """내가 한 수 쉬면 상대가 두는 수순. 체크를 받고 있으면 쉴 수 없다."""
        passed = skip(self.board)
        return None if passed is None else await self.reply(passed)

    async def recommended(self, config: AdviceConfig) -> str | None:
        """비슷하게 좋은 수 가운데 목적이 뚜렷한 수(PR 7)."""
        return await MoveAdvisor(self._engine, config).recommend(self.board.fen())

    async def why(self, config: ContrastConfig, move: str) -> MoveReasons:
        """move가 내가 둔 수보다 왜 좋은지, 두 수의 미래를 견줘 찾은 까닭."""
        if (config, move) not in self._why:
            reasoner = MoveReasoner(self._engine, config)
            self._why[config, move] = await reasoner.explain(self.board.fen(), move, self.mistake.mine)
        return self._why[config, move]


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
         min_factor: int = 30, since: int | None = None, far: bool = False) -> Haul | None:  # fmt: skip
    """수순에서 side가 얻은 것 하나. 메이트, 기물, 판의 모양 순서로 본다. 얻은 것이 없으면 None.

    기물은 처음으로 이득이 굳어진 조용한 판까지만 센다. 먼 뒤의 수까지 더하면 엔진이 이어 붙인 것을 이 계획의 몫으로 친다.
    since는 이득을 세기 시작하는 기물 차이(백 기준)다. 기물을 주고받는 도중의 판이면 그 전의 값을 준다.
    far이면 조용한 판에서는 얻은 것이 없더라도, 수순의 끝에서 앞서 있으면 얻은 것으로 본다."""
    now, sign = board.copy(stack=False), 1 if side else -1
    start = sign * (balance(now) if since is None else since)
    origins = {square: square for square in chess.SquareSet(now.occupied)}
    calm: dict[int, chess.Board] = {}
    catches: list[tuple[int, chess.Square, chess.PieceType, chess.Square]] = []
    losses: list[tuple[int, chess.Square, chess.PieceType]] = []
    spots: dict[int, chess.Square] = {}  # 몇 번째 수에 어느 칸에서 잡았나
    forked: set[chess.Square] = set()
    course = [sign * balance(now) - start]  # 한 수씩 둘 때마다, 얼마나 앞섰나
    for ply, uci in enumerate(line[:max_plies], start=1):
        move = chess.Move.from_uci(uci)
        mover = now.turn
        prey = now.piece_type_at(move.to_square)
        if mover == side and prey is not None and move.to_square in origins:
            hunter = origins.get(move.from_square, move.from_square)
            catches.append((ply, origins[move.to_square], prey, hunter))
            spots[ply] = move.to_square
        elif mover != side and prey is not None:
            losses.append((ply, move.to_square, prey))
        origins = _follow(now, move, origins)
        now.push(move)
        course.append(sign * balance(now) - start)
        if now.is_checkmate() and mover == side:
            king = now.king(not side)
            hunter = origins.get(move.to_square, move.from_square)
            return Haul(Prize.MATE, side, MATE_CP, origins.get(king or 0), chess.KING, ply, hunter)
        if mover == side:
            forked |= {origins.get(chess.parse_square(t.square), 64) for t in fork_targets(now, move.to_square)}
        if is_calm(now):
            calm[ply] = now.copy(stack=False)
    won = [ply for ply in calm if min(course[later] for later in calm if later >= ply) >= min_cp]
    if not won and (far or not calm) and _stands(now, side, course, min_cp):
        won = [len(course) - 1]  # 곳곳에서 잡을 것이 남아 조용해지지 않아도, 끝까지 앞서면 얻은 것이다
    if won:
        ply = won[0]
        gain = course[ply]
        # 맞바꾼 것이 아니라 정말 남긴 것: 그 뒤로 이득이 사라지지 않는 첫 잡기
        kept = [c for c in catches if c[0] <= ply and min(course[c[0] : ply + 1]) >= min_cp]
        if not kept:  # 승격처럼 잡지 않고 얻은 것
            return Haul(Prize.MATERIAL, side, gain, at=ply)
        first = kept[0]
        pins = {p.pinned.square for p in find_pins(board) if p.pinner.side is side_of(side)}
        taken, paid, swapped = [c for c in catches if c[0] <= ply], [], []
        for at, spot, kind in (p for p in losses if p[0] <= ply):
            # 같은 칸에서 바로 잡고 되잡은 것만 맞바꿨다고 본다
            same = (c for c in taken if PIECE_VALUES[c[2]] == PIECE_VALUES[kind] and abs(c[0] - at) == 1 and spots[c[0]] == spot)
            if pair := next(same, None):
                taken.remove(pair)
                swapped.append((pair[2], kind))
            else:
                paid.append(kind)
        net = sum(PIECE_VALUES[c[2]] for c in taken) - sum(PIECE_VALUES[kind] for kind in paid)
        if taken and net == gain + start - sign * balance(board):
            first = taken[0]
        else:  # 승격이 끼면 오간 기물만으로는 이득을 다 말할 수 없다
            taken, paid, swapped = [], [], []
        return Haul(Prize.MATERIAL, side, gain, first[1], first[2], first[0], first[3],
                    fork=first[1] in forked, pin=chess.square_name(first[1]) in pins, until=ply,
                    prey=tuple(c[1] for c in taken), paid=tuple(paid), swapped=tuple(swapped), alone={c[3] for c in taken} == {first[3]})  # fmt: skip
    if not calm:
        return None
    ply = max(calm)
    if course[ply] <= -min_cp:
        return None
    return _shape(board, calm[ply], line[:ply], side, ply, min_factor)


def _stands(end: chess.Board, side: chess.Color, course: Sequence[int], min_cp: int) -> bool:
    """수순의 마지막 두 판에서 앞서 있고, 상대가 둘 차례라면 바로 되찾을 것을 빼고도 앞서나."""
    owed = 0
    if end.turn != side:
        prey = end.occupied_co[side] & ~end.kings
        owed = max((best_exchange(end, square) for square in chess.SquareSet(prey)), default=0)
    return len(course) > 2 and course[-2] >= min_cp and course[-1] - max(0, owed) >= min_cp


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

    def first(pieces: Sequence[PieceRef]) -> chess.Square | None:
        return chess.parse_square(places.get(pieces[0].square, pieces[0].square)) if pieces else None

    ours = bool(best.pieces) and best.pieces[0].side is who
    square = first(best.pieces)
    return Haul(Prize.FACTOR, side, best.weight_cp, None if ours else square, None, ply, square if ours else None,
                factor=best, other=first(best.others))  # fmt: skip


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
