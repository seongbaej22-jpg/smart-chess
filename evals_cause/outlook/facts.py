"""구도 판의 정답. 조건을 하나씩 바꿔 다시 재서, 무엇이 우세를 떠받치는지 본다.

구도 판은 까닭이 한 수에 모이지 않는 판이다. 기물 수가 같고, 수순에서 기물을 얻지 않고, 가장 좋은 수를 막아도 우세가
대부분 남는다. 그런 판에서 퀸을 없애거나, 기물 하나를 다른 칸에 놓거나, 상대에게 한 수를 주었을 때 우세가 얼마나 사라지는지를
우세에 대한 비율(share)로 적는다. 0.5는 우세의 절반이 그 조건에 달렸다는 뜻이다.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum
from statistics import median

import chess

from evals_cause.edits import VALUE
from evals_cause.engine import Engine
from evals_cause.outlook.contract import Frozen, Position
from evals_cause.review.facts import harvest, points

NODES, CLOSE = 300_000, 100_000  # 지금 판과, 조건을 바꾼 판
LEAD = range(60, 221)
URGENT = 1.5  # 상대에게 한 수를 주면 우세가 뒤집히고도 남는 판은 구도가 아니라 당장의 위협이 까닭이다
SOLE = 0.6  # 가장 좋은 수를 막아 우세가 이만큼 사라지면 까닭이 한 수에 모인 판이다
REAL, MAIN = 0.35, 0.6  # 바꾸면 우세가 이만큼 사라지면 까닭이고, 이만큼이면 큰 까닭이다
NEAR, PLANS, AHEAD = 35, 6, 8  # 비슷하게 좋은 수의 점수 차이, 보는 수의 개수, 적어 두는 수순의 길이


class Kind(StrEnum):
    TEMPO = "상대에게 한 수"
    QUEENS = "퀸 없애기"
    ROOKS = "룩 없애기"
    HEAVY = "퀸과 룩 없애기"
    MINORS = "나이트와 비숍 없애기"
    SPACE = "앞선 폰 물리기"
    MINE = "내 기물을 다른 칸에"  # 좋은 쪽의 기물이 그 자리에 있어서 좋다
    THEIRS = "상대 기물을 다른 칸에"  # 나쁜 쪽의 기물이 그 자리에 있어서 나쁘다


# 웬만한 구도 판에서 이만큼은 줄어든다(연습용 후보의 중앙값). 기물이 줄면 어느 판이나 비겨 가므로, "기물을 바꾸지 않는 게 좋다"는
# 어느 판에나 맞는 말이다. 이보다 뚜렷이 커야 이 판의 까닭이다
USUAL = {
    Kind.TEMPO: 0.4,
    Kind.QUEENS: 0.1,
    Kind.ROOKS: 0.3,
    Kind.HEAVY: 0.7,
    Kind.MINORS: 0.9,
    Kind.SPACE: 0.5,
    Kind.MINE: 0.2,
    Kind.THEIRS: 0.1,
}
TRADES = (Kind.QUEENS, Kind.ROOKS, Kind.HEAVY, Kind.MINORS)
PLACED = (Kind.MINE, Kind.THEIRS)


class Support(Frozen):
    kind: Kind
    square: str = ""  # 기물을 옮겨 본 조건이면 그 기물이 선 칸
    low: float  # 바꾸면 사라지는 우세의 비율. 음수면 오히려 더 좋아진다. 두 엔진의 값 가운데 작은 것
    high: float
    usual: float = 0.0  # 웬만한 판에서 줄어드는 만큼

    @property
    def excess(self) -> float:
        """웬만한 판보다 얼마나 더 줄어드나."""
        return self.low - self.usual

    @property
    def is_real(self) -> bool:
        """작은 까닭. 기물을 통틀어 말하는 조건은 누구나 할 수 있는 말이라 큰 까닭일 때만 친다."""
        return self.is_main or self.kind not in (Kind.HEAVY, Kind.MINORS) and self.low >= max(REAL, self.usual + 0.1)

    @property
    def is_main(self) -> bool:
        return self.low >= max(MAIN, self.usual + 0.25)


class Facts(Frozen):
    position: Position
    leader: chess.Color
    cp: int
    supports: tuple[Support, ...]
    siblings: tuple[str, ...] = ()  # 같은 대국의 다른 장면. 설명만 읽고 이 판을 골라낼 수 있는지 볼 때 쓴다
    lines: tuple[tuple[str, ...], ...]  # 비슷하게 좋은 수마다 이어지는 수순. 첫째가 가장 좋다


class Skip(StrEnum):
    UNEVEN = "기물 수가 다르거나 주고받는 중"
    SIZE = "우세가 너무 작거나 큼"
    WINS = "기물을 얻는 수순이 있음"
    SOLE = "까닭이 한 수에 모임"


def study(engine: Engine, position: Position, strict: bool = True) -> Facts | Skip:
    """strict가 아니면 거르지 않고 재기만 한다."""
    board = chess.Board(position.fen)
    if strict and not is_even(board):
        return Skip.UNEVEN
    found = engine.choices(board, NODES * 2, PLANS)
    leader = board.turn if found[0][1] > 0 else not board.turn
    cp = abs(found[0][1])
    if strict and cp not in LEAD:
        return Skip.SIZE
    near = [(move, line) for move, score, line in found if found[0][1] - score <= NEAR]
    if strict and not _is_level(board, leader):
        return Skip.UNEVEN
    if strict and _wins(board, near[0][1], leader):
        return Skip.WINS
    scale = _Scale(engine, leader, cp)
    if strict and board.turn == leader and len(near) == 1 and scale.share(scale.barred(board, found[0][0])) >= SOLE:
        return Skip.SOLE
    return Facts(
        position=position,
        leader=leader,
        cp=cp,
        supports=tuple(_supports(scale, board, found[0][0])),
        lines=tuple(tuple(m.uci() for m in line[:AHEAD]) for _, line in near),
    )


def is_even(board: chess.Board) -> bool:
    """룩, 퀸, 가벼운 기물의 수가 같고, 폰은 하나까지만 다르고, 체크가 아니다."""
    count = {side: [len(board.pieces(k, side)) for k in range(1, 6)] for side in chess.COLORS}
    mine, other = count[chess.WHITE], count[chess.BLACK]
    even = abs(mine[0] - other[0]) <= 1 and mine[3:] == other[3:] and mine[1] + mine[2] == other[1] + other[2]
    return even and mine[1] + mine[2] + mine[3] >= 3 and not board.is_check()


def _is_level(board: chess.Board, leader: chess.Color) -> bool:
    """좋은 쪽이 폰을 더 가졌으면 그것이 까닭이라 구도 판이 아니다."""
    return points(board, leader) <= points(board, not leader)


def _wins(board: chess.Board, line: list[chess.Move], leader: chess.Color) -> bool:
    if board.turn == leader:
        return harvest(board, line) is not None
    view = board.copy(stack=False)
    for move in line[:1]:
        view.push(move)
    return harvest(view, line[1:]) is not None or points(view, leader) != points(board, leader)


class _Scale:
    def __init__(self, engine: Engine, leader: chess.Color, cp: int) -> None:
        self._engine, self._leader, self.cp = engine, leader, cp

    def value(self, board: chess.Board) -> int:
        white = self._engine.white_cp(board, CLOSE)
        return max(-1000, min(1000, white if self._leader else -white))

    def barred(self, board: chess.Board, move: chess.Move) -> int:
        white = self._engine.white_cp(board, CLOSE, move)
        return white if self._leader else -white

    def share(self, value: float) -> float:
        return round((self.cp - value) / self.cp, 2)

    @property
    def leader(self) -> chess.Color:
        return self._leader


def _support(kind: Kind, share: float, square: str = "") -> Support:
    return Support(kind=kind, square=square, low=share, high=share)


def _supports(scale: _Scale, board: chess.Board, best: chess.Move) -> Iterator[Support]:
    leader, idle = scale.leader, board.copy(stack=False)
    if board.turn != leader:
        idle.push(best)
    if not idle.is_check():
        idle.push(chess.Move.null())
        yield _support(Kind.TEMPO, scale.share(scale.value(chess.Board(idle.fen()))))
    for kind, gone in (
        (Kind.QUEENS, (chess.QUEEN,)),
        (Kind.ROOKS, (chess.ROOK,)),
        (Kind.HEAVY, (chess.QUEEN, chess.ROOK)),
        (Kind.MINORS, (chess.KNIGHT, chess.BISHOP)),
    ):
        if all(board.pieces(k, side) for k in gone for side in chess.COLORS):
            less = _clean({s: p for s, p in board.piece_map().items() if p.piece_type not in gone}, board)
            if less is not None:
                yield _support(kind, scale.share(scale.value(less)))
    back = _pulled_back(board, leader)
    if back is not None:
        yield _support(Kind.SPACE, scale.share(scale.value(back)))
    for square, piece in board.piece_map().items():
        if piece.piece_type in (chess.PAWN, chess.KING):
            continue
        values = [scale.value(b) for b in _elsewhere(board, square)]
        if values:
            # 내 기물은 웬만한 데로 옮겨도 나빠져야 그 자리가 까닭이고, 상대 기물은 가장 나은 데로 옮겨 본다
            mine = piece.color == leader
            share = scale.share(median(values) if mine else min(values))
            yield _support(Kind.MINE if mine else Kind.THEIRS, share, chess.square_name(square))


def _clean(pieces: dict[chess.Square, chess.Piece], board: chess.Board) -> chess.Board | None:
    view = board.copy(stack=False)
    view.set_piece_map(pieces)
    view.castling_rights, view.ep_square = view.clean_castling_rights(), None
    return view if view.is_valid() and any(view.legal_moves) else None


def _pulled_back(board: chess.Board, leader: chess.Color) -> chess.Board | None:
    """좋은 쪽이 넷째 줄 너머로 민 폰을 모두 한 칸씩 물린다."""
    pieces, step = board.piece_map(), -8 if leader else 8
    ranks = range(7)  # 뒤에 있는 폰부터 물려야 자리가 빈다
    for rank in ranks:
        for square in board.pieces(chess.PAWN, leader):
            depth = chess.square_rank(square) if leader else 7 - chess.square_rank(square)
            if depth == rank and depth >= 3 and square + step not in pieces:
                pieces[square + step] = pieces.pop(square)
    return _clean(pieces, board) if pieces != board.piece_map() else None


def _elsewhere(board: chess.Board, square: chess.Square) -> Iterator[chess.Board]:
    """그 기물을 갈 수 있는 다른 빈칸에 놓은 판들. 바로 잡히는 칸은 뺀다."""
    piece = board.piece_at(square)
    assert piece is not None
    for to in board.attacks(square):
        if board.piece_at(to):
            continue
        pieces = {s: p for s, p in board.piece_map().items() if s != square} | {to: piece}
        view = _clean(pieces, board)
        if view is not None and view.is_check() == board.is_check() and not _hangs(view, to):
            yield view


def _hangs(board: chess.Board, square: chess.Square) -> bool:
    piece = board.piece_at(square)
    assert piece is not None
    hunters = [VALUE[k] for s in board.attackers(not piece.color, square) if (k := board.piece_type_at(s))]
    return bool(hunters) and (min(hunters) < VALUE[piece.piece_type] or not board.attackers(piece.color, square))


def merge(first: Facts, second: Facts) -> Facts | None:
    """두 엔진이 같은 쪽을 좋게 보고, 이 판만의 큰 까닭을 하나라도 같이 찾았을 때만 남긴다."""
    if first.leader != second.leader:
        return None
    other = {(s.kind, s.square): s for s in second.supports}
    # 상대 기물을 옮겨 주는 것은 한 수를 거저 주는 것이기도 하다. 한 수의 값보다 커야 그 기물의 자리가 까닭이다
    tempo = min((s.low for f in (first, second) for s in f.supports if s.kind is Kind.TEMPO), default=0.0)
    usual = USUAL | {Kind.THEIRS: max(USUAL[Kind.THEIRS], tempo)}
    both = tuple(
        Support(kind=s.kind, square=s.square, low=min(s.low, o.low), high=max(s.high, o.high), usual=usual[s.kind])
        for s in first.supports
        if (o := other.get((s.kind, s.square)))
    )
    if not any(s.is_main and s.kind is not Kind.MINE for s in both):
        return None
    if any(s.kind is Kind.TEMPO and s.high > URGENT for s in both):
        return None
    lines = (*first.lines, *(line for line in second.lines if line not in first.lines))
    turn = chess.Board(first.position.fen).turn
    if all(len(line) < (1 if turn == first.leader else 2) for line in lines):
        return None  # 좋은 쪽이 앞으로 무엇을 둘지 알 수 없다
    return first.model_copy(update={"cp": (first.cp + second.cp) // 2, "supports": both, "lines": lines})
