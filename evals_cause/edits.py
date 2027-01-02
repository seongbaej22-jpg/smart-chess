"""국면에서 '원인일 수 있는 것'을 하나씩 뽑고, 그것만 평범하게 바꾼 판을 만든다.

원인 후보(Feature)마다 바꾼 판을 여러 개 만든다. 룩을 d8로 옮길 때와 f8로 옮길 때 값이 크게 달라질 수 있으므로,
여러 방법이 한목소리를 낼 때만 믿기 위해서다. 바꾼 판은 새 전술을 만들지 않는 것만 남긴다.

- piece: 나이트·비숍·룩·퀸을 평범한 칸으로 옮긴다
- king: 불리한 쪽 킹에게 캐슬링 권리를 돌려주거나 캐슬링한 자리에 놓는다. 둘 다 안 되면 더 안전한 칸으로 옮긴다
- pawn: 약하거나 앞서 나간 폰을 옆이나 뒤로 옮긴다
- file: 유리한 쪽 룩이나 퀸이 선 열린 줄에 폰을 하나씩 세워 닫는다
- material: 양쪽이 더 가진 기물과 폰을 빼서 기물 수를 똑같이 맞춘다
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import chess

VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
MAX_EDITS = 4
KINDS = ("piece", "king", "pawn", "file", "material")
CLOSED = ((2, 5), (1, 6), (2, 6), (1, 5))  # 줄을 닫을 때 백 폰과 흑 폰을 세우는 가로줄(0부터)
_ORDINARY = {chess.KNIGHT: 5, chess.BISHOP: 6, chess.ROOK: 6, chess.QUEEN: 10}  # 평범한 자리에서 움직일 칸 수


@dataclass(frozen=True)
class Edit:
    """판을 바꾸는 방법 하나. 다른 후보의 방법과 이어서 쓸 수 있도록 손댄 칸만 적는다."""

    label: str
    put: tuple[tuple[chess.Square, chess.Piece | None], ...] = ()
    rights: chess.Bitboard = 0  # 돌려주는 캐슬링 권리
    needs: tuple[chess.Square, ...] = ()  # 손대지는 않지만 그대로 있어야 뜻이 있는 칸

    def apply(self, board: chess.Board) -> chess.Board:
        view = board.copy(stack=False)
        for square, piece in self.put:
            view.set_piece_at(square, piece) if piece else view.remove_piece_at(square)
        view.castling_rights |= self.rights
        view.castling_rights = view.clean_castling_rights()
        view.ep_square = None
        return view

    @property
    def touched(self) -> frozenset[chess.Square]:
        return frozenset((*(square for square, _ in self.put), *self.needs))


@dataclass(frozen=True)
class Feature:
    kind: str
    squares: tuple[chess.Square, ...]  # 후보가 가리키는 기물이 선 칸
    side: chess.Color  # 그 기물의 편
    edits: tuple[Edit, ...]
    file: int | None = None

    @property
    def id(self) -> str:
        if self.kind == "material":
            return self.kind
        return f"{self.kind}:{chess.FILE_NAMES[self.file] if self.file is not None else chess.square_name(self.squares[0])}"


def features(board: chess.Board, leader: chess.Color) -> list[Feature]:
    found = [
        *_pieces(board),
        *_king(board, not leader),
        *_pawns(board),
        *open_files(board, leader),
        *_material(board, leader),
    ]
    return [f for f in found if f.edits]


# --- 바꾼 판이 믿을 만한가 ------------------------------------------------------------


def is_fair(before: chess.Board, after: chess.Board, moved: Iterable[chess.Square]) -> bool:
    """규칙에 맞고, 새로 잡힐 위험에 놓인 기물이 없고, 옮긴 기물이 새로 무엇을 노리지 않는 판."""
    return after.is_check() == before.is_check() and is_calm(before, after, moved)


def is_calm(
    before: chess.Board, after: chess.Board, moved: Iterable[chess.Square], target: chess.Square | None = None
) -> bool:
    """is_fair와 같되 체크가 풀리는 것은 허락하고, 전술이 노리던 target이 드러나는 것은 위험으로 세지 않는다."""
    if not after.is_valid():
        return False
    stayed = chess.SquareSet(before.occupied & after.occupied)
    if any(s != target and is_loose(after, s) and not is_loose(before, s) for s in stayed):
        return False
    for square in moved:
        piece = after.piece_at(square)
        if piece is None:
            continue
        hunters = [_worth(after, s) for s in after.attackers(not piece.color, square)]
        worth = VALUE[piece.piece_type]
        guarded = bool(after.attackers(piece.color, square))
        if hunters and (min(hunters) < worth or not guarded):
            return False
        for prey in after.attacks(square) & after.occupied_co[not piece.color]:
            loose = not after.attackers(not piece.color, prey)
            if _worth(after, prey) > worth or loose:
                return False
    return True


def is_loose(board: chess.Board, square: chess.Square) -> bool:
    """더 싼 기물이 노리거나, 지키는 기물보다 노리는 기물이 많다."""
    side = board.color_at(square)
    if side is None or board.piece_type_at(square) == chess.KING:
        return False
    hunters = board.attackers(not side, square)
    if not hunters:
        return False
    cheapest = min(_worth(board, s) for s in hunters)
    return cheapest < _worth(board, square) or len(hunters) > len(board.attackers(side, square))


def _worth(board: chess.Board, square: chess.Square) -> int:
    kind = board.piece_type_at(square)
    return VALUE[kind] if kind is not None else 0


def _rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color else 7 - rank


def _spread(options: Sequence[Edit]) -> tuple[Edit, ...]:
    """고르게 떨어진 MAX_EDITS개. 늘 같은 순서로 고른다."""
    if len(options) <= MAX_EDITS:
        return tuple(options)
    step = (len(options) - 1) / (MAX_EDITS - 1)
    return tuple(options[round(i * step)] for i in range(MAX_EDITS))


# --- 후보 ----------------------------------------------------------------------


def _pieces(board: chess.Board) -> Iterator[Feature]:
    for square, piece in sorted(board.piece_map().items()):
        if piece.piece_type not in OFFICERS:
            continue
        options = []
        for to in chess.SQUARES:
            if board.piece_at(to) or _rank(to, piece.color) > 2:
                continue
            if piece.piece_type == chess.BISHOP and _is_light(to) != _is_light(square):
                continue
            edit = Edit(f"{chess.square_name(square)}→{chess.square_name(to)}", ((square, None), (to, piece)))
            after = edit.apply(board)
            if is_fair(board, after, (to,)):
                reach = len(after.attacks(to) & ~after.occupied_co[piece.color])
                options.append((reach, to, edit))
        # 갇힌 구석도, 유난히 좋은 자리도 아닌 칸. 움직일 칸 수가 그 기물의 보통 값에 가까운 순서로 고른다
        options.sort(key=lambda o: (abs(o[0] - _ORDINARY[piece.piece_type]), o[1]))
        plain = [edit for reach, _, edit in options if 2 * reach >= _ORDINARY[piece.piece_type]]
        yield Feature("piece", (square,), piece.color, tuple(plain[:MAX_EDITS]))


def _is_light(square: chess.Square) -> bool:
    return bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[square])


def _king(board: chess.Board, side: chess.Color) -> Iterator[Feature]:
    king = board.king(side)
    assert king is not None
    home = chess.E1 if side else chess.E8
    corner = {True: chess.H1 if side else chess.H8, False: chess.A1 if side else chess.A8}
    rook, options = chess.Piece(chess.ROOK, side), []
    if king == home:
        starts = [s for s in corner.values() if board.piece_at(s) == rook]
        lost = sum(chess.BB_SQUARES[s] for s in starts) & ~board.castling_rights
        if lost:
            options.append(Edit("캐슬링 권리", (), lost, (king, *starts)))
        for short, start in corner.items():
            # 공격받는 룩까지 함께 옮기면 킹이 아니라 룩을 구한 값이 섞인다
            if start not in starts or board.attackers(not side, start):
                continue
            to, lands = (king + 2, king + 1) if short else (king - 2, king - 1)
            if any(board.piece_at(s) for s in chess.SquareSet.between(king, start)):
                continue
            castled = Edit(
                "캐슬링한 자리",
                ((king, None), (start, None), (to, chess.Piece(chess.KING, side)), (lands, rook)),
            )
            if _king_is_safe(board, castled.apply(board), to):
                options.append(castled)
    if options:
        yield Feature("king", (king,), side, tuple(options))
        return
    refuges = []
    for to in chess.SQUARES:
        if board.piece_at(to) or _rank(to, side) > 1 or chess.square_distance(to, king) < 2:
            continue
        edit = Edit(f"킹→{chess.square_name(to)}", ((king, None), (to, chess.Piece(chess.KING, side))))
        after = edit.apply(board)
        if _king_is_safe(board, after, to):
            refuges.append((-_shelter(after, to, side), to, edit))
    refuges.sort(key=lambda o: o[:2])
    yield Feature("king", (king,), side, tuple(edit for _, _, edit in refuges[:MAX_EDITS]))


def _king_is_safe(before: chess.Board, after: chess.Board, king: chess.Square) -> bool:
    side = after.color_at(king)
    return after.is_valid() and after.is_check() == before.is_check() and not after.attackers(not side, king)


def _shelter(board: chess.Board, king: chess.Square, side: chess.Color) -> int:
    """킹 바로 앞을 막은 자기 폰의 수에서, 킹 둘레를 겨누는 상대 기물의 수를 뺀 값."""
    ring = chess.SquareSet(chess.BB_KING_ATTACKS[king])
    pawns = sum(board.piece_at(s) == chess.Piece(chess.PAWN, side) for s in ring)
    hunters = {s for spot in ring for s in board.attackers(not side, spot)}
    return pawns - len(hunters)


def _pawns(board: chess.Board) -> Iterator[Feature]:
    for square in chess.scan_forward(board.pawns):
        side = bool(board.color_at(square))
        if not _is_notable(board, square, side):
            continue
        pawn, file, rank = chess.Piece(chess.PAWN, side), chess.square_file(square), chess.square_rank(square)
        back = -1 if side else 1
        options = []
        for df, dr in ((-1, 0), (1, 0), (0, back), (-1, back), (1, back), (0, 2 * back)):
            if not (0 <= file + df <= 7 and 1 <= rank + dr <= 6):
                continue
            to = chess.square(file + df, rank + dr)
            if board.piece_at(to):
                continue
            edit = Edit(f"{chess.square_name(square)}→{chess.square_name(to)}", ((square, None), (to, pawn)))
            if is_fair(board, edit.apply(board), (to,)):
                options.append(edit)
        yield Feature("pawn", (square,), side, tuple(options[:MAX_EDITS]))


def _is_notable(board: chess.Board, pawn: chess.Square, side: chess.Color) -> bool:
    """통과했거나, 지켜 줄 폰이 없거나, 겹쳤거나, 공격받는 폰."""
    own, theirs = board.pieces(chess.PAWN, side), board.pieces(chess.PAWN, not side)
    file = chess.square_file(pawn)
    near = [s for s in own if abs(chess.square_file(s) - file) == 1]
    ahead = [s for s in theirs if abs(chess.square_file(s) - file) <= 1 and _rank(s, side) > _rank(pawn, side)]
    supported = any(_rank(s, side) <= _rank(pawn, side) for s in near)
    doubled = any(chess.square_file(s) == file for s in own if s != pawn)
    return not ahead or not supported or doubled or bool(board.attackers(not side, pawn))


def open_files(
    board: chess.Board, leader: chess.Color, closed: Sequence[tuple[int, int]] = CLOSED
) -> Iterator[Feature]:
    for file, lane in enumerate(chess.BB_FILES):
        heavy = [s for s in chess.scan_forward((board.rooks | board.queens) & lane & board.occupied_co[leader])]
        if not heavy or board.pawns & lane:
            continue
        options = []
        for low, high in closed:
            white, black = chess.square(file, low), chess.square(file, high)
            if board.piece_at(white) or board.piece_at(black):
                continue
            edit = Edit(
                f"{chess.square_name(white)}·{chess.square_name(black)} 폰",
                ((white, chess.Piece(chess.PAWN, True)), (black, chess.Piece(chess.PAWN, False))),
            )
            after = edit.apply(board)
            quiet = not any(after.attacks(s) & after.occupied_co[not after.color_at(s)] for s in (white, black))
            if quiet and is_fair(board, after, (white, black)):
                options.append(edit)
        yield Feature("file", tuple(heavy), leader, tuple(options[:MAX_EDITS]), file)


def _material(board: chess.Board, leader: chess.Color) -> Iterator[Feature]:
    extra = {
        kind: len(board.pieces(kind, leader)) - len(board.pieces(kind, not leader))
        for kind in (chess.PAWN, *OFFICERS)
    }
    if sum(VALUE[kind] * count for kind, count in extra.items()) < 1:
        return
    spare = [(list(board.pieces(kind, leader if n > 0 else not leader)), abs(n)) for kind, n in extra.items() if n]
    options, seen = [], set()
    for turn in range(24):  # 어느 기물을 빼느냐에 따라 값이 달라지므로 돌아가며 고른다
        gone = sorted(spots[(turn + i * len(spots) // n) % len(spots)] for spots, n in spare for i in range(n))
        if tuple(gone) in seen:
            continue
        seen.add(tuple(gone))
        edit = Edit("·".join(map(chess.square_name, gone)) + " 뺌", tuple((square, None) for square in gone))
        if is_fair(board, edit.apply(board), ()):
            options.append(edit)
    yield Feature("material", (), leader, _spread(options))
