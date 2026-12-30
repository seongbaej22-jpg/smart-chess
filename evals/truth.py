"""python-chess만으로 다시 계산한 판의 사실.

채점의 기준이므로 app/의 계산을 가져다 쓰지 않는다. 각 함수는 체스 교과서의 정의를 그대로
옮긴 것이고, 여기 나온 값과 코치의 말이 다르면 코치가 틀린 것으로 본다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import chess

VALUE: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
SIDES: dict[str, chess.Color] = {"white": chess.WHITE, "black": chess.BLACK}


def color_of(side: str) -> chess.Color:
    return SIDES[side]


def side_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def names(squares: Iterable[chess.Square]) -> frozenset[str]:
    return frozenset(chess.square_name(s) for s in squares)


def advance(square: chess.Square, color: chess.Color) -> int:
    """자기 쪽에서 센 랭크(1~8)."""
    rank = chess.square_rank(square)
    return rank + 1 if color == chess.WHITE else 8 - rank


def seen_from(board: chess.Board, color: chess.Color) -> chess.Board:
    """color가 둘 차례라고 가정한 사본. 앙파상은 직전 수에만 유효해 지운다."""
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn = color
        view.ep_square = None
    return view


# --- 폰과 파일 -------------------------------------------------------------------


def open_files(board: chess.Board) -> frozenset[str]:
    return frozenset(
        chess.FILE_NAMES[f] for f in range(8) if not board.pawns & chess.BB_FILES[f]
    )


def half_open_files(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """color의 폰만 없는 파일."""
    own, enemy = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
    return frozenset(
        chess.FILE_NAMES[f]
        for f in range(8)
        if not own & chess.BB_FILES[f] and enemy & chess.BB_FILES[f]
    )


def isolated_pawns(board: chess.Board, color: chess.Color) -> frozenset[str]:
    pawns = board.pieces(chess.PAWN, color)
    files = {chess.square_file(s) for s in pawns}
    return names(
        s for s in pawns if not files & {chess.square_file(s) - 1, chess.square_file(s) + 1}
    )


def doubled_files(board: chess.Board, color: chess.Color) -> frozenset[str]:
    pawns = board.pieces(chess.PAWN, color)
    return frozenset(
        chess.FILE_NAMES[f] for f in range(8) if len(pawns & chess.BB_FILES[f]) > 1
    )


def doubled_pawns(board: chess.Board, color: chess.Color) -> frozenset[str]:
    files = doubled_files(board, color)
    return names(
        s
        for s in board.pieces(chess.PAWN, color)
        if chess.FILE_NAMES[chess.square_file(s)] in files
    )


def _front(square: chess.Square, color: chess.Color, width: int) -> chess.SquareSet:
    """square보다 앞에 있는, 좌우 width 파일까지의 칸."""
    file = chess.square_file(square)
    return chess.SquareSet(
        s
        for s in chess.SQUARES
        if abs(chess.square_file(s) - file) <= width
        and advance(s, color) > advance(square, color)
    )


def passed_pawns(board: chess.Board, color: chess.Color) -> frozenset[str]:
    own, enemy = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
    return names(
        s
        for s in own
        if not _front(s, color, 1) & enemy and not _front(s, color, 0) & own
    )


def backward_pawns(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """옆 폰이 뒤에서 받쳐 줄 수 없고, 앞 칸을 상대 폰이 지키는 폰."""
    own, enemy = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
    step = 8 if color == chess.WHITE else -8
    found = []
    for s in own:
        near = [
            p for p in own if abs(chess.square_file(p) - chess.square_file(s)) == 1
        ]
        if not near or any(advance(p, color) <= advance(s, color) for p in near):
            continue
        if board.attackers(not color, s + step) & enemy:
            found.append(s)
    return names(found)


# --- 기물 수와 활동성 --------------------------------------------------------------


def material(board: chess.Board, color: chess.Color) -> int:
    return sum(
        VALUE[p.piece_type]
        for p in board.piece_map().values()
        if p.color == color and p.piece_type != chess.KING
    )


def material_lead(board: chess.Board) -> int:
    """백이 앞선 만큼(폰 단위)."""
    return material(board, chess.WHITE) - material(board, chess.BLACK)


def legal_move_count(board: chess.Board, color: chess.Color) -> int:
    return seen_from(board, color).legal_moves.count()


def piece_moves(board: chess.Board, square: chess.Square) -> int:
    """그 기물이 둘 차례라고 볼 때 갈 수 있는 합법 칸 수."""
    piece = board.piece_at(square)
    if piece is None:
        return 0
    view = seen_from(board, piece.color)
    return len({m.to_square for m in view.legal_moves if m.from_square == square})


def reachable(board: chess.Board, square: chess.Square) -> frozenset[str]:
    """행마로 닿는 칸 가운데 자기 기물이 없는 칸."""
    color = board.color_at(square)
    if color is None:
        return frozenset()
    return names(s for s in board.attacks(square) if board.color_at(s) != color)


def free_squares(board: chess.Board, square: chess.Square) -> frozenset[str]:
    """그 기물이 갈 수 있는 칸. 자기 차례라고 보고, 핀에 묶였으면 그 줄만 센다."""
    color = board.color_at(square)
    if color is None:
        return frozenset()
    return reachable(board, square) & names(board.pin(color, square))


def longest_reach(board: chess.Board, square: chess.Square, file: str | None = None) -> int:
    """한 방향으로 가장 멀리 갈 수 있는 칸 수. file을 주면 그 파일을 따라 움직일 때만 잰다."""
    targets = (s for s in reachable(board, square) if file in (None, s[0]))
    return max((chess.square_distance(square, chess.parse_square(s)) for s in targets), default=0)


def kind_moves(board: chess.Board, color: chess.Color, kind: chess.PieceType) -> int:
    return sum(piece_moves(board, s) for s in board.pieces(kind, color))


def controlled(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """color의 기물이나 폰이 하나라도 공격하는 칸."""
    return names(s for s in chess.SQUARES if board.is_attacked_by(color, s))


def center_attacks(board: chess.Board, color: chess.Color) -> int:
    """중앙 네 칸을 노리는 횟수의 합."""
    return sum(len(board.attackers(color, s)) for s in CENTER)


def enemy_half_control(board: chess.Board, color: chess.Color) -> int:
    """상대 진영(자기 쪽에서 센 5~8랭크)에서 공격하는 칸 수."""
    return sum(
        1
        for s in chess.SQUARES
        if advance(s, color) >= 5 and board.is_attacked_by(color, s)
    )


def pawn_front(board: chess.Board, color: chess.Color) -> int:
    """c~f 폰이 전진한 칸의 합. 중앙 공간의 크기를 어림한다."""
    return sum(
        advance(s, color) - 2
        for s in board.pieces(chess.PAWN, color)
        if 2 <= chess.square_file(s) <= 5
    )


def undeveloped(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """아직 시작 칸에 있는 나이트와 비숍."""
    start = chess.Board()
    minors = start.pieces(chess.KNIGHT, color) | start.pieces(chess.BISHOP, color)
    return names(s for s in minors if board.piece_at(s) == start.piece_at(s))


# --- 킹 -------------------------------------------------------------------------


def king_square(board: chess.Board, color: chess.Color) -> chess.Square:
    king = board.king(color)
    if king is None:
        raise ValueError("킹이 없는 국면입니다")
    return king


@dataclass(frozen=True)
class FileThreat:
    """킹 근처 파일을 노리는 상대 룩·퀸과 그 사이를 막는 기물."""

    file: str
    attacker: str
    blockers: tuple[str, ...]


def king_files(board: chess.Board, color: chess.Color) -> tuple[FileThreat, ...]:
    """킹의 파일과 양옆 가운데 폰이 없는 파일에서, 킹 쪽을 향한 상대 룩·퀸."""
    king = king_square(board, color)
    found: list[FileThreat] = []
    for file in range(8):
        if abs(file - chess.square_file(king)) > 1 or board.pawns & chess.BB_FILES[file]:
            continue
        goal = chess.square(file, chess.square_rank(king))
        for s in chess.SquareSet(board.occupied_co[not color] & chess.BB_FILES[file]):
            if board.piece_type_at(s) in (chess.ROOK, chess.QUEEN):
                between = chess.SquareSet.between(s, goal) & board.occupied
                found.append(
                    FileThreat(
                        chess.FILE_NAMES[file],
                        chess.square_name(s),
                        tuple(chess.square_name(b) for b in between),
                    )
                )
    return tuple(found)


def king_zone_attackers(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """color의 킹과 그 주변 칸을 공격하는 상대 기물(폰, 킹 제외)."""
    king = king_square(board, color)
    zone = board.attacks(king) | chess.SquareSet([king])
    return names(
        s
        for s in chess.SquareSet(board.occupied_co[not color])
        if board.piece_type_at(s) not in (chess.PAWN, chess.KING) and board.attacks(s) & zone
    )


def missing_shield(board: chess.Board, color: chess.Color) -> int:
    """킹 앞 세 파일 가운데 바로 앞 두 랭크에 자기 폰이 없는 파일 수."""
    king = king_square(board, color)
    pawns = board.pieces(chess.PAWN, color)
    missing = 0
    for file in range(8):
        if abs(file - chess.square_file(king)) <= 1:
            cover = [
                s
                for s in pawns & chess.BB_FILES[file]
                if 1 <= advance(s, color) - advance(king, color) <= 2
            ]
            missing += not cover
    return missing


def castling_state(board: chess.Board, color: chess.Color) -> str:
    """'can'(권리 있음), 'castled'(배치로 추정), 'lost'."""
    if board.has_castling_rights(color):
        return "can"
    king = king_square(board, color)
    file = chess.square_file(king)
    if advance(king, color) != 1:
        return "lost"
    rooks = [
        chess.square_file(s) for s in board.pieces(chess.ROOK, color) if advance(s, color) == 1
    ]
    if file >= 6 and not any(r > file for r in rooks):
        return "castled"
    if file <= 2 and not any(r < file for r in rooks):
        return "castled"
    return "lost"


def back_rank_weak(board: chess.Board, color: chess.Color) -> bool:
    """킹이 맨 뒷줄에 있고 앞의 칸이 모두 자기 기물이나 상대의 공격으로 막혀 있다."""
    king = king_square(board, color)
    if advance(king, color) != 1:
        return False
    escapes = [s for s in board.attacks(king) if advance(s, color) == 2]
    closed = all(
        board.color_at(s) == color or board.is_attacked_by(not color, s) for s in escapes
    )
    heavy = board.pieces(chess.ROOK, not color) | board.pieces(chess.QUEEN, not color)
    return closed and bool(heavy)


# --- 전술 -----------------------------------------------------------------------


def exchange(board: chess.Board, square: chess.Square) -> int:
    """둘 차례인 쪽이 square를 잡기 시작해 서로 최선으로 주고받을 때의 이득. 손해면 0."""
    captures = [m for m in board.legal_moves if m.to_square == square and board.is_capture(m)]
    if not captures:
        return 0
    move = min(captures, key=lambda m: VALUE[board.piece_type_at(m.from_square) or chess.PAWN])
    victim = board.piece_type_at(square) or chess.PAWN
    board.push(move)
    gain = VALUE[victim] - exchange(board, square)
    board.pop()
    return max(0, gain)


def hanging(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """상대가 둘 차례라면 잡아서 이득을 보는 color의 기물."""
    view = seen_from(board, not color)
    if view.is_check() and board.turn == color:
        return frozenset()
    return names(
        s
        for s in chess.SquareSet(board.occupied_co[color])
        if board.piece_type_at(s) != chess.KING and exchange(view, s) > 0
    )


@dataclass(frozen=True)
class PinTruth:
    pinner: str
    pinned: str
    behind: str
    absolute: bool


def pins(board: chess.Board, victim: chess.Color) -> tuple[PinTruth, ...]:
    """victim의 기물이 걸린 핀. 뒤의 기물이 더 비싼 상대 핀도 포함한다."""
    found: list[PinTruth] = []
    for s in chess.SquareSet(board.occupied_co[not victim]):
        kind = board.piece_type_at(s)
        if kind not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        for front in board.attacks(s) & board.occupied_co[victim]:
            if board.piece_type_at(front) == chess.KING:
                continue
            behind = next(_beyond(board, s, front), None)
            if behind is None or board.color_at(behind) != victim:
                continue
            back_value = VALUE[board.piece_type_at(behind) or chess.PAWN]
            front_value = VALUE[board.piece_type_at(front) or chess.PAWN]
            if back_value > front_value:
                found.append(
                    PinTruth(
                        chess.square_name(s),
                        chess.square_name(front),
                        chess.square_name(behind),
                        board.piece_type_at(behind) == chess.KING,
                    )
                )
    return tuple(found)


def _beyond(board: chess.Board, origin: chess.Square, front: chess.Square) -> Iterator[chess.Square]:
    """origin에서 front를 지나 같은 선에서 만나는 기물의 칸."""
    ray = chess.SquareSet.ray(origin, front)
    behind = [
        s
        for s in ray
        if board.piece_at(s) is not None and front in chess.SquareSet.between(origin, s)
    ]
    yield from sorted(behind, key=lambda s: chess.square_distance(front, s))


def fork_squares(board: chess.Board, square: chess.Square) -> frozenset[str]:
    """square의 기물이 함께 노리는, 킹이거나 자기보다 비싸거나 지켜지지 않은 상대 기물."""
    piece = board.piece_at(square)
    if piece is None:
        return frozenset()
    targets = []
    for s in board.attacks(square) & board.occupied_co[not piece.color]:
        kind = board.piece_type_at(s) or chess.PAWN
        if kind == chess.PAWN:
            continue
        loose = not board.is_attacked_by(not piece.color, s)
        if kind == chess.KING or loose or VALUE[kind] > VALUE[piece.piece_type]:
            targets.append(s)
    return names(targets) if len(targets) >= 2 else frozenset()


def trapped(board: chess.Board, square: chess.Square) -> bool:
    """공격받고 있고, 어디로 가도 기물을 잃는다."""
    piece = board.piece_at(square)
    if piece is None or piece.piece_type in (chess.PAWN, chess.KING):
        return False
    view = seen_from(board, piece.color)
    for move in list(view.legal_moves):
        if move.from_square != square:
            continue
        won = VALUE[view.piece_type_at(move.to_square) or chess.PAWN] if view.is_capture(move) else 0
        view.push(move)
        lost = exchange(view, move.to_square)
        view.pop()
        if lost - won <= 0:
            return False
    return True


# --- 기물의 질 -------------------------------------------------------------------


def outposts(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """자기 폰이 받치고, 상대 폰이 쫓아낼 수 없는 4~6랭크의 나이트와 비숍."""
    pawns, enemy = board.pieces(chess.PAWN, color), board.pieces(chess.PAWN, not color)
    found = []
    for s in board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color):
        chasers = [
            p for p in _front(s, color, 1) & enemy if chess.square_file(p) != chess.square_file(s)
        ]
        if 4 <= advance(s, color) <= 6 and board.attackers(color, s) & pawns and not chasers:
            found.append(s)
    return names(found)


def same_color_pawns(board: chess.Board, square: chess.Square) -> frozenset[str]:
    """비숍과 같은 색 칸에 놓인 자기 폰."""
    color = board.color_at(square)
    if color is None:
        return frozenset()
    light = bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[square])
    mask = chess.BB_LIGHT_SQUARES if light else chess.BB_DARK_SQUARES
    return names(board.pieces(chess.PAWN, color) & mask)


def bad_bishops(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """자기 폰의 절반 이상이 같은 색 칸에 있고, 갈 수 있는 칸이 6칸 이하인 비숍."""
    total = len(board.pieces(chess.PAWN, color))
    return names(
        s
        for s in board.pieces(chess.BISHOP, color)
        if total >= 3
        and 2 * len(same_color_pawns(board, s)) >= total
        and len(reachable(board, s)) <= 6
    )


def bishop_pair(board: chess.Board, color: chess.Color) -> bool:
    return (
        len(board.pieces(chess.BISHOP, color)) >= 2 > len(board.pieces(chess.BISHOP, not color))
    )


def rooks_on_open_files(board: chess.Board, color: chess.Color) -> frozenset[str]:
    """자기 폰이 없는 파일에 선 룩."""
    own = board.pieces(chess.PAWN, color)
    return names(
        s
        for s in board.pieces(chess.ROOK, color)
        if not own & chess.BB_FILES[chess.square_file(s)]
    )


def rooks_on_seventh(board: chess.Board, color: chess.Color) -> frozenset[str]:
    return names(s for s in board.pieces(chess.ROOK, color) if advance(s, color) == 7)


# --- 색 뒤집기 -------------------------------------------------------------------


def flip_square(square: str) -> str:
    return f"{square[0]}{9 - int(square[1])}"


def flip_uci(uci: str) -> str:
    return flip_square(uci[:2]) + flip_square(uci[2:4]) + uci[4:]


def flip_fen(fen: str) -> str:
    """기물의 색과 위치, 차례, 캐슬링, 앙파상을 모두 뒤집는다."""
    placement, turn, castling, ep, *clocks = fen.split()
    rows = "/".join(row.swapcase() for row in reversed(placement.split("/")))
    rights = "".join(sorted(castling.swapcase())) if castling != "-" else "-"
    target = flip_square(ep) if ep != "-" else "-"
    return " ".join([rows, "b" if turn == "w" else "w", rights, target, *clocks])
