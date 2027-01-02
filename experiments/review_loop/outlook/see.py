"""판에서 바로 셀 수 있는 사실과, 그래서 상대가 못 하거나 잃는 것.

"어느 칸을 지킨다"에서 멈추지 않는다. 그 사실 때문에 누가 무엇을 못 하는지가 판에서 확인될 때만 사실로 삼는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange
from app.analyzer.position_factors import is_passed
from app.coach.korean import josa
from experiments.review_loop.evidence import skip
from experiments.review_loop.words import piece


class About(Enum):
    """무엇에 대한 사실인가. 어느 까닭을 뒷받침할지 정할 때 쓴다."""

    ROOM = auto()  # 기물이 갈 칸
    KING = auto()
    POST = auto()
    TIED = auto()  # 지키느라 묶인 기물
    PASSER = auto()
    WEAK = auto()  # 지켜 줄 폰이 없는 폰
    FILE = auto()
    HELD = auto()  # 밀지 못하는 폰


@dataclass(frozen=True)
class Fact:
    about: About
    squares: frozenset[chess.Square]  # 말에 나오는 기물과 칸
    text: str  # '…해서 …해요'로 끝나는 한 문장
    weight: float  # 클수록 먼저 말한다
    who: chess.Square | None = None  # 갈 곳이 적다는 말의 주인공
    prey: chess.Square | None = None  # 좋은 쪽이 노리는 칸


def names(squares: list[chess.Square]) -> str:
    """'d6', 'd6과 f6'. 셋부터는 쉼표로 잇는다."""
    found = [chess.square_name(s) for s in squares]
    return found[0] if len(found) == 1 else f"{', '.join(found[:-2] + [josa(found[-2], '과/와')])} {found[-1]}"


def side_name(side: chess.Color) -> str:
    return "백" if side == chess.WHITE else "흑"


def _value(board: chess.Board, square: chess.Square) -> int:
    return PIECE_VALUES[board.piece_type_at(square) or chess.PAWN]


def _pieces(board: chess.Board, side: chess.Color) -> chess.SquareSet:
    return chess.SquareSet(board.occupied_co[side] & ~board.pawns & ~board.kings)


def chasers(board: chess.Board, square: chess.Square, side: chess.Color) -> chess.SquareSet:
    """side의 폰 가운데 앞으로 나아가면 그 칸을 공격할 수 있는 것."""
    file, rank, found = (chess.square_file(square), chess.square_rank(square), chess.SquareSet())
    for pawn in board.pieces(chess.PAWN, side):
        ahead = chess.square_rank(pawn) < rank if side == chess.WHITE else chess.square_rank(pawn) > rank
        if abs(chess.square_file(pawn) - file) == 1 and ahead:
            found.add(pawn)
    return found


def room(board: chess.Board, good: chess.Color) -> list[Fact]:
    """좋은 쪽 폰이 지켜서 나쁜 쪽 기물이 못 가는 칸. 갈 곳이 적은 기물부터."""
    found = []
    for square in _pieces(board, not good):
        kind, out = board.piece_type_at(square), sorted(exits(board, square))
        if kind == chess.QUEEN:
            continue
        shut: dict[chess.Square, list[chess.Square]] = {}
        for spot in board.attacks(square) - chess.SquareSet(board.occupied):
            for pawn in board.attackers(good, spot) & board.pawns:
                shut.setdefault(pawn, []).append(spot)
        if not shut or len(out) > 5 or board.is_pinned(not good, square):
            continue
        pawns = sorted(shut, key=lambda s: (-len(shut[s]), s))[:2]
        spots = sorted({s for p in pawns for s in shut[p]})
        guard = josa(" ".join([names(pawns), "폰"]), "이/가")
        takes = any(board.piece_at(s) is not None for s in out)
        where = "그리로 못 가요" if takes or len(out) > 3 else f"그리로 못 가고, 갈 곳이 {names(out)}뿐이에요" if out else "그리로 못 가고, 달리 갈 곳도 없어요"
        text = f"{side_name(good)}의 {guard} {josa(names(spots), '을/를')} 지켜서 {josa(piece(board, square), '은/는')} {where}"
        found.append(
            Fact(
                About.ROOM,
                frozenset([square, *pawns, *spots]),
                text,
                3.0 - 0.6 * len(out) + 0.3 * len(spots) + (0.3 if kind == chess.KNIGHT else -0.5 if kind == chess.ROOK else 0),
                square,
            )
        )
    return found


def exits(board: chess.Board, square: chess.Square) -> set[chess.Square]:
    """그 기물이 가도 잃지 않는 칸. 여럿이 겨누는 칸은 끝까지 주고받아 본다."""
    side = board.color_at(square)
    assert side is not None
    now = board.copy(stack=False)
    now.turn, now.ep_square = side, None
    found = set()
    for move in now.generate_legal_moves(from_mask=chess.BB_SQUARES[square]):
        gain = PIECE_VALUES[board.piece_type_at(move.to_square) or chess.PAWN] if board.piece_at(move.to_square) else 0
        then = now.copy(stack=False)
        then.push(move)
        if best_exchange(then, move.to_square) - gain < 80:
            found.add(move.to_square)
    return found


def cramped(board: chess.Board, good: chess.Color) -> bool:
    """나쁜 쪽의 룩, 비숍, 나이트가 안전하게 갈 칸이 좋은 쪽보다 적은가."""
    kinds = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
    count = [sum(len(exits(board, s)) for s in chess.SquareSet(board.occupied_co[c]) if board.piece_type_at(s) in kinds) for c in (good, not good)]
    return count[1] < count[0]


def driven(board: chess.Board, good: chess.Color) -> list[Fact]:
    """좋은 쪽 기물이 겨눠서, 가면 잃는 칸뿐인 나쁜 쪽 기물."""
    found = []
    for square in _pieces(board, not good):
        out = sorted(exits(board, square))
        shut = [s for s in board.attacks(square) if board.piece_at(s) is None and s not in out]
        if len(out) > 2 or len(shut) < 2 or board.is_pinned(not good, square) or any(board.piece_at(s) is not None for s in out):
            continue
        who: dict[chess.Square, list[chess.Square]] = {}
        for spot in shut:
            for by in board.attackers(good, spot) - chess.SquareSet(board.kings):
                who.setdefault(by, []).append(spot)
        if not who:
            continue
        top = max(who, key=lambda s: (len(who[s]), -_value(board, s)))
        if len(who[top]) < 2 or board.piece_type_at(top) == chess.PAWN:
            continue
        where = f"안전하게 갈 곳이 {names(out)}뿐이에요" if out else "안전하게 갈 곳이 없어요"
        text = f"{side_name(good)}의 {josa(piece(board, top), '이/가')} {josa(names(sorted(who[top])[:3]), '을/를')} 겨눠서 {josa(piece(board, square), '은/는')} 그리로 못 가고, {where}"
        found.append(Fact(About.ROOM, frozenset([square, top, *who[top][:3]]), text, 2.2 - 0.4 * len(out), square))
    return found


def sealed(board: chess.Board, good: chess.Color) -> list[Fact]:
    """제 폰에 막힌 비숍의 마지막 출구까지 좋은 쪽이 지키는 경우."""
    found = []
    for square in board.pieces(chess.BISHOP, not good):
        walls = sorted(board.attacks(square) & board.pieces(chess.PAWN, not good))
        shut = [s for s in board.attacks(square) if board.piece_at(s) is None and board.attackers(good, s) - chess.SquareSet(board.kings)]
        if not walls or not shut or exits(board, square) or board.is_pinned(not good, square):
            continue
        door = max(shut, key=lambda s: len(board.attackers(good, s)))
        by = sorted(board.attackers(good, door) - chess.SquareSet(board.kings), key=lambda s: _value(board, s))[:2]
        who = f"{josa(piece(board, by[0]), '과/와')} {piece(board, by[1])}" if len(by) > 1 else piece(board, by[0])
        text = f"{side_name(good)}의 {josa(who, '이/가')} {josa(names([door]), '을/를')} 지키고 {names(walls[:2])} 폰도 길을 막아서, {josa(piece(board, square), '은/는')} 나갈 곳이 없어요"
        found.append(Fact(About.ROOM, frozenset([square, door, *by]), text, 2.7, square))
    return found


def boxed(board: chess.Board, good: chess.Color) -> list[Fact]:
    """제 기물에 막혀 아직 나오지 못한 룩."""
    found = []
    for square in board.pieces(chess.ROOK, not good):
        walls = sorted(board.attacks(square) & board.occupied_co[not good] & ~board.kings)
        out = [s for s in board.attacks(square) if board.color_at(s) is not (not good)]
        if len(walls) < 2 or len(out) > 1 or any(board.piece_type_at(s) == chess.ROOK for s in walls):
            continue
        blocks = f"{josa(piece(board, walls[0]), '과/와')} {piece(board, walls[1])}"
        where = f"갈 곳이 {names(out)}뿐이에요" if out else "아직 나올 길이 없어요"
        text = f"{side_name(not good)}의 {piece(board, square)}은 자기 {josa(blocks, '으로/로')} 길이 막혀 {where}".replace(
            f"자기 {josa(blocks, '으로/로')}", f"자기 {blocks}에"
        )
        found.append(Fact(About.ROOM, frozenset([square, *walls]), text, 1.2 - 0.2 * len(out), square))
    return found


def caged(board: chess.Board, good: chess.Color) -> list[Fact]:
    """제 폰에 막혀 갈 곳이 거의 없는 비숍."""
    found = []
    for square in board.pieces(chess.BISHOP, not good):
        walls = sorted(board.attacks(square) & board.pieces(chess.PAWN, not good))
        out = sorted(exits(board, square))
        if len(walls) < 2 or len(out) > 1:
            continue
        where = f"갈 곳이 {names(out)}뿐이에요" if out else "나갈 길이 없어요"
        text = f"{side_name(not good)}의 {piece(board, square)}은 자기 {names(walls)} 폰에 막혀 {where}"
        found.append(Fact(About.ROOM, frozenset([square, *walls, *out]), text, 1.2 - 0.2 * len(out), square))
    return found


def posts(board: chess.Board, good: chess.Color) -> list[Fact]:
    """폰이 지켜 주고 쫓아낼 상대 폰이 없는 나이트나 비숍."""
    found = []
    for square in _pieces(board, good):
        rank = chess.square_rank(square) if good else 7 - chess.square_rank(square)
        kind = board.piece_type_at(square)
        if kind != chess.KNIGHT or rank not in (3, 4, 5) or chasers(board, square, not good):
            continue
        if not board.attackers(good, square) & board.pawns:
            continue
        hits = sorted((s for s in board.attacks(square) & board.occupied_co[not good] & ~board.kings), key=lambda s: -_value(board, s))
        shut = sorted(
            s
            for s in board.attacks(square)
            if board.piece_at(s) is None and any(board.piece_type_at(a) not in (chess.PAWN, chess.KING) for a in board.attackers(not good, s))
        )
        tail, used = "", []
        if hits:
            used = hits[:1]
            tail = f"{side_name(not good)}은 이 나이트가 노리는 {josa(piece(board, hits[0]), '을/를')} 계속 지켜야 해요"
        elif shut:
            used = shut[:2]
            tail = f"{side_name(not good)} 기물이 {josa(names(used), '으로/로')} 못 들어와요"
        else:
            continue
        text = f"{side_name(good)}의 {josa(piece(board, square), '은/는')} 전초기지에 있어서 {side_name(not good)}이 폰으로 쫓아낼 수 없어요. 그래서 {tail}"
        found.append(Fact(About.POST, frozenset([square, *used]), text, 2.4 + 0.3 * (rank - 3)))
    return found


def king(board: chess.Board, good: chess.Color) -> list[Fact]:
    """나쁜 쪽 킹 옆에서 킹만 지키는 칸과 그 칸을 겨누는 기물."""
    home = board.king(not good)
    assert home is not None
    found = []
    for spot in chess.SquareSet(chess.BB_KING_ATTACKS[home]):
        by = sorted(board.attackers(good, spot) - chess.SquareSet(board.kings), key=lambda s: _value(board, s))
        guards = [s for s in board.attackers(not good, spot) if s != home]
        if not by or guards or board.color_at(spot) == good:
            continue
        who = by[-2:] if len(by) > 1 else by
        aim = " ".join([josa(piece(board, who[0]), "과/와"), piece(board, who[1])]) if len(who) > 1 else piece(board, who[0])
        if len(by) > 1:
            text = f"{josa(names([spot]), '은/는')} {piece(board, home)}만 지키는데 {side_name(good)}의 {josa(aim, '이/가')} 함께 겨눠서, {josa(piece(board, who[0]), '이/가')} 들어가도 킹이 못 잡아요"
        else:
            if board.color_at(spot) is None:
                continue
            text = f"{side_name(good)}의 {josa(aim, '이/가')} {josa(piece(board, spot), '을/를')} 노리는데 지키는 기물이 {piece(board, home)}뿐이라, 기물 하나가 더 노리면 {josa(piece(board, spot), '을/를')} 잃어요"
        found.append(
            Fact(
                About.KING,
                frozenset([home, spot, *who]),
                text,
                1.2 + 0.9 * (len(by) > 1) + 0.3 * any(board.piece_type_at(s) == chess.QUEEN for s in by),
                prey=spot,
            )
        )
    idle = skip(board) if board.turn == good else board
    if home in (chess.E1, chess.E8, chess.D1, chess.D8) and idle is not None and len(board.pieces(chess.QUEEN, good)) > 0:
        file = chess.BB_FILES[chess.square_file(home)]
        mine = [s for s in (board.pieces(chess.ROOK, good) | board.pieces(chess.QUEEN, good)) & chess.SquareSet(file)]
        if mine and not board.pieces(chess.PAWN, not good) & chess.SquareSet(file):
            text = f"{josa(piece(board, home), '이/가')} 아직 가운데 있는데 {side_name(good)}의 {josa(piece(board, mine[0]), '이/가')} {chess.FILE_NAMES[chess.square_file(home)]}파일에서 마주 봐서 편히 못 움직여요"
            found.append(Fact(About.KING, frozenset([home, mine[0]]), text, 2.6))
    return found


def tied(board: chess.Board, good: chess.Color) -> list[Fact]:
    """한 기물만 지키고 있어서, 그 기물이 떠나면 잃는 것."""
    found = []
    idle = board if board.turn == good else skip(board)
    if idle is None:
        return []
    for prey in chess.SquareSet(board.occupied_co[not good] & ~board.kings):
        by, guards = board.attackers(good, prey), board.attackers(not good, prey)
        if not by or len(guards) != 1 or best_exchange(idle, prey) > 0:
            continue
        guard = next(iter(guards))
        if board.piece_type_at(guard) in (chess.PAWN, chess.KING):
            continue
        then = idle.copy(stack=False)
        then.remove_piece_at(guard)
        if not then.is_valid() or best_exchange(then, prey) < 80:
            continue
        hit = min(by, key=lambda s: _value(board, s))
        text = f"{side_name(good)}의 {josa(piece(board, hit), '이/가')} {josa(piece(board, prey), '을/를')} 노리는데 지키는 기물이 {piece(board, guard)} 하나라서, {josa(piece(board, guard), '이/가')} 떠나면 {josa(piece(board, prey), '을/를')} 잃어요"
        found.append(Fact(About.TIED, frozenset([prey, guard, hit]), text, 1.8 + _value(board, guard) / 1000 + _value(board, prey) / 1500, prey=prey))
    return found


def pawns(board: chess.Board, good: chess.Color) -> list[Fact]:
    """좋은 쪽의 통과한 폰과 나쁜 쪽의 고립된 폰."""
    found = []
    for square in board.pieces(chess.PAWN, good):
        rank = chess.square_rank(square) if good else 7 - chess.square_rank(square)
        if rank < 3 or not is_passed(board, square, good):
            continue
        front = square + (8 if good else -8)
        stop = piece(board, front) if board.color_at(front) is (not good) else None
        text = f"{side_name(good)}의 {josa(piece(board, square), '은/는')} 통과한 폰이라 {side_name(not good)}은 폰으로 막을 수 없어요. 그래서 "
        text += (
            f"{josa(stop, '은/는')} 그 앞을 떠나지 못해요" if stop else f"{side_name(not good)}은 기물 하나로 {josa(names([front]), '을/를')} 막아 두어야 해요"
        )
        found.append(Fact(About.PASSER, frozenset([square]), text, 1.2 + 0.5 * (rank - 3)))
    for square in board.pieces(chess.PAWN, not good):
        file = chess.square_file(square)
        near = [f for f in (file - 1, file + 1) if 0 <= f < 8]
        if any(board.pieces(chess.PAWN, not good) & chess.SquareSet(chess.BB_FILES[f]) for f in near):
            continue
        by, guards = (board.attackers(good, square), sorted(board.attackers(not good, square) - chess.SquareSet(board.kings)))
        if not by or not guards:
            continue
        text = f"{side_name(not good)}의 {josa(piece(board, square), '은/는')} 고립된 폰이라 폰으로 못 지키고, {josa(piece(board, guards[0]), '이/가')} 지키느라 묶여요"
        found.append(Fact(About.WEAK, frozenset([square, guards[0]]), text, 2.0))
    return found


def files(board: chess.Board, good: chess.Color) -> list[Fact]:
    """좋은 쪽 룩이 잡은 열린 파일과, 상대 기물이 들어오지 못하는 까닭."""
    found = []
    for rook in board.pieces(chess.ROOK, good):
        file = chess.square_file(rook)
        line = chess.SquareSet(chess.BB_FILES[file])
        if line & board.pawns or line & (board.pieces(chess.ROOK, not good) | board.pieces(chess.QUEEN, not good)):
            continue
        deep = [s for s in board.attacks(rook) & line if (chess.square_rank(s) if good else 7 - chess.square_rank(s)) >= 6 and not board.attackers(not good, s)]
        if deep:
            text = f"{side_name(good)}의 {josa(piece(board, rook), '이/가')} 열린 {chess.FILE_NAMES[file]}파일로 {names(deep[:1])}까지 들어갈 수 있고, {side_name(not good)}은 그 칸을 지키는 기물이 없어요"
            found.append(Fact(About.FILE, frozenset([rook, deep[0]]), text, 2.1))
    return found


def held(board: chess.Board, good: chess.Color) -> list[Fact]:
    """나쁜 쪽이 밀고 싶어도 밀면 잃는 가운데 폰."""
    found = []
    idle = board if board.turn != good else skip(board)
    if idle is None:
        return []
    for square in board.pieces(chess.PAWN, not good):
        spot = square + (8 if not good else -8)
        if chess.square_file(square) not in (1, 2, 3, 4, 5, 6) or board.piece_at(spot) is not None:
            continue
        move = chess.Move(square, spot)
        by = sorted(board.attackers(good, spot) - chess.SquareSet(board.kings), key=lambda s: _value(board, s))
        if not by or move not in idle.legal_moves or chess.square_rank(spot) in (0, 7):
            continue
        then = idle.copy(stack=False)
        then.push(move)
        if best_exchange(then, spot) < 80:
            continue
        who = " ".join([josa(piece(board, by[0]), "과/와"), piece(board, by[1])]) if len(by) > 1 else piece(board, by[0])
        text = f"{side_name(good)}의 {josa(who, '이/가')} {josa(names([spot]), '을/를')} 지켜서, {side_name(not good)}이 {josa(piece(board, square), '을/를')} {josa(names([spot]), '으로/로')} 밀면 그 폰을 잃어요"
        found.append(
            Fact(
                About.HELD,
                frozenset([square, spot, *by[:2]]),
                text,
                1.9 if chess.square_file(square) in (3, 4) else 1.5 if chess.square_file(square) in (2, 5) else 1.0,
            )
        )
    return found


def castle(board: chess.Board, good: chess.Color) -> list[Fact]:
    """지나갈 칸이 공격받아 캐슬링을 못 하는 킹."""
    home = board.king(not good)
    if home is None or not board.has_castling_rights(not good):
        return []
    for near, far, ok in ((1, 2, board.has_kingside_castling_rights(not good)), (-1, -2, board.has_queenside_castling_rights(not good))):
        if not ok:
            continue
        for spot in (home + near, home + far):
            by = sorted(board.attackers(good, spot), key=lambda s: _value(board, s))
            if by:
                side = "킹 쪽" if near > 0 else "퀸 쪽"
                text = f"{side_name(good)}의 {josa(piece(board, by[0]), '이/가')} {josa(names([spot]), '을/를')} 겨눠서 {piece(board, home)}은 {side}으로 캐슬링하지 못해요"
                return [Fact(About.KING, frozenset([home, spot, by[0]]), text, 2.5 if near > 0 else 1.4)]
    return []


def shared(board: chess.Board, good: chess.Color) -> list[Fact]:
    """여럿이 지키지만 하나라도 떠나면 잃는 것."""
    found = []
    idle = board if board.turn == good else skip(board)
    if idle is None:
        return []
    for prey in chess.SquareSet(board.occupied_co[not good] & ~board.kings):
        by, guards = board.attackers(good, prey), board.attackers(not good, prey)
        if len(by) < 2 or len(guards) < 2 or best_exchange(idle, prey) > 0:
            continue
        stuck = []
        for guard in guards - chess.SquareSet(board.kings | board.pawns):
            then = idle.copy(stack=False)
            then.remove_piece_at(guard)
            if then.is_valid() and best_exchange(then, prey) >= 80:
                stuck.append(guard)
        if not stuck:
            continue
        guard = max(stuck, key=lambda s: _value(board, s))
        hits = sorted(by, key=lambda s: _value(board, s))[:2]
        who = f"{josa(piece(board, hits[0]), '과/와')} {piece(board, hits[1])}"
        text = f"{side_name(good)}의 {josa(who, '이/가')} {josa(piece(board, prey), '을/를')} 함께 노려서, {josa(piece(board, guard), '이/가')} 떠나면 {josa(piece(board, prey), '을/를')} 잃어요"
        found.append(Fact(About.TIED, frozenset([prey, guard, *hits]), text, 2.0 + _value(board, guard) / 1000 + _value(board, prey) / 1500, prey=prey))
    return found


def pinned(board: chess.Board, good: chess.Color) -> list[Fact]:
    """움직이면 킹이 공격받아 그 자리에 묶인 기물."""
    home, found = board.king(not good), []
    for square in _pieces(board, not good):
        if home is None or not board.is_pinned(not good, square):
            continue
        by = [s for s in board.pin(not good, square) & board.occupied_co[good] & board.attackers_mask(good, square)]
        if not by or any(s in board.attacks(square) and _value(board, s) <= _value(board, square) for s in by):
            continue
        text = f"{side_name(good)}의 {josa(piece(board, by[0]), '이/가')} {piece(board, square)} 뒤의 킹까지 겨눠서, {josa(piece(board, square), '은/는')} 그 줄을 떠나지 못해요"
        found.append(Fact(About.TIED, frozenset([square, by[0], home]), text, 2.5))
    return found


def facts(board: chess.Board, good: chess.Color) -> list[Fact]:
    every = [f for look in (room, sealed, driven, boxed, caged, posts, king, castle, tied, shared, pinned, pawns, held, files) for f in look(board, good)]
    return sorted(every, key=lambda f: -f.weight)
