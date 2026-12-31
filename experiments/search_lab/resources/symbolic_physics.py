"""판 위의 물리: 어느 칸을 누가 누르고 누가 지키며, 그래서 상대가 무엇을 잃는가.

모두 python-chess의 비트보드로만 센다. 점수를 추측하지 않고, 센 것만 돌려준다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import chess

VALUE = (0, 1, 3, 3, 5, 9, 100)  # 종류 번호로 찾는 기물 점수. 킹은 잡히지 않는다
SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


def squares(mask: int) -> tuple[chess.Square, ...]:
    return tuple(chess.scan_forward(mask))


def names(found: Iterable[chess.Square]) -> list[str]:
    return [chess.square_name(s) for s in found]


def material(board: chess.Board, color: chess.Color) -> int:
    own = board.occupied_co[color]
    return (
        chess.popcount(board.pawns & own)
        + 3 * chess.popcount((board.knights | board.bishops) & own)
        + 5 * chess.popcount(board.rooks & own)
        + 9 * chess.popcount(board.queens & own)
    )


def lead(board: chess.Board, color: chess.Color) -> int:
    return material(board, color) - material(board, not color)


def forward_rank(square: chess.Square, color: chess.Color) -> int:
    """color가 볼 때 몇 번째 줄인가(0~7)."""
    rank = chess.square_rank(square)
    return rank if color else 7 - rank


# --- 교환 계산 ----------------------------------------------------------------------


def exchange_gain(board: chess.Board, square: chess.Square, by: chess.Color) -> int:
    """by가 square의 기물을 먼저 잡고 서로 가장 싼 기물로 되잡을 때 by가 버는 점수. 손해면 0이다."""
    victim = board.piece_type_at(square)
    if victim is None or board.color_at(square) == by:
        return 0
    occupied, side = board.occupied, by
    gains = [VALUE[victim]]
    hunters = _free_attackers(board, square, by, occupied)
    if not hunters:
        return 0
    while True:
        kind, bit = _cheapest(board, hunters)
        occupied ^= bit
        side = not side
        hunters = _free_attackers(board, square, side, occupied)
        if not hunters:
            break
        gains.append(VALUE[kind] - gains[-1])
        if kind == chess.KING:  # 지켜진 칸으로는 킹이 잡으러 갈 수 없다
            gains.pop()
            gains.pop()
            break
    if not gains:
        return 0
    for i in range(len(gains) - 2, -1, -1):
        gains[i] = -max(-gains[i], gains[i + 1])
    return max(0, gains[0])


def _free_attackers(board: chess.Board, square: chess.Square, color: chess.Color, occupied: int) -> int:
    found = board.attackers_mask(color, square, occupied) & occupied
    return found & ~_stuck(board, square, color, found)


def _stuck(board: chess.Board, square: chess.Square, color: chess.Color, among: int) -> int:
    """킹 앞에 묶여 square로 갈 수 없는 기물."""
    king, stuck = board.king(color), 0
    if king is None:
        return 0
    risky = among & (chess.BB_RANK_ATTACKS[king][0] | chess.BB_FILE_ATTACKS[king][0] | chess.BB_DIAG_ATTACKS[king][0])
    for s in chess.scan_forward(risky):
        if not board.pin_mask(color, s) & chess.BB_SQUARES[square]:
            stuck |= chess.BB_SQUARES[s]
    return stuck


def _cheapest(board: chess.Board, among: int) -> tuple[int, int]:
    for kind, mask in enumerate(
        (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings), 1
    ):
        if found := among & mask:
            return kind, found & -found
    raise ValueError("공격자가 없음")


def lands_safely(board: chess.Board, start: chess.Square, end: chess.Square) -> bool:
    """start의 기물이 end로 가서 손해 없이 서 있을 수 있는가(그 자리에서 잡는 이득은 더한다)."""
    piece = board.piece_at(start)
    if piece is None:
        return False
    won = VALUE[board.piece_type_at(end) or 0]
    view = board.copy(stack=False)
    view.remove_piece_at(start)
    view.set_piece_at(end, piece)
    return exchange_gain(view, end, not piece.color) <= won


# --- 타깃 압박 ----------------------------------------------------------------------


@dataclass(frozen=True)
class TargetPressure:
    """한 칸에 겹친 화력. 공격하는 쪽은 by다."""

    square: chess.Square
    by: chess.Color
    attackers: tuple[chess.Square, ...]  # 바로 닿는 기물 모두
    defenders: tuple[chess.Square, ...]
    xray: tuple[chess.Square, ...]  # 막혀 있지만 같은 줄에 선 비숍·룩·퀸
    battery: tuple[chess.Square, ...]  # xray 가운데 앞의 자기편과 겹쳐, 이어서 닿는 기물
    stuck: tuple[chess.Square, ...]  # 핀에 묶여 이 칸을 지키지 못하는 수비 기물
    gain: int  # 지금 by가 잡기 시작하면 버는 점수

    @property
    def fire(self) -> int:
        return len(self.attackers) + len(self.battery)

    @property
    def guard(self) -> int:
        return len(self.defenders) - len(self.stuck)

    @property
    def margin(self) -> int:
        return self.fire - self.guard


def target_pressure(board: chess.Board, square: chess.Square, by: chess.Color) -> TargetPressure:
    bit = chess.BB_SQUARES[square]
    attackers = board.attackers_mask(by, square)
    defenders = board.attackers_mask(not by, square) & ~bit
    xray, battery = xray_attackers(board, square, by)
    return TargetPressure(
        square=square,
        by=by,
        attackers=squares(attackers),
        defenders=squares(defenders),
        xray=squares(xray),
        battery=squares(battery),
        stuck=squares(_stuck(board, square, not by, defenders)),
        gain=exchange_gain(board, square, by),
    )


def xray_attackers(board: chess.Board, square: chess.Square, by: chess.Color) -> tuple[int, int]:
    """막힌 채 square를 겨누는 by의 기물과, 그 가운데 앞의 자기편에 이어 닿는 배터리."""
    own = board.occupied_co[by]
    straight = (board.rooks | board.queens) & own
    slant = (board.bishops | board.queens) & own
    lanes = (
        (straight & (chess.BB_RANK_ATTACKS[square][0] | chess.BB_FILE_ATTACKS[square][0]), straight),
        (slant & chess.BB_DIAG_ATTACKS[square][0], slant),
    )
    xray = battery = 0
    for hunters, movers in lanes:
        for s in chess.scan_forward(hunters):
            blockers = chess.between(s, square) & board.occupied
            if not blockers:
                continue
            chain = not blockers & ~movers
            pawns = board.pawns & own & blockers
            if chain or not blockers & (blockers - 1):
                xray |= chess.BB_SQUARES[s]
            if chain or (blockers == pawns and board.attackers_mask(by, square) & pawns):
                battery |= chess.BB_SQUARES[s]
    return xray, battery


def potential_attackers(
    board: chess.Board, square: chess.Square, by: chess.Color, *, safe: bool = True
) -> list[tuple[chess.Square, chess.Move]]:
    """지금은 닿지 않지만 한 수를 두면 square를 공격하는 by의 기물과 그 수."""
    view = board if board.turn == by else _handed(board, by)
    if view is None:
        return []
    already = board.attackers_mask(by, square)
    own, occupied = board.occupied_co[by], board.occupied
    goal = chess.BB_SQUARES[square]
    found: list[tuple[chess.Square, chess.Move]] = []
    lines = {
        chess.KNIGHT: chess.BB_KNIGHT_ATTACKS[square],
        chess.BISHOP: _diagonal(square, occupied),
        chess.ROOK: _straight(square, occupied),
    }
    lines[chess.QUEEN] = lines[chess.BISHOP] | lines[chess.ROOK]
    for s in chess.scan_forward(own & ~already & ~board.pawns & ~board.kings & ~goal):
        kind = board.piece_type_at(s) or 0
        landings = board.attacks_mask(s) & ~own & lines[kind] & ~goal
        for end in chess.scan_forward(landings):
            move = chess.Move(s, end)
            if view.is_legal(move) and (not safe or lands_safely(board, s, end)):
                found.append((s, move))
                break
    return found


def _handed(board: chess.Board, color: chess.Color) -> chess.Board | None:
    if board.is_check():
        return None
    view = board.copy(stack=False)
    view.turn = color
    view.ep_square = None
    return view


def _diagonal(square: chess.Square, occupied: int) -> int:
    return chess.BB_DIAG_ATTACKS[square][chess.BB_DIAG_MASKS[square] & occupied]


def _straight(square: chess.Square, occupied: int) -> int:
    return (
        chess.BB_RANK_ATTACKS[square][chess.BB_RANK_MASKS[square] & occupied]
        | chess.BB_FILE_ATTACKS[square][chess.BB_FILE_MASKS[square] & occupied]
    )


@dataclass(frozen=True)
class Overload:
    """한 기물이 두 곳을 지키느라 하나를 버려야 하는 경우."""

    defender: chess.Square
    duties: tuple[chess.Square, ...]


def overloaded(board: chess.Board, by: chess.Color) -> list[Overload]:
    """혼자 지키는, 공격받는 자리가 둘 이상인 상대 기물."""
    duties: dict[chess.Square, list[chess.Square]] = {}
    for s in chess.scan_forward(board.occupied_co[not by] & ~board.kings):
        if not board.attackers_mask(by, s):
            continue
        guards = squares(board.attackers_mask(not by, s))
        if len(guards) == 1 and exchange_gain(_without(board, guards[0]), s, by) > 0:
            duties.setdefault(guards[0], []).append(s)
    return [Overload(g, tuple(d)) for g, d in duties.items() if len(d) >= 2]


def _without(board: chess.Board, square: chess.Square) -> chess.Board:
    view = board.copy(stack=False)
    view.remove_piece_at(square)
    return view


# --- 킹의 도주로 --------------------------------------------------------------------


@dataclass(frozen=True)
class KingEscapeMap:
    king: chess.Square
    free: tuple[chess.Square, ...]  # 갈 수 있는 칸
    denied: tuple[chess.Square, ...]  # 상대 화력이 막은 칸
    walled: tuple[chess.Square, ...]  # 자기 기물이 막은 칸
    deniers: tuple[chess.Square, ...]  # 막고 있는 상대 기물
    castling: bool  # 캐슬링할 권리가 하나라도 남았는가
    castling_blocked: tuple[chess.Square, ...]  # 캐슬링 길을 겨누는 상대 기물
    shield: tuple[chess.Square, ...]  # 킹 앞 두 줄의 자기 폰


def king_escape_map(board: chess.Board, color: chess.Color) -> KingEscapeMap:
    king = board.king(color)
    if king is None:
        raise ValueError("킹이 없는 판")
    own, bare = board.occupied_co[color], board.occupied ^ chess.BB_SQUARES[king]
    free, denied, walled, deniers = 0, 0, 0, 0
    for s in chess.scan_forward(chess.BB_KING_ATTACKS[king]):
        bit = chess.BB_SQUARES[s]
        if own & bit:
            walled |= bit
        elif hit := board.attackers_mask(not color, s, bare):
            denied, deniers = denied | bit, deniers | hit
        else:
            free |= bit
    rights = board.castling_rights & (chess.BB_RANK_1 if color else chess.BB_RANK_8)
    blocked = 0
    for rook in chess.scan_forward(rights):
        wing = 1 if chess.square_file(rook) > chess.square_file(king) else -1
        for step in (1, 2):
            blocked |= board.attackers_mask(not color, king + wing * step, bare)
    return KingEscapeMap(
        king=king,
        free=squares(free),
        denied=squares(denied),
        walled=squares(walled),
        deniers=squares(deniers),
        castling=bool(rights),
        castling_blocked=squares(blocked) if rights else (),
        shield=squares(shield_mask(king, color) & board.pawns & own),
    )


@lru_cache(maxsize=128)
def shield_mask(king: chess.Square, color: chess.Color) -> int:
    file, rank = chess.square_file(king), chess.square_rank(king)
    mask = 0
    for step in (1, 2):
        ahead = rank + (step if color else -step)
        if 0 <= ahead <= 7:
            for f in range(max(0, file - 1), min(7, file + 1) + 1):
                mask |= chess.BB_SQUARES[chess.square(f, ahead)]
    return mask


@lru_cache(maxsize=128)
def zone_mask(king: chess.Square, color: chess.Color) -> int:
    """킹과 둘레 8칸, 그리고 그 앞 한 줄."""
    ring = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    return ring | shield_mask(king, color)


# --- 바뀐 구역 ----------------------------------------------------------------------


def line_boards(board: chess.Board, moves: Sequence[str]) -> Iterator[tuple[chess.Move, chess.Board]]:
    """수순을 따라간 판. 둔 수와 둔 뒤의 판을 차례로 준다. 매번 새 판이다."""
    now = board.copy(stack=False)
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if not now.is_legal(move):
            return
        now = now.copy(stack=False)
        now.push(move)
        yield move, now


def dirty_squares(before: chess.Board, after: chess.Board, radius: int = 0) -> int:
    """두 판에서 놓인 기물이나 받는 화력이 달라진 칸. radius만큼 둘레로 넓힌다."""
    changed = 0
    for mask in ("pawns", "knights", "bishops", "rooks", "queens", "kings"):
        changed |= getattr(before, mask) ^ getattr(after, mask)
    changed |= before.occupied_co[chess.WHITE] ^ after.occupied_co[chess.WHITE]
    for _ in range(radius):
        for s in chess.scan_forward(changed):
            changed |= chess.BB_KING_ATTACKS[s]
    return changed


# --- 움직이지 않는 약점 -------------------------------------------------------------


@dataclass(frozen=True)
class Weakness:
    """몇 수 안에 고칠 수 없는 약점."""

    kind: str  # isolated, backward, doubled, hole, post, king_hole, open_file, seventh, bad_bishop, passed
    square: chess.Square  # 약점의 칸
    side: chess.Color  # 약점을 가진 쪽
    pressers: tuple[chess.Square, ...]  # 그 약점을 쓰고 있는 상대 기물


def _files_beside(file: int) -> int:
    return (chess.BB_FILES[file - 1] if file else 0) | (chess.BB_FILES[file + 1] if file < 7 else 0)


@lru_cache(maxsize=128)
def ahead_mask(square: chess.Square, color: chess.Color) -> int:
    """color가 볼 때 square보다 앞줄 전체."""
    rank = chess.square_rank(square)
    ranks = range(rank + 1, 8) if color else range(rank)
    return sum(chess.BB_RANKS[r] for r in ranks)


def weaknesses(board: chess.Board, side: chess.Color) -> list[Weakness]:
    """side가 가진 약점. 상대 기물이 실제로 쓰고 있는지도 함께 적는다."""
    by = not side
    own_pawns = board.pawns & board.occupied_co[side]
    their_pawns = board.pawns & board.occupied_co[by]
    found: list[Weakness] = []

    def press(square: chess.Square) -> tuple[chess.Square, ...]:
        mask = board.attackers_mask(by, square) | xray_attackers(board, square, by)[1]
        return squares(mask & ~board.pawns & ~board.kings)

    for s in chess.scan_forward(own_pawns):
        file, lane = chess.square_file(s), chess.BB_FILES[chess.square_file(s)]
        beside = _files_beside(file)
        behind = ahead_mask(s, by) | chess.BB_RANKS[chess.square_rank(s)]
        if not own_pawns & beside:
            found.append(Weakness("isolated", s, side, press(s)))
        elif not own_pawns & beside & behind:
            front = s + (8 if side else -8)
            if board.attackers_mask(by, front) & their_pawns and not their_pawns & lane & ahead_mask(s, side):
                found.append(Weakness("backward", s, side, press(s)))
        if own_pawns & lane & ahead_mask(s, side):
            found.append(Weakness("doubled", s, side, press(s)))
    for s in chess.scan_forward(their_pawns):
        lanes = chess.BB_FILES[chess.square_file(s)] | _files_beside(chess.square_file(s))
        if not own_pawns & lanes & ahead_mask(s, by) and forward_rank(s, by) >= 4:
            found.append(Weakness("passed", s, side, (s,)))
    for s in chess.scan_forward((board.knights | board.bishops) & board.occupied_co[by]):
        if not (3 <= forward_rank(s, by) <= 5 and _is_hole(s, side, own_pawns)):
            continue
        helpers = board.attackers_mask(by, s)
        if helpers & their_pawns:
            found.append(Weakness("hole", s, side, (s,)))
        elif helpers and board.knights & chess.BB_SQUARES[s] and not exchange_gain(board, s, side):
            found.append(Weakness("post", s, side, (s,)))
    king = board.king(side)
    if king is not None:
        for s in chess.scan_forward(shield_mask(king, side) & ~board.occupied):
            hunters = board.attackers_mask(by, s) & ~board.kings
            if _is_hole(s, side, own_pawns) and hunters & (hunters - 1):
                found.append(Weakness("king_hole", s, side, squares(hunters)))
    for s in chess.scan_forward((board.rooks | board.queens) & board.occupied_co[by]):
        rank = forward_rank(s, by)
        if rank == 6:
            found.append(Weakness("seventh", s, side, (s,)))
        lane = chess.BB_FILES[chess.square_file(s)]
        if board.piece_type_at(s) == chess.ROOK and not board.pawns & lane:
            rivals = (board.rooks | board.queens) & board.occupied_co[side] & lane
            if not rivals:
                found.append(Weakness("open_file", s, side, (s,)))
    for s in chess.scan_forward(board.bishops & board.occupied_co[side]):
        shade = chess.BB_LIGHT_SQUARES if chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[s] else chess.BB_DARK_SQUARES
        fixed = [
            p for p in chess.scan_forward(own_pawns & shade)
            if board.occupied & chess.BB_SQUARES[p + (8 if side else -8)]
        ]
        if len(fixed) >= 3 and chess.popcount(board.attacks_mask(s) & ~own_pawns) <= 4:
            found.append(Weakness("bad_bishop", s, side, tuple(fixed)))
    return found


def _is_hole(square: chess.Square, side: chess.Color, own_pawns: int) -> bool:
    """side의 폰이 앞으로도 쫓아낼 수 없는 칸인가."""
    guards = _files_beside(chess.square_file(square)) & ahead_mask(square, not side)
    return not own_pawns & guards


# --- 활동성 -------------------------------------------------------------------------


@dataclass(frozen=True)
class Activity:
    square: chess.Square
    forward: int  # 상대 진영 쪽에서 안전하게 누르는 칸 수
    idle: bool  # 아직 꺼내지 않았거나 앞에서 하는 일이 없음


def activity(board: chess.Board, color: chess.Color) -> list[Activity]:
    """킹과 폰을 뺀 기물이 앞쪽 네 줄에서 안전하게 누르는 칸."""
    own = board.occupied_co[color]
    half = 0
    for r in range(4, 8) if color else range(4):
        half |= chess.BB_RANKS[r]
    enemy = board.occupied_co[not color]
    pawn_hits = _pawn_attacks(board, not color)
    cheap = 0
    for s in chess.scan_forward((board.knights | board.bishops) & enemy):
        cheap |= board.attacks_mask(s)
    found = []
    for s in chess.scan_forward(own & ~board.pawns & ~board.kings):
        reach = board.attacks_mask(s) & half & ~own & ~pawn_hits
        if chess.BB_SQUARES[s] & (board.rooks | board.queens):
            reach &= ~cheap
        count = chess.popcount(reach)
        home = forward_rank(s, color) == 0
        found.append(Activity(s, count, count == 0 and home))
    return found


def _pawn_attacks(board: chess.Board, color: chess.Color) -> int:
    pawns = board.pawns & board.occupied_co[color]
    if color:
        return ((pawns << 7) & ~chess.BB_FILE_H | (pawns << 9) & ~chess.BB_FILE_A) & chess.BB_ALL
    return (pawns >> 7) & ~chess.BB_FILE_A | (pawns >> 9) & ~chess.BB_FILE_H
