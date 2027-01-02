"""판에서 참인지 거짓인지 바로 가려지는 작은 사실들.

체스 용어는 모두 이 사실의 조합으로 푼다(terms.py). 목록에 없는 말도 모델이 이 사실들로 풀어 적으면 같은 방법으로 확인한다.
사실마다 참일 때의 말과 거짓일 때의 말이 함께 있다. 그래서 용어가 맞으면 왜 맞는지, 틀리면 어디가 다른지가 저절로 나온다.

주인공은 칸 하나와 편 하나다. 기물이 있으면 그 기물의 편에서 보고, 빈칸이면 그 칸을 쓰려는 편에서 본다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, find_pins
from app.analyzer.position_factors import FactorKind, is_passed, position_factors, same_color_pawns, shield_gaps
from app.coach.korean import josa
from experiments.review_loop.evidence import skip
from experiments.review_loop.outlook.see import chasers, exits, names, side_name
from experiments.review_loop.outlook.weak import rank_of
from experiments.review_loop.words import piece

_SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


@dataclass(frozen=True)
class View:
    """판 위의 주인공."""

    board: chess.Board
    square: chess.Square
    side: chess.Color

    @property
    def kind(self) -> chess.PieceType | None:
        return self.board.piece_type_at(self.square) if self.board.color_at(self.square) == self.side else None

    @property
    def cell(self) -> str:
        return chess.square_name(self.square)

    @property
    def rank(self) -> int:
        return rank_of(self.square, self.side)

    @property
    def file(self) -> chess.SquareSet:
        return chess.SquareSet(chess.BB_FILES[chess.square_file(self.square)])

    @property
    def lane(self) -> str:
        return f"{chess.FILE_NAMES[chess.square_file(self.square)]}파일"

    @property
    def front(self) -> chess.Square | None:
        spot = self.square + (8 if self.side else -8)
        return spot if 0 <= spot < 64 else None

    def mine(self, *kinds: chess.PieceType) -> chess.SquareSet:
        return chess.SquareSet(self.board.occupied_co[self.side] & _mask(self.board, kinds))

    def theirs(self, *kinds: chess.PieceType) -> chess.SquareSet:
        return chess.SquareSet(self.board.occupied_co[not self.side] & _mask(self.board, kinds))

    def name(self, square: chess.Square) -> str:
        return piece(self.board, square)

    def near_pawns(self, side: chess.Color | None = None) -> list[chess.Square]:
        file = chess.square_file(self.square)
        return [p for p in self.board.pieces(chess.PAWN, self.side if side is None else side) if abs(chess.square_file(p) - file) == 1]


def _mask(board: chess.Board, kinds: tuple[chess.PieceType, ...]) -> int:
    found = 0
    for kind in kinds or chess.PIECE_TYPES:
        found |= int(board.pieces(kind, True)) | int(board.pieces(kind, False))
    return found


@dataclass(frozen=True)
class Fact:
    about: str  # 모델에게 알려 주는 뜻
    holds: Callable[[View], bool]
    yes: Callable[[View], str]  # 참일 때의 말. '…요'로 끝난다. 말할 것이 없으면 빈 글
    no: Callable[[View], str]  # 거짓일 때의 말


def _is(*kinds: chess.PieceType) -> Callable[[View], bool]:
    return lambda v: v.kind in kinds


def _not_kind(what: str) -> Callable[[View], str]:
    return lambda v: f"{v.cell}에는 {side_name(v.side)}의 {josa(what, '이/가')} 없어요" if v.kind is None else f"{v.cell}에 있는 것은 {josa(v.name(v.square).split()[-1], '이에요/예요')}"


def _quiet(v: View) -> str:
    return ""


def _foe(v: View) -> str:
    return side_name(not v.side)


def _me(v: View) -> str:
    return side_name(v.side)


def hunters(board: chess.Board, square: chess.Square, side: chess.Color) -> chess.SquareSet:
    """지금이나 앞으로 나아가서 그 칸을 공격할 수 있는 side의 폰. 길이 상대 폰에 막힌 폰은 못 간다."""
    found = chess.SquareSet()
    foe = board.pieces(chess.PAWN, not side)
    for pawn in chasers(board, square, side):
        step = 8 if side == chess.WHITE else -8
        spot, goal = pawn, chess.square(chess.square_file(pawn), chess.square_rank(square)) - step
        while spot != goal and spot + step not in foe:
            spot += step
        if spot == goal:
            found.add(pawn)
    return found


# --- 폰과 칸 ---------------------------------------------------------------------


def _backing(v: View) -> list[chess.Square]:
    return [s for s in v.board.attackers(v.side, v.square) if v.board.piece_type_at(s) == chess.PAWN]


def _chased(v: View) -> str:
    rams = sorted(hunters(v.board, v.square, not v.side), key=lambda p: abs(chess.square_rank(p) - chess.square_rank(v.square)))
    goal = chess.square(chess.square_file(rams[0]), chess.square_rank(v.square)) + (8 if v.side else -8)
    if goal == rams[0]:
        return f"{_foe(v)}의 {josa(v.name(rams[0]), '이/가')} 이미 그 칸을 지켜요"
    return f"{_foe(v)}이 {josa(v.name(rams[0]), '을/를')} {josa(chess.square_name(goal), '으로/로')} 밀어 쫓아낼 수 있어요"


def _no_near(v: View) -> bool:
    return not v.near_pawns()


def _behind_all(v: View) -> bool:
    near = v.near_pawns()
    return bool(near) and all(rank_of(p, v.side) > v.rank for p in near)


def _helper(v: View) -> str:
    near = v.near_pawns()
    if not near:
        return f"옆 파일에 {_me(v)} 폰이 아예 없어요"
    level = [p for p in near if rank_of(p, v.side) <= v.rank]
    return f"옆의 {josa(v.name(level[0]), '이/가')} 나란히 있거나 뒤에 있어서 지켜 줄 수 있어요"


def _front_held(v: View) -> bool:
    return v.front is not None and bool(v.board.attackers(not v.side, v.front) & v.board.pawns)


def _same(v: View) -> list[chess.Square]:
    return [p for p in v.mine(chess.PAWN) & v.file if p != v.square]


def _stopper(v: View) -> str:
    ahead = [p for p in v.theirs(chess.PAWN) if abs(chess.square_file(p) - chess.square_file(v.square)) <= 1 and rank_of(p, v.side) > v.rank]
    own = [p for p in _same(v) if rank_of(p, v.side) > v.rank]
    return f"앞길을 {_foe(v)}의 {josa(v.name(ahead[0]), '이/가')} 막거나 지켜요" if ahead else f"앞을 {_me(v)}의 {josa(v.name(own[0]), '이/가')} 막고 있어요" if own else "앞길이 막혀 있어요"


def _blocker(v: View) -> chess.Square | None:
    return v.front if v.front is not None and v.board.color_at(v.front) == (not v.side) and v.board.piece_type_at(v.front) != chess.PAWN else None


def _pair(v: View) -> list[chess.Square]:
    """행잉 폰의 짝. 옆 파일에 하나뿐이고, 둘의 바깥쪽 옆 파일에는 제 폰이 없다."""
    near = v.near_pawns()
    if len(near) != 1 or _same(v):
        return []
    other = View(v.board, near[0], v.side)
    return near if other.near_pawns() == [v.square] and not _same(other) and abs(other.rank - v.rank) <= 1 else []


def _chain(v: View) -> list[chess.Square]:
    """이 폰이 지켜 주는 앞쪽 제 폰."""
    return [s for s in v.board.attacks(v.square) if v.board.piece_at(s) == chess.Piece(chess.PAWN, v.side)] if v.kind == chess.PAWN else []


def _passed_mates(v: View) -> list[chess.Square]:
    return [p for p in v.near_pawns() if is_passed(v.board, p, v.side) and abs(rank_of(p, v.side) - v.rank) <= 1]


# --- 줄 --------------------------------------------------------------------------


def _mates(v: View) -> list[chess.Square]:
    """같은 줄에서 사이에 아무것도 없이 이어 선 제 기물. 퀸은 룩과도 비숍과도 짝이 된다."""
    kind, found = v.kind, []
    if kind not in _SLIDERS:
        return []
    for other in v.mine(*_SLIDERS):
        straight = chess.square_file(other) == chess.square_file(v.square)
        slant = chess.square_distance(other, v.square) == abs(chess.square_file(other) - chess.square_file(v.square)) == abs(chess.square_rank(other) - chess.square_rank(v.square))
        if other == v.square or not (straight or slant) or chess.SquareSet(chess.between(v.square, other)) & chess.SquareSet(v.board.occupied):
            continue
        need = (chess.ROOK, chess.QUEEN) if straight else (chess.BISHOP, chess.QUEEN)
        if kind in need and v.board.piece_type_at(other) in need:
            found.append(other)
    return found


def _aim(v: View) -> list[chess.Square]:
    """배터리가 겨누는 상대 기물이나 상대 킹 둘레의 칸."""
    king, found = v.board.king(not v.side), []
    ring = chess.SquareSet(chess.BB_KING_ATTACKS[king]) if king is not None else chess.SquareSet()
    for mate in _mates(v):
        head, tail = (v.square, mate) if rank_of(v.square, v.side) > rank_of(mate, v.side) else (mate, v.square)
        for spot in v.board.attacks(head) & chess.SquareSet(chess.ray(head, tail)):
            if spot != tail and (v.board.color_at(spot) == (not v.side) or spot in ring):
                found.append(spot)
    return sorted(found, key=lambda s: -PIECE_VALUES[v.board.piece_type_at(s) or chess.PAWN] if v.board.piece_at(s) else 0)


def _pin(v: View, held: bool) -> tuple[chess.Square, chess.Square] | None:
    """held면 v가 묶인 기물, 아니면 v가 묶고 있는 기물. (앞 기물, 뒤 기물)."""
    for pin in find_pins(v.board):
        front, back = chess.parse_square(pin.pinned.square), chess.parse_square(pin.behind.square)
        if held and front == v.square:
            return front, back
        if not held and chess.parse_square(pin.pinner.square) == v.square:
            return front, back
    return None


def _hits_foe(v: View) -> list[chess.Square]:
    return sorted(v.board.attacks(v.square) & v.theirs(), key=lambda s: -PIECE_VALUES[v.board.piece_type_at(s) or chess.PAWN])


def _shade(square: chess.Square) -> chess.SquareSet:
    return chess.SquareSet(chess.BB_LIGHT_SQUARES if chess.BB_LIGHT_SQUARES >> square & 1 else chess.BB_DARK_SQUARES)


# --- 수비와 킹 ---------------------------------------------------------------------


def _factor(v: View, kind: FactorKind) -> bool:
    return any(f.kind is kind and f.pieces and f.pieces[0].square == v.cell for f in position_factors(v.board))


def _charges(v: View) -> list[chess.Square]:
    """이 기물이 혼자 지키는, 공격받는 제 기물."""
    return [s for s in v.board.attacks(v.square) & v.mine() if v.board.piece_type_at(s) != chess.KING and v.board.attackers(not v.side, s) and list(v.board.attackers(v.side, s)) == [v.square]]


def _loose(v: View) -> bool:
    return v.kind not in (None, chess.KING) and not v.board.attackers(v.side, v.square)


def _loses(v: View) -> bool:
    board = v.board if v.board.turn != v.side else skip(v.board)
    return v.kind not in (None, chess.KING) and board is not None and best_exchange(board, v.square) >= 80


def _few(v: View) -> bool:
    return v.kind not in (None, chess.PAWN, chess.KING) and len(exits(v.board, v.square)) <= 2


def _roads(v: View) -> str:
    out = sorted(exits(v.board, v.square))
    return f"안전하게 갈 수 있는 칸이 {names(out)}뿐이에요" if out else "안전하게 갈 수 있는 칸이 없어요"


def _bare(v: View) -> list[int]:
    """킹과 그 옆에서 제 폰이 하나도 없는 파일."""
    file, pawns = chess.square_file(v.square), v.mine(chess.PAWN)
    return [f for f in range(max(0, file - 1), min(7, file + 1) + 1) if not pawns & chess.SquareSet(chess.BB_FILES[f])]


def _files(files: list[int]) -> str:
    return ", ".join(chess.FILE_NAMES[f] for f in files) + "파일"


def _air(v: View) -> bool:
    """첫 줄의 킹이 위로 나갈 칸이 없나."""
    return v.rank == 0 and not any(rank_of(s, v.side) == 1 and v.board.color_at(s) != v.side and not v.board.attackers(not v.side, s) for s in v.board.attacks(v.square))


FACTS: dict[str, Fact] = {
    # 무엇인가
    "pawn": Fact("폰이다", _is(chess.PAWN), _quiet, _not_kind("폰")),
    "knight": Fact("나이트다", _is(chess.KNIGHT), _quiet, _not_kind("나이트")),
    "bishop": Fact("비숍이다", _is(chess.BISHOP), _quiet, _not_kind("비숍")),
    "rook": Fact("룩이다", _is(chess.ROOK), _quiet, _not_kind("룩")),
    "minor": Fact("나이트나 비숍이다", _is(chess.KNIGHT, chess.BISHOP), _quiet, _not_kind("나이트나 비숍")),
    "heavy": Fact("룩이나 퀸이다", _is(chess.ROOK, chess.QUEEN), _quiet, _not_kind("룩이나 퀸")),
    "king": Fact("킹이다", _is(chess.KING), _quiet, _not_kind("킹")),
    "piece": Fact("폰과 킹이 아닌 기물이다", _is(chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN), _quiet, _not_kind("기물")),
    # 폰과 칸
    "foe_half": Fact("상대 진영 쪽 칸이다(자기가 볼 때 넷째 줄부터 여섯째 줄)", lambda v: v.rank in (3, 4, 5), _quiet, lambda v: f"{josa(v.cell, '은/는')} {_me(v)} 기물이 서도 힘을 쓰기 어려운 자리예요"),
    "pawn_backed": Fact("제 폰이 그 칸을 지킨다", lambda v: bool(_backing(v)), lambda v: f"{josa(v.name(_backing(v)[0]), '이/가')} 받쳐 줘요", lambda v: f"받쳐 주는 {_me(v)} 폰이 없어요"),
    "unchased": Fact("상대 폰이 지금도 앞으로도 그 칸을 공격할 수 없다", lambda v: not hunters(v.board, v.square, not v.side), lambda v: f"{_foe(v)}이 폰으로 쫓아낼 수 없어요", _chased),
    "no_pawn_beside": Fact("옆 파일에 제 폰이 하나도 없다", _no_near, lambda v: "옆 파일에 지켜 줄 폰이 없어요", lambda v: f"옆 파일에 {_me(v)}의 {josa(v.name(v.near_pawns()[0]), '이/가')} 있어요"),
    "pawns_beside_ahead": Fact("옆 파일의 제 폰이 모두 앞서 나가 있다", _behind_all, lambda v: "옆 폰들이 앞서 나가서 지켜 줄 폰이 없어요", _helper),
    "front_held_by_pawn": Fact("바로 앞칸을 상대 폰이 지킨다", _front_held, lambda v: f"앞칸 {josa(chess.square_name(v.front or 0), '을/를')} {_foe(v)} 폰이 지켜요", lambda v: f"앞칸을 지키는 {_foe(v)} 폰이 없어요"),
    "doubled": Fact("같은 파일에 제 폰이 또 있다", lambda v: bool(_same(v)), lambda v: f"{v.lane}에 {_me(v)}의 {josa(v.name(_same(v)[0]), '이/가')} 하나 더 있어요", lambda v: f"{v.lane}에 {_me(v)} 폰은 이것뿐이에요"),
    "not_doubled": Fact("같은 파일에 제 폰이 또 없다", lambda v: not _same(v), _quiet, lambda v: f"{v.lane}에 {_me(v)} 폰이 하나 더 있어서, 그보다는 겹친 폰이에요"),
    "passed": Fact("앞과 옆 파일에서 막거나 지키는 상대 폰이 없다", lambda v: is_passed(v.board, v.square, v.side), lambda v: f"앞을 막거나 지키는 {_foe(v)} 폰이 없어요", _stopper),
    "passed_beside": Fact("바로 옆 파일에도 통과한 제 폰이 나란히 있다", lambda v: bool(_passed_mates(v)), lambda v: f"옆의 {v.name(_passed_mates(v)[0])}도 통과한 폰이라 서로 지켜 줘요", lambda v: "옆 파일에 나란히 가는 통과한 폰이 없어요"),
    "blocked_by_piece": Fact("바로 앞칸을 상대 기물(폰이 아닌)이 막고 있다", lambda v: _blocker(v) is not None, lambda v: f"{_foe(v)}의 {josa(v.name(_blocker(v) or 0), '이/가')} 바로 앞을 막아요", lambda v: f"바로 앞을 막은 {_foe(v)} 기물이 없어요"),
    "blocks_passer": Fact("상대의 통과한 폰 바로 앞에 서 있다", lambda v: v.front is not None and v.board.piece_at(v.front) == chess.Piece(chess.PAWN, not v.side) and is_passed(v.board, v.front, not v.side), lambda v: f"{_foe(v)}의 통과한 {josa(v.name(v.front or 0), '을/를')} 바로 앞에서 막아요", lambda v: f"바로 앞에 {_foe(v)}의 통과한 폰이 없어요"),
    "center_file": Fact("d파일이나 e파일에 있다", lambda v: chess.square_file(v.square) in (3, 4), _quiet, lambda v: "가운데 파일의 폰이 아니에요"),
    "d_file": Fact("d파일에 있다", lambda v: chess.square_file(v.square) == 3, _quiet, lambda v: "d파일의 폰이 아니에요"),
    "hanging_pair": Fact("넷째 줄이나 다섯째 줄의 c, d폰처럼 옆 폰과 단둘이고, 그 둘을 지켜 줄 다른 폰이 없다", lambda v: bool(_pair(v)) and v.rank in (3, 4) and all(rank_of(p, v.side) in (3, 4) for p in _pair(v)), lambda v: f"{josa(v.name(_pair(v)[0]), '과/와')} 단둘이 서 있고, 둘을 지켜 줄 다른 폰이 없어요", lambda v: "옆 폰과 단둘이 나아가 있는 모양이 아니에요"),
    "chain_base": Fact("셋 넘게 비스듬히 이어진 제 폰들의 맨 아래에 있다", lambda v: bool(_chain(v)) and not _backing(v) and any(_chain(View(v.board, s, v.side)) for s in _chain(v)), lambda v: f"{josa(v.name(_chain(v)[0]), '을/를')} 받치는 맨 아래 폰이고, 이 폰을 받치는 폰은 없어요", lambda v: f"{josa(v.name(_backing(v)[0]), '이/가')} 뒤에서 받쳐 줘요" if _backing(v) else "이 폰 위로 비스듬히 이어진 폰이 셋이 안 돼요"),
    # 줄
    "file_open": Fact("그 파일에 양쪽 폰이 하나도 없다", lambda v: not v.board.pawns & int(v.file), lambda v: f"{v.lane}에는 폰이 하나도 없어요", lambda v: f"{v.lane}에 {josa(v.name(next(iter(v.file & chess.SquareSet(v.board.pawns)))), '이/가')} 있어요"),
    "file_half_open": Fact("그 파일에 제 폰은 없고 상대 폰만 있다", lambda v: not v.mine(chess.PAWN) & v.file and bool(v.theirs(chess.PAWN) & v.file), lambda v: f"{v.lane}에 {_me(v)} 폰은 없고 {_foe(v)}의 {v.name(next(iter(v.theirs(chess.PAWN) & v.file)))}만 있어요", lambda v: f"{v.lane}에 {_me(v)} 폰이 있어요" if v.mine(chess.PAWN) & v.file else f"{v.lane}에는 양쪽 폰이 모두 없어요"),
    "file_half_open_foe": Fact("그 파일에 상대 폰이 없어서 상대의 룩과 퀸이 정면으로 겨눌 수 있다", lambda v: not v.theirs(chess.PAWN) & v.file, lambda v: f"{v.lane}에 {_foe(v)} 폰이 없어서 정면으로 겨눌 수 있어요", lambda v: f"{v.lane}에 {_foe(v)} 폰이 있어서 정면으로 겨눌 수 없어요"),
    "seventh": Fact("자기가 볼 때 일곱째 줄에 있다", lambda v: v.rank == 6, _quiet, lambda v: "일곱째 줄에 있지 않아요"),
    "seventh_prey": Fact("같은 줄에 상대 폰이 있거나 상대 킹을 첫 줄에 가둔다", lambda v: bool(v.theirs(chess.PAWN) & chess.SquareSet(chess.BB_RANKS[chess.square_rank(v.square)])) or (v.board.king(not v.side) is not None and rank_of(v.board.king(not v.side) or 0, v.side) == 7), _quiet, lambda v: "그 줄에 잡을 폰도, 가둘 킹도 없어요"),
    "lined_up": Fact("퀸, 룩, 비숍 가운데 둘이 한 줄에 이어 서서 힘을 합친다", lambda v: bool(_mates(v)), lambda v: f"{josa(v.name(_mates(v)[0]), '과/와')} 한 줄에 이어 서 있어요", lambda v: "같은 줄에서 힘을 합치는 기물이 없어요"),
    "line_aims": Fact("이어 선 두 기물의 줄 끝에 상대 기물이나 상대 킹 둘레가 있다", lambda v: bool(_aim(v)), _quiet, lambda v: "그 줄 끝에 노릴 것이 없어요"),
    "long_diagonal": Fact("g2, b2, g7, b7에서 긴 대각선에 서 있다", lambda v: v.rank == 1 and chess.square_file(v.square) in (1, 6), _quiet, lambda v: "긴 대각선의 시작에 선 비숍이 아니에요"),
    "diagonal_clear": Fact("비숍 앞의 대각선이 네 칸 넘게 트여 있다", lambda v: sum(rank_of(s, v.side) > v.rank and v.board.color_at(s) != v.side for s in v.board.attacks(v.square)) >= 4, lambda v: "앞의 대각선이 길게 트여 있어요", lambda v: "앞의 대각선이 막혀 있어요"),
    "pinned": Fact("뒤에 더 귀한 기물이나 킹이 있어 비키기 어렵다", lambda v: _pin(v, True) is not None, lambda v: f"뒤에 {josa(v.name((_pin(v, True) or (0, 0))[1]), '이/가')} 있어서 비키기 어려워요", lambda v: "이 기물을 묶은 상대 기물이 없어요"),
    "pins": Fact("상대 기물을 더 귀한 기물 앞에 묶고 있다", lambda v: _pin(v, False) is not None, lambda v: f"{_foe(v)}의 {josa(v.name((_pin(v, False) or (0, 0))[0]), '을/를')} {v.name((_pin(v, False) or (0, 0))[1])} 앞에 묶어요", lambda v: "묶고 있는 상대 기물이 없어요"),
    "own_pawns_same_shade": Fact("비숍과 같은 색 칸에 가운데 쪽 제 폰이 둘 넘게 있다", lambda v: len(same_color_pawns(v.board, v.square)) >= 2, lambda v: f"{names(sorted(same_color_pawns(v.board, v.square))[:3])}의 제 폰이 비숍과 같은 색 칸에 있어요", lambda v: "비숍과 같은 색 칸에 선 제 폰이 적어요"),
    "walled_in": Fact("비숍이 움직이지 못하는 제 폰들에 막혀 있다", lambda v: _factor(v, FactorKind.BAD_BISHOP), lambda v: "그 폰들이 길을 막아요", lambda v: "폰들 바깥으로 나와 있거나 앞이 트여 있어요"),
    # 수비
    "undefended": Fact("지켜 주는 제 기물이 하나도 없다", _loose, lambda v: "지켜 주는 기물이 없어요", lambda v: f"{josa(v.name(next(iter(v.board.attackers(v.side, v.square)))), '이/가')} 지켜 줘요" if v.board.attackers(v.side, v.square) else "지킬 기물이 없는 칸이에요"),
    "attacked": Fact("상대 기물이 겨누고 있다", lambda v: bool(v.board.attackers(not v.side, v.square)), lambda v: f"{_foe(v)}의 {josa(v.name(next(iter(v.board.attackers(not v.side, v.square)))), '이/가')} 겨누고 있어요", lambda v: f"겨누는 {_foe(v)} 기물이 없어요"),
    "loses_exchange": Fact("상대 차례라면 잡혀서 손해를 본다", _loses, lambda v: f"{_foe(v)}이 잡으면 손해를 봐요", lambda v: f"{_foe(v)}이 잡아도 손해를 보지 않아요"),
    "few_exits": Fact("안전하게 갈 수 있는 칸이 둘 이하다", _few, _roads, lambda v: "안전하게 갈 수 있는 칸이 여럿이에요"),
    "no_exits": Fact("안전하게 갈 수 있는 칸이 하나도 없다", lambda v: _few(v) and not exits(v.board, v.square), _roads, lambda v: "아직 안전하게 나갈 칸이 있어요"),
    "overloaded": Fact("공격받는 제 기물 둘 이상을 혼자 지킨다", lambda v: len(_charges(v)) >= 2, lambda v: f"{josa(v.name(_charges(v)[0]), '과/와')} {josa(v.name(_charges(v)[1]), '을/를')} 혼자 지켜요", lambda v: "혼자 떠맡은 기물이 둘이 안 돼요"),
    # 킹
    "in_center": Fact("킹이 아직 가운데에 있다", lambda v: v.rank <= 1 and chess.square_file(v.square) in (3, 4), lambda v: "아직 캐슬링할 수는 있어요" if v.board.has_castling_rights(v.side) else "캐슬링할 기회도 지나갔어요", lambda v: "킹이 이미 옆으로 피해 있어요"),
    "foe_queen": Fact("상대에게 퀸이 있다", lambda v: bool(v.theirs(chess.QUEEN)), _quiet, lambda v: f"{_foe(v)}에게 공격할 퀸이 없어요"),
    "foe_heavy": Fact("상대에게 룩이나 퀸이 있다", lambda v: bool(v.theirs(chess.ROOK, chess.QUEEN)), _quiet, lambda v: f"{_foe(v)}에게 룩이나 퀸이 없어요"),
    "shield_broken": Fact("킹 앞을 막아 줄 폰이 없거나 너무 나가 있다", lambda v: bool(shield_gaps(v.board, v.side)), lambda v: f"킹 앞 {names(sorted(shield_gaps(v.board, v.side))[:2])} 쪽을 막아 줄 폰이 없어요", lambda v: "킹 앞의 폰들이 제자리에서 막아 줘요"),
    "king_file_bare": Fact("킹이 선 파일이나 바로 옆 파일에 제 폰이 하나도 없다", lambda v: bool(_bare(v)), lambda v: f"킹 둘레의 {_files(_bare(v))}에 {_me(v)} 폰이 없어요", lambda v: "킹 둘레의 파일마다 폰이 있어요"),
    "no_air": Fact("첫 줄의 킹이 위로 나갈 칸이 없다", _air, lambda v: "킹이 첫 줄에서 위로 나갈 칸이 없어요", lambda v: "킹이 위로 나갈 칸이 있어요"),
    "back_rank_thin": Fact("첫 줄을 지키는 룩이나 퀸이 하나도 없거나 하나뿐이다", lambda v: len([s for s in v.mine(chess.ROOK, chess.QUEEN) if rank_of(s, v.side) == 0]) <= 1, lambda v: "첫 줄을 지키는 룩과 퀸이 모자라요", lambda v: "룩과 퀸이 첫 줄을 지켜요"),
    # 편 전체
    "two_bishops": Fact("비숍이 둘 다 있다", lambda v: len(v.mine(chess.BISHOP)) >= 2, _quiet, lambda v: f"{_me(v)}에게 비숍이 둘 있지 않아요"),
    "foe_lacks_pair": Fact("상대는 비숍이 하나뿐이거나 없다", lambda v: len(v.theirs(chess.BISHOP)) < 2, lambda v: f"{_foe(v)}은 비숍이 둘이 아니에요", lambda v: f"{_foe(v)}도 비숍이 둘이에요"),
    "opposite_bishops": Fact("양쪽에 비숍이 하나씩 있고 다니는 색이 다르다", lambda v: len(v.mine(chess.BISHOP)) == len(v.theirs(chess.BISHOP)) == 1 and not (_shade(next(iter(v.mine(chess.BISHOP)))) & v.theirs(chess.BISHOP)), lambda v: "양쪽 비숍이 서로 다른 색 칸으로만 다녀요", lambda v: "양쪽에 비숍이 하나씩이고 색이 다른 모양이 아니에요"),
}  # fmt: skip


__all__ = ["FACTS", "Fact", "View", "hunters"]
