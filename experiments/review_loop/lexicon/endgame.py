"""엔드게임에서 쓰는 말. 판 하나만 보고 확인한다."""

from __future__ import annotations

from collections.abc import Iterable

import chess

from app.analyzer.position_factors import is_passed
from experiments.review_loop.lexicon.shape import (
    BISHOP,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    file_of,
    forward,
    is_endgame,
    lane,
    officers,
    own,
    passers,
    shade,
)
from experiments.review_loop.lexicon.word import (
    BOTH,
    Hit,
    board_word,
    eul,
    foe,
    iga,
    me,
    names,
    piece,
    wa,
)
from experiments.review_loop.outlook.weak import rank_of

# --- 종류 ----------------------------------------------------------------------------


def _only(b: chess.Board, kind: chess.PieceType) -> bool:
    """폰과 킹 말고는 양쪽에 그 기물만 남았고, 적어도 한쪽에는 있나."""
    left = [b.piece_type_at(s) for c in BOTH for s in officers(b, c)]
    return bool(left) and all(k == kind for k in left)


@board_word("pawn_endgame", "폰 엔드게임", "Pawn Endgame", "킹과 폰만 남은 엔드게임. 오포지션과 통과한 폰이 승부를 가른다.", "킹 폰 엔드게임")
def _pawn_end(b: chess.Board) -> Iterable[Hit]:
    if b.pawns and not any(officers(b, c) for c in BOTH):
        yield (), None, "킹과 폰만 남았어요"


for _key, _name, _en, _kind, _what in (
    ("rook_endgame", "룩 엔드게임", "Rook Endgame", ROOK, "룩"),
    ("queen_endgame", "퀸 엔드게임", "Queen Endgame", QUEEN, "퀸"),
    ("bishop_endgame", "비숍 엔드게임", "Bishop Endgame", BISHOP, "비숍"),
    ("knight_endgame", "나이트 엔드게임", "Knight Endgame", KNIGHT, "나이트"),
):
    board_word(_key, _name, _en, f"킹과 폰 말고는 {_what}만 남은 엔드게임.")(lambda b, kind=_kind, what=_what: [((), None, f"킹과 폰 말고는 {what}만 남았어요")] if _only(b, kind) else [])  # type: ignore[misc]


@board_word("same_color_bishops", "동색 비숍 엔드게임", "Same-Colored Bishop Endgame", "양쪽에 하나씩 남은 비숍이 같은 색 칸으로 다니는 엔드게임. 반대색일 때보다 이기기 쉽다.", "같은 색 비숍")
def _same(b: chess.Board) -> Iterable[Hit]:
    w, k = own(b, True, BISHOP), own(b, False, BISHOP)
    if _only(b, BISHOP) and len(w) == len(k) == 1 and k[0] in shade(w[0]):
        yield (w[0], k[0]), None, "양쪽 비숍이 같은 색 칸으로 다녀서 서로의 폰을 공격할 수 있어요"


# --- 킹의 싸움 -------------------------------------------------------------------------


def _kings(b: chess.Board) -> tuple[chess.Square, chess.Square] | None:
    w, k = b.king(True), b.king(False)
    return None if w is None or k is None else (w, k)


def opposition(b: chess.Board) -> tuple[str, chess.Color] | None:
    """(어떤 오포지션인가, 오포지션을 쥔 쪽). 둘 차례가 아닌 쪽이 쥔다. 기물이 남아 있으면 이 말을 쓰지 않는다."""
    kings = _kings(b)
    if kings is None or any(officers(b, c) for c in BOTH):
        return None
    df, dr = (abs(f(kings[0]) - f(kings[1])) for f in (chess.square_file, chess.square_rank))
    clear = not chess.between(*kings) & b.occupied
    if 0 in (df, dr):
        far = df + dr
        return ("direct", not b.turn) if far == 2 and clear else ("distant", not b.turn) if far in (4, 6) and clear else None
    return ("diagonal", not b.turn) if df == dr and df in (2, 4, 6) and clear else None


def _faces(kind: str, text: str):  # type: ignore[no-untyped-def]
    def look(b: chess.Board) -> Iterable[Hit]:
        found, kings = opposition(b), _kings(b)
        if found is not None and found[0] == kind and kings is not None:
            gap = chess.square_distance(*kings) - 1
            yield kings, found[1], text.format(w=wa(chess.square_name(kings[0])), k=chess.square_name(kings[1]), gap=gap, x=me(b.turn), y=me(found[1]))

    return look


board_word("opposition", "오포지션", "Opposition", "두 킹이 한 칸을 사이에 두고 마주 선 것. 둘 차례인 쪽이 비켜야 해서, 차례가 아닌 쪽이 오포지션을 쥔다.", "대립")(
    _faces("direct", "{w} {k}의 킹이 한 칸을 두고 마주 섰고 {x}이 둘 차례라서, 킹으로 두면 {x}이 길을 내줘야 해요")
)
board_word("distant_opposition", "원거리 오포지션", "Distant Opposition", "두 킹이 같은 줄에서 세 칸이나 다섯 칸을 사이에 두고 마주 선 것. 다가가면 오포지션이 된다.", "먼 오포지션")(
    _faces("distant", "{w} {k}의 킹 사이가 {gap}칸으로 홀수이고 {x}이 둘 차례라서, 다가가면 {y}이 오포지션을 쥐어요")
)
board_word("diagonal_opposition", "대각선 오포지션", "Diagonal Opposition", "두 킹이 대각선에서 홀수 칸을 사이에 두고 마주 선 것.")(
    _faces("diagonal", "{w} {k}의 킹이 대각선에서 {gap}칸을 두고 마주 섰고 {x}이 둘 차례예요")
)


@board_word("corresponding_squares", "대응 칸", "Corresponding Squares", "한쪽 킹이 어느 칸에 서면 상대 킹도 꼭 정해진 칸에 서야 하는, 서로 짝이 되는 두 칸. 오포지션은 가장 쉬운 보기다.", "짝 칸", note="모든 짝을 찾으려면 결과를 다 계산해야 한다. 여기서는 오포지션으로 짝이 되는 칸만 알아본다.")
def _corresponding(b: chess.Board) -> Iterable[Hit]:
    found, kings = opposition(b), _kings(b)
    if found is not None and kings is not None:
        yield kings, found[1], f"{wa(chess.square_name(kings[0]))} {iga(chess.square_name(kings[1]))} 짝이라서, 먼저 비켜야 하는 {iga(me(b.turn))} 불리해요"


def key_squares(pawn: chess.Square, side: chess.Color) -> list[chess.Square]:
    """폰 하나만 남은 엔드게임에서, 제 킹이 차지하면 누가 둘 차례든 이기는 칸."""
    file, rank = chess.square_file(pawn), rank_of(pawn, side)

    def at(f: int, r: int) -> chess.Square:
        return chess.square(f, r if side else 7 - r)

    if file in (0, 7):
        near = 1 if file == 0 else 6
        return [at(near, 6), at(near, 7)]
    rows = (rank + 2,) if rank <= 3 else (rank + 1, rank + 2) if rank <= 5 else (7,)
    return [at(f, r) for r in rows if r <= 7 for f in (file - 1, file, file + 1) if at(f, r) != pawn]


def lone_pawn(b: chess.Board) -> tuple[chess.Square, chess.Color] | None:
    """킹 둘과 폰 하나만 남은 판이면 그 폰."""
    if chess.popcount(b.occupied) != 3 or chess.popcount(b.pawns) != 1:
        return None
    pawn = next(iter(chess.SquareSet(b.pawns)))
    side = b.color_at(pawn)
    return None if side is None else (pawn, side)


@board_word("key_square", "키 스퀘어", "Key Square", "폰 하나만 남은 엔드게임에서, 제 킹이 차지하면 폰을 승격시킬 수 있는 칸.", "핵심 칸", "주요 칸")
def _keys(b: chess.Board) -> Iterable[Hit]:
    found = lone_pawn(b)
    if found is None:
        return
    pawn, side = found
    keys, king = key_squares(pawn, side), b.king(side)
    held = king in keys
    yield keys, side, f"{iga(me(side))} {names(keys)} 가운데 하나에 킹을 세우면 이겨요" + (f". 지금 킹이 {chess.square_name(king or 0)}에 서 있어요" if held else "")


def in_square(b: chess.Board, pawn: chess.Square) -> bool:
    """상대 킹이 통과한 폰의 사각형 안에 있거나, 제 차례에 들어올 수 있나."""
    side = b.color_at(pawn)
    assert side is not None
    king = b.king(not side)
    assert king is not None
    rank = max(rank_of(pawn, side), 2)  # 처음 자리의 폰은 두 칸을 갈 수 있다
    goal = chess.square(chess.square_file(pawn), 7 if side else 0)
    return chess.square_distance(king, goal) <= 7 - rank + (b.turn != side)


@board_word("rule_of_square", "사각형 규칙", "Rule of the Square", "통과한 폰에서 승격 칸까지를 한 변으로 사각형을 그려, 상대 킹이 그 안에 있으면 폰을 잡을 수 있다고 보는 방법.", "정사각형 규칙")
def _square(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        if officers(b, not side):
            continue
        for p in passers(b, side):
            king, goal = b.king(not side), chess.square(chess.square_file(p), 7 if side else 0)
            path = chess.SquareSet(chess.between(p, goal) | chess.BB_SQUARES[goal])
            if king is None or path & b.occupied_co[side]:
                continue
            inside = in_square(b, p)
            yield (p, goal), side, f"{foe(side)} 킹이 {piece(b, p)}의 사각형 " + ("안에 들어올 수 있어서 쫓아가 잡을 수 있어요" if inside else "밖에 있어서, 폰이 혼자 달려도 잡지 못해요")


@board_word("trebuchet", "트레뷰셰", "Trebuchet", "맞물린 폰 한 쌍을 두 킹이 옆에서 서로 노리는 모양. 먼저 두는 쪽이 제 폰을 잃고 진다.")
def _trebuchet(b: chess.Board) -> Iterable[Hit]:
    kings = _kings(b)
    if kings is None or any(officers(b, c) for c in BOTH):
        return
    w, k = kings
    for p in b.pieces(PAWN, True):
        q = p + 8
        if b.piece_at(q) == chess.Piece(PAWN, False) and chess.square_distance(w, q) == chess.square_distance(k, p) == 1 and (chess.square_file(w) - chess.square_file(p)) * (chess.square_file(k) - chess.square_file(p)) < 0 and chess.square_rank(w) == chess.square_rank(q) and chess.square_rank(k) == chess.square_rank(p):
            yield (p, q, w, k), not b.turn, f"두 킹이 {names([p, q])}의 폰을 서로 노리고, {me(b.turn)}이 둘 차례라 먼저 물러나야 해요"


@board_word("reserve_tempo", "예비 템포", "Reserve Tempo", "킹을 움직이지 않고 차례를 넘길 수 있게 남겨 둔 폰 한 수.", "스페어 템포", "여분의 수")
def _reserve(b: chess.Board) -> Iterable[Hit]:
    if any(officers(b, c) for c in BOTH) or not all(b.pieces(PAWN, c) for c in BOTH):
        return
    for side in BOTH:
        spare = []
        for p in b.pieces(PAWN, side):
            goal = p + forward(side)
            hit = [s for s in b.attackers(not side, goal) if b.piece_type_at(s) == PAWN]
            if b.piece_at(goal) is None and not hit and rank_of(p, side) <= 4 and not is_passed(b, p, side):
                spare.append(p)
        if spare:
            yield spare, side, f"{me(side)}은 {names(spare)}의 폰을 밀어 차례를 넘길 수 있어요"


# --- 룩과 비숍의 엔드게임 -------------------------------------------------------------------


def _rook_pawn(b: chess.Board) -> tuple[chess.Color, chess.Square, chess.Square, chess.Square, chess.Square, chess.Square] | None:
    """룩과 폰 하나 대 룩. (폰을 가진 쪽, 폰, 그쪽 킹, 그쪽 룩, 상대 킹, 상대 룩)."""
    if chess.popcount(b.occupied) != 5 or chess.popcount(b.pawns) != 1 or len(b.pieces(ROOK, True)) != 1 or len(b.pieces(ROOK, False)) != 1:
        return None
    pawn = next(iter(chess.SquareSet(b.pawns)))
    side, kings = b.color_at(pawn), _kings(b)
    if side is None or kings is None:
        return None
    mine, theirs = (kings[0], kings[1]) if side else (kings[1], kings[0])
    return side, pawn, mine, next(iter(b.pieces(ROOK, side))), theirs, next(iter(b.pieces(ROOK, not side)))


@board_word("lucena", "루세나 포지션", "Lucena Position", "룩과 폰 대 룩에서, 폰이 승격 한 칸 앞에 있고 제 킹이 그 앞칸에 서 있으며 상대 킹은 떨어져 있는 이기는 모양.")
def _lucena(b: chess.Board) -> Iterable[Hit]:
    if (found := _rook_pawn(b)) is None:
        return
    side, pawn, king, rook, other, _ = found
    cut = abs(chess.square_file(other) - chess.square_file(pawn))
    if rank_of(pawn, side) == 6 and king == pawn + forward(side) and cut >= 2 and chess.square_file(pawn) not in (0, 7):
        yield (king, pawn, rook), side, f"{iga(piece(b, pawn))} 승격 한 칸 앞이고 {foe(side)} 킹이 {cut}파일 떨어져 있어서, 룩으로 체크를 막아 주면 승격해요"


@board_word("building_bridge", "다리 놓기", "Building a Bridge", "루세나에서 룩을 넷째 줄로 올려, 킹이 나올 때 오는 체크를 룩으로 막는 방법.")
def _bridge(b: chess.Board) -> Iterable[Hit]:
    if (found := _rook_pawn(b)) is None:
        return
    side, pawn, king, rook, other, _ = found
    if rank_of(pawn, side) == 6 and rank_of(rook, side) == 3 and rank_of(king, side) >= 5 and chess.square_distance(king, pawn) <= 2 and abs(chess.square_file(other) - chess.square_file(pawn)) >= 2:
        yield (rook, king, pawn), side, f"{iga(piece(b, rook))} 넷째 줄에 있어서, 킹이 나와 체크를 받으면 룩으로 막을 수 있어요"


@board_word("philidor", "필리도르 포지션", "Philidor Position", "룩과 폰 대 룩에서, 지키는 킹이 승격 칸에 있고 룩이 제 셋째 줄을 막아 비기는 모양.", "셋째 줄 수비", "필리도어 포지션")
def _philidor(b: chess.Board) -> Iterable[Hit]:
    if (found := _rook_pawn(b)) is None:
        return
    side, pawn, king, _, other, guard = found
    goal = chess.square(chess.square_file(pawn), 7 if side else 0)
    if rank_of(guard, side) == 5 and rank_of(pawn, side) <= 4 and rank_of(king, side) <= 4 and chess.square_distance(other, goal) <= 1:
        yield (guard, other, pawn), not side, f"{iga(piece(b, guard))} 셋째 줄을 막아서 {foe(not side)} 킹이 올라오지 못하고, {me(not side)} 킹은 승격 칸을 지켜요"


@board_word("vancura", "반추라 포지션", "Vancura Position", "룩 폰을 지키느라 상대 룩이 그 앞에 묶였을 때, 옆에서 폰을 겨누며 체크해 비기는 모양.")
def _vancura(b: chess.Board) -> Iterable[Hit]:
    if (found := _rook_pawn(b)) is None:
        return
    side, pawn, _, rook, _, guard = found
    far = abs(chess.square_file(guard) - chess.square_file(pawn))
    if chess.square_file(pawn) in (0, 7) and rank_of(pawn, side) in (4, 5) and rook in file_of(pawn) and rank_of(rook, side) > rank_of(pawn, side) and chess.square_rank(guard) == chess.square_rank(pawn) and far >= 3 and not chess.between(guard, pawn) & b.occupied:
        yield (guard, pawn, rook), not side, f"{iga(piece(b, guard))} 옆에서 {eul(piece(b, pawn))} 겨누고, {piece(b, rook)}은 그 앞을 지키느라 나오지 못해요"


@board_word("checking_distance", "체크 거리", "Checking Distance", "지키는 룩이 상대 킹과 세 줄 넘게 떨어져 있어서 옆이나 뒤에서 계속 체크할 수 있는 것.")
def _distance(b: chess.Board) -> Iterable[Hit]:
    if (found := _rook_pawn(b)) is None:
        return
    side, pawn, king, _, _, guard = found
    for what, gap, lined in (("옆", abs(chess.square_file(guard) - chess.square_file(king)), chess.square_rank(guard) == chess.square_rank(king) or abs(chess.square_file(guard) - chess.square_file(pawn)) >= 4),):
        if gap >= 4 and abs(chess.square_file(guard) - chess.square_file(pawn)) >= 4 and lined:
            yield (guard, king), not side, f"{iga(piece(b, guard))} {foe(not side)} 킹과 {gap - 1}칸 떨어져 있어서 {what}에서 계속 체크할 수 있어요"


def _wrong(b: chess.Board) -> tuple[chess.Color, chess.Square, chess.Square, bool] | None:
    """(비숍을 가진 쪽, 비숍, 룩 폰, 상대 킹이 구석을 쥐었나). 비숍이 승격 칸의 색을 못 밟을 때만."""
    for side in BOTH:
        left, pawns = officers(b, side), list(b.pieces(PAWN, side))
        king = b.king(not side)
        if king is None or officers(b, not side) or len(left) != 1 or b.piece_type_at(left[0]) != BISHOP or not pawns:
            continue
        file = chess.square_file(pawns[0])
        goal = chess.square(file, 7 if side else 0)
        if file in (0, 7) and all(chess.square_file(p) == file for p in pawns) and goal not in shade(left[0]):
            return side, left[0], pawns[0], chess.square_distance(king, goal) <= 1
    return None


for _key, _name, _en, _means in (
    ("wrong_bishop", "잘못된 비숍", "Wrong Bishop", "룩 폰과 함께 남았는데 승격 칸과 색이 다른 비숍. 상대 킹이 구석에 들어가면 이기지 못한다."),
    ("wrong_rook_pawn", "잘못된 룩 폰", "Wrong Rook Pawn", "승격 칸이 제 비숍과 다른 색인 룩 폰. 상대 킹이 구석에 들어가면 이기지 못한다."),
):

    @board_word(_key, _name, _en, _means)
    def _wrong_one(b: chess.Board, first: bool = _key == "wrong_bishop") -> Iterable[Hit]:
        if (found := _wrong(b)) is not None:
            side, bishop, pawn, corner = found
            goal = chess.square_name(chess.square(chess.square_file(pawn), 7 if side else 0))
            yield (bishop if first else pawn,), side, f"{iga(piece(b, bishop))} 승격 칸 {eul(goal)} 지킬 수 없어요" + (f". {foe(side)} 킹이 이미 구석을 쥐고 있어서 비겨요" if corner else "")


_TROITSKY = ("a4", "b6", "c5", "d4", "e4", "f5", "g6", "h4")


@board_word("troitsky_line", "트로이츠키 라인", "Troitsky Line", "나이트 둘 대 폰 하나에서, 나이트로 막은 폰이 이 선을 넘지 않았으면 이론상 이기는 경계.")
def _troitsky(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        pawns = list(b.pieces(PAWN, not side))
        if [b.piece_type_at(s) for s in officers(b, side)] != [KNIGHT, KNIGHT] or b.pieces(PAWN, side) or officers(b, not side) or len(pawns) != 1:
            continue
        edge = chess.parse_square(_TROITSKY[chess.square_file(pawns[0])])
        limit = rank_of(edge, True)
        back = rank_of(pawns[0], side) >= limit
        if b.color_at(pawns[0] + forward(not side)) == side and b.piece_type_at(pawns[0] + forward(not side)) == KNIGHT:
            yield (pawns[0],), side, f"나이트로 막은 {iga(piece(b, pawns[0]))} 선을 " + ("넘지 않아서 이론상 이겨요" if back else "넘어서 늘 이기지는 못해요")


@board_word("pawn_race", "폰 레이스", "Pawn Race", "양쪽이 통과한 폰을 서로 먼저 승격시키려고 달리는 것. 한 수 차이로 갈린다.", "폰 경주")
def _race(b: chess.Board) -> Iterable[Hit]:
    if any(officers(b, c) for c in BOTH):
        return
    runs = {c: [p for p in passers(b, c) if not in_square(b, p)] for c in BOTH}
    if runs[True] and runs[False]:
        need = {c: min(7 - max(rank_of(p, c), 2 if rank_of(p, c) == 1 else 0) for p in runs[c]) for c in BOTH}
        first = b.turn if need[b.turn] <= need[not b.turn] else not b.turn
        yield [p for c in BOTH for p in runs[c]], first, f"백은 {need[True]}수, 흑은 {need[False]}수면 승격하고 {me(b.turn)}이 둘 차례라서 {me(first)}이 먼저 승격해요"


__all__ = ["in_square", "is_endgame", "key_squares", "lane", "lone_pawn", "opposition"]
