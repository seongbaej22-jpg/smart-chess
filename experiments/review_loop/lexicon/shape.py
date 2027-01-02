"""판 하나만 보고 확인하는 용어: 기물과 줄의 이름, 기물의 자리, 폰의 모양.

이미 문답에서 쓰던 용어(ask/terms.py)는 그 정의를 그대로 부른다. 같은 말의 정의가 두 벌이 되지 않게 하려는 것이다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, find_pins
from app.analyzer.position_factors import (
    center_control,
    is_passed,
    is_undeveloped,
    shield_gaps,
)
from app.coach.korean import josa
from experiments.review_loop.ask.facts import hunters
from experiments.review_loop.ask.terms import TERMS, check, holds
from experiments.review_loop.lexicon.word import (
    BOTH,
    SLIDERS,
    Hit,
    board_word,
    eul,
    eun,
    foe,
    iga,
    me,
    names,
    piece,
    ro,
    wa,
)
from experiments.review_loop.outlook.see import exits
from experiments.review_loop.outlook.weak import rank_of

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING
Look = Callable[[chess.Board], Iterable[Hit]]
CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
WIDE = chess.SquareSet([chess.square(f, r) for f in range(2, 6) for r in range(2, 6)])


# --- 도우미 ------------------------------------------------------------------------


def forward(side: chess.Color) -> int:
    return 8 if side else -8


def own(board: chess.Board, side: chess.Color, *kinds: chess.PieceType) -> list[chess.Square]:
    """side의 기물이 선 칸. 종류를 주지 않으면 킹까지 모두."""
    return [s for s in chess.SquareSet(board.occupied_co[side]) if not kinds or board.piece_type_at(s) in kinds]


def officers(board: chess.Board, side: chess.Color) -> list[chess.Square]:
    """폰과 킹이 아닌 기물."""
    return own(board, side, KNIGHT, BISHOP, ROOK, QUEEN)


def file_of(square: chess.Square) -> chess.SquareSet:
    return chess.SquareSet(chess.BB_FILES[chess.square_file(square)])


def pawn_files(board: chess.Board, side: chess.Color) -> set[int]:
    return {chess.square_file(p) for p in board.pieces(PAWN, side)}


def lane(file: int) -> str:
    return f"{chess.FILE_NAMES[file]}파일"


def shade(square: chess.Square) -> chess.SquareSet:
    return chess.SquareSet(chess.BB_LIGHT_SQUARES if chess.BB_LIGHT_SQUARES >> square & 1 else chess.BB_DARK_SQUARES)


def material(board: chess.Board, side: chess.Color) -> int:
    return sum(PIECE_VALUES[k] * (len(board.pieces(k, side)) - len(board.pieces(k, not side))) for k in PIECE_VALUES)


def force(board: chess.Board, side: chess.Color) -> int:
    return sum(PIECE_VALUES[board.piece_type_at(s) or PAWN] for s in officers(board, side))


def is_endgame(board: chess.Board) -> bool:
    """퀸이 모두 있으면 퀸뿐일 때만, 아니면 양쪽 모두 룩 하나와 작은 기물 둘 안쪽일 때."""
    return max(force(board, c) for c in BOTH) <= 1150


def passers(board: chess.Board, side: chess.Color) -> list[chess.Square]:
    """통과한 폰. 겹쳐 있으면 앞선 것만."""
    return [p for p in board.pieces(PAWN, side) if is_passed(board, p, side)]


def backing(board: chess.Board, square: chess.Square, side: chess.Color) -> list[chess.Square]:
    return [s for s in board.attackers(side, square) if board.piece_type_at(s) == PAWN]


def breaks(board: chess.Board, side: chess.Color) -> list[tuple[chess.Square, chess.Square]]:
    """side의 폰이 한 번 밀어 상대 폰과 맞부딪힐 수 있는 (폰, 갈 칸)."""
    found = []
    for pawn in board.pieces(PAWN, side):
        spot = pawn + forward(side)
        for step in range(2 if rank_of(pawn, side) == 1 else 1):
            goal = spot + step * forward(side)
            if board.piece_at(goal) is not None:
                break
            if chess.SquareSet(chess.BB_PAWN_ATTACKS[side][goal]) & board.pieces(PAWN, not side):
                found.append((pawn, goal))
    return found


def _each(pred: Callable[[chess.Board, chess.Square, chess.Color], str | None], *kinds: chess.PieceType) -> Look:
    """기물 하나하나를 보고, 맞으면 까닭을 내는 함수를 판 전체로 넓힌다. 빈 글도 '맞다'이다."""

    def look(board: chess.Board) -> Iterable[Hit]:
        for side in BOTH:
            for s in own(board, side, *kinds):
                if (why := pred(board, s, side)) is not None:
                    yield (s,), side, why

    return look


def _sides(pred: Callable[[chess.Board, chess.Color], tuple[Iterable[chess.Square], str] | None]) -> Look:
    """한쪽 전체를 보고 정하는 말."""

    def look(board: chess.Board) -> Iterable[Hit]:
        for side in BOTH:
            if (found := pred(board, side)) is not None:
                yield found[0], side, found[1]

    return look


def _term(key: str) -> Look:
    """문답에서 쓰는 정의를 그대로."""
    term = TERMS[key]

    def look(board: chess.Board) -> Iterable[Hit]:
        for side in BOTH:
            king = board.king(side)
            spots: Iterable[chess.Square] = chess.SQUARES if term.where == "cell" else [king] if term.where == "king" and king is not None else own(board, side)
            for s in spots:
                if holds(term, board, s, side):
                    yield (s,), side, ", ".join(check(term, board, s, side).why)

    return look


def _region(squares: Iterable[chess.Square]) -> Look:
    """판이 어떻든 정해져 있는 자리의 이름."""
    fixed = tuple(squares)
    return lambda board: [(fixed, None, "")]


def _regions(groups: Iterable[Iterable[chess.Square]]) -> Look:
    fixed = [tuple(g) for g in groups]
    return lambda board: [(g, None, "") for g in fixed]


# --- 기물과 자리의 이름 ----------------------------------------------------------------

_ANY = _each(lambda b, s, c: "")
board_word("piece", "기물", "Piece", "폰과 킹을 뺀 나이트, 비숍, 룩, 퀸.", "피스", note="폰과 킹까지 모두 기물이라고 부르는 사람도 많다. 여기서는 좁은 뜻을 쓴다.")(_each(lambda b, s, c: "", KNIGHT, BISHOP, ROOK, QUEEN))
for _key, _name, _en, _kind, _moves in (
    ("king", "킹", "King", KING, "잡히면 지는 기물. 어느 쪽으로든 한 칸씩 간다."),
    ("queen", "퀸", "Queen", QUEEN, "가로, 세로, 대각선으로 막힐 때까지 가는 가장 강한 기물."),
    ("rook", "룩", "Rook", ROOK, "가로와 세로로 막힐 때까지 가는 기물."),
    ("bishop", "비숍", "Bishop", BISHOP, "대각선으로 막힐 때까지 가는 기물. 한 가지 색 칸만 다닌다."),
    ("knight", "나이트", "Knight", KNIGHT, "한쪽으로 두 칸, 옆으로 한 칸을 뛰는 기물. 다른 기물을 넘어간다."),
    ("pawn", "폰", "Pawn", PAWN, "앞으로 한 칸씩 가고 앞쪽 대각선을 잡는 말. 끝 줄에 닿으면 승격한다."),
):
    board_word(_key, _name, _en, _moves)(_each(lambda b, s, c: "", _kind))
board_word("major_piece", "메이저 피스", "Major Piece", "룩과 퀸. 킹 하나만 도와주면 혼자서도 메이트를 만든다.", "큰 기물", "중기물")(_each(lambda b, s, c: "", ROOK, QUEEN))
board_word("minor_piece", "마이너 피스", "Minor Piece", "나이트와 비숍.", "작은 기물", "경기물")(_each(lambda b, s, c: "", KNIGHT, BISHOP))
board_word("line_piece", "라인 피스", "Line Piece", "줄을 따라 멀리 가는 비숍, 룩, 퀸.", "장거리 기물")(_each(lambda b, s, c: "", *SLIDERS))
for _key, _name, _en, _files in (("rook_pawn", "룩 폰", "Rook Pawn", (0, 7)), ("knight_pawn", "나이트 폰", "Knight Pawn", (1, 6)), ("bishop_pawn", "비숍 폰", "Bishop Pawn", (2, 5)), ("central_pawn", "중앙 폰", "Central Pawn", (3, 4)), ("flank_pawn", "날개 폰", "Flank Pawn", (0, 1, 6, 7))):
    _what = "a, b, g, h파일" if len(_files) == 4 else "와 ".join(lane(f)[0] for f in _files) + "파일"
    board_word(_key, _name, _en, f"{_what}에 선 폰.")(_each(lambda b, s, c, files=_files: "" if chess.square_file(s) in files else None, PAWN))  # type: ignore[misc]
board_word("light_square_bishop", "밝은 칸 비숍", "Light-Squared Bishop", "밝은 칸으로만 다니는 비숍.", "백색 칸 비숍")(_each(lambda b, s, c: "" if chess.BB_LIGHT_SQUARES >> s & 1 else None, BISHOP))
board_word("dark_square_bishop", "어두운 칸 비숍", "Dark-Squared Bishop", "어두운 칸으로만 다니는 비숍.", "흑색 칸 비숍")(_each(lambda b, s, c: "" if chess.BB_DARK_SQUARES >> s & 1 else None, BISHOP))
board_word("colorbound", "컬러바운드", "Colorbound", "한 가지 색 칸으로만 다닐 수 있는 것. 비숍이 그렇다.")(_each(lambda b, s, c: f"{'밝은' if chess.BB_LIGHT_SQUARES >> s & 1 else '어두운'} 칸으로만 다녀요", BISHOP))

board_word("square", "칸", "Square", "판의 64개 자리 하나하나.")(_regions([[s] for s in chess.SQUARES]))
board_word("file", "파일", "File", "세로줄. a부터 h까지.")(_regions(chess.SquareSet(f) for f in chess.BB_FILES))
board_word("rank", "랭크", "Rank", "가로줄. 1부터 8까지.")(_regions(chess.SquareSet(r) for r in chess.BB_RANKS))
board_word("diagonal", "대각선", "Diagonal", "비스듬히 이어진 같은 색 칸의 줄.")(
    _regions([s for s in chess.SQUARES if chess.square_rank(s) + sign * chess.square_file(s) == n] for sign, lo, hi in ((1, 1, 13), (-1, -6, 6)) for n in range(lo, hi + 1))
)
board_word("long_diagonal", "긴 대각선", "Long Diagonal", "구석에서 구석까지 여덟 칸이 이어진 a1-h8과 h1-a8.")(_regions(([chess.square(i, i) for i in range(8)], [chess.square(i, 7 - i) for i in range(8)])))
board_word("light_dark_square", "밝은 칸과 어두운 칸", "Light and Dark Squares", "판의 두 가지 색 칸. h1과 a8은 밝은 칸이다.")(_regions((chess.SquareSet(chess.BB_LIGHT_SQUARES), chess.SquareSet(chess.BB_DARK_SQUARES))))
board_word("kingside", "킹사이드", "Kingside", "e파일부터 h파일까지, 처음에 킹이 있는 쪽 절반.", "킹 쪽")(_region(s for s in chess.SQUARES if chess.square_file(s) >= 4))
board_word("queenside", "퀸사이드", "Queenside", "a파일부터 d파일까지, 처음에 퀸이 있는 쪽 절반.", "퀸 쪽")(_region(s for s in chess.SQUARES if chess.square_file(s) <= 3))
board_word("flank", "플랭크", "Flank", "가운데 두 파일을 뺀 양쪽. a~c파일과 f~h파일.", "측면")(_regions(([s for s in chess.SQUARES if chess.square_file(s) <= 2], [s for s in chess.SQUARES if chess.square_file(s) >= 5])))
board_word("wing", "날개", "Wing", "플랭크와 같은 말.", "윙")(_regions(([s for s in chess.SQUARES if chess.square_file(s) <= 2], [s for s in chess.SQUARES if chess.square_file(s) >= 5])))
board_word("center", "중앙", "Center", "d4, e4, d5, e5 네 칸.", "센터")(_region(CENTER))
board_word("expanded_center", "확장된 중앙", "Expanded Center", "c3부터 f6까지의 열여섯 칸.", "넓은 중앙")(_region(WIDE))
board_word("center_file", "중앙 파일", "Center File", "d파일과 e파일.")(_regions((chess.SquareSet(chess.BB_FILE_D), chess.SquareSet(chess.BB_FILE_E))))
board_word("back_rank", "백랭크", "Back Rank", "각자 처음에 킹과 기물이 놓인 첫 줄.", "첫 줄")(lambda b: [(chess.SquareSet(chess.BB_RANK_1), True, ""), (chess.SquareSet(chess.BB_RANK_8), False, "")])
board_word("eighth_rank", "8랭크", "Eighth Rank", "자기 폰이 닿으면 승격하는 줄. 백은 여덟째 줄, 흑은 첫째 줄이다.", "승격 줄")(lambda b: [(chess.SquareSet(chess.BB_RANK_8), True, ""), (chess.SquareSet(chess.BB_RANK_1), False, "")])


# --- 판의 상태 -----------------------------------------------------------------------


@board_word("check", "체크", "Check", "킹이 공격받고 있어서 바로 막아야 하는 상태.")
def _check(b: chess.Board) -> Iterable[Hit]:
    if b.is_check():
        yield [b.king(b.turn) or 0], b.turn, f"{iga(piece(b, next(iter(b.checkers()))))} 킹을 공격해요"


@board_word("checkmate", "체크메이트", "Checkmate", "체크를 받았는데 피하거나 막거나 잡을 방법이 없는 상태. 게임이 끝난다.", "메이트", "외통수")
def _checkmate(b: chess.Board) -> Iterable[Hit]:
    if b.is_checkmate():
        yield [b.king(b.turn) or 0], b.turn, "체크를 피할 수도, 막을 수도, 잡을 수도 없어요"


@board_word("stalemate", "스테일메이트", "Stalemate", "체크는 아닌데 둘 수 있는 수가 하나도 없는 상태. 무승부다.")
def _stalemate(b: chess.Board) -> Iterable[Hit]:
    if b.is_stalemate():
        yield [b.king(b.turn) or 0], b.turn, f"{me(b.turn)}은 체크가 아닌데 둘 수 있는 수가 없어요"


board_word("insufficient_material", "기물 부족", "Insufficient Material", "어떻게 두어도 메이트를 만들 수 없을 만큼 기물이 적은 것.")(
    lambda b: [((), None, "남은 기물로는 메이트를 만들 수 없어요")] if b.is_insufficient_material() else []
)


@board_word("dead_position", "데드 포지션", "Dead Position", "어느 쪽도 메이트할 길이 남지 않아 바로 무승부가 되는 판.", note="기물이 부족한 판과, 폰이 모두 맞물려 킹만 남고 서로 넘어갈 수 없는 판만 알아본다.")
def _dead(b: chess.Board) -> Iterable[Hit]:
    if b.is_insufficient_material():
        yield (), None, "남은 기물로는 메이트를 만들 수 없어요"
    elif not any(officers(b, c) for c in BOTH) and _walled(b):
        yield (), None, "폰이 모두 맞물렸고, 킹도 상대 폰에 닿을 길이 없어요"


def _walled(b: chess.Board) -> bool:
    """모든 폰이 상대 폰에 막혀 있고, 킹이 어느 상대 폰에도 다가갈 수 없나."""
    for side in BOTH:
        for p in b.pieces(PAWN, side):
            if b.piece_at(p + forward(side)) != chess.Piece(PAWN, not side) or b.attacks(p) & b.occupied_co[not side]:
                return False
    for side in BOTH:
        king = b.king(side)
        if king is None:
            return False
        bad = chess.SquareSet(b.occupied_co[side] & ~b.kings)
        for p in b.pieces(PAWN, not side):
            bad |= b.attacks(p)
        seen, todo = {king}, [king]
        while todo:
            for s in chess.SquareSet(chess.BB_KING_ATTACKS[todo.pop()]) - bad:
                if s not in seen:
                    seen.add(s)
                    todo.append(s)
        if any(p in seen for p in b.pieces(PAWN, not side)):
            return False
    return True


@board_word("illegal_position", "불법 포지션", "Illegal Position", "규칙대로 두어서는 나올 수 없는 판.")
def _illegal(b: chess.Board) -> Iterable[Hit]:
    status = b.status()
    said = {chess.STATUS_OPPOSITE_CHECK: "둘 차례가 아닌 쪽의 킹이 이미 체크를 받고 있어요", chess.STATUS_PAWNS_ON_BACKRANK: "폰이 첫 줄이나 마지막 줄에 있어요", chess.STATUS_TOO_MANY_KINGS: "킹이 너무 많아요", chess.STATUS_NO_WHITE_KING: "백 킹이 없어요", chess.STATUS_NO_BLACK_KING: "흑 킹이 없어요"}
    if status != chess.STATUS_VALID:
        yield (), None, next((t for flag, t in said.items() if status & flag), "규칙대로 두어서는 이 판이 나올 수 없어요")


@board_word("symmetry", "대칭", "Symmetry", "양쪽 기물이 거울처럼 똑같이 놓인 것.", note="폰만 대칭인 것은 대칭 폰 구조라고 따로 부른다. 여기서는 모든 기물이 같은 자리에 있을 때만 쓴다.")
def _symmetry(b: chess.Board) -> Iterable[Hit]:
    if chess.popcount(b.occupied) > 4 and all(b.piece_at(chess.square_mirror(s)) == chess.Piece(p.piece_type, not p.color) for s, p in b.piece_map().items()):
        yield (), None, "백과 흑의 기물이 거울처럼 같은 자리에 있어요"


@board_word("material", "머티리얼", "Material", "판에 남은 기물의 값을 더해 견준 것.", "기물 점수", "기물 이득")
def _material(b: chess.Board) -> Iterable[Hit]:
    gap = material(b, chess.WHITE)
    if abs(gap) >= 50:
        yield (), gap > 0, f"기물 점수로 {me(gap > 0)}이 {abs(gap) / 100:g}점 앞서요"


@board_word("imbalance", "불균형", "Imbalance", "양쪽이 서로 다른 종류의 기물을 가진 것. 점수가 비슷해도 강한 곳이 다르다.", note="폰 구조나 공간의 차이까지 불균형이라고 부르기도 한다. 여기서는 기물 종류만 본다.")
def _imbalance(b: chess.Board) -> Iterable[Hit]:
    extra = {c: [k for k in (QUEEN, ROOK, BISHOP, KNIGHT) for _ in range(len(b.pieces(k, c)) - len(b.pieces(k, not c)))] for c in BOTH}
    if extra[True] and extra[False]:
        say = {c: ", ".join(chess_name(k) for k in extra[c]) for c in BOTH}
        yield (), None, f"백에게는 {iga(say[True])}, 흑에게는 {iga(say[False])} 더 있어요"


def chess_name(kind: chess.PieceType) -> str:
    from experiments.review_loop.words import kind_name

    return kind_name(kind)


@board_word("knight_vs_bishop", "나이트 대 비숍", "Knight vs Bishop", "한쪽은 나이트, 다른 쪽은 비숍을 하나씩 더 가진 싸움. 막힌 판은 나이트, 트인 판은 비숍이 좋다.")
def _nvb(b: chess.Board) -> Iterable[Hit]:
    n, d = len(b.pieces(KNIGHT, True)) - len(b.pieces(KNIGHT, False)), len(b.pieces(BISHOP, True)) - len(b.pieces(BISHOP, False))
    if (n, d) in ((1, -1), (-1, 1)):
        yield (), n > 0, f"{me(n > 0)}은 나이트, {foe(n > 0)}은 비숍을 하나씩 더 가졌어요"


@board_word("middlegame", "미들게임", "Middlegame", "기물을 거의 다 꺼냈고 아직 엔드게임은 아닌 때.", "중반")
def _middle(b: chess.Board) -> Iterable[Hit]:
    if not is_endgame(b) and sum(is_undeveloped(b, s) for c in BOTH for s in own(b, c, KNIGHT, BISHOP)) <= 3:
        yield (), None, "기물이 거의 다 나왔고, 아직 큰 기물이 많이 남아 있어요"


@board_word("endgame", "엔드게임", "Endgame", "기물이 많이 바뀌어 킹도 나와서 싸울 수 있는 때.", "종반")
def _end(b: chess.Board) -> Iterable[Hit]:
    if is_endgame(b):
        yield (), None, "기물이 많이 줄어서 킹이 나와도 메이트당할 걱정이 적어요"


@board_word("development", "전개", "Development", "나이트와 비숍을 처음 자리에서 꺼내고 캐슬링하는 것.", "디벨롭먼트")
def _develop(b: chess.Board) -> Iterable[Hit]:
    late = {c: [s for s in own(b, c, KNIGHT, BISHOP) if is_undeveloped(b, s)] for c in BOTH}
    for side in BOTH:
        if len(late[not side]) - len(late[side]) >= 2:
            yield late[not side], side, f"{foe(side)}은 {iga(names(late[not side]))} 아직 처음 자리에 있고, {me(side)}은 {len(late[not side]) - len(late[side])}개를 더 꺼냈어요"


@board_word("early_queen", "퀸 일찍 나오기", "Early Queen", "나이트와 비숍을 거의 꺼내지 않았는데 퀸부터 나온 것. 쫓기면서 수를 잃기 쉽다.")
def _early(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        late = [s for s in own(b, side, KNIGHT, BISHOP) if is_undeveloped(b, s)]
        for q in b.pieces(QUEEN, side):
            if len(late) >= 3 and rank_of(q, side) >= 2:
                yield (q,), side, f"{names(late)}의 기물이 아직 처음 자리인데 퀸이 {chess.square_name(q)}까지 나왔어요"


# --- 핀, 배터리, 지키고 잡는 것 -----------------------------------------------------------


def _pins(keep: Callable[[chess.Board, chess.Square, chess.Square, chess.Square, bool], bool]) -> Look:
    def look(b: chess.Board) -> Iterable[Hit]:
        for pin in find_pins(b):
            by, held, back = (chess.parse_square(r.square) for r in (pin.pinner, pin.pinned, pin.behind))
            if keep(b, by, held, back, pin.absolute):
                after = "비키면 킹이 체크에 걸려서 비킬 수 없어요" if pin.absolute else f"비키면 {iga(piece(b, back))} 잡혀요"
                yield (by, held, back), b.color_at(held), f"{piece(b, by)} 앞에서 {iga(piece(b, held))} {eul(piece(b, back))} 가리고 있어서, {after}"

    return look


def _slides(b: chess.Board, by: chess.Square, held: chess.Square, back: chess.Square) -> bool:
    return bool(b.attacks(held) & chess.SquareSet(chess.between(by, back) | chess.BB_SQUARES[by])) and b.piece_type_at(held) != KNIGHT


board_word("pin", "핀", "Pin", "뒤에 더 귀한 것이 있어서 앞의 기물이 줄에서 비키기 어려운 것.", "핀에 걸림")(_pins(lambda b, by, held, back, hard: True))
board_word("absolute_pin", "절대 핀", "Absolute Pin", "뒤에 킹이 있어서 규칙상 줄에서 비킬 수 없는 핀.", "앱솔루트 핀")(_pins(lambda b, by, held, back, hard: hard))
board_word("relative_pin", "상대 핀", "Relative Pin", "비킬 수는 있지만 비키면 뒤의 기물을 잃는 핀.", "렐러티브 핀")(_pins(lambda b, by, held, back, hard: not hard))
board_word("partial_pin", "부분 핀", "Partial Pin", "핀에 걸렸지만 그 줄을 따라서는 움직일 수 있는 것.", "파셜 핀")(_pins(lambda b, by, held, back, hard: _slides(b, by, held, back)))


@board_word("situational_pin", "상황 핀", "Situational Pin", "뒤에 귀한 기물은 없지만, 비키면 메이트 같은 큰일이 나서 움직이기 어려운 것.")
def _situational(b: chess.Board) -> Iterable[Hit]:
    """그 기물이 사라지면 겨누던 기물이 곧바로 메이트하는가."""
    for side in BOTH:
        for s in officers(b, side):
            for hunter in b.attackers(not side, s):
                if b.piece_type_at(hunter) not in SLIDERS or b.is_pinned(side, s):
                    continue
                gone = b.copy(stack=False)
                gone.remove_piece_at(s)
                gone.turn, gone.ep_square = not side, None
                if not gone.is_valid():
                    continue
                mate = next((m for m in gone.generate_legal_moves(from_mask=chess.BB_SQUARES[hunter]) if chess.BB_RAYS[hunter][s] >> m.to_square & 1 and chess.square_distance(hunter, m.to_square) > chess.square_distance(hunter, s) and _mates(gone, m)), None)
                if mate is not None:
                    yield (hunter, s, mate.to_square), side, f"{iga(piece(b, s))} 비키면 {iga(piece(b, hunter))} {chess.square_name(mate.to_square)}에서 메이트해요"


def _mates(b: chess.Board, move: chess.Move) -> bool:
    then = b.copy(stack=False)
    then.push(move)
    return then.is_checkmate()


board_word("battery", "배터리", "Battery", "퀸, 룩, 비숍 가운데 둘이 한 줄에 이어 서서 같은 곳을 겨누는 것.")(_term("battery"))


@board_word("alekhines_gun", "알레킨의 총", "Alekhine's Gun", "한 파일에 룩 둘이 앞에 서고 퀸이 맨 뒤에서 받치는 배터리.")
def _gun(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for q in b.pieces(QUEEN, side):
            rooks = [r for r in b.pieces(ROOK, side) & file_of(q) if rank_of(r, side) > rank_of(q, side)]
            far = max(rooks, key=lambda r: rank_of(r, side), default=q)
            if len(rooks) == 2 and not any(s not in rooks for s in chess.SquareSet(chess.between(q, far) & b.occupied)):
                yield (*rooks, q), side, f"{lane(chess.square_file(q))}에 룩 둘이 서고 퀸이 뒤에서 받쳐요"


@board_word("blind_pigs", "블라인드 피그", "Blind Pigs", "상대의 둘째 줄에 나란히 들어간 룩 둘.", "눈먼 돼지")
def _pigs(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        rooks = [r for r in b.pieces(ROOK, side) if rank_of(r, side) == 6]
        if len(rooks) >= 2:
            yield rooks, side, f"{names(rooks)}의 룩 둘이 {foe(side)}의 둘째 줄에 들어가 있어요"


@board_word("x_ray", "엑스레이", "X-Ray Attack", "사이에 낀 상대 기물 너머까지 줄이 이어지는 것. 그 기물이 비키면 바로 힘을 쓴다.", "엑스레이 공격")
def _xray(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in own(b, side, *SLIDERS):
            for front in b.attacks(s) & b.occupied_co[not side]:
                line = chess.SquareSet(chess.ray(s, front)) & b.occupied
                beyond = [t for t in line if chess.between(s, t) >> front & 1]
                back = min(beyond, key=lambda t: chess.square_distance(s, t), default=None)
                kind = None if back is None else b.piece_type_at(back)
                if back is None or kind in (None, PAWN) or b.piece_type_at(front) == KING:
                    continue
                verb = "겨눠요" if b.color_at(back) != side else "지켜요"
                yield (s, front, back), side, f"{iga(piece(b, s))} {piece(b, front)} 너머의 {eul(piece(b, back))} {verb}"


def _hang(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    at = b if b.turn != c else _passed(b)
    hit = b.attackers(not c, s)
    if at is None or not hit or b.attackers(c, s) or best_exchange(at, s) <= 0:
        return None
    return f"{eul(piece(b, s))} {iga(piece(b, next(iter(hit))))} 겨누는데 지켜 주는 기물이 없어요"


def _passed(b: chess.Board) -> chess.Board | None:
    """차례만 넘긴 판."""
    if b.is_check():
        return None
    then = b.copy(stack=False)
    then.turn, then.ep_square = not b.turn, None
    return then if then.is_valid() else None


def _enprise(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    at = b if b.turn != c else _passed(b)
    if at is None or best_exchange(at, s) < 80:
        return None
    return f"{eul(piece(b, s))} {foe(c)}이 잡으면, 되잡아도 {me(c)}이 손해예요" if b.attackers(c, s) else f"{eul(piece(b, s))} {iga(piece(b, next(iter(b.attackers(not c, s)))))} 그냥 잡을 수 있어요"


board_word("hanging_piece", "행잉 피스", "Hanging Piece", "공격받고 있는데 아무도 지켜 주지 않아 공짜로 잡히는 기물.", "공짜로 잡히는 기물")(_each(_hang, PAWN, KNIGHT, BISHOP, ROOK, QUEEN))
board_word("loose_piece", "무방비 기물", "Loose Piece", "지금 공격받지 않더라도 지켜 주는 기물이 없는 기물. 포크나 핀에 걸리기 쉽다.", "루스 피스", "보호받지 않는 기물")(_term("loose"))
board_word("en_prise", "앙프리즈", "En Prise", "상대가 지금 잡으면 이득을 보는 자리에 있는 기물. 되잡을 수 있어도 손해면 앙프리즈다.", "잡힐 위기")(_each(_enprise, PAWN, KNIGHT, BISHOP, ROOK, QUEEN))
board_word("trapped_piece", "갇힌 기물", "Trapped Piece", "공격받고 있는데 안전하게 갈 칸이 없는 기물.", "트랩트 피스")(_term("trapped"))
board_word("overloading", "과부하", "Overloading", "한 기물이 지킬 것을 둘 넘게 혼자 떠맡은 것. 하나를 지키러 가면 다른 하나를 잃는다.", "오버로딩", "오버로드")(_term("overloaded"))


@board_word("domination", "도미네이션", "Domination", "상대 기물이 갈 수 있는 칸을 모두 눌러, 어디로 가도 잡히게 만든 것.", "지배")
def _dominated(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in officers(b, side):
            goals = [t for t in b.attacks(s) if b.color_at(t) != side]
            if len(goals) >= 2 and not exits(b, s) and not b.is_pinned(side, s):
                yield (s,), not side, f"{me(side)}의 {iga(piece(b, s))} 갈 수 있는 칸 {len(goals)}곳이 모두 잡히는 자리예요"


def _guarded(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    by = list(b.attackers(c, s))
    return f"{iga(piece(b, by[0]))} 지켜요" if by else None


board_word("protection", "보호", "Protection", "잡히면 되잡을 수 있게 다른 기물이 지키는 것. 싼 기물로 잡으러 오면 그래도 손해일 수 있다.", "지킴")(_each(_guarded, PAWN, KNIGHT, BISHOP, ROOK, QUEEN))


@board_word("cover", "커버", "Cover", "공격받는 기물이나 칸을 지키거나, 공격이 오는 줄을 막아 주는 것.", "엄호")
def _cover(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in officers(b, side):
            for guard in b.attackers(side, s):
                if b.attackers(not side, s):
                    yield (guard, s), side, f"{iga(piece(b, guard))} 공격받는 {eul(piece(b, s))} 지켜요"


@board_word("overprotection", "오버프로텍션", "Overprotection", "중요한 가운데 칸이나 폰을 필요한 것보다 더 많이 지키는 것. 님초비치가 권했다.", "과잉 보호")
def _over(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in chess.SquareSet(WIDE) & b.occupied_co[side]:
            guards, rams = b.attackers(side, s), b.attackers(not side, s)
            if b.piece_type_at(s) == PAWN and rank_of(s, side) >= 3 and len(guards) >= 3 and len(guards) >= len(rams) + 2:
                yield (s, *guards), side, f"{eul(piece(b, s))} {foe(side)} 기물 {len(rams)}개가 노리는데 {len(guards)}개가 지켜요"


@board_word("strongpoint", "스트롱포인트", "Strongpoint", "폰이 지키고 기물도 여럿이 지켜서 좀처럼 내주지 않는 가운데 폰.")
def _strongpoint(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in chess.SquareSet(CENTER) & b.pieces(PAWN, side):
            if backing(b, s, side) and len(b.attackers(side, s)) >= 3 and b.attackers(not side, s):
                yield (s,), side, f"{eul(piece(b, s))} 폰이 받치고 모두 {len(b.attackers(side, s))}개가 지켜요"


@board_word("tension", "긴장", "Tension", "폰이나 기물이 서로 잡을 수 있게 맞닿아 있는데 아직 아무도 잡지 않은 것.", "텐션")
def _tension(b: chess.Board) -> Iterable[Hit]:
    for s in b.pieces(PAWN, True):
        for t in b.attacks(s) & b.pieces(PAWN, False):
            yield (s, t), None, f"{wa(piece(b, s))} {iga(piece(b, t))} 서로 잡을 수 있어요"


# --- 비숍 ----------------------------------------------------------------------------


def _home_fianchetto(b: chess.Board, side: chess.Color, pushed: int) -> list[chess.Square]:
    """b2나 g2의 비숍. 그 파일의 폰이 pushed칸 나가 있어야 한다."""
    rows = {1: (2,), 2: (3,)}[pushed]
    return [s for s in b.pieces(BISHOP, side) if rank_of(s, side) == 1 and chess.square_file(s) in (1, 6) and any(rank_of(p, side) in rows for p in b.pieces(PAWN, side) & file_of(s))]


board_word("fianchetto", "피앙케토", "Fianchetto", "나이트 폰을 밀고 그 자리에 비숍을 놓아 긴 대각선을 보게 하는 것.", "피안케토")(
    _sides(lambda b, c: (found, f"{names(found)}의 비숍이 긴 대각선을 봐요") if (found := _home_fianchetto(b, c, 1) + _home_fianchetto(b, c, 2)) else None)
)
board_word("double_fianchetto", "더블 피앙케토", "Double Fianchetto", "양쪽 비숍을 모두 피앙케토한 것.")(
    _sides(lambda b, c: (found, f"{names(found)}의 두 비숍이 모두 긴 대각선을 봐요") if len(found := _home_fianchetto(b, c, 1) + _home_fianchetto(b, c, 2)) == 2 else None)
)
board_word("long_fianchetto", "롱 피앙케토", "Long Fianchetto", "나이트 폰을 두 칸 밀고 그 뒤에 비숍을 놓은 것. 공간은 넓지만 약한 칸이 더 생긴다.")(
    _sides(lambda b, c: (found, f"{names(found)}의 비숍 앞 폰이 두 칸 나가 있어요") if (found := _home_fianchetto(b, c, 2)) else None)
)
board_word("indian_bishop", "인디언 비숍", "Indian Bishop", "흑이 g7이나 b7에 피앙케토한 비숍. 킹스 인디언과 퀸스 인디언에서 나온다.")(
    lambda b: [((s,), False, f"{iga(piece(b, s))} 긴 대각선을 봐요") for s in _home_fianchetto(b, False, 1)]
)


@board_word("french_bishop", "프렌치 비숍", "French Bishop", "프렌치 디펜스에서 e6과 d5의 제 폰에 막힌 흑의 c8 비숍.", "나쁜 프렌치 비숍")
def _french(b: chess.Board) -> Iterable[Hit]:
    pawns = b.pieces(PAWN, False)
    for s in b.pieces(BISHOP, False):
        if s in (chess.C8, chess.D7) and chess.E6 in pawns and chess.D5 in pawns:
            yield (s,), False, f"{iga(piece(b, s))} e6과 d5의 제 폰에 막혀 있어요"


@board_word("horwitz_bishops", "호르비츠 비숍", "Horwitz Bishops", "바로 옆에 붙은 두 대각선을 나란히 겨누는 비숍 둘.", "하위츠 비숍")
def _horwitz(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        pair = own(b, side, BISHOP)
        for i, s in enumerate(pair):
            for t in pair[i + 1 :]:
                for sign in (1, -1):
                    line = {q: chess.square_rank(q) + sign * chess.square_file(q) for q in (s, t)}
                    reach = [sum(rank_of(x, side) > rank_of(q, side) for x in b.attacks(q) if chess.square_rank(x) + sign * chess.square_file(x) == line[q]) for q in (s, t)]
                    if abs(line[s] - line[t]) == 1 and min(reach) >= 3:
                        yield (s, t), side, f"{names([s, t])}의 비숍이 붙어 있는 두 대각선을 나란히 겨눠요"


board_word("bishop_pair", "비숍 페어", "Bishop Pair", "비숍을 둘 다 가졌고 상대는 그렇지 않은 것. 두 색 칸을 모두 다룰 수 있다.", "투 비숍", "비숍 쌍")(_term("bishop_pair"))
board_word("bad_bishop", "나쁜 비숍", "Bad Bishop", "제 폰이 같은 색 칸에 막혀 서 있어서 갈 길이 없는 비숍.", "배드 비숍")(_term("bad_bishop"))


def _good_bishop(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    fixed = [p for p in b.pieces(PAWN, c) & WIDE if b.piece_at(p + forward(c)) is not None and b.piece_at(p + forward(c)) == chess.Piece(PAWN, not c)]
    same = [p for p in fixed if p in shade(s)]
    return "가운데에 막혀 선 제 폰들이 비숍과 다른 색 칸에 있어서 길을 막지 않아요" if fixed and not same and len(b.attacks(s)) >= 5 else None


board_word("good_bishop", "좋은 비숍", "Good Bishop", "막혀 선 제 폰들이 다른 색 칸에 있어서 길이 트인 비숍.", "굿 비숍")(_each(_good_bishop, BISHOP))


@board_word("opposite_color_bishops", "반대색 비숍", "Opposite-Colored Bishops", "양쪽에 하나씩 남은 비숍이 서로 다른 색 칸으로 다니는 것. 엔드게임에서는 비기기 쉽고, 기물이 많으면 공격하는 쪽에 좋다.", "이색 비숍")
def _ocb(b: chess.Board) -> Iterable[Hit]:
    w, k = own(b, True, BISHOP), own(b, False, BISHOP)
    if len(w) == len(k) == 1 and k[0] not in shade(w[0]):
        yield (w[0], k[0]), None, "양쪽 비숍이 서로 다른 색 칸으로만 다녀요"


@board_word("color_complex", "컬러 콤플렉스", "Color Complex", "한 가지 색 칸이 통째로 약해진 것. 폰은 다른 색 칸에 있고, 그 색의 비숍도 없다.", "색깔 약점")
def _complex(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for group in (chess.SquareSet(chess.BB_LIGHT_SQUARES), chess.SquareSet(chess.BB_DARK_SQUARES)):
            if b.pieces(BISHOP, side) & group or not b.pieces(BISHOP, not side) & group:
                continue
            holes = [s for s in group if rank_of(s, not side) in (3, 4, 5) and 1 <= chess.square_file(s) <= 6 and not hunters(b, s, side)]
            used = [s for s in holes if b.attackers(not side, s)]
            if len(holes) >= 5 and len(used) >= 3:
                shade_name = "밝은" if chess.BB_LIGHT_SQUARES >> holes[0] & 1 else "어두운"
                yield holes, side, f"{me(side)}에게 {shade_name} 칸 비숍이 없고, {names(used[:3])} 같은 {shade_name} 칸을 폰으로 지킬 수 없어요"


# --- 칸 ------------------------------------------------------------------------------

board_word("outpost", "아웃포스트", "Outpost", "제 폰이 받쳐 주고 상대 폰이 쫓아낼 수 없는 상대 진영의 자리에 나이트나 비숍이 선 것.", "전초기지")(_term("outpost"))


def _hole_squares(b: chess.Board, side: chess.Color) -> list[chess.Square]:
    """side의 폰이 다시는 지킬 수 없는, 상대가 쓸 만큼 깊은 칸."""
    return [s for s in chess.SQUARES if rank_of(s, not side) in (3, 4, 5) and not hunters(b, s, side) and b.color_at(s) != side]


def _holes(deep: bool) -> Look:
    def look(b: chess.Board) -> Iterable[Hit]:
        for side in BOTH:
            for s in _hole_squares(b, side):
                users = [u for u in b.attackers(not side, s) if b.piece_type_at(u) != KING]
                if 1 <= chess.square_file(s) <= 6 and (users if not deep else True):
                    yield (s,), side, f"{eul(chess.square_name(s))} 지킬 수 있는 {me(side)} 폰이 더는 없어요" if deep else f"{me(side)} 폰이 {eul(chess.square_name(s))} 지킬 수 없고, {iga(piece(b, users[0]))} 그리로 갈 수 있어요"

    return look


board_word("holes", "홀", "Hole", "제 폰으로는 다시 지킬 수 없게 된 제 진영의 칸.", "구멍")(_holes(True))
board_word("weak_square", "약한 칸", "Weak Square", "제 폰으로 지킬 수 없고, 상대 기물이 들어올 수 있는 칸.", "약점 칸")(_holes(False))


def _posts(strong: bool) -> Look:
    def look(b: chess.Board) -> Iterable[Hit]:
        for side in BOTH:
            for s in chess.SQUARES:
                if rank_of(s, side) not in (3, 4, 5) or hunters(b, s, not side) or b.color_at(s) == (not side):
                    continue
                users = [u for u in b.attackers(side, s) if b.piece_type_at(u) in (KNIGHT, BISHOP)] or ([s] if b.piece_type_at(s) in (KNIGHT, BISHOP) else [])
                if users and (not strong or len(b.attackers(side, s)) >= max(2, len(b.attackers(not side, s)))):
                    yield (s,), side, f"{foe(side)} 폰이 {eul(chess.square_name(s))} 공격할 수 없어서 {me(side)} 기물이 쫓기지 않고 설 수 있어요"

    return look


board_word("support_point", "서포트 포인트", "Support Point", "상대 폰이 공격할 수 없어서 기물을 둘 만한 칸. 제 폰이 받쳐 주지 않아도 된다.")(_posts(False))
board_word("strong_square", "강한 칸", "Strong Square", "상대 폰이 쫓아낼 수 없고, 상대보다 많이 지켜서 제 기물이 편히 머물 수 있는 상대 쪽 칸.")(_posts(True))


@board_word("weakness", "약점", "Weakness", "공격하기는 쉽고 지키기는 어려운 폰이나 칸.", "위크니스")
def _weakness(b: chess.Board) -> Iterable[Hit]:
    from experiments.review_loop.outlook.weak import weaknesses

    said = {"BACKWARD": "옆 폰이 앞서 나가 지켜 줄 폰이 없고 앞칸도 막혔어요", "ISOLATED": "옆 파일에 지켜 줄 폰이 없어요"}
    for side in BOTH:
        for weak in weaknesses(b, side):
            yield (weak.square,), side, f"{eun(piece(b, weak.square))} " + said.get(weak.kind.name, "공격받으면 지키기 어려운 자리예요")


@board_word("two_weaknesses", "두 약점 원칙", "Principle of Two Weaknesses", "약점 하나는 지킬 수 있어도, 멀리 떨어진 둘은 함께 지키기 어렵다는 원칙. 여기서는 그런 약점 둘이 실제로 있는 것을 찾는다.")
def _two(b: chess.Board) -> Iterable[Hit]:
    from experiments.review_loop.outlook.weak import weaknesses

    for side in BOTH:
        spots = [w.square for w in weaknesses(b, side)]
        far = next(((s, t) for s in spots for t in spots if chess.square_file(t) - chess.square_file(s) >= 4), None)
        if far is not None:
            yield far, side, f"{wa(piece(b, far[0]))} {iga(piece(b, far[1]))} 멀리 떨어진 약점이라 한꺼번에 지키기 어려워요"


# --- 파일 ----------------------------------------------------------------------------


@board_word("open_file", "오픈 파일", "Open File", "양쪽 폰이 하나도 없는 파일. 룩이 상대 진영까지 들어갈 길이 된다.", "열린 파일")
def _open(b: chess.Board) -> Iterable[Hit]:
    for f in range(8):
        if not b.pawns & chess.BB_FILES[f]:
            yield chess.SquareSet(chess.BB_FILES[f]), None, f"{lane(f)}에는 폰이 하나도 없어요"


@board_word("semi_open_file", "세미 오픈 파일", "Semi-Open File", "제 폰은 없고 상대 폰만 있는 파일. 룩으로 그 폰을 누를 수 있다.", "반열린 파일", "하프 오픈 파일")
def _semi(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for f in pawn_files(b, not side) - pawn_files(b, side):
            prey = list(b.pieces(PAWN, not side) & chess.SquareSet(chess.BB_FILES[f]))
            yield chess.SquareSet(chess.BB_FILES[f]), side, f"{lane(f)}에 {me(side)} 폰은 없고 {foe(side)}의 {piece(b, prey[0])}만 있어요"


@board_word("closed_file", "클로즈드 파일", "Closed File", "양쪽 폰이 모두 있어서 룩이 지나갈 수 없는 파일.", "닫힌 파일")
def _closed_file(b: chess.Board) -> Iterable[Hit]:
    for f in pawn_files(b, True) & pawn_files(b, False):
        yield chess.SquareSet(chess.BB_FILES[f]), None, f"{lane(f)}에 양쪽 폰이 모두 있어요"


@board_word("open_lines", "오픈 라인", "Open Lines", "폰에 막히지 않아 룩, 비숍, 퀸이 멀리까지 보는 줄.", "열린 줄")
def _lines(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in own(b, side, *SLIDERS):
            for step in chess.SquareSet(chess.BB_KING_ATTACKS[s]) & b.attacks(s):
                line = [t for t in b.attacks(s) & chess.SquareSet(chess.ray(s, step)) if not chess.between(t, step) >> s & 1]
                if len(line) >= 5 and any(rank_of(t, side) >= 5 for t in line):
                    end = max(line, key=lambda t: chess.square_distance(s, t))
                    yield (s, end), side, f"{iga(piece(b, s))} {chess.square_name(end)}까지 막히지 않고 봐요"


@board_word("rook_seventh", "7랭크 룩", "Rook on the Seventh", "상대의 둘째 줄까지 들어간 룩. 폰을 노리고 킹을 첫 줄에 가둔다.", "일곱째 줄의 룩")
def _seventh(b: chess.Board) -> Iterable[Hit]:
    yield from _term("rook_seventh")(b)


@board_word("connected_rooks", "연결된 룩", "Connected Rooks", "사이에 아무것도 없어서 서로 지켜 주는 룩 둘.", "커넥티드 룩")
def _connected(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        rooks = own(b, side, ROOK)
        pair = next(((r, t) for r in rooks for t in rooks if r < t and t in b.attacks(r)), None)
        if pair:
            yield pair, side, f"{names(list(pair))}의 룩 사이에 아무것도 없어서 서로 지켜요"


@board_word("doubled_rooks", "더블 룩", "Doubled Rooks", "한 파일이나 한 줄에 겹쳐 서서 힘을 합친 룩 둘.", "겹친 룩")
def _doubled_rooks(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        rooks = own(b, side, ROOK)
        for r in rooks:
            for t in b.attacks(r) & b.pieces(ROOK, side):
                deep = chess.square_file(r) == chess.square_file(t) or rank_of(r, side) == 6
                if r < t and deep:
                    yield (r, t), side, f"{names([r, t])}의 룩이 한 줄에서 힘을 합쳐요"


# --- 폰 구조 --------------------------------------------------------------------------

for _key, _name, _en, _means, _old, _also in (
    ("isolated_pawn", "고립된 폰", "Isolated Pawn", "옆 파일에 제 폰이 없어서 폰으로는 지켜 줄 수 없는 폰.", "isolated", ("고립 폰", "아이솔레이티드 폰")),
    ("iqp", "고립된 퀸 폰", "Isolated Queen's Pawn", "c파일과 e파일에 제 폰이 없는 d폰. 앞칸은 약하지만 기물이 활발해진다.", "iqp", ("IQP", "아이솔라니")),
    ("backward_pawn", "뒤처진 폰", "Backward Pawn", "옆 폰들이 모두 앞서 나갔고, 앞칸은 상대 폰이 지켜서 나아가지도 못하는 폰.", "backward", ("백워드 폰",)),
    ("doubled_pawn", "겹친 폰", "Doubled Pawns", "한 파일에 제 폰이 둘 이상 있는 것. 서로 지켜 주지 못한다.", "doubled", ("더블 폰", "이중 폰")),
    ("passed_pawn", "통과한 폰", "Passed Pawn", "승격할 때까지 막거나 잡을 상대 폰이 앞에도 옆 파일에도 없는 폰.", "passed", ("통과 폰", "패스트 폰")),
    ("protected_passed_pawn", "보호받는 통과한 폰", "Protected Passed Pawn", "다른 폰이 받쳐 주는 통과한 폰. 킹이나 기물로 잡기 어렵다.", "protected_passer", ("지켜진 통과한 폰",)),
    ("connected_passed_pawns", "연결된 통과한 폰", "Connected Passed Pawns", "옆 파일에 나란히 있는 통과한 폰 둘. 서로 지켜 주며 나아간다.", "connected_passers", ("연결 통과 폰",)),
    ("hanging_pawns", "행잉 폰", "Hanging Pawns", "옆 파일에 지켜 줄 폰 없이 단둘이 나란히 나아가 있는 폰.", "hanging_pawns", ()),
):
    board_word(_key, _name, _en, _means, *_also)(_term(_old))


@board_word("tripled_pawns", "삼중 폰", "Tripled Pawns", "한 파일에 제 폰이 셋 쌓인 것.", "트리플 폰")
def _tripled(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for f in range(8):
            stack = list(b.pieces(PAWN, side) & chess.SquareSet(chess.BB_FILES[f]))
            if len(stack) >= 3:
                yield stack, side, f"{lane(f)}에 {me(side)} 폰이 {len(stack)}개 쌓여 있어요"


@board_word("pawn_chain", "폰 사슬", "Pawn Chain", "비스듬히 이어져 서로 받쳐 주는 폰들. 맨 아래 폰이 약점이 되기 쉽다.", "폰 체인")
def _chains(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        pawns = b.pieces(PAWN, side)
        for base in pawns:
            if backing(b, base, side):
                continue
            for turn in (-1, 1):
                chain, s = [base], base + forward(side) + turn
                while 0 <= s < 64 and s in pawns and chess.square_distance(s, chain[-1]) == 1:
                    chain.append(s)
                    s += forward(side) + turn
                if len(chain) >= 3:
                    yield chain, side, f"{names(chain)}의 폰이 비스듬히 이어져 있고, {iga(chess.square_name(base))} 밑동이에요"


@board_word("connected_pawns", "연결된 폰", "Connected Pawns", "옆 파일에 있어서 서로 받쳐 줄 수 있는 제 폰들.", "커넥티드 폰")
def _joined(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for s in b.pieces(PAWN, side):
            for t in b.pieces(PAWN, side):
                if chess.square_file(t) - chess.square_file(s) == 1 and abs(chess.square_rank(s) - chess.square_rank(t)) <= 1:
                    yield (s, t), side, f"{names([s, t])}의 폰이 서로 받쳐 줄 수 있어요"


@board_word("pawn_islands", "폰 섬", "Pawn Islands", "빈 파일로 끊어진 폰 무리. 섬이 많을수록 지킬 것이 많다.", "폰 아일랜드")
def _islands(b: chess.Board) -> Iterable[Hit]:
    count = {c: sum(f in files and f - 1 not in files for f in range(8)) for c in BOTH for files in [pawn_files(b, c)]}
    for side in BOTH:
        if count[side] >= 2:
            yield list(b.pieces(PAWN, side)), side, f"{me(side)} 폰이 {count[side]}무리로 끊어져 있어요" + (f". {foe(side)}은 {count[not side]}무리예요" if count[side] != count[not side] else "")


_WINGS = (("퀸사이드", (0, 1, 2)), ("킹사이드", (5, 6, 7)))


def _majorities(b: chess.Board) -> list[tuple[chess.Color, str, list[chess.Square], int]]:
    found = []
    for name, files in _WINGS:
        lanes = chess.SquareSet(sum(chess.BB_FILES[f] for f in files))
        for side in BOTH:
            mine, theirs = b.pieces(PAWN, side) & lanes, b.pieces(PAWN, not side) & lanes
            if len(mine) > len(theirs):
                found.append((side, name, list(mine), len(theirs)))
    return found


@board_word("pawn_majority", "폰 우위", "Pawn Majority", "한쪽 날개에 상대보다 폰이 많은 것. 밀어서 통과한 폰을 만들 수 있다.", "폰 머조리티")
def _majority(b: chess.Board) -> Iterable[Hit]:
    for side, name, pawns, other in _majorities(b):
        yield pawns, side, f"{name}에서 {me(side)} 폰은 {len(pawns)}개, {foe(side)} 폰은 {other}개예요"


@board_word("candidate_pawn", "후보 폰", "Candidate Pawn", "아직 통과한 폰은 아니지만, 앞에 상대 폰이 없고 옆 폰의 도움을 받아 통과할 수 있는 폰.", "캔디데이트 폰")
def _candidates(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for p in b.pieces(PAWN, side):
            f = chess.square_file(p)
            ahead = [q for q in b.pieces(PAWN, not side) if rank_of(q, side) > rank_of(p, side)]
            guards = [q for q in ahead if abs(chess.square_file(q) - f) == 1]
            helpers = [q for q in b.pieces(PAWN, side) if abs(chess.square_file(q) - f) == 1 and rank_of(q, side) <= rank_of(p, side) + 1]
            if guards and not any(chess.square_file(q) == f for q in ahead) and len(helpers) >= len(guards) and not b.pieces(PAWN, side) & file_of(p) - chess.SquareSet([p]):
                yield (p,), side, f"앞에는 {foe(side)} 폰이 없고, 길을 지키는 {names(guards)} 폰보다 도와줄 제 폰이 적지 않아요"


def _outside(b: chess.Board, side: chess.Color) -> list[chess.Square]:
    """다른 폰들과 세 파일 넘게 떨어진 통과한 폰."""
    found = []
    for p in passers(b, side):
        rest = [q for q in chess.SquareSet(b.pawns) if q != p and abs(chess.square_file(q) - chess.square_file(p)) > 1]
        near = [q for q in chess.SquareSet(b.pawns) if q != p and abs(chess.square_file(q) - chess.square_file(p)) <= 1]
        if rest and not near and min(abs(chess.square_file(q) - chess.square_file(p)) for q in rest) >= 3 and chess.square_file(p) in (0, 1, 2, 5, 6, 7):
            found.append(p)
    return found


for _key, _name, _en, _also in (("outside_passed_pawn", "외부 통과한 폰", "Outside Passed Pawn", ("아웃사이드 통과 폰",)), ("distant_passed_pawn", "먼 통과한 폰", "Distant Passed Pawn", ("먼 통과 폰",))):
    board_word(_key, _name, _en, "다른 폰들과 멀리 떨어진 날개의 통과한 폰. 상대 킹을 그리로 끌어내고 반대쪽 폰을 잡는 데 쓴다.", *_also)(
        _sides(lambda b, c: (found, f"{names(found)}의 통과한 폰이 다른 폰들과 멀리 떨어져 있어요") if (found := _outside(b, c)) else None)
    )


@board_word("advanced_pawn", "전진한 폰", "Advanced Pawn", "가운데를 넘어 상대 진영까지 나아간 폰.", "나아간 폰")
def _advanced(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for p in b.pieces(PAWN, side):
            if rank_of(p, side) >= 4:
                yield (p,), side, f"승격까지 {7 - rank_of(p, side)}칸 남았어요"


@board_word("pawn_roller", "폰 롤러", "Pawn Roller", "나란히 밀고 올라가는 연결된 통과한 폰 둘.")
def _roller(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        found = passers(b, side)
        for s in found:
            for t in found:
                if chess.square_file(t) - chess.square_file(s) == 1 and abs(rank_of(s, side) - rank_of(t, side)) <= 1 and min(rank_of(s, side), rank_of(t, side)) >= 3:
                    yield (s, t), side, f"{names([s, t])}의 통과한 폰이 나란히 올라가요"


@board_word("blockade", "블로케이드", "Blockade", "통과한 폰 바로 앞에 기물을 세워 나아가지 못하게 막는 것.", "봉쇄", note="폰 사슬 앞을 막는 것까지 부르기도 한다. 여기서는 통과한 폰과 고립된 폰만 센다.")
def _blockade(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for p in b.pieces(PAWN, side):
            front = p + forward(side)
            if b.color_at(front) == (not side) and b.piece_type_at(front) != PAWN and (is_passed(b, p, side) or not {chess.square_file(p) - 1, chess.square_file(p) + 1} & pawn_files(b, side)):
                yield (front, p), not side, f"{iga(piece(b, front))} {foe(not side)}의 {piece(b, p)} 바로 앞을 막아요"


@board_word("tarrasch_rule", "타라쉬 규칙", "Tarrasch Rule", "룩은 통과한 폰의 뒤에 두라는 지침. 제 폰이면 밀어 주고 상대 폰이면 붙잡는다.")
def _tarrasch(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for p in passers(b, side):
            for c in BOTH:
                for r in b.pieces(ROOK, c) & file_of(p):
                    if rank_of(r, side) < rank_of(p, side) and not chess.between(r, p) & b.occupied:
                        yield (r, p), c, f"{iga(piece(b, r))} 통과한 {piece(b, p)} 뒤에 있어요"


# --- 가운데 --------------------------------------------------------------------------


@board_word("pawn_center", "폰 센터", "Pawn Center", "가운데에 제 폰 둘이 나란히 나가 있는 것.", "폰 중앙")
def _pawn_center(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        pawns = [p for p in b.pieces(PAWN, side) & WIDE if rank_of(p, side) in (3, 4)]
        mid = [p for p in pawns if p in CENTER]
        if mid and len(pawns) >= 2 and len([p for p in b.pieces(PAWN, not side) & CENTER]) < len(pawns):
            yield pawns, side, f"{names(pawns)}의 폰이 가운데를 차지해요"


@board_word("mobile_pawn_center", "모바일 폰 센터", "Mobile Pawn Center", "막혀 있지 않아 함께 밀고 올라갈 수 있는 가운데 폰들.", "움직이는 폰 센터")
def _mobile(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        pawns = [p for p in b.pieces(PAWN, side) & CENTER]
        free = [p for p in pawns if b.piece_at(p + forward(side)) is None and len(backing(b, p + forward(side), not side)) <= len(backing(b, p + forward(side), side))]
        if len(pawns) == 2 and free:
            yield pawns, side, f"{names(pawns)}의 폰이 나란하고 {iga(names(free))} 더 나아갈 수 있어요"


@board_word("vanished_center", "배니시드 센터", "Vanished Center", "가운데 두 파일에서 폰이 모두 사라진 것.", "사라진 중앙")
def _vanished(b: chess.Board) -> Iterable[Hit]:
    if b.pawns and not b.pawns & (chess.BB_FILE_D | chess.BB_FILE_E):
        yield (), None, "d파일과 e파일에 폰이 하나도 없어요"


def _rams(b: chess.Board) -> list[tuple[chess.Square, chess.Square]]:
    """서로 맞부딪혀 막힌 폰 쌍."""
    return [(p, p + 8) for p in b.pieces(PAWN, True) if b.piece_at(p + 8) == chess.Piece(PAWN, False)]


@board_word("closed_position", "클로즈드 포지션", "Closed Position", "가운데 폰들이 맞물려 줄이 거의 막힌 판. 돌아가는 기동이 많고 나이트가 좋다.", "닫힌 판")
def _closed(b: chess.Board) -> Iterable[Hit]:
    mid = [r for r in _rams(b) if 2 <= chess.square_file(r[0]) <= 5]
    if len(mid) >= 2 and not any(not b.pawns & chess.BB_FILES[f] for f in (2, 3, 4, 5)):
        yield [s for r in mid for s in r], None, f"{', '.join(lane(chess.square_file(r[0])) for r in mid)}에서 폰이 맞물려 줄이 막혀 있어요"


@board_word("blocked_position", "블록드 포지션", "Blocked Position", "폰이 거의 다 맞물려 어느 쪽도 뚫고 나가기 어려운 판.", "막힌 판")
def _blocked(b: chess.Board) -> Iterable[Hit]:
    rams = _rams(b)
    if len(rams) >= 4 and 2 * len(rams) >= 0.7 * chess.popcount(b.pawns):
        yield [s for r in rams for s in r], None, f"폰 {len(rams)}쌍이 맞물려서 밀 수 있는 폰이 거의 없어요"


@board_word("open_position", "오픈 포지션", "Open Position", "가운데 폰이 바뀌어 사라지고 줄이 트인 판. 비숍과 룩이 좋고 한 수의 값이 크다.", "열린 판")
def _open_position(b: chess.Board) -> Iterable[Hit]:
    bare = [f for f in range(8) if not b.pawns & chess.BB_FILES[f]]
    if b.pawns and {3, 4} & set(bare) and not [r for r in _rams(b) if chess.square_file(r[0]) in (3, 4)]:
        yield (), None, f"{', '.join(lane(f) for f in bare)}에 폰이 없고 가운데에 맞물린 폰도 없어요"


@board_word("control_center", "중앙 통제", "Control of the Center", "가운데 네 칸을 상대보다 더 많이 겨누고 차지하는 것.", "중앙 장악")
def _control(b: chess.Board) -> Iterable[Hit]:
    held = {c: center_control(b, c) for c in BOTH}
    for side in BOTH:
        if len(held[side]) - len(held[not side]) >= 2:
            yield held[side], side, f"가운데 네 칸 가운데 {eul(names(list(held[side])))} {iga(me(side))} 쥐고 있어요"


@board_word("occupation", "오큐페이션", "Occupation", "가운데 칸에 기물이나 폰을 직접 세워 차지하는 것.", "점거")
def _occupation(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        held = [s for s in CENTER & b.occupied_co[side]]
        if held:
            yield held, side, f"{iga(me(side))} 가운데의 {eul(names(held))} 차지했어요"


def _central(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    return f"{iga(piece(b, s))} 가운데에 서 있어서 {len(b.attacks(s))}칸을 봐요" if s in CENTER and (b.piece_type_at(s) != KING or is_endgame(b)) else None


board_word("centralization", "중앙화", "Centralization", "기물이나 엔드게임의 킹을 가운데로 데려와 여러 곳에 힘을 쓰게 하는 것.", "센트럴라이제이션")(_each(_central, KNIGHT, BISHOP, ROOK, QUEEN, KING))


def _octo(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    reach = [t for t in b.attacks(s) if b.color_at(t) != c]
    return f"{chess.square_name(s)}에서 쫓기지 않고 {len(reach)}칸을 눌러요" if rank_of(s, c) in (4, 5) and 2 <= chess.square_file(s) <= 5 and len(reach) >= 6 and not hunters(b, s, not c) else None


board_word("octopus", "옥토퍼스", "Octopus", "상대 진영 깊숙이 자리 잡고 사방의 칸을 누르는 나이트.", "문어 나이트")(_each(_octo, KNIGHT))


# --- 공간과 활동성 ----------------------------------------------------------------------


def _ground(b: chess.Board, side: chess.Color) -> chess.SquareSet:
    """제 폰들보다 뒤에 있거나 폰이 지키는, 가운데 쪽 칸."""
    found = chess.SquareSet()
    for f in range(1, 7):
        pawns = [rank_of(p, side) for p in b.pieces(PAWN, side) & chess.SquareSet(chess.BB_FILES[f])]
        for r in range(1, max(pawns, default=1) + 1):
            found.add(chess.square(f, r if side else 7 - r))
    return found


@board_word("space_advantage", "공간 우위", "Space Advantage", "폰이 더 나아가 있어서 그 뒤에서 기물이 움직일 자리가 상대보다 넓은 것.", "스페이스", "공간")
def _space(b: chess.Board) -> Iterable[Hit]:
    room = {c: len(_ground(b, c)) for c in BOTH}
    for side in BOTH:
        if room[side] - room[not side] >= 4 and not is_endgame(b):
            far = sorted(b.pieces(PAWN, side), key=lambda p: -rank_of(p, side))[:2]
            yield far, side, f"{names(far)}까지 나간 폰 뒤로 {me(side)} 기물이 쓸 자리가 {foe(side)}보다 넓어요"


def _liberty(b: chess.Board, side: chess.Color) -> float:
    spots = [s for s in own(b, side, KNIGHT, BISHOP, ROOK)]
    return sum(len(exits(b, s)) for s in spots) / max(1, len(spots))


@board_word("cramped", "크램프트", "Cramped", "자리가 좁아 제 기물끼리 길을 막는 것.", "비좁음")
def _cramped(b: chess.Board) -> Iterable[Hit]:
    room = {c: len(_ground(b, c)) for c in BOTH}
    for side in BOTH:
        stuck = [s for s in own(b, side, KNIGHT, BISHOP, ROOK) if len(exits(b, s)) <= 2]
        if room[not side] - room[side] >= 4 and len(stuck) >= 3 and _liberty(b, side) < _liberty(b, not side) and not is_endgame(b):
            yield stuck, side, f"{names(stuck)}의 기물이 갈 수 있는 칸이 둘도 안 되거나 겨우 둘이에요"


@board_word("bind", "바인드", "Bind", "앞선 폰과 기물로 상대의 폰 브레이크를 눌러 숨통을 조이는 것.", "조임")
def _bind(b: chess.Board) -> Iterable[Hit]:
    room = {c: len(_ground(b, c)) for c in BOTH}
    for side in BOTH:
        free = [(p, g) for p, g in breaks(b, not side) if best_exchange(_moved(b, p, g), g) <= 0]
        front = [p for p in b.pieces(PAWN, side) & WIDE if rank_of(p, side) >= 3]
        if room[side] - room[not side] >= 4 and len(front) >= 2 and not free and not is_endgame(b):
            yield front, side, f"{names(front)}의 폰이 눌러서 {foe(side)}이 안전하게 밀어 맞부딪힐 폰이 없어요"


def _moved(b: chess.Board, a: chess.Square, z: chess.Square) -> chess.Board:
    """a의 폰을 z로 옮기고 상대 차례로 만든 판."""
    then = b.copy(stack=False)
    man = then.remove_piece_at(a)
    then.set_piece_at(z, man)
    then.turn, then.ep_square = not (man.color if man else b.turn), None
    return then


@board_word("maroczy_bind", "마로치 바인드", "Maroczy Bind", "c4와 e4의 폰으로 d5를 눌러 상대의 d5 밀기를 막는 구조.")
def _maroczy(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        if _has(b, side, "c4 e4") and 3 not in pawn_files(b, side) and 2 not in pawn_files(b, not side) and _has_any(b, not side, "d6 d7", flip=side):
            yield [_at(x, side) for x in ("c4", "e4")], side, f"{names([_at('c4', side), _at('e4', side)])}의 폰이 {eul(chess.square_name(_at('d5', side)))} 함께 눌러요"


@board_word("mobility", "기동성", "Mobility", "기물이 안전하게 갈 수 있는 칸의 수.", "모빌리티")
def _mobility(b: chess.Board) -> Iterable[Hit]:
    free = {c: sum(len(exits(b, s)) for s in officers(b, c)) for c in BOTH}
    for side in BOTH:
        if free[side] >= free[not side] + 10 and free[side] >= 1.4 * free[not side]:
            yield (), side, f"{me(side)} 기물이 안전하게 갈 수 있는 칸은 {free[side]}곳, {foe(side)}은 {free[not side]}곳이에요"


def _busy(b: chess.Board, s: chess.Square, c: chess.Color) -> int:
    """상대 진영 쪽으로 누르는 칸의 수."""
    return sum(rank_of(t, c) >= 4 for t in b.attacks(s) if b.color_at(t) != c)


_AVERAGE = {KNIGHT: 3, BISHOP: 4, ROOK: 6, QUEEN: 9}


def _active(b: chess.Board, s: chess.Square, c: chess.Color) -> str | None:
    hit = _busy(b, s, c)
    return f"상대 쪽 칸 {hit}곳을 눌러요" if hit >= _AVERAGE[b.piece_type_at(s) or KNIGHT] and not _enprise(b, s, c) else None


board_word("active", "액티브", "Active", "상대 진영의 칸을 많이 누르는 기물.", "활발한 기물")(_each(_active, KNIGHT, BISHOP, ROOK, QUEEN))
board_word("passive", "패시브", "Passive", "갈 곳이 거의 없이 지키기만 하는 기물.", "소극적인 기물")(_term("passive"))


@board_word("activity", "활동성", "Piece Activity", "기물들이 상대 쪽 칸을 얼마나 누르는가.", "기물 활동성")
def _activity(b: chess.Board) -> Iterable[Hit]:
    hit = {c: sum(_busy(b, s, c) for s in officers(b, c)) for c in BOTH}
    for side in BOTH:
        if hit[side] >= hit[not side] + 8 and hit[side] >= 1.5 * hit[not side]:
            yield (), side, f"{me(side)} 기물은 상대 쪽 칸을 {hit[side]}번 누르고, {foe(side)} 기물은 {hit[not side]}번 눌러요"


@board_word("coordination", "기물 조화", "Coordination", "기물 셋 이상이 같은 목표를 함께 겨누는 것.", "협응")
def _coordination(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        king = b.king(not side)
        ring = chess.SquareSet(chess.BB_KING_ATTACKS[king]) if king is not None else chess.SquareSet()
        aims = [s for s in chess.SquareSet(b.occupied_co[not side] & ~b.kings) | ring if b.color_at(s) != side]
        best = max(aims, key=lambda s: len([a for a in b.attackers(side, s) if b.piece_type_at(a) not in (PAWN, KING)]), default=None)
        crew = [] if best is None else [a for a in b.attackers(side, best) if b.piece_type_at(a) not in (PAWN, KING)]
        if best is not None and len(crew) >= 3:
            yield (*crew, best), side, f"{names(crew)}의 기물이 함께 {eul(piece(b, best))} 겨눠요"


@board_word("harmony", "하모니", "Harmony", "기물과 폰이 서로 길을 막지 않는 것.", note="넓게 쓰는 말이다. 여기서는 갈 곳이 모자란 기물도, 제 폰에 막힌 비숍도 없을 때만 쓴다.")
def _harmony(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        crew = officers(b, side)
        if len(crew) >= 4 and all(len(exits(b, s)) >= 4 for s in crew) and not any(holds(TERMS["bad_bishop"], b, s, side) for s in crew):
            yield crew, side, f"{me(side)} 기물 {len(crew)}개가 모두 네 칸 넘게 편히 움직일 수 있어요"


@board_word("overextended", "오버익스텐디드", "Overextended", "너무 멀리 나가서 폰으로 받쳐 줄 수 없고 오히려 공격받는 폰.", "지나치게 나간 폰")
def _overextended(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        for p in b.pieces(PAWN, side):
            hits, guards = b.attackers(not side, p), b.attackers(side, p)
            if rank_of(p, side) in (4, 5) and not hunters(b, p, side) and hits and len(hits) >= len(guards) and not is_passed(b, p, side):
                yield (p,), side, f"{iga(piece(b, p))} 멀리 나가 있어 받쳐 줄 제 폰이 없고, {len(hits)}개가 노려요"


# --- 킹 ------------------------------------------------------------------------------

board_word("back_rank_tactic", "백랭크 약점", "Back-Rank Weakness", "킹이 첫 줄에서 위로 나갈 칸이 없고 그 줄을 지키는 기물도 모자란 것.", "백 랭크 약점")(_term("back_rank"))
board_word("exposed_king", "노출된 킹", "Exposed King", "앞을 막아 줄 폰이 없어 공격에 그대로 드러난 킹.", "열린 킹")(
    lambda b: [*_term("exposed_king")(b), *(h for h in _term("king_center")(b) if h[1] is not None and _bare_center(b, h[1]))]
)


def _bare_center(b: chess.Board, side: chess.Color) -> bool:
    king = b.king(side)
    return king is not None and not b.pieces(PAWN, side) & file_of(king) and bool(b.pieces(QUEEN, not side))


@board_word("pawn_shield", "폰 방패", "Pawn Shield", "옆으로 피한 킹 앞을 막아 주는 폰들.", "킹 앞의 폰")
def _shield(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        king = b.king(side)
        if king is None or rank_of(king, side) > 1 or chess.square_file(king) in (3, 4):
            continue
        wall = [p for p in b.pieces(PAWN, side) if abs(chess.square_file(p) - chess.square_file(king)) <= 1 and 1 <= rank_of(p, side) - rank_of(king, side) <= 2]
        if len(wall) >= 2:
            yield wall, side, f"{names(wall)}의 폰이 {me(side)} 킹 앞을 막아 줘요"


@board_word("king_safety", "킹 안전", "King Safety", "킹 앞의 폰과 둘레의 지키는 기물이 상대의 공격을 막을 만한가.", "킹의 안전")
def _safety(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        king = b.king(side)
        if king is None:
            continue
        ring = chess.SquareSet(chess.BB_KING_ATTACKS[king])
        foes = {a for s in ring for a in b.attackers(not side, s) if b.piece_type_at(a) not in (PAWN, KING)}
        if not shield_gaps(b, side) and len(foes) <= 1 and chess.square_file(king) not in (3, 4) and not is_endgame(b):
            yield (king,), side, f"{me(side)} 킹 앞의 폰이 제자리에 있고, 둘레를 겨누는 {foe(side)} 기물이 {len(foes)}개예요"


@board_word("flight_square", "탈출 칸", "Flight Square", "체크를 받았을 때 킹이 피할 수 있는 안전한 칸.", "도망칠 칸", "숨을 칸")
def _flight(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        king = b.king(side)
        out = [] if king is None else [s for s in b.attacks(king) if b.color_at(s) != side and not b.attackers(not side, s)]
        if out:
            yield out, side, f"{me(side)} 킹은 {ro(names(out[:3]))} 피할 수 있어요"


@board_word("opposite_castling", "반대쪽 캐슬링", "Opposite-Side Castling", "두 킹이 서로 반대쪽 날개로 피해 있는 것. 서로 폰을 밀어 공격하기 쉽다.")
def _opposite(b: chess.Board) -> Iterable[Hit]:
    w, k = b.king(True), b.king(False)
    if w is None or k is None or is_endgame(b) or rank_of(w, True) > 1 or rank_of(k, False) > 1:
        return
    f, g = chess.square_file(w), chess.square_file(k)
    if (f <= 2 and g >= 6) or (f >= 6 and g <= 2):
        yield (w, k), None, f"백 킹은 {lane(f)}, 흑 킹은 {lane(g)}에 있어요"


@board_word("bare_king", "맨 킹", "Bare King", "다른 기물과 폰을 모두 잃고 홀로 남은 킹.", "벌거벗은 킹")
def _bare_king(b: chess.Board) -> Iterable[Hit]:
    for side in BOTH:
        if own(b, side) == [b.king(side)]:
            yield own(b, side), side, f"{me(side)}에게는 킹만 남았어요"


# --- 이름난 폰 구조 ----------------------------------------------------------------------


def _at(name: str, side: chess.Color) -> chess.Square:
    """백이 가진 모양으로 적은 칸을, 흑이 가졌을 때의 칸으로 뒤집는다."""
    square = chess.parse_square(name)
    return square if side else chess.square_mirror(square)


def _has(b: chess.Board, owner: chess.Color, cells: str, flip: chess.Color | None = None) -> bool:
    side = owner if flip is None else flip
    return all(b.piece_at(_at(c, side)) == chess.Piece(PAWN, owner) for c in cells.split())


def _has_any(b: chess.Board, owner: chess.Color, cells: str, flip: chess.Color) -> bool:
    return any(b.piece_at(_at(c, flip)) == chess.Piece(PAWN, owner) for c in cells.split())


def _structure(mine: str, mine_no: str, theirs: str, theirs_no: str, why: str) -> Look:
    """백이 mine을, 흑이 theirs를 가진 구조. 색을 뒤집은 것도 찾는다. why의 {x}는 첫째 편, {y}는 상대."""

    def look(b: chess.Board) -> Iterable[Hit]:
        for side in BOTH:
            gone = not {chess.FILE_NAMES.index(f) for f in mine_no} & pawn_files(b, side) and not {chess.FILE_NAMES.index(f) for f in theirs_no} & pawn_files(b, not side)
            if gone and _has(b, side, mine) and _has(b, not side, theirs, flip=side):
                spots = [_at(c, side) for c in (mine + " " + theirs).split()]
                yield spots, side, why.format(x=me(side), y=foe(side), d5=eul(chess.square_name(_at("d5", side))), d5n=wa(chess.square_name(_at("d5", side))), d6=chess.square_name(_at("d6", side)), e5=eul(chess.square_name(_at("e5", side))), c=lane(2))

    return look


board_word("carlsbad_structure", "칼스바드 구조", "Carlsbad Structure", "퀸스 갬빗 교환 변형의 구조. 한쪽은 d4와 e3, 다른 쪽은 c6과 d5에 폰이 있고, c파일과 e파일이 반쯤 열린다. 마이너리티 어택이 대표 계획이다.", "카를스바트 구조")(
    _structure("d4 e3", "c", "c6 d5", "e", "{x}은 {c}을, {y}은 e파일을 반쯤 열린 줄로 써요. {x}은 b폰을 밀어 c폰을 약하게 만드는 계획이 있어요")
)
board_word("caro_formation", "카로 구조", "Caro Formation", "한쪽의 e폰과 상대의 d폰이 바뀌어, d4 폰이 c6과 e6의 폰과 마주 선 구조.")(
    _structure("d4", "e", "c6 e6", "d", "{x}의 폰이 가운데에서 더 넓은 자리를 차지하고, {y}은 c폰을 밀어 그 폰에 맞부딪힐 수 있어요")
)
board_word("slav_formation", "슬라브 구조", "Slav Formation", "한쪽의 c폰과 상대의 d폰이 바뀌어, d4와 e3의 폰이 c6과 e6의 폰과 마주 선 구조.")(
    _structure("d4 e3", "c", "c6 e6", "d", "{x}은 반쯤 열린 {c}을 쓸 수 있고, {y}은 c폰이나 e폰을 밀어 맞부딪힐 수 있어요")
)
board_word("boleslavsky_hole", "볼레슬랍스키 홀", "Boleslavsky Hole", "시실리안에서 흑이 e5로 밀어 d5가 구멍이 되고 d6 폰이 뒤처진 구조.")(
    _structure("e4", "d", "d6 e5", "c", "{y} 폰이 {d5} 지킬 수 없고 {d6} 폰이 뒤처져 있어요")
)
board_word("scheveningen_formation", "스헤베닝언 구조", "Scheveningen Formation", "시실리안에서 흑 폰이 d6과 e6에 나란히 서서 e4 폰을 마주 보는 구조.")(
    _structure("e4", "d", "d6 e6", "c", "{y}의 두 폰이 {d5n} {e5} 지키고, {x}은 더 넓은 자리를 써요")
)
board_word("hedgehog", "헤지호그", "Hedgehog", "a6, b6, d6, e6에 폰을 낮게 세우고 뒤에서 기다리다 b5나 d5로 튀어나오는 구조.", "고슴도치")(
    _structure("c4 e4", "d", "a6 b6 d6 e6", "c", "{y}의 폰 넷이 셋째 줄에 낮게 서서 버티고, {x}은 더 넓은 자리를 써요")
)
board_word("benoni_formation", "베노니 구조", "Benoni Formation", "한쪽은 d5와 e4, 다른 쪽은 c5와 d6에 폰이 있는 구조. 가운데 공간과 퀸사이드 폰 우위가 맞선다.", note="이 사전을 만들 때 참고한 백과사전은 흑의 e6 폰까지 넣었다. 흔히 쓰는 뜻은 e폰과 d폰을 바꾼 뒤라서, e6 폰은 있어도 없어도 되는 것으로 보았다.")(
    _structure("d5 e4", "c", "c5 d6", "", "{x}은 가운데에서 더 넓은 자리를, {y}은 퀸사이드에서 더 많은 폰을 가졌어요")
)


@board_word("pawn_structure", "폰 구조", "Pawn Structure", "폰들이 놓인 모양 전체. 어디를 공략하고 어디로 밀지를 정한다.", "폰 스트럭처")
def _pawn_structure(b: chess.Board) -> Iterable[Hit]:
    if b.pawns:
        yield list(chess.SquareSet(b.pawns)), None, f"백 폰은 {names(list(b.pieces(PAWN, True))) if b.pieces(PAWN, True) else '없고'}, 흑 폰은 {names(list(b.pieces(PAWN, False))) if b.pieces(PAWN, False) else '없는 것'}이에요"


__all__ = ["CENTER", "WIDE", "breaks", "file_of", "force", "forward", "is_endgame", "lane", "material", "officers", "own", "passers", "pawn_files", "shade"]
