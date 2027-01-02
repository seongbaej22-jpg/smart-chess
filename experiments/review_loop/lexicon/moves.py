"""수 하나로 확인하는 말. 두기 전과 둔 뒤의 판만 본다."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, exchange_gain
from app.analyzer.position_factors import shield_gaps
from experiments.review_loop.ask.acts import _break, _lift, _luft, _minority, _storm
from experiments.review_loop.lexicon.shape import (
    BISHOP,
    CENTER,
    KING,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    file_of,
    forward,
    is_endgame,
    lane,
    material,
    officers,
    own,
    pawn_files,
)
from experiments.review_loop.lexicon.word import (
    SLIDERS,
    Hit,
    Step,
    eul,
    foe,
    iga,
    me,
    move_word,
    names,
    piece,
    ro,
    wa,
)
from experiments.review_loop.outlook.weak import rank_of

Old = Callable[[chess.Board, chess.Board, chess.Move], str]


def _act(old: Old) -> Callable[[Step], Iterable[Hit]]:
    """문답에서 쓰는 수의 용어를 그대로."""

    def look(s: Step) -> Iterable[Hit]:
        if why := old(s.board, s.then, s.move):
            yield (s.move.to_square,), s.side, why

    return look


def after(s: Step) -> str:
    """옮긴 뒤의 기물 이름."""
    return piece(s.then, s.move.to_square)


def hit(b: chess.Board, square: chess.Square) -> list[chess.Square]:
    """그 기물이 노리는, 잡으면 이득인 상대 기물과 킹."""
    side = b.color_at(square)
    ready = b.copy(stack=False)
    ready.turn, ready.ep_square = bool(side), None
    found = []
    for t in b.attacks(square) & b.occupied_co[not side]:
        if b.piece_type_at(t) == KING:
            found.append(t)
        else:
            takes = [chess.Move(square, t, p) for p in ((QUEEN,) if b.piece_type_at(square) == PAWN and chess.square_rank(t) in (0, 7) else (None,))]
            if any(m in ready.pseudo_legal_moves and exchange_gain(ready, m) >= 80 for m in takes):
                found.append(t)
    return sorted(found, key=lambda t: -PIECE_VALUES.get(b.piece_type_at(t) or PAWN, 10_000))


def safe(s: Step) -> bool:
    """옮긴 기물이 그냥 잡히지 않나."""
    return best_exchange(s.then, s.move.to_square) <= 0


# --- 규칙의 수 ------------------------------------------------------------------------


@move_word("legal_move", "합법수", "Legal Move", "규칙에 맞는 수. 둔 뒤에 제 킹이 체크에 걸려 있으면 안 된다.", "규칙에 맞는 수")
def _legal(s: Step) -> Iterable[Hit]:
    if s.board.is_legal(s.move):
        yield (s.move.to_square,), s.side, "규칙에 맞는 수예요"


@move_word("illegal_move", "불법수", "Illegal Move", "규칙에 어긋나서 둘 수 없는 수.", "규칙에 어긋난 수")
def _illegal(s: Step) -> Iterable[Hit]:
    from app.analyzer.fact_extractor import explain_illegal_move

    if not s.board.is_legal(s.move):
        why = "둘 수 없는 수예요"
        if s.board.piece_at(s.move.from_square) is not None and (fact := explain_illegal_move(s.board, s.move)):
            why = fact.description.rstrip(".")
        yield (s.move.to_square,), s.side, why


@move_word("castling", "캐슬링", "Castling", "킹을 룩 쪽으로 두 칸 옮기고 룩을 킹 너머로 넘기는 수. 킹을 피하게 하고 룩을 꺼낸다.")
def _castle(s: Step) -> Iterable[Hit]:
    if s.board.is_castling(s.move):
        yield (s.move.to_square,), s.side, "킹을 가운데에서 옮기고 룩을 꺼내요"


@move_word("castling_into_it", "위험으로 캐슬링", "Castling Into It", "캐슬링한 쪽이 오히려 상대 공격이 모인 곳인 것.")
def _into(s: Step) -> Iterable[Hit]:
    if not s.board.is_castling(s.move):
        return
    then, king = s.then, s.move.to_square
    ring = chess.SquareSet(chess.BB_KING_ATTACKS[king])
    foes = sorted({a for q in ring for a in then.attackers(not s.side, q) if then.piece_type_at(a) not in (PAWN, KING)})
    if shield_gaps(then, s.side) and len(foes) >= 2 or len(foes) >= 3:
        yield (king,), s.side, f"그쪽은 {foe(s.side)}의 {names(foes)} 기물이 이미 겨누고 있어요"


@move_word("artificial_castling", "인공 캐슬링", "Artificial Castling", "캐슬링 대신 킹과 룩을 따로 옮겨 캐슬링한 것과 같은 자리를 만드는 것.", "수동 캐슬링")
def _artificial(s: Step) -> Iterable[Hit]:
    if s.board.is_castling(s.move) or s.kind not in (KING, ROOK):
        return
    def done(b: chess.Board) -> bool:
        king = b.king(s.side)
        if king is None or rank_of(king, s.side) > 1:
            return False
        f = chess.square_file(king)
        row = 0 if s.side else 56
        return (f >= 6 and bool(b.pieces(ROOK, s.side) & chess.SquareSet([row + 5, row + 4]))) and b.piece_type_at(row + 7) != ROOK or (f <= 2 and bool(b.pieces(ROOK, s.side) & chess.SquareSet([row + 3]))) and b.piece_type_at(row) != ROOK
    if done(s.then) and not done(s.board) and not s.board.has_castling_rights(s.side) and not is_endgame(s.board):
        yield (s.move.to_square,), s.side, "캐슬링하지 않고도 킹은 옆으로 피하고 룩은 가운데로 나왔어요"


@move_word("en_passant", "앙파상", "En Passant", "두 칸 나아가 바로 옆에 온 상대 폰을, 한 칸만 나온 것처럼 잡는 수. 바로 다음 수에만 된다.")
def _ep(s: Step) -> Iterable[Hit]:
    if s.board.is_en_passant(s.move):
        yield (s.move.to_square,), s.side, "방금 두 칸 나아간 폰을 지나가는 길에서 잡아요"


@move_word("passar_battaglia", "파사르 바탈리아", "Passar Battaglia", "앙파상이 없던 옛 규칙. 두 칸 나아가며 상대 폰이 지키는 칸을 그냥 지나칠 수 있었다.", note="지금은 없는 규칙이다. 옛 규칙이라면 그냥 지나갔을 두 칸 밀기를 찾는다.")
def _battaglia(s: Step) -> Iterable[Hit]:
    if s.kind == PAWN and chess.square_distance(s.move.from_square, s.move.to_square) == 2 and s.then.has_legal_en_passant():
        yield (s.move.to_square,), s.side, "옛 규칙이라면 그냥 지나갔겠지만, 지금은 앙파상으로 잡힐 수 있어요"


@move_word("promotion", "프로모션", "Promotion", "끝줄에 닿은 폰을 퀸, 룩, 비숍, 나이트 가운데 하나로 바꾸는 것.", "승격")
def _promotion(s: Step) -> Iterable[Hit]:
    if s.move.promotion:
        yield (s.move.to_square,), s.side, f"폰이 끝줄에 닿아 {ro(after(s).split()[-1])} 바뀌어요"


@move_word("queening", "퀸 승격", "Queening", "폰을 퀸으로 승격시키는 것.", "퀴닝")
def _queening(s: Step) -> Iterable[Hit]:
    if s.move.promotion == QUEEN:
        yield (s.move.to_square,), s.side, "폰이 끝줄에 닿아 퀸이 돼요"


@move_word("underpromotion", "언더프로모션", "Underpromotion", "퀸 대신 룩, 비숍, 나이트로 승격하는 것. 스테일메이트를 피하거나 나이트 체크가 필요할 때 쓴다.", "낮은 승격")
def _under(s: Step) -> Iterable[Hit]:
    if s.move.promotion and s.move.promotion != QUEEN:
        queen = Step(s.board, chess.Move(s.move.from_square, s.move.to_square, QUEEN)).then
        why = "퀸으로 바꾸면 스테일메이트가 돼서예요" if queen.is_stalemate() else "나이트로 바꿔야 바로 체크할 수 있어서예요" if s.move.promotion == KNIGHT and s.then.is_check() and not queen.is_check() else "퀸이 아닌 기물로 바꿔요"
        yield (s.move.to_square,), s.side, why


@move_word("capture", "잡기", "Capture", "상대 기물이 있는 칸으로 가서 그 기물을 없애는 수.")
def _capture(s: Step) -> Iterable[Hit]:
    if s.board.is_capture(s.move):
        prey = piece(s.board, s.move.to_square) if s.board.piece_at(s.move.to_square) else f"{chess.square_name(s.move.to_square)} 옆의 폰"
        yield (s.move.to_square,), s.side, f"{eul(prey)} 잡아요"


@move_word("push", "푸시", "Push", "폰을 잡지 않고 앞으로 미는 것.", "밀기")
def _push(s: Step) -> Iterable[Hit]:
    if s.kind == PAWN and not s.board.is_capture(s.move):
        yield (s.move.to_square,), s.side, f"{piece(s.board, s.move.from_square)}을 {ro(chess.square_name(s.move.to_square))} 밀어요"


# --- 폰의 수 ------------------------------------------------------------------------

move_word("pawn_break", "폰 브레이크", "Pawn Break", "폰을 밀어 상대 폰과 맞부딪히게 하는 수. 줄을 열거나 상대 폰 구조를 흔든다.", "폰 돌파구")(_act(_break))
move_word("pawn_lever", "폰 레버", "Pawn Lever", "폰을 밀어 상대 폰과 서로 잡을 수 있게 만드는 수. 상대가 잡을지 지나갈지 골라야 한다.", "레버")(_act(_break))
move_word("pawn_storm", "폰 스톰", "Pawn Storm", "제 킹과 먼 쪽의 폰들을 밀어 상대 킹 앞을 허무는 것.", "폰 폭풍")(_act(_storm))
move_word("minority_attack", "마이너리티 어택", "Minority Attack", "폰이 적은 쪽에서 폰을 밀어, 많은 쪽에 약한 폰을 남기는 계획.", "소수파 공격")(_act(_minority))
move_word("rook_lift", "룩 리프트", "Rook Lift", "룩을 셋째 줄이나 넷째 줄로 올려 옆으로 움직이게 하는 것.")(_act(_lift))
move_word("luft", "루프트", "Luft", "캐슬링한 킹 앞의 가장자리 폰을 밀어 나갈 칸을 만드는 것.", "숨구멍")(_act(_luft))


@move_word("break", "브레이크", "Break", "막힌 구조를 여는 폰의 밀기나 잡기.", "돌파구")
def _any_break(s: Step) -> Iterable[Hit]:
    if why := _break(s.board, s.then, s.move):
        yield (s.move.to_square,), s.side, why
    elif s.kind == PAWN and s.board.is_capture(s.move) and s.board.piece_type_at(s.move.to_square) == PAWN:
        was, now = (not b.pawns & chess.BB_FILES[chess.square_file(s.move.from_square)] for b in (s.board, s.then))
        if now and not was:
            yield (s.move.to_square,), s.side, f"폰을 잡으면서 {iga(lane(chess.square_file(s.move.from_square)))} 열려요"


@move_word("can_opener", "캔 오프너", "Can Opener", "킹사이드로 캐슬링한 상대에게 h폰을 밀고 들어가 킹 옆의 줄을 여는 공격.")
def _can(s: Step) -> Iterable[Hit]:
    king = s.board.king(not s.side)
    if king is not None and s.kind == PAWN and chess.square_file(s.move.to_square) == 7 and rank_of(s.move.to_square, s.side) in (3, 4) and chess.square_file(king) >= 6 and rank_of(king, not s.side) <= 1 and not s.board.is_capture(s.move):
        g = chess.square(6, 5 if s.side else 2)
        mine = s.board.king(s.side)
        if s.board.piece_at(g) == chess.Piece(PAWN, not s.side) and (mine is None or chess.square_file(mine) <= 4):
            yield (s.move.to_square, g), s.side, f"h폰으로 {eul(piece(s.board, g))} 부딪쳐 {foe(s.side)} 킹 옆의 h파일을 열려고 해요"


def _chased(s: Step) -> list[chess.Square]:
    return [] if s.kind != PAWN or not safe(s) else [t for t in s.then.attacks(s.move.to_square) & s.then.occupied_co[not s.side] if s.then.piece_type_at(t) not in (PAWN, KING)]


for _key, _name, _en, _means in (
    ("kick", "킥", "Kick", "폰으로 상대 기물을 공격해 좋은 자리에서 쫓아내는 것."),
    ("harry", "해리", "Harry", "상대 기물이나 폰을 공격해 계속 귀찮게 하는 것. 흔히 폰으로 기물을 쫓을 때 쓴다."),
):
    move_word(_key, _name, _en, _means)(lambda s: [((s.move.to_square, t), s.side, f"폰으로 {eul(piece(s.then, t))} 쫓아요") for t in _chased(s)[:1]])


@move_word("put_the_question", "풋 더 퀘스천", "Put the Question", "나이트를 묶은 비숍을 룩 폰으로 건드려, 잡을지 물러날지 정하게 하는 수.", "비숍에게 묻기")
def _question(s: Step) -> Iterable[Hit]:
    for t in _chased(s):
        held = [n for n in s.then.attacks(t) & s.then.pieces(KNIGHT, s.side)]
        if s.then.piece_type_at(t) == BISHOP and chess.square_file(s.move.to_square) in (0, 7) and held:
            yield (s.move.to_square, t), s.side, f"{eul(piece(s.then, held[0]))} 누르는 {piece(s.then, t)}에게 잡을지 물러날지 물어요"


# --- 기물의 수 -----------------------------------------------------------------------


@move_word("mysterious_rook_move", "미스터리어스 룩 무브", "Mysterious Rook Move", "아직 닫힌 파일에 룩을 미리 놓는 수. 상대가 그 줄을 열면 곧바로 힘을 쓴다.", "수수께끼 룩")
def _mysterious(s: Step) -> Iterable[Hit]:
    f = chess.square_file(s.move.to_square)
    if s.kind == ROOK and not s.board.is_capture(s.move) and rank_of(s.move.to_square, s.side) == 0 and f in pawn_files(s.board, s.side) and f in pawn_files(s.board, not s.side) and f != chess.square_file(s.move.from_square) and not s.then.is_check():
        foe_pawn = [p for p in s.board.pieces(PAWN, not s.side) if abs(chess.square_file(p) - f) <= 1 and rank_of(p, not s.side) in (1, 2, 3)]
        front = [p for p in s.board.pieces(PAWN, s.side) & file_of(s.move.to_square)]
        if foe_pawn and front and not s.then.attacks(s.move.to_square) & s.then.occupied_co[not s.side]:
            yield (s.move.to_square,), s.side, f"{lane(f)}은 아직 닫혀 있지만, 열리면 룩이 바로 힘을 써요"


@move_word("unpinning", "언피닝", "Unpinning", "핀에 걸린 기물을 풀어 주는 것. 건 기물을 쫓거나, 사이를 막거나, 뒤의 기물을 비킨다.", "핀 풀기")
def _unpin(s: Step) -> Iterable[Hit]:
    from app.analyzer.fact_extractor import find_pins

    color = "white" if s.side else "black"
    was = {(p.pinned.square, p.behind.kind): p for p in find_pins(s.board) if p.pinned.side.value == color}
    now = {p.pinned.square for p in find_pins(s.then)}
    for (square, _), pin in was.items():
        at = chess.parse_square(square)
        if at != s.move.from_square and square not in now and s.then.color_at(at) == s.side:
            how = "건 기물을 잡아서" if s.move.to_square == chess.parse_square(pin.pinner.square) else "뒤의 기물을 비켜서" if s.move.from_square == chess.parse_square(pin.behind.square) else "사이를 막아서"
            yield (at,), s.side, f"{how} {iga(piece(s.then, at))} 다시 움직일 수 있어요"


@move_word("interpose", "인터포즈", "Interpose", "공격이 오는 줄 사이에 기물을 넣어 막는 것.", "끼워 막기")
def _interpose(s: Step) -> Iterable[Hit]:
    king = s.board.king(s.side)
    for by in s.board.checkers():
        if king is not None and s.kind != KING and chess.between(by, king) >> s.move.to_square & 1:
            yield (s.move.to_square, by), s.side, f"{wa(piece(s.board, by))} 킹 사이를 막아요"


@move_word("cross_check", "크로스 체크", "Cross-Check", "체크를 막거나 피하면서 거꾸로 상대에게 체크하는 수.")
def _cross(s: Step) -> Iterable[Hit]:
    if s.board.is_check() and s.then.is_check():
        yield (s.move.to_square,), s.side, "체크를 막으면서 거꾸로 체크해요"


@move_word("discovered_check", "디스커버드 체크", "Discovered Check", "앞의 기물이 비키면서 뒤에 있던 기물이 체크하게 되는 것.", "디스커버 체크")
def _discovered_check(s: Step) -> Iterable[Hit]:
    behind = [c for c in s.then.checkers() if c != s.move.to_square and s.then.piece_type_at(c) in SLIDERS and not s.board.is_castling(s.move)]
    if behind:
        yield (s.move.to_square, behind[0]), s.side, f"{iga(piece(s.board, s.move.from_square))} 비키면서 뒤의 {iga(piece(s.then, behind[0]))} 체크해요"


@move_word("double_check", "더블 체크", "Double Check", "기물 둘이 한꺼번에 체크하는 것. 둘 다 막을 수 없어서 킹이 움직여야만 한다.", "이중 체크")
def _double_check(s: Step) -> Iterable[Hit]:
    by = list(s.then.checkers())
    if len(by) >= 2:
        yield by, s.side, f"{wa(piece(s.then, by[0]))} {iga(piece(s.then, by[1]))} 함께 체크해서, 킹이 움직이는 수밖에 없어요"


@move_word("collinear_move", "콜리니어 무브", "Collinear Move", "상대의 줄 기물과 마주 본 줄 위에서, 잡지 않고 그 줄을 따라 다가가거나 물러나는 수.")
def _collinear(s: Step) -> Iterable[Hit]:
    a, z = s.move.from_square, s.move.to_square
    if s.kind not in SLIDERS or s.board.is_capture(s.move):
        return
    for t in s.board.attackers(not s.side, a):
        if s.board.piece_type_at(t) in SLIDERS and chess.ray(a, t) >> z & 1 and z in s.then.attacks(t):
            yield (z, t), s.side, f"{wa(piece(s.board, t))} 마주 본 줄을 벗어나지 않고 움직여요"


@move_word("valve", "밸브", "Valve", "한 수로 줄 하나를 열면서 다른 줄 하나를 막는 것.")
def _valve(s: Step) -> Iterable[Hit]:
    """제 줄 기물의 길은 열고, 상대 줄 기물의 길은 막는다."""
    a, z = s.move.from_square, s.move.to_square
    opened = [q for q in own(s.board, s.side, *SLIDERS) if q != a and len(s.then.attacks(q) - s.board.attacks(q)) >= 2 and a in s.board.attacks(q)]
    shut = [q for q in own(s.board, not s.side, *SLIDERS) if q != z and len(s.board.attacks(q) - s.then.attacks(q)) >= 2 and z in s.board.attacks(q)]
    if opened and shut:
        yield (z, opened[0], shut[0]), s.side, f"{piece(s.board, opened[0])}의 길은 열고 {piece(s.board, shut[0])}의 길은 막아요"


@move_word("recapture", "되잡기", "Recapture", "상대가 방금 잡은 그 칸에서 다시 잡는 것.", "리캡처")
def _recapture(s: Step) -> Iterable[Hit]:
    if s.board.move_stack and s.board.is_capture(s.move):
        past = s.board.copy()
        last = past.pop()
        if past.is_capture(last) and last.to_square == s.move.to_square:
            yield (s.move.to_square,), s.side, f"{foe(s.side)}이 방금 잡은 {chess.square_name(s.move.to_square)}에서 다시 잡아요"


def menaces(s: Step) -> list[chess.Square]:
    """이 수로 새로 노리게 된, 잡으면 이득인 것. 비켜서 열린 줄의 몫도 센다."""
    then, was = s.then, {t for q in own(s.board, s.side) for t in hit(s.board, q)}
    fresh = {t for q in own(then, s.side) for t in hit(then, q)}
    return sorted(fresh - was, key=lambda t: -PIECE_VALUES.get(then.piece_type_at(t) or PAWN, 10_000))


def mates_next(b: chess.Board, side: chess.Color) -> chess.Move | None:
    """side가 한 번 더 두면 메이트인가."""
    ready = b.copy(stack=False)
    ready.turn, ready.ep_square = side, None
    if not ready.is_valid():
        return None
    for m in ready.legal_moves:
        if ready.gives_check(m):
            ready.push(m)
            done = ready.is_checkmate()
            ready.pop()
            if done:
                return m
    return None


@move_word("threat", "위협", "Threat", "다음 수에 메이트나 기물처럼 확실한 이득을 얻으려는 수. 상대는 막거나 더 큰 위협으로 맞서야 한다.")
def _threat(s: Step) -> Iterable[Hit]:
    if (mate := mates_next(s.then, s.side)) is not None and mates_next(s.board, s.side) is None and not s.then.is_check():
        yield (s.move.to_square, mate.to_square), s.side, f"다음에 {chess.square_name(mate.to_square)}에서 메이트하려고 해요"
    elif safe(s) and (prey := [t for t in menaces(s) if s.then.piece_type_at(t) != KING]):
        yield (s.move.to_square, prey[0]), s.side, f"다음에 {eul(piece(s.then, prey[0]))} 잡으려고 해요"


@move_word("forcing_move", "강제성 있는 수", "Forcing Move", "체크, 잡기, 큰 위협처럼 상대가 답할 수 있는 수를 좁히는 수. 계산할 때 먼저 본다.", "포싱 무브")
def _forcing(s: Step) -> Iterable[Hit]:
    if s.then.is_check():
        yield (s.move.to_square,), s.side, f"체크라서 {foe(s.side)}이 둘 수 있는 수가 {s.then.legal_moves.count()}개뿐이에요"
    elif s.board.is_capture(s.move):
        yield (s.move.to_square,), s.side, "기물을 잡아서 되잡거나 대신 얻을 것을 찾아야 해요"
    else:
        yield from _threat(s)


@move_word("forced_move", "강제 수", "Forced Move", "다른 수가 없어서 둘 수밖에 없는 수.", "외길 수")
def _forced(s: Step) -> Iterable[Hit]:
    if s.board.legal_moves.count() == 1:
        yield (s.move.to_square,), s.side, "둘 수 있는 수가 이것 하나뿐이에요"


@move_word("double_attack", "더블 어택", "Double Attack", "한 수로 두 가지를 한꺼번에 노리는 것. 포크도 그 가운데 하나다.", "이중 공격")
def _double(s: Step) -> Iterable[Hit]:
    prey = menaces(s) if safe(s) or s.then.is_check() else []
    if len(prey) >= 2:
        yield (s.move.to_square, *prey), s.side, f"{wa(piece(s.then, prey[0]))} {eul(piece(s.then, prey[1]))} 한꺼번에 노려요"


@move_word("counterattack", "역습", "Counterattack", "공격받은 것을 지키기만 하지 않고, 그만큼 큰 것을 맞받아 공격하는 수.", "카운터어택")
def _counter(s: Step) -> Iterable[Hit]:
    at_risk = [q for q in officers(s.board, s.side) if _hangs(s.board, q) and q != s.move.from_square]
    still = [q for q in at_risk if best_exchange(s.then, q) >= 80]
    prey = [t for t in menaces(s) if still and (s.then.piece_type_at(t) == KING or PIECE_VALUES[s.then.piece_type_at(t) or PAWN] >= PIECE_VALUES[s.then.piece_type_at(still[0]) or PAWN])]
    if prey and safe(s):
        yield (s.move.to_square, prey[0], still[0]), s.side, f"{iga(piece(s.board, still[0]))} 공격받는데, 지키는 대신 {eul(piece(s.then, prey[0]))} 노려요"


def _hangs(b: chess.Board, square: chess.Square) -> bool:
    ready = b.copy(stack=False)
    ready.turn, ready.ep_square = not b.color_at(square), None
    return best_exchange(ready, square) >= 80


@move_word("trade", "교환", "Trade", "비슷한 값의 기물을 서로 잡아 없애는 것.", "맞교환", "트레이드")
def _trade(s: Step) -> Iterable[Hit]:
    prey, back = s.board.piece_type_at(s.move.to_square), list(s.then.attackers(not s.side, s.move.to_square))
    if prey not in (None, PAWN) and back and abs(PIECE_VALUES[prey or PAWN] - PIECE_VALUES[s.kind] if s.kind != KING else 999) <= 60:
        yield (s.move.to_square,), s.side, f"{wa(piece(s.board, s.move.from_square))} {eul(piece(s.board, s.move.to_square))} 바꿔요"


@move_word("minor_exchange", "마이너 교환", "Minor Exchange", "비숍 하나와 나이트 하나를 바꾸는 것.", note="작은 기물끼리의 교환을 모두 부르는 말이 아니다. 비숍과 나이트를 바꿀 때만 쓴다.")
def _minor(s: Step) -> Iterable[Hit]:
    prey = s.board.piece_type_at(s.move.to_square)
    if {s.kind, prey} == {KNIGHT, BISHOP} and s.then.attackers(not s.side, s.move.to_square):
        yield (s.move.to_square,), s.side, f"{eul(piece(s.board, s.move.from_square))} 내주고 {eul(piece(s.board, s.move.to_square))} 잡아요"


@move_word("exchange", "익스체인지", "The Exchange", "룩과 작은 기물의 값 차이. 룩을 주고 작은 기물을 얻으면 익스체인지를 잃은 것이다.", "퀄리티", "룩과 작은 기물의 차이")
def _exchange(s: Step) -> Iterable[Hit]:
    prey, back = s.board.piece_type_at(s.move.to_square), s.then.attackers(not s.side, s.move.to_square)
    if prey == ROOK and s.kind in (KNIGHT, BISHOP) and back:
        yield (s.move.to_square,), s.side, f"{eul(piece(s.board, s.move.from_square))} 내주고 {eul(piece(s.board, s.move.to_square))} 잡아서 익스체인지를 얻어요"


@move_word("simplification", "단순화", "Simplification", "기물을 바꿔 판을 간단하게 만드는 것. 앞선 쪽이 반격을 줄이려고 쓴다.", "심플리피케이션")
def _simple(s: Step) -> Iterable[Hit]:
    ahead = material(s.board, s.side)
    if ahead >= 150 and any(True for _ in _trade(s)):
        yield (s.move.to_square,), s.side, f"기물에서 {ahead / 100:g}점 앞서 있어서, 바꿀수록 {foe(s.side)}이 반격할 힘이 줄어요"


@move_word("quiet_move", "조용한 수", "Quiet Move", "체크도 잡기도 아닌 수. 그러면서 막기 어려운 위협을 만들 때 특히 강하다.", "콰이엇 무브", note="수순의 말(quiet_blow)은 이득까지 확인한 것이고, 여기서는 수의 겉모습만 본다.")
def _quiet(s: Step) -> Iterable[Hit]:
    if not s.board.is_capture(s.move) and not s.then.is_check() and not s.move.promotion and not s.board.is_castling(s.move):
        yield (s.move.to_square,), s.side, "체크도 잡기도 아니에요"


@move_word("silent_move", "사일런트 무브", "Silent Move", "잡지도 않고 새로 노리는 것도 없는 수. 그런데도 전술의 일부일 때가 있다.")
def _silent(s: Step) -> Iterable[Hit]:
    if any(True for _ in _quiet(s)) and not menaces(s) and mates_next(s.then, s.side) is None:
        yield (s.move.to_square,), s.side, "잡지도 않고 새로 노리는 것도 없어요"


@move_word("counting_attackers", "공격자와 수비자 세기", "Counting Attackers and Defenders", "한 칸을 겨누는 기물과 지키는 기물의 수와 값을 견주어, 잡기 시작하면 누가 이득인지 셈하는 것.", "카운팅")
def _counting(s: Step) -> Iterable[Hit]:
    if s.board.is_capture(s.move) and s.board.piece_at(s.move.to_square):
        at = s.move.to_square
        a, d, gain = len(s.board.attackers(s.side, at)), len(s.board.attackers(not s.side, at)), exchange_gain(s.board, s.move)
        end = f"끝까지 바꾸면 {gain / 100:g}점 이득이에요" if gain > 0 else "끝까지 바꾸면 본전이에요" if gain == 0 else f"끝까지 바꾸면 {-gain / 100:g}점 손해예요"
        yield (at,), s.side, f"{eul(chess.square_name(at))} {me(s.side)}은 {a}개가 겨누고 {foe(s.side)}은 {d}개가 지켜요. {end}"


@move_word("shouldering", "숄더링", "Shouldering", "킹으로 상대 킹의 길을 막아 돌아가게 만드는 것.", "어깨싸움", "바디체크")
def _shoulder(s: Step) -> Iterable[Hit]:
    """킹을 옮긴 뒤 상대 킹이 통과한 폰 앞까지 가는 길이 한 수 넘게 길어졌나."""
    other = s.board.king(not s.side)
    if s.kind != KING or other is None or not is_endgame(s.board) or s.board.is_capture(s.move):
        return
    from app.analyzer.position_factors import is_passed

    for p in s.board.pieces(PAWN, True) | s.board.pieces(PAWN, False):
        side = s.board.color_at(p)
        if side is None or not is_passed(s.board, p, side):
            continue
        goal = p + forward(side)
        was, now = walk(s.board, other, goal), walk(s.then, other, goal)
        if was is not None and (now is None or now > was) and chess.square_distance(s.move.to_square, other) == 2:
            yield (s.move.to_square, other), s.side, f"{foe(s.side)} 킹이 {chess.square_name(goal)}까지 {was}수면 갔는데, 이제 " + (f"{now}수가 걸려요" if now is not None else "갈 수 없어요")
            return


def walk(b: chess.Board, king: chess.Square, goal: chess.Square) -> int | None:
    """판이 그대로라면 킹이 goal까지 몇 수에 가나."""
    side = b.color_at(king)
    bare = b.copy(stack=False)
    bare.remove_piece_at(king)
    seen, edge, count = {king}, [king], 0
    while edge and count < 12:
        if goal in edge:
            return count
        count += 1
        edge = list({t for q in edge for t in chess.SquareSet(chess.BB_KING_ATTACKS[q]) if t not in seen and b.color_at(t) != side and not bare.attackers(not side, t)})
        seen.update(edge)
    return None


@move_word("outflanking", "아웃플랭킹", "Outflanking", "킹이 마주 선 상대 킹의 옆으로 돌아 들어가는 것. 오포지션을 쥐고 있다가 쓴다.", "옆으로 돌기")
def _outflank(s: Step) -> Iterable[Hit]:
    other = s.board.king(not s.side)
    if s.kind != KING or other is None or any(officers(s.board, c) for c in chess.COLORS) or not s.board.pawns:
        return
    a, z = s.move.from_square, s.move.to_square
    up = rank_of(z, s.side) > rank_of(a, s.side)
    apart = abs(chess.square_file(z) - chess.square_file(other)) > abs(chess.square_file(a) - chess.square_file(other))
    if up and apart and abs(chess.square_file(a) - chess.square_file(other)) <= 1 and chess.square_distance(a, other) == 2 and rank_of(z, s.side) < rank_of(other, s.side) + 1:
        yield (z, other), s.side, f"{foe(s.side)} 킹의 옆으로 돌아 {ro(chess.square_name(z))} 올라가요"


@move_word("reti_maneuver", "레티 기동", "Reti Maneuver", "킹이 대각선으로 걸어, 상대 폰을 쫓는 일과 제 폰을 돕는 일을 한꺼번에 하는 것.", "레티 아이디어")
def _reti(s: Step) -> Iterable[Hit]:
    if s.kind != KING or any(officers(s.board, c) for c in chess.COLORS):
        return
    from app.analyzer.position_factors import is_passed

    a, z = s.move.from_square, s.move.to_square
    mine = [p for p in s.board.pieces(PAWN, s.side) if is_passed(s.board, p, s.side)]
    theirs = [p for p in s.board.pieces(PAWN, not s.side) if is_passed(s.board, p, not s.side)]
    for p in mine:
        for q in theirs:
            end = chess.square(chess.square_file(q), 0 if s.side else 7)
            goals = (p + forward(s.side), end)
            if chess.square_file(a) != chess.square_file(z) and chess.square_rank(a) != chess.square_rank(z) and all(chess.square_distance(z, g) < chess.square_distance(a, g) for g in goals) and abs(chess.square_file(p) - chess.square_file(q)) >= 3:
                yield (z, p, q), s.side, f"한 걸음으로 {eul(piece(s.board, q))} 쫓으면서 {piece(s.board, p)}에도 다가가요"
                return


__all__ = ["CENTER", "after", "hit", "mates_next", "menaces", "safe", "walk"]
