"""수 하나가 판에서 하는 일. 기물을 바로 얻지 않는 수도 무엇을 하는지는 판에서 셀 수 있다.

엔진의 점수나 수순의 먼 미래는 쓰지 않는다. 여기 적힌 일은 모두 그 수를 두자마자 참인 것이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, exchange_gain, find_pins, fork_targets
from app.analyzer.position_factors import is_passed
from app.coach.korean import josa
from experiments.review_loop.evidence import after, skip
from experiments.review_loop.words import acts, kind_name, piece, sent, shut_in, ways_out


class Does(IntEnum):
    """하는 일. 앞에 있는 것부터 말한다."""

    MATE = 1  # 다음 수에 메이트를 노린다
    FORK = 2
    CHASE = 3  # 그대로 두면 손해를 보는 기물을 만든다
    WIN_PAWN = 4  # 폰 하나를 거저 잡는다
    PIN = 5
    SHUT = 6  # 기물이 갈 길을 막는다
    BEHIND = 7  # 자기 기물 뒤에서 더 큰 기물이나 킹을 겨눈다. 앞의 기물이 비키면 공격이 된다
    SHIELD = 8  # 킹 앞의 폰을 무너뜨린다
    GUARD = 9  # 다른 기물을 지키던 기물을 맞바꿔 없앤다
    BLOCKADE = 10  # 통과한 폰의 길을 막는다
    RUN = 11  # 통과한 폰을 민다
    STOP = 12  # 상대가 두려던 수를 못 두게 한다
    PASS = 13  # 맞바꾼 뒤 막을 폰이 없는 폰이 생긴다
    PAWNS = 14  # 되잡는 쪽의 폰을 겹치게 하거나 외톨이로 만든다
    CASTLE = 15  # 캐슬링하지 못하게 한다
    LURE = 16  # 기물을 내주고 이어서 다른 일을 한다
    BREAK = 17  # 폰을 맞부딪혀 길을 연다
    FILE = 18  # 열린 파일을 차지한다
    POST = 19  # 쫓아낼 폰이 없는 상대 쪽 칸에 자리 잡는다
    KING = 20  # 킹 옆 칸을 겨눈다
    HIT_PAWN = 21
    OPEN = 22  # 뒤에 있던 기물의 길을 연다
    TRADE = 23  # 기물을 맞바꾼다

@dataclass(frozen=True)
class Deed:
    """일 하나와 그것을 부르는 세 가지 말. 당하는 쪽에서 본다."""

    does: Does
    squares: tuple[chess.Square, ...]  # 당하는 기물이나 칸. 수를 두기 전 판의 자리
    goal: str  # '내 c3 나이트를 쫓으려고'
    hurt: str  # '내 c3 나이트가 쫓겨요'
    spared: str  # '내 c3 나이트가 쫓기지 않아요'
    faint: bool = False  # 참이지만 상대가 그러려고 뒀다고 하기에는 약한 일

    def same(self, other: Deed) -> bool:
        return self.does is other.does and bool(set(self.squares) & set(other.squares))


def value(board: chess.Board, square: chess.Square) -> int:
    return PIECE_VALUES[board.piece_type_at(square) or chess.PAWN]


def deeds(board: chess.Board, move: str, whose: str = "내", wanted: tuple[str, ...] = (), line: tuple[str, ...] = ()) -> list[Deed]:
    """둘 차례인 쪽이 move로 하는 일. whose는 당하는 쪽을 부르는 말, wanted는 당하는 쪽이 두고 싶던 수들이다.

    line은 move로 시작하는 엔진의 수순이다. 둔 기물을 내주는 수라면 그다음 수가 하는 일까지 본다."""
    step = chess.Move.from_uci(move)
    then, side = after(board, move), board.turn
    found: list[Deed] = []
    if board.is_capture(step):
        found += _swap(board, step, whose) + _torn(board, step, line, whose)
        prey = board.piece_type_at(step.to_square)
        if prey == chess.PAWN and exchange_gain(board, step) >= 80:
            name = f"{whose} {piece(board, step.to_square)}"
            found.append(Deed(Does.WIN_PAWN, (step.to_square,), "폰 하나를 벌려고", f"{josa(name, '이/가')} 거저 잡혀요", f"{josa(name, '이/가')} 거저 잡히지 않아요"))
        if not found and prey not in (None, chess.PAWN):  # 기물을 얻거나 되잡는 수다. 자리의 일이 아니라 잡는 일로 말해야 한다
            return []
    found = list({d.does: d for d in reversed(found)}.values())
    if board.is_capture(step) and found:  # 맞바꾼 다음 수가 하는 일까지 본다
        found += _lure(then, step, line, whose)
    found += _break(board, then, step, line, whose)  # 폰을 잠깐 내주더라도 길은 열린다
    if best_exchange(then, step.to_square) > 0:  # 둔 기물이 그냥 잡힌다면 그 기물이 한 일은 없는 셈이다
        return sorted(found or _lure(then, step, line, whose), key=lambda d: d.does)
    if not then.is_check():
        found += _mate(then, whose)
    found += _hits(board, then, step, whose)
    found += _pins(board, then, whose)
    found += _behind(then, step, side, whose)
    found += _pawn_race(board, then, step, side, whose)
    found += _stops(board, then, step, whose, wanted)
    found += _king(board, then, step, side, whose)
    found += _file(then, step, side, whose)
    found += _shut(board, then, step, whose)
    found += _post(then, step, side)
    found += _open(board, then, step, side, whose)
    return sorted(found, key=lambda d: d.does)


def _lure(then: chess.Board, step: chess.Move, line: tuple[str, ...], whose: str) -> list[Deed]:
    """내준 기물을 잡으면 이어지는 수가 하는 일."""
    if len(line) < 3 or line[1][2:4] != chess.square_name(step.to_square):
        return []
    taken = after(then, line[1])
    told = [d for d in deeds(taken, line[2], whose) if d.does not in (Does.LURE, Does.TRADE)]
    if not told:
        return []
    strong = told[0].does <= Does.BEHIND or told[0].does is Does.CASTLE or " 옆의 " in told[0].goal
    return [Deed(Does.LURE, told[0].squares, f"{'내주고' if then.piece_type_at(step.to_square) == chess.PAWN else '맞바꾸고'}, 이어서 {sent(taken, line[2])} {told[0].goal}", f"{josa(piece(then, step.to_square), '을/를')} 잡으면 상대는 {sent(taken, line[2])} {told[0].goal} 해요", told[0].spared, faint=not strong)]


def _mate(then: chess.Board, whose: str) -> list[Deed]:
    idle = skip(then)
    if idle is None:
        return []
    for move in idle.legal_moves:
        if idle.gives_check(move) and after(idle, move.uci()).is_checkmate():
            to, king = chess.square_name(move.to_square), then.king(then.turn)
            assert king is not None
            who = josa(piece(then, move.from_square), "으로/로")
            return [
                Deed(
                    Does.MATE, (king,), f"다음에 {who} {to}에서 {josa(f'{whose} {piece(then, king)}', '을/를')} 메이트하려고",
                    f"{josa(f'{whose} {piece(then, king)}', '이/가')} {to}에서 메이트 위협을 받아요", f"{to}의 메이트 위협에 걸리지 않아요",
                )
            ]  # fmt: skip
    return []


def _hanging(board: chess.Board, side: chess.Color) -> dict[chess.Square, int]:
    """side의 기물 가운데 상대 차례라면 잃는 것과 그 손해."""
    idle = board if board.turn != side else skip(board)
    if idle is None:
        return {}
    squares = chess.SquareSet(board.occupied_co[side] & ~board.kings)
    return {s: loss for s in squares if (loss := best_exchange(idle, s)) >= 80}


def _hits(board: chess.Board, then: chess.Board, step: chess.Move, whose: str) -> list[Deed]:
    if then.is_check():  # 체크를 피해야 해서 쉬어 볼 수 없다. 포크만 센다
        hit = {chess.parse_square(ref.square) for ref in fork_targets(then, step.to_square)}
        king = then.king(then.turn)
        rest = [s for s in hit if s != king]
        if king is None or not rest:
            return []
        prey = max(rest, key=lambda s: value(then, s))
        names = f"{whose} {josa(piece(then, king), '과/와')} {piece(then, prey)}"
        return [_fork(then, step, (king, prey), names)]
    side = then.turn
    was, now = _hanging(board, side), _hanging(then, side)
    if board.is_check():  # 체크를 피하는 수다. 전부터 걸려 있던 기물을 새로 공격한 것으로 세지 않는다
        now = {s: loss for s, loss in now.items() if s in then.attacks(step.to_square)}
    new = sorted((s for s, loss in now.items() if loss > was.get(s, 0) + 50), key=lambda s: (-value(then, s), s))
    found = []
    if facing := [s for s in new if _faces(then, step.to_square, s)]:  # 서로 잡을 수 있으면 쫓는 것이 아니라 맞바꾸자는 것이다
        name = f"{whose} {piece(then, facing[0])}"
        found.append(Deed(Does.TRADE, (facing[0],), f"{josa(name, '과/와')} 맞바꾸려고", f"{josa(name, '을/를')} 맞바꾸게 돼요", f"{josa(name, '을/를')} 그대로 남겨요"))
        both = [s for s in new if s not in facing and then.piece_type_at(s) != chess.PAWN and s in then.attacks(step.to_square)]
        if both:  # 맞바꾸자고 하면서 다른 기물까지 함께 건드린다
            pair = f"{whose} {josa(piece(then, facing[0]), '과/와')} {piece(then, both[0])}"
            return [Deed(Does.CHASE, (facing[0], both[0]), f"{josa(pair, '을/를')} 한꺼번에 공격하려고", f"{josa(pair, '이/가')} 한꺼번에 공격받아요", f"{josa(pair, '이/가')} 한꺼번에 공격받지 않아요"), *found]
        new = [s for s in new if s not in facing]
    pieces = [s for s in new if then.piece_type_at(s) != chess.PAWN]
    forked = [s for s in pieces if s in then.attacks(step.to_square)]
    if len(forked) >= 2:
        a, b = forked[:2]
        names = f"{whose} {josa(piece(then, a), '과/와')} {piece(then, b)}"
        found.append(_fork(then, step, (a, b), names))
    elif pieces:
        name = f"{whose} {piece(then, pieces[0])}"
        found.append(Deed(Does.CHASE, (pieces[0],), f"{josa(name, '을/를')} 쫓으려고", f"{josa(name, '이/가')} 쫓겨요", f"{josa(name, '이/가')} 쫓기지 않고 그 자리에 남아요"))
    elif new:
        king = then.king(side)
        by = f"{piece(then, king)} 옆의 " if king is not None and chess.square_distance(king, new[0]) == 1 else ""
        name = f"{whose} {by}{piece(then, new[0])}"
        found.append(Deed(Does.HIT_PAWN, (new[0],), f"{josa(name, '을/를')} 공격하려고", f"{josa(name, '이/가')} 공격받아요", f"{josa(name, '이/가')} 공격받지 않아요"))
    return found


def _fork(then: chess.Board, step: chess.Move, squares: tuple[chess.Square, ...], names: str) -> Deed:
    who = josa(piece(then, step.to_square), "이/가")
    lost = [s for s in squares if then.piece_type_at(s) != chess.KING]
    safe = "도 ".join(piece(then, s) for s in lost) + "도 " if len(lost) > 1 else josa(piece(then, lost[0]), "을/를") + " "
    return Deed(Does.FORK, squares, f"{josa(names, '을/를')} 포크로 함께 노리려고", f"{who} {josa(names, '을/를')} 포크로 함께 노려요", f"{names.split()[0]} {safe}잃지 않아요".replace("내 ", "나는 ", 1))


def _faces(then: chess.Board, mover: chess.Square, target: chess.Square) -> bool:
    same = then.piece_type_at(mover) == then.piece_type_at(target)
    return same and then.piece_type_at(mover) != chess.PAWN and any(m.from_square == target and m.to_square == mover for m in then.legal_moves)


def _pins(board: chess.Board, then: chess.Board, whose: str) -> list[Deed]:
    side, found = then.turn, []
    was = {(p.pinned.square, p.behind.square) for p in find_pins(board)}
    for pin in find_pins(then):
        front, behind = chess.parse_square(pin.pinned.square), chess.parse_square(pin.behind.square)
        if then.color_at(front) != side or (pin.pinned.square, pin.behind.square) in was or then.piece_type_at(front) == chess.PAWN:
            continue
        name = f"{whose} {piece(then, front)}"
        back = f"{piece(then, behind)} 앞에"
        found.append(Deed(Does.PIN, (front,), f"{josa(name, '을/를')} {back} 묶으려고", f"{josa(name, '이/가')} {back} 묶여요", f"{josa(name, '이/가')} 묶이지 않아요"))
    return found[:1]


def _behind(then: chess.Board, step: chess.Move, side: chess.Color, whose: str) -> list[Deed]:
    kind, spot = then.piece_type_at(step.to_square), step.to_square
    if kind not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        return []
    for front in then.attacks(spot) & then.occupied_co[side] & ~then.pawns:
        opened = then.copy(stack=False)
        opened.remove_piece_at(front)
        for prey in opened.attacks(spot) - then.attacks(spot):
            big = then.piece_type_at(prey) in (chess.QUEEN, chess.ROOK) and value(then, prey) > PIECE_VALUES[kind]
            if then.color_at(prey) != side and big and chess.ray(spot, front) == chess.ray(spot, prey):
                name, cover = f"{whose} {piece(then, prey)}", f"{josa(piece(then, front), '이/가')} 비키는 순간"
                return [Deed(Does.BEHIND, (prey,), f"{cover} {josa(name, '이/가')} 걸리게 하려고", f"{cover} {josa(name, '이/가')} {piece(then, spot)}에게 걸려요", f"{josa(name, '이/가')} 걸리지 않아요")]
    return []


def _pawn_race(board: chess.Board, then: chess.Board, step: chess.Move, side: chess.Color, whose: str) -> list[Deed]:
    found = []
    front = step.to_square + (8 if side == chess.WHITE else -8)
    if 0 <= front < 64 and then.piece_type_at(front) == chess.PAWN and then.color_at(front) != side and is_passed(then, front, not side):
        name = f"{whose} {piece(then, front)}"
        found.append(Deed(Does.BLOCKADE, (front,), f"{josa(name, '이/가')} 더 나아가지 못하게 막으려고", f"{josa(name, '이/가')} 막혀서 더 나아가지 못해요", f"{josa(name, '이/가')} 계속 나아갈 수 있어요"))
    if then.piece_type_at(step.to_square) == chess.PAWN and is_passed(then, step.to_square, side):
        rank = chess.square_rank(step.to_square) if side == chess.WHITE else 7 - chess.square_rank(step.to_square)
        if rank >= 4:
            other = "상대의" if whose == "내" else "내"
            was, now = f"{other} {piece(board, step.from_square)}", f"{other} {piece(then, step.to_square)}"
            found.append(Deed(Does.RUN, (step.from_square, step.to_square), "막을 폰이 없는 그 폰을 퀸으로 승격시키려고", f"막을 폰이 없는 {josa(now, '이/가')} 승격하러 달려요", f"{josa(was, '이/가')} 퀸이 되는 것을 막아요"))
    return found


def _stops(board: chess.Board, then: chess.Board, step: chess.Move, whose: str, wanted: tuple[str, ...]) -> list[Deed]:
    """두고 싶던 수가 이제는 규칙에 어긋나거나, 두면 그 기물을 잃게 된다."""
    idle = skip(board)
    if idle is None or then.is_check():
        return []
    for uci in wanted:
        move = chess.Move.from_uci(uci)
        if move not in idle.legal_moves or idle.is_castling(move) or move.to_square == step.from_square:
            continue
        safe = best_exchange(after(idle, uci), move.to_square) == 0
        if move in then.legal_moves and not (safe and best_exchange(after(then, uci), move.to_square) > 0):
            continue
        who = "내가" if whose == "내" else "상대가"
        plan = f"{who} {acts(idle, uci).removesuffix('요')}"  # '내가 f7 폰을 f5로 보내', '… 잡아'
        if plan.endswith("보내"):
            doing, able = plan + "는", plan.removesuffix("내") + "낼"
        elif plan.endswith("잡아"):
            doing, able = plan.removesuffix("아") + "는", plan.removesuffix("아") + "을"
        else:
            continue
        return [Deed(Does.STOP, (move.from_square, move.to_square), f"{doing} 수를 막으려고", f"{doing} 수가 막혀요", f"{able} 수 있어요")]
    return []


def _king(board: chess.Board, then: chess.Board, step: chess.Move, side: chess.Color, whose: str) -> list[Deed]:
    king = then.king(not side)
    assert king is not None
    found, name = [], f"{whose} {piece(then, king)}"
    idle = skip(board)
    if idle is not None and not then.is_check() and then.has_castling_rights(not side):
        could, can = ({m.uci() for m in b.legal_moves if b.is_castling(m)} for b in (idle, then))
        if could and not can:
            found.append(Deed(Does.CASTLE, (king,), f"{josa(name, '이/가')} 캐슬링하지 못하게 하려고", f"{josa(name, '이/가')} 캐슬링하지 못해요", f"{josa(name, '이/가')} 캐슬링할 수 있어요"))
    if then.piece_type_at(step.to_square) in (chess.PAWN, chess.KING):
        return found
    ring = chess.SquareSet(chess.BB_KING_ATTACKS[king])
    near = (ring & then.attacks(step.to_square)) - (ring & board.attacks(step.from_square))
    weak = [s for s in near if then.color_at(s) != side and len(then.attackers(side, s)) >= len(then.attackers(not side, s))]
    if weak:
        spot = chess.square_name(weak[0])
        found.append(Deed(Does.KING, (weak[0],), f"{name} 옆의 {josa(spot, '을/를')} 겨누려고", f"{name} 옆의 {josa(spot, '이/가')} 공격받아요", f"{name} 옆의 {josa(spot, '이/가')} 안전해요"))
    return found


def _file(then: chess.Board, step: chess.Move, side: chess.Color, whose: str) -> list[Deed]:
    if then.piece_type_at(step.to_square) not in (chess.ROOK, chess.QUEEN):
        return []
    file = chess.square_file(step.to_square)
    if file == chess.square_file(step.from_square) or then.pawns & chess.BB_FILES[file]:
        return []
    name = f"열린 {chess.FILE_NAMES[file]}파일"
    taker = "상대가" if whose == "내" else "내가"
    return [Deed(Does.FILE, (step.to_square,), f"{josa(name, '을/를')} 차지하려고", f"{taker} {josa(name, '을/를')} 차지해요", f"{josa(name, '을/를')} 쉽게 내주지 않아요")]


def _break(board: chess.Board, then: chess.Board, step: chess.Move, line: tuple[str, ...], whose: str) -> list[Deed]:
    """폰을 밀어 상대 폰과 맞부딪힌다. 이어지는 수순에서 그 폰들이 정말 맞바뀔 때만 길이 열린다고 말한다."""
    if board.is_capture(step) or then.piece_type_at(step.to_square) != chess.PAWN:
        return []
    for prey in then.attacks(step.to_square) & then.pieces(chess.PAWN, then.turn):
        pair = {chess.square_name(step.to_square), chess.square_name(prey)}
        b, swapped = then.copy(stack=False), False
        for uci in line[1:4]:
            move = chess.Move.from_uci(uci)
            swapped = swapped or (b.piece_type_at(move.from_square) == chess.PAWN and uci[:2] in pair and uci[2:4] in pair)
            b.push(move)
        if not swapped:
            continue
        king, name = then.king(then.turn), f"{whose} {piece(then, prey)}"
        assert king is not None
        center = chess.square_file(prey) in (3, 4)
        if not then.queens | then.rooks:  # 열린 길을 쓸 기물이 없다
            return []
        where = "중앙" if center else f"{chess.FILE_NAMES[chess.square_file(prey)]}파일"
        early = f"{whose} {piece(then, king)}이 아직 가운데 있을 때 " if center and king in (chess.E1, chess.D1, chess.E8, chess.D8) else ""
        return [Deed(Does.BREAK, (prey,), f"{josa(name, '과/와')} 맞부딪혀 {early}{josa(where, '을/를')} 열려고", f"{early}{josa(where, '이/가')} 열려요", f"{josa(where, '이/가')} 바로 열리지 않아요")]
    return []


def _shut(board: chess.Board, then: chess.Board, step: chess.Move, whose: str) -> list[Deed]:
    found = shut_in(board, step.uci())
    if not found:
        return []
    square = found[0][0]
    name = f"{whose} {piece(then, square)}"
    if not ways_out(then, square):
        return [Deed(Does.SHUT, (square,), f"{josa(name, '을/를')} 가두려고", f"{josa(name, '이/가')} 갇혀요", f"{josa(name, '이/가')} 갇히지 않아요")]
    return [Deed(Does.SHUT, (square,), f"{name}의 퇴로를 끊으려고", f"{josa(name, '이/가')} 갈 칸이 하나만 남아요", f"{josa(name, '이/가')} 갈 칸이 남아요")]


def _post(then: chess.Board, step: chess.Move, side: chess.Color) -> list[Deed]:
    """나이트나 비숍이 폰의 도움을 받으며, 상대 폰이 쫓아낼 수 없는 상대 쪽 칸에 선다."""
    spot = step.to_square
    rank = chess.square_rank(spot) if side == chess.WHITE else 7 - chess.square_rank(spot)
    if then.piece_type_at(spot) not in (chess.KNIGHT, chess.BISHOP) or rank not in (4, 5):
        return []
    if not then.attackers(side, spot) & then.pawns:
        return []
    file, ahead = chess.square_file(spot), chess.SquareSet()
    for near in (file - 1, file + 1):
        for up in range(8):
            if 0 <= near < 8 and (up > chess.square_rank(spot) if side == chess.WHITE else up < chess.square_rank(spot)):
                ahead.add(chess.square(near, up))
    if ahead & then.pieces(chess.PAWN, not side):
        return []
    name, kind = chess.square_name(spot), kind_name(then.piece_type_at(spot) or chess.KNIGHT)
    return [Deed(Does.POST, (spot,), f"폰으로 쫓아낼 수 없는 자리를 {josa(kind, '으로/로')} 차지하려고", f"{name} {josa(kind, '을/를')} 폰으로 쫓아낼 수 없어요", f"{josa(name, '을/를')} 쉽게 내주지 않아요")]


def _open(board: chess.Board, then: chess.Board, step: chess.Move, side: chess.Color, whose: str) -> list[Deed]:
    """수를 두고 나서 뒤에 있던 기물이 갈 칸이 넷 이상 늘었다."""
    if then.piece_type_at(step.to_square) in (chess.ROOK, chess.QUEEN, chess.KING):
        return []
    best: tuple[int, chess.Square] | None = None
    for square in chess.SquareSet(then.occupied_co[side] & (then.bishops | then.rooks | then.queens)) - chess.SquareSet([step.to_square]):
        free = len(then.attacks(square) - chess.SquareSet(then.occupied_co[side])) - len(board.attacks(square) - chess.SquareSet(board.occupied_co[side]))
        if free >= 4 and (best is None or free > best[0]):
            best = free, square
    if best is None:
        return []
    other = "상대의" if whose == "내" else "내"
    name = piece(then, best[1])
    return [Deed(Does.OPEN, (best[1],), f"{name}의 길을 열려고", f"{other} {name}의 길이 열려요", f"{other} {name}의 길이 열리지 않아요")]


def _torn(board: chess.Board, step: chess.Move, line: tuple[str, ...], whose: str) -> list[Deed]:
    """엔진의 수순에서 폰으로 되잡아 폰의 모양이 무너지는 것. 다른 기물로도 되잡을 수 있어, 폰으로 되잡으면 그렇다고 말한다."""
    if len(line) < 2 or line[1][2:4] != chess.square_name(step.to_square):
        return []
    then, back = after(board, step.uci()), chess.Move.from_uci(line[1])
    side = then.turn
    king = then.king(side)
    if then.piece_type_at(back.from_square) != chess.PAWN or king is None:
        return []
    with_it, file = f"{josa(piece(then, back.from_square), '으로/로')} 되잡으면", chess.square_file(step.to_square)
    safe = king not in (chess.D1, chess.E1, chess.D8, chess.E8)  # 가운데 킹 앞의 폰은 방패라고 부르지 않는다
    if safe and chess.square_distance(king, back.from_square) == 1 and not after(then, line[1]).pieces(chess.PAWN, side) & chess.BB_FILES[chess.square_file(back.from_square)]:
        name = f"{whose} {piece(then, king)}"
        return [Deed(Does.SHIELD, (king, back.from_square), f"{name} 앞의 폰을 무너뜨리려고", f"{with_it} {name} 앞이 열려요", f"{name} 앞의 폰이 그대로 남아요")]
    if then.pieces(chess.PAWN, side) & chess.BB_FILES[file]:
        name = f"{whose} {chess.FILE_NAMES[file]}파일"
        return [Deed(Does.PAWNS, (step.to_square,), f"{name}의 폰을 겹치게 하려고", f"{with_it} {name}의 폰이 겹쳐요", f"{name}의 폰이 겹치지 않아요")]
    return []


def _swap(board: chess.Board, step: chess.Move, whose: str) -> list[Deed]:
    """값이 비슷한 기물끼리의 맞교환과, 되잡은 폰이 겹치는 것."""
    hunter, prey = board.piece_type_at(step.from_square), board.piece_type_at(step.to_square)
    if hunter is None or prey is None or prey == chess.PAWN or abs(PIECE_VALUES[hunter] - PIECE_VALUES[prey]) > 50:
        return []
    then = after(board, step.uci())
    backs = [m for m in then.legal_moves if m.to_square == step.to_square]
    if not backs:
        return []
    name = f"{whose} {piece(board, step.to_square)}"
    found = [Deed(Does.TRADE, (step.to_square,), f"{josa(name, '을/를')} 맞바꿔 없애려고", f"{josa(name, '이/가')} 맞바꿔져 사라져요", f"{josa(name, '이/가')} 그대로 남아요")]
    if len({m.from_square for m in backs}) == 1:
        later = after(then, backs[0].uci())
        guarded = [s for s in board.attacks(step.to_square) if board.color_at(s) is not None and board.color_at(s) != board.turn]
        idle, now = _hanging(board, not board.turn), _hanging(later, not board.turn)
        if left := [s for s in guarded if s in now and s not in idle and later.piece_type_at(s) is not None]:
            ward = piece(board, max(left, key=lambda s: (value(board, s), s)))
            found.append(Deed(Does.GUARD, (step.to_square,), f"{whose} {josa(ward, '을/를')} 지키던 {josa(piece(board, step.to_square), '을/를')} 없애려고", f"{whose} {josa(ward, '을/를')} 지키던 기물이 사라져요", f"{josa(piece(board, step.to_square), '이/가')} 남아 {josa(ward, '을/를')} 계속 지켜요"))
        for pawn in later.pieces(chess.PAWN, board.turn):
            if is_passed(later, pawn, board.turn) and not is_passed(board, pawn, board.turn):
                name = f"{chess.square_name(pawn)} 폰"
                found.append(Deed(Does.PASS, (pawn,), f"{josa(name, '을/를')} 막을 폰이 없게 만들려고", f"상대의 {josa(name, '을/를')} 막을 폰이 없어져요", f"상대의 {josa(name, '을/를')} 막을 폰이 그대로 있어요"))
                break
        if later.piece_type_at(step.to_square) == chess.KING and then.has_castling_rights(then.turn):
            king = f"{whose} {piece(then, backs[0].from_square)}"
            found.append(Deed(Does.CASTLE, (backs[0].from_square,), f"{josa(king, '이/가')} 되잡느라 캐슬링하지 못하게 하려고", f"{josa(king, '이/가')} 되잡느라 캐슬링하지 못해요", f"{josa(king, '이/가')} 캐슬링할 수 있어요"))
    if all(then.piece_type_at(m.from_square) == chess.PAWN for m in backs):
        file = chess.square_file(step.to_square)
        alone = [b for b in (after(then, m.uci()) for m in backs) for s in [step.to_square] if not any(
            0 <= near < 8 and b.pieces(chess.PAWN, then.turn) & chess.BB_FILES[near] for near in (file - 1, file + 1))]  # fmt: skip
        if then.pieces(chess.PAWN, then.turn) & chess.BB_FILES[file]:
            line = f"{whose} {chess.FILE_NAMES[file]}파일"
            found.append(Deed(Does.PAWNS, (step.to_square,), f"{line}의 폰을 겹치게 하려고", f"{line}의 폰이 겹쳐요", f"{line}의 폰이 겹치지 않아요"))
        elif len(alone) == len(backs):
            lone = chess.square_name(step.to_square)
            found.append(Deed(Does.PAWNS, (step.to_square,), f"{whose} {lone}에 외톨이 폰을 만들려고", f"{whose} {lone} 폰이 옆에 지켜 줄 폰이 없는 외톨이가 돼요", f"{whose} 폰이 외톨이가 되지 않아요"))
    return found
