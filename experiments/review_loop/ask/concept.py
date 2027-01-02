"""약한 칸, 뒤처진 폰, 공간을 판에서 확인할 수 있는 약속으로 정의한다.

개념마다 네 가지를 정한다.
1. 판에서 무엇을 보나: sign. 폰의 자리만으로 정해진다.
2. 그래서 무엇을 할 수 있나: aims. 이미 있는 관계(선다, 공격한다, 민다)로 옮긴다.
3. 상대는 어떻게 푸나: remedy. 그리고 상대가 받은 뒤에도 남았나: kept.
4. 정말 중요한가: mended. 그것만 고친 판을 만들어 형세를 견준다.

판을 말로 풀 때(read.py)도, 사람의 말을 잴 때(weigh.py)도 여기 있는 것만 쓴다. 그래서 두 방향이 어긋나지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import best_exchange
from app.coach.korean import josa
from experiments.review_loop.ask.effect import Effect, Idea, Relation
from experiments.review_loop.evidence import after, skip
from experiments.review_loop.outlook.measure import tidy
from experiments.review_loop.outlook.see import chasers, names, side_name
from experiments.review_loop.outlook.weak import Kind, Weakness, pawn_weakness, rank_of, repaired
from experiments.review_loop.words import piece

MINORS = (chess.KNIGHT, chess.BISHOP)
IDEA_KO = {Idea.HOLE: "약한 칸", Idea.BACKWARD: "뒤처진 폰", Idea.SPACE: "공간"}


@dataclass(frozen=True)
class Sign:
    """판에 보이는 개념 하나."""

    idea: Idea
    side: chess.Color  # 약점을 가진 쪽. 공간이면 좁아지는 쪽
    square: chess.Square  # 약한 칸, 뒤처진 폰의 칸, 앞선 폰의 칸
    pawn: chess.Square | None = None  # 약한 칸을 만든 뒤처진 폰
    shut: tuple[chess.Square, ...] = ()  # 공간: 폰이 지켜서 상대 기물이 못 쓰는 칸


def _step(side: chess.Color) -> int:
    return 8 if side == chess.WHITE else -8


def hunters(board: chess.Board, square: chess.Square, side: chess.Color) -> chess.SquareSet:
    """지금이나 앞으로 나아가서 그 칸을 공격할 수 있는 side의 폰. 길이 상대 폰에 막힌 폰은 못 간다."""
    found = chess.SquareSet()
    foe = board.pieces(chess.PAWN, not side)
    for pawn in chasers(board, square, side):
        spot, goal = pawn, chess.square(chess.square_file(pawn), chess.square_rank(square)) - _step(side)
        while spot != goal and spot + _step(side) not in foe:
            spot += _step(side)
        if spot == goal:
            found.add(pawn)
    return found


def backward(board: chess.Board, square: chess.Square | None) -> Sign | None:
    """옆 폰이 모두 앞서 있고, 앞칸을 상대 폰이 지키고, 겹치지 않은 폰. 같은 파일에 상대 폰이 있어도 뒤처진 것은 같다."""
    if square is None or board.piece_type_at(square) != chess.PAWN:
        return None
    side = board.color_at(square)
    assert side is not None
    beside = _beside(board, square, side)
    if not beside or any(rank_of(p, side) <= rank_of(square, side) for p in beside) or _doubled(board, square, side):
        return None
    return Sign(Idea.BACKWARD, side, square) if board.attackers(not side, square + _step(side)) & board.pawns else None


def _beside(board: chess.Board, square: chess.Square, side: chess.Color) -> list[chess.Square]:
    return [p for p in board.pieces(chess.PAWN, side) if abs(chess.square_file(p) - chess.square_file(square)) == 1]


def _doubled(board: chess.Board, square: chess.Square, side: chess.Color) -> bool:
    return len(board.pieces(chess.PAWN, side) & chess.SquareSet(chess.BB_FILES[chess.square_file(square)])) > 1


def hole(board: chess.Board, square: chess.Square, side: chess.Color) -> Sign | None:
    """side의 폰이 다시는 지킬 수 없고, 상대가 쓸 만큼 깊은 칸."""
    if rank_of(square, not side) not in (3, 4, 5) or hunters(board, square, side) or board.color_at(square) == side:
        return None
    late = backward(board, square - _step(side))
    return Sign(Idea.HOLE, side, square, pawn=late.square if late is not None and late.side == side else None)


def space(board: chess.Board, square: chess.Square, owner: chess.Color) -> Sign | None:
    """넷째 줄을 넘어선 owner의 폰과, 그 폰이 지켜서 상대 기물이 못 쓰는 칸."""
    if board.piece_at(square) != chess.Piece(chess.PAWN, owner) or rank_of(square, owner) < 3:
        return None
    shut = []
    for spot in board.attacks(square):
        others = board.attackers(owner, spot) & board.pawns
        users = [s for s in board.attackers(not owner, spot) if board.piece_type_at(s) not in (chess.PAWN, chess.KING)]
        there = board.color_at(spot) == (not owner) and board.piece_type_at(spot) != chess.PAWN
        if len(others) == 1 and (there or (users and board.color_at(spot) is None)):
            shut.append(spot)
    return Sign(Idea.SPACE, not owner, square, shut=tuple(sorted(shut)))


def sign(board: chess.Board, effect: Effect) -> Sign | None:
    """effect가 부르는 이름이 이 판에서 맞는가."""
    if effect.square is None:
        return None
    if effect.idea is Idea.HOLE:
        return hole(board, effect.square, not effect.who)
    if effect.idea is Idea.SPACE:
        return space(board, effect.square, effect.who)
    weak = effect.who if effect.relation is Relation.STANDS else not effect.who
    spot = effect.square - _step(weak) if effect.relation is Relation.STANDS else effect.square
    found = backward(board, spot)
    return found if found is not None and found.side == weak else None


def signs(board: chess.Board, side: chess.Color) -> list[Sign]:
    """side가 가진 약한 칸과 뒤처진 폰. 약한 칸은 상대 폰이 받쳐 주거나 뒤처진 폰의 앞인 것만 든다."""
    late = [s for p in board.pieces(chess.PAWN, side) if (s := backward(board, p)) is not None]
    holes = [s for q in chess.SQUARES if (s := hole(board, q, side)) is not None and 2 <= chess.square_file(q) <= 5]
    return late + [h for h in holes if h.pawn is not None or board.attackers(not side, h.square) & board.pawns]


def aims(board: chess.Board, found: Sign) -> list[Effect]:
    """그 약점이 있어서 상대가 할 수 있게 되는 일."""
    who = not found.side
    if found.idea is Idea.BACKWARD:
        return [Effect(Relation.HITS, who, found.square, idea=Idea.BACKWARD)]
    return [Effect(Relation.STANDS, who, found.square, kind, idea=Idea.HOLE) for kind in MINORS if board.pieces(kind, who)]


def grown(board: chess.Board, move: chess.Move) -> Effect | None:
    """공간을 넓히는 수인가."""
    if board.piece_type_at(move.from_square) != chess.PAWN or board.is_capture(move):
        return None
    found = space(after(board, move.uci()), move.to_square, board.turn)
    return Effect(Relation.STANDS, board.turn, move.to_square, chess.PAWN, idea=Idea.SPACE) if found is not None and found.shut else None


def kept(board: chess.Board, line: tuple[str, ...], effect: Effect) -> bool:
    """line의 첫 수로 이룬 일이 상대가 받은 뒤에도 남는가. 잡혀도 되잡아 그 자리에 남으면 남은 것이다."""
    who, spot = effect.who, effect.square
    assert spot is not None
    boards = [board]
    for uci in line[:6]:
        boards.append(after(boards[-1], uci))
    if len(boards) < 3:
        return True
    if effect.relation is Relation.HITS:
        taken = chess.Move.from_uci(line[1])
        at = 3 if boards[1].is_capture(taken) and len(boards) > 3 else 2
        gone = at == 3 and chess.Move.from_uci(line[2]).to_square == spot  # 그 폰을 잡았다
        return gone or (sign(boards[at], effect) is not None and bool(boards[at].attackers(who, spot)))
    for n in range(1, len(boards) - 1):
        move = chess.Move.from_uci(line[n])
        if move.to_square == spot and boards[n].turn != who:  # 잡혔다
            back = n + 2 < len(boards) and chess.Move.from_uci(line[n + 1]).to_square == spot
            if not back:
                return False
        if move.from_square == spot and boards[n].turn == who:  # 스스로 떠났다. 쫓겨서 떠났으면 막힌 것이다
            chased = boards[n].attackers(not who, spot) - boards[n - 1].attackers(not who, spot)
            return not (n == 2 and chased and effect.idea is Idea.HOLE)
    return True


def answers(board: chess.Board, move: str, answer: str, effect: Effect) -> bool:
    """상대의 응수가 그 일을 직접 건드리는가. 그 칸을 잡거나 지키거나 비키거나, 그 일을 할 기물을 잡는다."""
    spot, step, then = effect.square, chess.Move.from_uci(answer), after(board, move)
    assert spot is not None
    if spot in (step.to_square, step.from_square) or (then.is_capture(step) and step.to_square == chess.Move.from_uci(move).to_square):
        return True
    return bool(after(then, answer).attackers(not effect.who, spot) - then.attackers(not effect.who, spot)) and not then.is_capture(step)


def _put(board: chess.Board, pawn: chess.Square, spot: chess.Square) -> chess.Board | None:
    if board.piece_at(spot) is not None:
        return None
    then = board.copy(stack=False)
    man = then.remove_piece_at(pawn)
    then.set_piece_at(spot, man)
    return tidy(then)


def mended(board: chess.Board, found: Sign) -> list[chess.Board]:
    """그것만 고친 판들. 약한 칸은 상대 폰 하나를 쫓을 수 있는 자리에 두고, 앞선 폰은 한 칸 물린다."""
    if found.idea is Idea.SPACE:
        back = found.square - _step(not found.side)
        then = _put(board, found.square, back)
        return [then] if then is not None else []
    late = found.square if found.idea is Idea.BACKWARD else found.pawn
    if late is not None:
        return repaired(board, Weakness(Kind.BACKWARD, found.side, late, hole=late + _step(found.side)))
    boards = []
    for file in (chess.square_file(found.square) - 1, chess.square_file(found.square) + 1):
        if not 0 <= file < 8:
            continue
        near = chess.square(file, chess.square_rank(found.square)) - _step(found.side)
        for spot in (near, near - _step(found.side)):
            if not 1 <= rank_of(spot, found.side) <= 4:
                continue
            for pawn in board.pieces(chess.PAWN, found.side):
                if abs(chess.square_file(pawn) - file) <= 1 and (then := _put(board, pawn, spot)) is not None and hunters(then, found.square, found.side):
                    boards.append(then)
            break
    return boards


def seen(board: chess.Board, found: Sign) -> str:
    """1. 판에서 보이는 것."""
    weak, cell = side_name(found.side), chess.square_name(found.square)
    if found.idea is Idea.BACKWARD:
        front = chess.square_name(found.square + _step(found.side))
        return f"{weak}의 {cell} 폰은 옆에서 지켜 줄 폰이 없고 앞칸 {josa(front, '을/를')} {side_name(not found.side)} 폰이 지키는 뒤처진 폰이에요."
    if found.idea is Idea.HOLE:
        if found.pawn is not None:
            return f"{weak}의 {josa(piece(board, found.pawn), '이/가')} 뒤처져 있어서, 그 앞의 {josa(cell, '이/가')} 약한 칸이에요."
        return f"{josa(cell, '은/는')} {weak}이 폰으로 지킬 수 없는 약한 칸이에요."
    if not found.shut:
        return f"{side_name(not found.side)} 폰이 {cell}까지 나아가 자리를 차지해요."
    there = [s for s in found.shut if board.color_at(s) == found.side]
    if there:
        return f"{side_name(not found.side)}의 {cell} 폰이 {weak}의 {josa(piece(board, there[0]), '을/를')} 쫓아내요. {weak}은 {josa(chess.square_name(there[0]), '을/를')} 다시 쓰기 어려워요."
    return f"{side_name(not found.side)}의 {cell} 폰이 {josa(names(list(found.shut)), '을/를')} 지켜서, {weak} 기물이 그리로 갈 수 없어요."


def remedy(board: chess.Board, found: Sign) -> str:
    """3. 상대가 푸는 방법. board에서 약점을 가진 쪽이 둘 수 있는 것만 말한다."""
    weak, cell = side_name(found.side), chess.square_name(found.square)
    if found.idea is Idea.BACKWARD:
        front = found.square + _step(found.side)
        name = josa(chess.square_name(front), "으로/로")
        free = board if board.turn == found.side else skip(board)
        push = chess.Move(found.square, front)
        if free is not None and push in free.legal_moves:
            loses = best_exchange(after(free, push.uci()), front) > 0
            return f"{weak}은 {name} 밀어야 약점이 풀리는데, 지금 밀면 폰을 잃어요." if loses else f"{weak}은 이 폰을 {name} 밀어서 약점을 풀 수 있어요."
        return f"{weak}은 이 폰을 {name} 밀어야 약점이 풀리는데, 지금은 길이 막혀 있어요."
    if found.idea is Idea.HOLE:
        by = [s for s in board.attackers(found.side, found.square) if board.piece_type_at(s) in MINORS]
        if by:
            return f"{weak}은 {josa(piece(board, by[0]), '으로/로')} 바꿔서 없애야 해요."
        return f"{weak}에게는 지금 {josa(cell, '을/를')} 겨누는 나이트나 비숍도 없어요."
    rams = [p for p in hunters(board, found.square, found.side)]
    if rams:
        return f"{weak}은 {josa(piece(board, rams[0]), '을/를')} 밀어 이 폰에 맞서야 자리를 되찾아요."
    return f"{weak}에게는 이 폰에 맞설 폰이 없어요."


def unlike(board: chess.Board, effect: Effect) -> str:
    """판이 말과 다른 까닭."""
    assert effect.square is not None
    cell = chess.square_name(effect.square)
    if effect.idea is Idea.HOLE:
        weak = not effect.who
        rams = sorted(hunters(board, effect.square, weak), key=lambda p: abs(chess.square_rank(p) - chess.square_rank(effect.square or 0)))
        if rams:
            goal = chess.square(chess.square_file(rams[0]), chess.square_rank(effect.square)) - _step(weak)
            how = f"{josa(piece(board, rams[0]), '이/가')} 이미 그 칸을 지켜요" if goal == rams[0] else f"{josa(piece(board, rams[0]), '을/를')} {josa(chess.square_name(goal), '으로/로')} 밀어 쫓아낼 수 있어요"
            return f"그런데 {josa(cell, '은/는')} 약한 칸이 아니에요. {side_name(weak)}이 {how}."
        if board.color_at(effect.square) == weak:
            return f"그런데 {cell}에는 {side_name(weak)}의 {josa(piece(board, effect.square), '이/가')} 있어서, 아직 약한 칸이라고 할 수 없어요."
        return f"그런데 {josa(cell, '은/는')} {side_name(effect.who)} 기물이 서도 힘을 쓰기 어려운 자리라, 약한 칸이라고 하지 않아요."
    spot = effect.square if effect.relation is not Relation.STANDS else effect.square - _step(effect.who)
    if board.piece_type_at(spot) != chess.PAWN:
        return f"그런데 {chess.square_name(spot)}에는 폰이 없어요."
    side = board.color_at(spot)
    assert side is not None
    name, weak_as = josa(f"{chess.square_name(spot)} 폰", "은/는"), pawn_weakness(board, spot)
    beside = _beside(board, spot, side)
    if weak_as is not None and weak_as.kind is Kind.ISOLATED:
        return f"그런데 {name} 뒤처진 폰이 아니라 고립된 폰이에요. 옆 파일에 {side_name(side)} 폰이 아예 없어요."
    guard = [p for p in beside if rank_of(p, side) <= rank_of(spot, side)]
    if guard:
        return f"그런데 {name} 뒤처진 폰이 아니에요. 옆의 {josa(piece(board, guard[0]), '이/가')} 나란히 있거나 뒤에 있어서 지켜 줄 수 있어요."
    if _doubled(board, spot, side):
        return f"그런데 {name} 뒤처진 폰이라기보다 겹친 폰이에요. 같은 파일에 {side_name(side)} 폰이 하나 더 있어요."
    front = spot + _step(side)
    rest = "없어서 앞으로 나갈 수 있어요" if board.piece_at(front) is None else "없고, 지금 앞이 막혀 있을 뿐이에요"
    return f"그런데 {name} 뒤처진 폰이 아니에요. {josa(chess.square_name(front), '을/를')} 지키는 {side_name(not side)} 폰이 {rest}."


__all__ = ["IDEA_KO", "MINORS", "Sign", "aims", "answers", "backward", "grown", "hole", "hunters", "kept", "mended", "rank_of", "remedy", "seen", "sign", "signs", "space", "unlike"]
