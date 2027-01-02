"""폰 엔드게임의 까닭을 말한다. 정답을 먼저 알고, 판을 조금 바꿔 정답이 뒤집히는지 보고 나서 이름을 댄다.

오포지션은 모양만 보면 쉽게 붙일 수 있지만, 오포지션을 쥐고도 비기는 판과 없어도 이기는 판이 많다. 그래서 세 가지를 잰다.
1. 같은 판에서 차례만 바꾸면 결과가 달라지나. 달라져야 "누가 비켜야 하나"가 까닭이다.
2. 상대 킹을 한 칸 옆으로 옮기면 결과가 달라지나.
3. 공격하는 킹이 어느 칸에 서면 상대가 어디 있든, 누가 두든 이기나. 그런 칸이 키 스퀘어다. 외운 표가 아니라 계산한 정답에서 찾는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import chess

from app.analyzer.position_factors import is_passed
from app.coach.korean import josa
from experiments.review_loop.lexicon.endgame import opposition
from experiments.review_loop.lexicon.word import (
    BOARDS,
    eul,
    eun,
    iga,
    me,
    names,
    ro,
    wa,
)
from experiments.review_loop.outlook.weak import rank_of
from experiments.review_loop.theory.pawns import Verdict, after, best, line, solve

KINDS = {"direct": "오포지션", "distant": "원거리 오포지션", "diagonal": "대각선 오포지션"}
nm = chess.square_name


def say(winner: chess.Color | None) -> str:
    return "비겨요" if winner is None else f"{iga(me(winner))} 이겨요"


def turned(b: chess.Board) -> chess.Board | None:
    """차례만 바꾼 판."""
    other = b.copy(stack=False)
    other.turn, other.ep_square = not b.turn, None
    return other if other.is_valid() else None


def moved(b: chess.Board, side: chess.Color, to: chess.Square) -> chess.Board | None:
    """side의 킹만 다른 칸에 놓은 판."""
    king = b.king(side)
    if king is None or b.piece_at(to):
        return None
    other = b.copy(stack=False)
    other.remove_piece_at(king)
    other.set_piece_at(to, chess.Piece(chess.KING, side))
    return other if other.is_valid() else None


@lru_cache(maxsize=512)
def keys(white: int, black: int, side: chess.Color) -> tuple[chess.Square, ...]:
    """side의 킹이 서기만 하면, 상대 킹이 앞 어디에 있든, 누가 두든 이기는 칸."""
    found = []
    ahead = [(p, 1 if side else -1) for p in chess.scan_forward(white if side else black)]
    for k in chess.SQUARES:
        if (white | black) >> k & 1 or not any(abs(chess.square_file(k) - chess.square_file(p)) <= 1 and (chess.square_rank(k) - chess.square_rank(p)) * up > 0 for p, up in ahead):
            continue  # 폰의 앞길을 여는 칸만 키 스퀘어라고 부른다
        board = chess.Board(None)
        for s in chess.scan_forward(white):
            board.set_piece_at(s, chess.Piece(chess.PAWN, chess.WHITE))
        for s in chess.scan_forward(black):
            board.set_piece_at(s, chess.Piece(chess.PAWN, chess.BLACK))
        board.set_piece_at(k, chess.Piece(chess.KING, side))
        held = True
        for o in chess.SQUARES:
            if board.piece_at(o) or chess.square_distance(o, k) < 2:
                continue
            if any(chess.square_distance(o, p) < chess.square_distance(k, p) for p in chess.scan_forward(white if side else black)):
                continue  # 내 킹보다 먼저 폰에 닿으면 폰부터 잃는다. 키 스퀘어는 상대 킹이 앞을 막을 때의 말이다
            board.set_piece_at(o, chess.Piece(chess.KING, not side))
            for turn in chess.COLORS:
                board.turn = turn
                if held and board.is_valid():
                    v = solve(board)
                    held = v.winner is side and v.sure
            board.remove_piece_at(o)
            if not held:
                break
        if held:
            found.append(k)
    return tuple(found)


def keys_of(b: chess.Board, side: chess.Color) -> tuple[chess.Square, ...]:
    return keys(b.pieces_mask(chess.PAWN, chess.WHITE), b.pieces_mask(chess.PAWN, chess.BLACK), side)


def alone(b: chess.Board, side: chess.Color) -> chess.Square | None:
    """킹의 도움 없이 혼자 승격하는 폰. 제 킹을 가장 먼 구석들에 놓아도 이기는지로 확인한다."""
    runners = [p for p in b.pieces(chess.PAWN, side) if is_passed(b, p, side)]
    if not runners:
        return None
    p = max(runners, key=lambda s: rank_of(s, side))
    far = [c for c in (chess.A1, chess.H1, chess.A8, chess.H8, chess.A4, chess.H4) if chess.square_distance(c, p) >= 3 and chess.square_file(c) != chess.square_file(p)]
    tried = [o for c in far if (o := moved(b, side, c)) is not None]
    return p if tried and all(solve(o).winner is side for o in tried) else None


@dataclass(frozen=True)
class Reason:
    kind: str  # 이름
    text: str
    proof: str = ""  # 판을 바꿔 확인한 것


@dataclass(frozen=True)
class Account:
    """판 하나의 설명."""

    board: chess.Board
    verdict: Verdict
    reasons: tuple[Reason, ...]
    good: tuple[chess.Move, ...]  # 결과를 지키는 수
    plan: tuple[chess.Move, ...]
    slip: str = ""  # 자연스러워 보이지만 결과를 놓치는 수

    def words(self) -> str:
        b, held = self.board, [self.board.san(m) for m in self.good]
        out = [f"{iga(me(b.turn))} 둘 차례이고, 잘 두면 {say(self.verdict.winner)}."]
        for r in self.reasons:
            out.append(r.text + (f" {r.proof}" if r.proof else ""))
        total = b.legal_moves.count()
        if self.verdict.winner in (None, b.turn) and self.slip and len(held) < total:
            out.append((f"이 결과를 지키는 수는 {held[0]} 하나뿐이에요." if len(held) == 1 else f"이 결과를 지키는 수는 {josa(', '.join(held), '이에요/예요')}." if len(held) <= 3 else "") + f" {self.slip}")
        if self.plan:
            out.append(f"수순: {b.variation_san(list(self.plan))}")
        return "\n".join(x.strip() for x in out)


def attacker(b: chess.Board, v: Verdict) -> chess.Color:
    """이기려고 하는 쪽. 비기는 판이면 폰이 더 많거나 더 나아간 쪽."""
    if v.winner is not None:
        return v.winner
    return max(chess.COLORS, key=lambda c: (len(b.pieces(chess.PAWN, c)), max((rank_of(p, c) for p in b.pieces(chess.PAWN, c)), default=0), c))


def _shift(b: chess.Board, v: Verdict, side: chess.Color) -> str:
    """side의 킹을 옆 칸으로 옮기면 결과가 달라지나."""
    king = b.king(side)
    assert king is not None
    beside = sorted((s for s in chess.SquareSet(chess.BB_KING_ATTACKS[king])), key=lambda s: (chess.square_rank(s) != chess.square_rank(king), s))
    for s in beside:
        if (o := moved(b, side, s)) is not None and (w := solve(o)).sure and w.winner != v.winner:
            return f"{me(side)} 킹이 {nm(king)} 대신 {nm(s)}에 있어도 결과가 바뀌어서 {say(w.winner)}."
    return ""


def _rank(v: Verdict, side: chess.Color) -> int:
    return 0 if v.winner is None else 1 if v.winner is side else -1


def standoff(b: chess.Board, v: Verdict) -> Reason | None:
    """둘 차례인 쪽이 비켜야 해서 정해진 결과인가. 차례를 넘길 수 있다면 더 나았을 때만 그렇게 말한다."""
    other = turned(b)
    if other is None or not (w := solve(other)).sure or _rank(w, b.turn) <= _rank(v, b.turn):
        return None
    wk, bk = b.king(chess.WHITE), b.king(chess.BLACK)
    assert wk is not None and bk is not None
    proof = f"같은 판에서 {iga(me(not b.turn))} 둘 차례라면 {say(w.winner)}."
    found, side = opposition(b), attacker(b, v if v.winner is not None else w)
    if found is not None:
        gap = chess.square_distance(wk, bk) - 1
        face = f"두 킹이 {wa(nm(wk))} {nm(bk)}에서 {'한' if gap == 1 else gap} 칸을 두고 마주 섰는데 {iga(me(b.turn))} 둘 차례라서, {iga(me(not b.turn))} {eul(KINDS[found[0]])} 쥐고 있어요."
        gate = _gate(b, side)
        if side is b.turn:
            again = "다시 마주 서서" if _meets(b) else "따라와서"
            why = f"{me(b.turn)} 킹이 어느 쪽으로 비켜도 {me(not b.turn)} 킹이 {again} {gate}에 못 들어가게 해요." if gate else f"{me(b.turn)} 킹은 더 나아갈 수 없어요."
        else:
            why = f"{me(b.turn)} 킹이 한쪽으로 비키면 {me(side)} 킹이 반대쪽으로 돌아 {ro(gate)} 들어가요." if gate else f"{me(b.turn)} 킹이 비켜야 해서 길이 열려요."
        return Reason("오포지션", f"{face} {why}", f"{proof} {_shift(b, v, not side)}".strip())
    name = " 이런 판을 트레뷔셰라고 불러요." if BOARDS["trebuchet"].look(b) else ""
    return Reason("상호 추크츠방", f"{nm(wk)}의 백 킹과 {nm(bk)}의 흑 킹은 서로 짝이 되는 대응 칸에 서 있어요. 먼저 두는 쪽이 자리를 비켜야 해서 손해예요.{name}", proof)


def _meets(b: chess.Board) -> bool:
    """둘 차례인 쪽의 킹이 어디로 비켜도, 상대가 결과를 지키면서 다시 오포지션을 쥘 수 있나."""
    want = solve(b).winner
    king = b.king(b.turn)
    for m in b.legal_moves:
        if m.from_square != king:
            continue
        then = b.copy(stack=False)
        then.push(m)
        answers = []
        for a, w in best(then):
            now = then.copy(stack=False)
            now.push(a)
            answers.append(w.winner == want and now.ep_square is None and opposition(now) is not None)
        if not any(answers):
            return False
    return True


def _gate(b: chess.Board, side: chess.Color) -> str:
    """가장 가까운 키 스퀘어들."""
    king = b.king(side)
    found = keys_of(b, side)
    if king is None or not found:
        return ""
    near = min(chess.square_distance(king, s) for s in found)
    close = [s for s in found if chess.square_distance(king, s) == near][:3]
    return f"키 스퀘어 {names(close)}"


def explain(b: chess.Board) -> Account | None:
    """폰 엔드게임 하나를 설명한다. 정답을 모르면 None."""
    v = solve(b)
    if not v.sure:
        return None
    ranked = best(b)
    good = tuple(m for m, w in ranked if w.sure and w.winner == v.winner)
    side = attacker(b, v)
    plan = tuple(line(b, 9)) if v.winner is not None else _defence(b, side)
    reasons: list[Reason] = []
    runner = alone(b, side) if v.winner is not None else None
    king, guard = b.king(side), b.king(not side)
    assert king is not None and guard is not None
    if runner is not None:
        reasons.append(Reason("통과한 폰의 사각형", f"{nm(guard)}의 {me(not side)} 킹이 {nm(runner)} 폰의 사각형 밖에 있어서, 폰이 킹의 도움 없이 혼자 승격해요.", f"{me(side)} 킹을 먼 구석에 놓아도 이겨요."))
    elif v.winner is b.turn and (t := _triangle(b, v)) is not None:
        reasons.append(t)
    elif king in keys_of(b, side):
        reasons.append(Reason("키 스퀘어", f"{me(side)} 킹이 이미 키 스퀘어 {nm(king)}에 서 있어요.", f"여기서는 {me(not side)} 킹이 어디에 있든, 누가 둘 차례든 이겨요. 그래서 오포지션을 따질 필요가 없어요."))
    elif (r := standoff(b, v)) is not None:
        reasons.append(r)
    elif v.winner is not None:
        reasons += _through(b, v, good)
    else:
        saved = _handed(b, good) if b.turn is not side and len(good) <= 2 else None
        reasons.append(saved or _holds(b, side))
    return Account(b, v, tuple(reasons), good, plan, _slip(b, v, ranked))


def _triangle(b: chess.Board, v: Verdict) -> Reason | None:
    """가장 빠른 길이 한 수를 버려, 같은 판을 상대 차례로 만드는 길인가."""
    other, now, path = turned(b), b.copy(stack=False), line(b, 9)
    if other is None or not (w := solve(other)).sure or w.winner is not b.turn or w.plies >= v.plies:
        return None
    for i, m in enumerate(path):
        now.push(m)
        if i % 2 == 0 and now.board_fen() == b.board_fen():
            trip = [nm(x.to_square) for x in path[:i:2]]
            return Reason("삼각 이동", f"{me(b.turn)} 킹이 {eul(', '.join(trip))} 거쳐 {ro(nm(m.to_square))} 돌아와 차례를 넘겨요. 똑같은 판인데 이번에는 {iga(me(not b.turn))} 둘 차례라서 비켜야 해요.", f"처음부터 {iga(me(not b.turn))} 둘 차례였다면 {(v.plies - w.plies) // 2 + 1}수 빨리 이겨요.")
    return None


def _defence(b: chess.Board, side: chess.Color) -> tuple[chess.Move, ...]:
    """비기는 판에서, 이기려는 쪽이 가장 앞으로 나아가려 할 때 지키는 쪽이 어떻게 막는지."""
    now = b.copy(stack=False)
    found: list[chess.Move] = []
    gate = keys_of(b, side)
    while len(found) < 7 and (moves := [(m, w) for m, w in best(now) if w.winner is None]):
        if now.turn is side:
            king = now.king(side)
            at = [(min((chess.square_distance(m.to_square, s) for s in gate), default=0) if m.from_square == king else 9, -rank_of(m.to_square, side), m) for m, _ in moves]
            pick = min(at, key=lambda x: x[:2])[2]
        else:

            def faces(m: chess.Move) -> tuple[bool, int]:
                then = now.copy(stack=False)
                then.push(m)
                return opposition(then) is None, len([1 for s in gate if chess.square_distance(m.to_square, s) > 1])

            pick = min((m for m, _ in moves), key=faces)
        found.append(pick)
        now.push(pick)
    return tuple(found)


def _through(b: chess.Board, v: Verdict, good: tuple[chess.Move, ...]) -> list[Reason]:
    """이기는 수를 둔 뒤의 판에서 까닭을 찾는다."""
    side = v.winner
    assert side is not None
    if b.turn is not side:
        gate = _gate(b, side)
        return [Reason("키 스퀘어", f"{eun(me(b.turn))} {me(side)} 킹이 {ro(gate)} 가는 것을 막을 수 없어요." if gate else f"{eun(me(b.turn))} 폰을 막으러 갈 시간이 모자라요.")]
    if (r := _handed(b, good)) is not None:
        return [r]
    for m in good[:1]:
        then = b.copy(stack=False)
        then.push(m)
        king = then.king(side)
        if king in keys_of(then, side) and king is not None:
            return [Reason("키 스퀘어", f"{ro(b.san(m))} 키 스퀘어 {nm(king)}에 들어가요. 이제 누가 둘 차례든 이겨요.")]
    gate = _gate(b, side)
    return [Reason("키 스퀘어", f"{me(side)} 킹이 {gate}에 먼저 닿아요.")] if gate else []


def _handed(b: chess.Board, good: tuple[chess.Move, ...]) -> Reason | None:
    """결과를 지키는 수가, 상대를 먼저 비켜야 하는 자리로 모는 수인가."""
    for m in good:
        then = b.copy(stack=False)
        then.push(m)
        if then.ep_square is None and (r := standoff(then, after(b, m))) is not None:
            return Reason(r.kind, f"{iga(b.san(m))} 핵심이에요. 이 수를 두면 {r.text}", r.proof)
    return None


def _holds(b: chess.Board, side: chess.Color) -> Reason:
    gate, guard = _gate(b, side), b.king(not side)
    assert guard is not None
    if not gate:
        return Reason("키 스퀘어", f"이 폰으로는 {me(side)} 킹이 어디에 서도 늘 이기는 칸이 없어요.")
    return Reason("키 스퀘어", f"{me(side)} 킹이 {gate}에 들어가면 이기지만, {nm(guard)}의 {me(not side)} 킹이 늦지 않게 막아요.")


def _slip(b: chess.Board, v: Verdict, ranked: list[tuple[chess.Move, Verdict]]) -> str:
    """결과를 놓치는 수 가운데 가장 자연스러운 것. 앞으로 가는 폰과 킹을 먼저 본다."""
    if v.winner is not None and v.winner is not b.turn:
        return ""
    bad = [(m, w) for m, w in ranked if w.sure and w.winner != v.winner]
    if not bad:
        return ""
    ahead = 1 if b.turn else -1

    def natural(x: tuple[chess.Move, Verdict]) -> tuple[bool, int]:
        m = x[0]
        return b.piece_type_at(m.from_square) != chess.PAWN, -ahead * (chess.square_rank(m.to_square) - chess.square_rank(m.from_square))

    m, w = min(bad, key=natural)
    then = b.copy(stack=False)
    then.push(m)
    replies = best(then)
    text = f"{ro(b.san(m))} 두면 {say(w.winner)}."
    if replies:
        answer = replies[0][0]
        now = then.copy(stack=False)
        now.push(answer)
        seized = opposition(now) if now.ep_square is None else None
        flips = seized is not None and (o := turned(now)) is not None and solve(o).winner != w.winner
        tail = f"{iga(me(then.turn))} {ro(then.san(answer))} {eul(KINDS[seized[0]])} 쥐기 때문이에요." if flips and seized else f"{iga(me(then.turn))} {ro(then.san(answer))} 받아요."
        text += f" {tail}"
    return text


__all__ = ["Account", "Reason", "explain", "keys", "keys_of", "moved", "turned"]
