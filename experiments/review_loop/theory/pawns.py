"""킹과 폰만 남은 판을 끝까지 계산한다.

폰은 앞으로만 가므로 폰의 배치는 되돌아오지 않는다. 그래서 폰의 배치마다 두 킹의 자리와 차례를 모두 늘어놓고,
이미 계산한 다음 배치의 결과에서 거꾸로 풀면 승, 무, 패와 몇 수가 걸리는지가 정확히 나온다.

승격한 뒤는 따로 풀지 않는다. 승격한 퀸이 바로 잡히지 않고 상대 폰이 승격까지 두 칸 넘게 남았으면 이긴 것으로 본다.
상대 폰이 더 가까우면 여기서는 알 수 없다. 그런 자리를 모두 백이 이긴다고 치고 한 번, 흑이 이긴다고 치고 한 번 풀어서,
두 결과가 같을 때만 정답이라고 한다(sure).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from functools import lru_cache

import chess

KINGS = chess.BB_KING_ATTACKS
Pawns = tuple[int, int]  # 백 폰과 흑 폰의 자리
W, B = chess.WHITE, chess.BLACK


class TooHard(ValueError):
    """킹과 폰 말고 다른 기물이 있거나 폰이 너무 많다."""


@dataclass(frozen=True)
class Verdict:
    winner: chess.Color | None
    plies: int  # 승격이나 메이트까지 남은 수(한쪽이 두면 1). 비기면 0
    sure: bool = True


def _index(wk: int, bk: int, turn: bool) -> int:
    return (wk << 7) | (bk << 1) | turn


def _far(pawns: Pawns, side: chess.Color) -> bool:
    """side의 폰이 모두 승격까지 두 칸 넘게 남았나."""
    near = (chess.BB_RANK_6 | chess.BB_RANK_7) if side else (chess.BB_RANK_3 | chess.BB_RANK_2)
    return not pawns[0 if side else 1] & near


def _attacks(pawns: Pawns, side: chess.Color) -> int:
    found = 0
    for s in chess.scan_forward(pawns[0 if side else 1]):
        found |= chess.BB_PAWN_ATTACKS[side][s]
    return found


class Table:
    """폰 배치 하나에서 가능한 모든 판의 결과."""

    def __init__(self, pawns: Pawns, lean: chess.Color) -> None:
        self.pawns = pawns
        self.lean = lean  # 알 수 없는 자리는 이쪽이 이긴다고 친다
        self.winner: dict[int, chess.Color] = {}
        self.plies: dict[int, int] = {}
        self.legal: set[int] = set()
        self._solve()

    def _solve(self) -> None:
        taken = self.pawns[0] | self.pawns[1]
        hits = {c: _attacks(self.pawns, c) for c in (W, B)}
        for wk in chess.SQUARES:
            for bk in chess.SQUARES:
                if wk == bk or KINGS[wk] >> bk & 1 or (taken >> wk | taken >> bk) & 1:
                    continue
                if not hits[W] >> bk & 1:
                    self.legal.add(_index(wk, bk, W))
                if not hits[B] >> wk & 1:
                    self.legal.add(_index(wk, bk, B))
        left: dict[int, int] = {}
        worst: dict[int, int] = {}
        heap: list[tuple[int, int, chess.Color]] = []
        for at in self.legal:
            wk, bk, turn = at >> 7, at >> 1 & 63, bool(at & 1)
            king, other = (wk, bk) if turn else (bk, wk)
            inside = 0
            safe, longest, out = False, 0, 0  # safe: 지지 않는 길이 있다
            for to in chess.scan_forward(KINGS[king] & ~KINGS[other] & ~hits[not turn] & ~self.pawns[0 if turn else 1]):
                if taken >> to & 1:
                    continue
                inside += 1
            for v in self._exits(wk, bk, turn):
                out += 1
                if v.winner is turn:
                    heapq.heappush(heap, (v.plies + 1, at, turn))
                    safe = True
                elif v.winner is None:
                    safe = True
                else:
                    longest = max(longest, v.plies)
            if inside + out == 0:
                if hits[not turn] >> king & 1:
                    heapq.heappush(heap, (0, at, not turn))
                continue
            left[at] = -1 if safe else inside
            worst[at] = longest
            if not safe and inside == 0:
                heapq.heappush(heap, (longest + 1, at, not turn))
        while heap:
            d, at, who = heapq.heappop(heap)
            if at in self.winner:
                continue
            self.winner[at], self.plies[at] = who, d
            wk, bk, mover = at >> 7, at >> 1 & 63, not at & 1  # 이 판에 이르게 둔 쪽
            king = wk if mover else bk
            for back in chess.scan_forward(KINGS[king]):
                was = _index(back, bk, W) if mover else _index(wk, back, B)
                if was not in self.legal or was in self.winner:
                    continue
                if who is mover:
                    heapq.heappush(heap, (d + 1, was, mover))
                elif left.get(was, -1) > 0:
                    left[was] -= 1
                    worst[was] = max(worst[was], d)
                    if left[was] == 0:
                        heapq.heappush(heap, (worst[was] + 1, was, who))

    def _exits(self, wk: int, bk: int, turn: bool) -> list[Verdict]:
        """폰의 배치가 바뀌는 수들의 결과. 폰을 밀거나, 폰으로나 킹으로 폰을 잡는 수."""
        found = []
        mine, yours = self.pawns if turn else self.pawns[::-1]
        king, other = (wk, bk) if turn else (bk, wk)
        for to in chess.scan_forward(KINGS[king] & yours & ~KINGS[other]):
            rest = yours & ~chess.BB_SQUARES[to]
            after = (mine, rest) if turn else (rest, mine)
            if not _attacks(after, not turn) >> to & 1:
                found.append(_look(after, *((to, bk) if turn else (wk, to)), not turn, self.lean))
        step = 8 if turn else -8
        full = mine | yours | chess.BB_SQUARES[wk] | chess.BB_SQUARES[bk]
        for s in chess.scan_forward(mine):
            goals = []
            if not full >> (s + step) & 1:
                goals.append(s + step)
                if chess.square_rank(s) == (1 if turn else 6) and not full >> (s + 2 * step) & 1:
                    goals.append(s + 2 * step)
            goals += chess.scan_forward(chess.BB_PAWN_ATTACKS[turn][s] & yours)
            for to in goals:
                now, rest = mine & ~chess.BB_SQUARES[s], yours & ~chess.BB_SQUARES[to]
                bare = (now, rest) if turn else (rest, now)
                if _attacks(bare, not turn) >> king & 1:
                    continue
                if chess.square_rank(to) in (0, 7):
                    found.append(_crowned(bare, to, wk, bk, turn, self.lean))
                    continue
                now |= chess.BB_SQUARES[to]
                after = (now, rest) if turn else (rest, now)
                if abs(to - s) == 16 and chess.BB_PAWN_ATTACKS[turn][s + step] & rest:
                    found.append(_en_passant(after, s + step, to, wk, bk, turn, self.lean))
                else:
                    found.append(_look(after, wk, bk, not turn, self.lean))
        return found


def _en_passant(after: Pawns, spot: int, to: int, wk: int, bk: int, turn: bool, lean: bool) -> Verdict:
    """두 칸 밀었을 때, 상대가 앙파상으로 잡는 편이 나으면 그 결과."""
    best = _look(after, wk, bk, not turn, lean)
    mine, yours = after if turn else after[::-1]
    for p in chess.scan_forward(chess.BB_PAWN_ATTACKS[turn][spot] & yours):
        rest, came = mine & ~chess.BB_SQUARES[to], yours & ~chess.BB_SQUARES[p] | chess.BB_SQUARES[spot]
        now = (rest, came) if turn else (came, rest)
        if _attacks(now, turn) >> (bk if turn else wk) & 1:
            continue
        v = _look(now, wk, bk, turn, lean)
        v = Verdict(v.winner, v.plies + 1)
        if _worth(v, not turn) > _worth(best, not turn):
            best = v
    return best


def _worth(v: Verdict, side: chess.Color) -> int:
    return 0 if v.winner is None else (1000 - v.plies if v.winner is side else v.plies - 1000)


def _crowned(rest: Pawns, at: int, wk: int, bk: int, turn: bool, lean: bool) -> Verdict:
    king, other = (wk, bk) if turn else (bk, wk)
    if KINGS[other] >> at & 1 and not KINGS[king] >> at & 1:
        after = _look(rest, *((wk, at) if turn else (at, bk)), turn, lean)  # 승격하자마자 잡힌다
        return Verdict(after.winner, after.plies + 1)
    board = chess.Board(None)
    for side, pawns in zip((W, B), rest):
        for s in chess.scan_forward(pawns):
            board.set_piece_at(s, chess.Piece(chess.PAWN, side))
    board.set_piece_at(wk, chess.Piece(chess.KING, W))
    board.set_piece_at(bk, chess.Piece(chess.KING, B))
    board.turn = not turn
    for kind in (chess.QUEEN, chess.ROOK):
        board.set_piece_at(at, chess.Piece(kind, turn))
        if not board.is_stalemate():
            return Verdict(turn if _far(rest, not turn) else lean, 0)
    return Verdict(None, 0)


@lru_cache(maxsize=4096)
def table(pawns: Pawns, lean: chess.Color) -> Table:
    return Table(pawns, lean)


def _look(pawns: Pawns, wk: int, bk: int, turn: bool, lean: bool) -> Verdict:
    if not pawns[0] | pawns[1]:
        return Verdict(None, 0)
    t, at = table(pawns, lean), _index(wk, bk, turn)
    return Verdict(t.winner[at], t.plies[at]) if at in t.winner else Verdict(None, 0)


def _agree(one: Verdict, two: Verdict) -> Verdict:
    return Verdict(one.winner, max(one.plies, two.plies), one.winner == two.winner)


def look(pawns: Pawns, wk: int, bk: int, turn: chess.Color) -> Verdict:
    one = _look(pawns, wk, bk, turn, W)
    return _agree(one, _look(pawns, wk, bk, turn, B)) if pawns[0] and pawns[1] else one


def solve(board: chess.Board) -> Verdict:
    """킹과 폰만 남은 판의 정답."""
    pawns = (board.pieces_mask(chess.PAWN, W), board.pieces_mask(chess.PAWN, B))
    wk, bk = board.king(W), board.king(B)
    if board.occupied != pawns[0] | pawns[1] | board.kings or wk is None or bk is None or chess.popcount(pawns[0] | pawns[1]) > 4:
        raise TooHard(board.fen())
    if board.ep_square is not None and board.has_legal_en_passant():
        raise TooHard("앙파상을 할 수 있는 판은 둔 뒤의 판으로 물어야 한다")
    return look(pawns, wk, bk, board.turn)


def after(board: chess.Board, move: chess.Move) -> Verdict:
    """그 수를 둔 뒤의 정답."""
    then = board.copy(stack=False)
    then.push(move)
    if move.promotion:
        rest = (then.pieces_mask(chess.PAWN, W), then.pieces_mask(chess.PAWN, B))
        wk, bk = then.king(W), then.king(B)
        assert wk is not None and bk is not None
        return _agree(*(_crowned(rest, move.to_square, wk, bk, board.turn, lean) for lean in (W, B)))
    if then.ep_square is not None and then.has_legal_en_passant():
        found = [after(then, m) for m in then.legal_moves]
        best = max(found, key=lambda v: _worth(v, then.turn))
        return Verdict(best.winner, best.plies + 1 if best.winner is not None else 0, best.sure)
    return solve(then)


def best(board: chess.Board) -> list[tuple[chess.Move, Verdict]]:
    """모든 수와 그 정답을 좋은 순서로."""
    found = [(m, after(board, m)) for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
    return sorted(found, key=lambda x: -_worth(x[1], board.turn))


def line(board: chess.Board, plies: int = 12) -> list[chess.Move]:
    """양쪽이 가장 잘 둔 수순. 승격하면 멈춘다."""
    now = board.copy(stack=False)
    found: list[chess.Move] = []
    while len(found) < plies and (moves := best(now)):
        found.append(moves[0][0])
        now.push(moves[0][0])
        if found[-1].promotion:
            break
    return found


__all__ = ["TooHard", "Verdict", "after", "best", "line", "look", "solve"]
