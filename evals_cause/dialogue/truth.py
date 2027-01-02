"""생각이 통하는지의 정답. 답을 만드는 쪽의 코드를 쓰지 않고, 바람이 상대의 가장 좋은 응수 뒤에도 판에 남는지를 본다.

- 바람이 남는다: 약한 칸이면 나이트가 그 칸에 들어가도 손해가 없고, 이미 들어갔으면 그대로 서 있다. 뒤처진 폰이면 그 폰이 그 자리에서 여전히 공격받고 여전히
  뒤처져 있다. 공간이면 민 폰이 그대로 서서 그 칸들을 지킨다.
- 상대의 응수는 하나만 보지 않는다. 비슷하게 좋은 응수가 모두 같은 결과를 낼 때만 문항으로 쓴다.
- 점수는 둘 차례인 쪽에서 본 cp이고, 경계에 걸친 것은 버린다.
"""

from __future__ import annotations

from collections.abc import Iterator

import chess

from evals_cause.dialogue.contract import Frozen, Idea, Verdict
from evals_cause.dialogue.geometry import denied, holds, is_backward
from evals_cause.engine import Engine

WIDE, DEEP, LAND = 400_000, 400_000, 150_000  # 지금 판, 그 수를 둔 판, 바람을 이룬 판
FINE, COST = 30, 120  # 이만큼 안이면 괜찮은 수, 이만큼 넘으면 잃는 것이 큰 수
NEAR, LANDED = 25, 50  # 비슷하게 좋은 응수, 바람을 이룰 때 봐주는 손해
REPLIES = 8
CLOSE = 4  # 비슷하게 좋은 응수는 좋은 순서로 이만큼까지 본다


class Wish(Frozen):
    """사람이 품은 생각 하나."""

    fen: str
    idea: Idea
    spot: str
    move: str


class Truth(Frozen):
    wish: Wish
    verdict: Verdict
    also: tuple[Verdict, ...] = ()  # 함께 맞다고 치는 판정
    near: tuple[str, ...] = ()  # 상대의 가장 좋은 응수와 비슷하게 좋은 응수
    stops: tuple[str, ...] = ()  # 바람을 막는 상대의 좋은 응수
    paid: tuple[int, ...] = ()  # stops마다 상대가 가장 좋은 응수보다 잃는 cp
    softs: tuple[str, ...] = ()  # 상대가 이렇게 받으면 바람이 이루어지는 덜 좋은 응수
    best: str  # 이 판에서 가장 좋은 수
    lost: int  # 가장 좋은 수보다 잃는 cp


def after(board: chess.Board, move: chess.Move) -> chess.Board:
    then = board.copy(stack=False)
    then.push(move)
    return then


def links(wish: Wish) -> bool:
    """이 수가 그 일을 시작하는가. 둔 기물이 새로 그 칸을 겨누거나, 민 폰이 새 칸을 지킨다."""
    board, move, spot = chess.Board(wish.fen), chess.Move.from_uci(wish.move), chess.parse_square(wish.spot)
    if wish.idea is Idea.SPACE:
        return move.to_square == spot and board.piece_type_at(move.from_square) == chess.PAWN and bool(denied(board, move))
    if wish.idea is Idea.HOLE and move.to_square == spot:
        return board.piece_type_at(move.from_square) == chess.KNIGHT
    then = after(board, move)
    return spot in then.attacks(move.to_square) and spot not in board.attacks(move.from_square)


def is_apart(wish: Wish) -> bool:
    """이 수가 그 일과 아무 상관이 없는가. 길을 열거나 막거나 받쳐 주지도 않는다."""
    board, move, spot = chess.Board(wish.fen), chess.Move.from_uci(wish.move), chess.parse_square(wish.spot)
    side, then = board.turn, after(board, move)
    if board.piece_type_at(move.from_square) in (chess.KNIGHT, chess.PAWN) or move.to_square == spot or board.is_capture(move):
        return False
    if set(board.attackers(side, spot)) != set(then.attackers(side, spot)) or then.is_check():
        return False
    free = after(then, chess.Move.null())
    if wish.idea is Idea.HOLE:
        return _steps(board, spot, side) <= _steps(free, spot, side)
    return not {m.uci() for m in _hits(free, spot)} - {m.uci() for m in _hits(board, spot)}


def _steps(board: chess.Board, spot: chess.Square, side: chess.Color) -> int:
    """나이트가 제 편 기물을 피해 그 칸까지 가는 데 드는 수. 이 수가 길을 터 주었다면 줄어든다."""
    reached, steps = set(board.pieces(chess.KNIGHT, side)), 0
    while reached and spot not in reached and steps < 6:
        reached |= {t for s in reached for t in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[s]) if board.color_at(t) != side}
        steps += 1
    return steps


def _hits(board: chess.Board, spot: chess.Square) -> list[chess.Move]:
    """다음 수에 그 폰을 새로 공격하게 되는 수."""
    return [m for m in board.legal_moves if spot in after(board, m).attacks(m.to_square) and spot not in board.attacks(m.from_square)]


class Judge:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._tops: dict[str, list[tuple[chess.Move, int, list[chess.Move]]]] = {}

    def top(self, board: chess.Board) -> list[tuple[chess.Move, int, list[chess.Move]]]:
        key = board.fen()
        if key not in self._tops:
            self._tops[key] = self._engine.choices(board, WIDE, 8)
        return self._tops[key]

    def _value(self, board: chess.Board, side: chess.Color, nodes: int) -> int:
        white = self._engine.white_cp(board, nodes)
        return max(-1000, min(1000, white if side else -white))

    def alive(self, wish: Wish, board: chess.Board) -> bool | None:
        """사람이 둘 차례인 판에서 바람이 아직 살아 있나. 그 칸에서 주고받게 되면 어느 쪽이라고 하지 않는다."""
        move, spot, side = chess.Move.from_uci(wish.move), chess.parse_square(wish.spot), chess.Board(wish.fen).turn
        mover = board.piece_at(move.to_square)
        if wish.idea is Idea.HOLE and move.to_square == spot:
            if mover is None or mover.color != side:
                return None
            if any(board.piece_type_at(s) == chess.PAWN for s in board.attackers(not side, spot)):
                return False
            return None if _falls(board, spot, self._engine.best_line(board, LAND)) else True
        if mover is None or mover.color != side:
            return False
        if wish.idea is Idea.SPACE:
            return not _falls(board, spot, self._engine.best_line(board, LAND))
        if wish.idea is Idea.BACKWARD:
            return is_backward(board, spot, side) is not False and spot in board.attacks(move.to_square) and board.color_at(spot) == (not side)
        land = chess.Move(move.to_square, spot)
        if land not in board.legal_moves:
            return False
        return self._value(board, side, LAND) - self._value(after(board, land), side, LAND) <= LANDED

    def judge(self, wish: Wish) -> Truth | None:
        """뚜렷하지 않으면 None."""
        board, move, spot = chess.Board(wish.fen), chess.Move.from_uci(wish.move), chess.parse_square(wish.spot)
        side, then = board.turn, after(board, move)
        if then.is_game_over():
            return None
        found = self.top(board)
        replies = self._engine.choices(then, DEEP, REPLIES)
        worth = -replies[0][1]
        lost = max(0, found[0][1] - worth)
        best = found[0][0].uci()
        near = [m for m, cp, _ in replies if replies[0][1] - cp <= NEAR][:CLOSE]
        made = dict[chess.Move, bool | None]()
        real = True if wish.idea is Idea.SPACE else holds(wish.idea, board, spot, side)

        def told(verdict: Verdict, *also: Verdict) -> Truth:
            if verdict in (Verdict.WORKS, Verdict.STOPPED, Verdict.COSTLY):  # 나머지 응수는 이어지는 말에만 쓰므로 정답이 정해진 뒤에 본다
                made.update({m: self.alive(wish, after(then, m)) for m, _, _ in replies if m not in made})
            stops = tuple(m.uci() for m, _, _ in replies if made.get(m) is False)
            paid = tuple(replies[0][1] - cp for m, cp, _ in replies if made.get(m) is False)
            softs = tuple(m.uci() for m, cp, _ in replies if made.get(m) and m not in near and -cp >= found[0][1] - FINE)
            return Truth(wish=wish, verdict=verdict, also=also, near=tuple(m.uci() for m in near), stops=stops, paid=paid, softs=softs, best=best, lost=lost)

        if not links(wish):
            return told(Verdict.UNLINKED) if real and is_apart(wish) and lost <= FINE else None
        if real is None or real is False and lost > FINE or lost > FINE and real and lost < COST and not self._idle(wish, then):
            return None
        for m in near:
            made[m] = self.alive(wish, after(then, m))
            if (made[m] is None or made[m] != made[near[0]]) and lost < COST:
                return None  # 뚜렷하지 않거나, 비슷하게 좋은 응수끼리 결과가 다르다
        kept, gone = all(made.values()), all(v is False for v in made.values())
        if real is False:
            # 상대가 정말 폰으로 쫓거나 지킬 수 있을 때만 쓴다. 그래서 막힌다고 말해도 맞다
            return told(Verdict.UNTRUE, Verdict.STOPPED) if gone else None
        if lost >= COST:
            return told(Verdict.COSTLY, *((Verdict.STOPPED,) if gone else ()))
        if kept and lost <= FINE:
            return told(Verdict.WORKS)
        if gone and self._idle(wish, then):
            return told(Verdict.STOPPED, *((Verdict.COSTLY,) if lost > 2 * FINE else ()))
        return None

    def _idle(self, wish: Wish, then: chess.Board) -> bool:
        """상대가 쉬면 이루어지나."""
        if then.is_check():
            return False
        free = then.copy(stack=False)
        free.push(chess.Move.null())
        free.clear_stack()
        return bool(self.alive(wish, free))


def _falls(board: chess.Board, spot: chess.Square, line: list[chess.Move]) -> bool:
    """좋은 수순에서 그 폰이 곧 잡히거나 떠나나."""
    return any(spot in (m.to_square, m.from_square) for m in line[:5])


def wishes(board: chess.Board, tops: list[chess.Move]) -> Iterator[Wish]:
    """이 판에서 사람이 품을 만한 생각들. 맞는 것과 틀린 것이 섞여 있다."""
    side, fen = board.turn, board.fen()
    spots = {
        Idea.HOLE: [s for s in chess.SQUARES if holds(Idea.HOLE, board, s, side) is not None and board.color_at(s) != side],
        Idea.BACKWARD: [s for s in board.pieces(chess.PAWN, not side) if 2 <= chess.square_rank(s) <= 5 or is_backward(board, s, side)],
    }
    for move in board.legal_moves:
        kind, to = board.piece_type_at(move.from_square), chess.square_name(move.to_square)
        if board.is_capture(move) or board.gives_check(move) or move.promotion or board.is_castling(move):
            continue
        if kind == chess.PAWN:
            wish = Wish(fen=fen, idea=Idea.SPACE, spot=to, move=move.uci())
            if chess.square_rank(move.to_square) in (3, 4) and links(wish) and chess.square_file(move.to_square) in range(1, 7):
                yield wish
            continue
        for idea, cells in spots.items():
            if idea is Idea.HOLE and kind != chess.KNIGHT or idea is Idea.BACKWARD and kind == chess.KING:
                continue
            for s in cells:
                wish = Wish(fen=fen, idea=idea, spot=chess.square_name(s), move=move.uci())
                if holds(idea, board, s, side) is not None and links(wish):
                    yield wish
    for move in tops:
        for idea, cells in spots.items():
            for s in cells:
                wish = Wish(fen=fen, idea=idea, spot=chess.square_name(s), move=move.uci())
                if holds(idea, board, s, side) and is_apart(wish) and not links(wish) and _reachable(board, idea, s):
                    yield wish


def _reachable(board: chess.Board, idea: Idea, spot: chess.Square) -> bool:
    """약한 칸이면 나이트가 두 수 안에 갈 수 있어야 그 생각을 할 만하다."""
    if idea is not Idea.HOLE:
        return True
    return any(chess.square_distance(n, spot) <= 4 for n in board.pieces(chess.KNIGHT, board.turn))
