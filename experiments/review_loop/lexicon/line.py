"""수순을 끝까지 따라가야 확인되는 말. 전술의 이름은 모두 여기 있다.

모양만 맞는다고 이름을 붙이지 않는다. 예전 코치(app/analyzer/tactic_motifs.py)처럼 세 가지를 함께 본다.
1. 수순이 끝났을 때 정말 이득이 남았나. 기물 점수나 메이트로 확인한다(Line.pays).
2. 그 모양이 그 이득에 정말 쓰였나. 포크라면 노리던 것을 그 기물이 실제로 잡아야 한다.
3. 판에서 확인되는 까닭을 댈 수 있나.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange
from app.analyzer.position_factors import is_passed
from experiments.review_loop.lexicon.moves import _hangs, hit, menaces
from experiments.review_loop.lexicon.shape import (
    BISHOP,
    KING,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    force,
    forward,
    is_endgame,
    material,
    officers,
)
from experiments.review_loop.lexicon.word import (
    LINES,
    SLIDERS,
    Hit,
    Step,
    eul,
    foe,
    iga,
    line_word,
    me,
    piece,
    ro,
    wa,
)
from experiments.review_loop.outlook.weak import rank_of

WORTH = 100  # 이만큼은 얻어야 이득이라고 한다


@dataclass(frozen=True)
class Line:
    """board에서 moves를 차례로 두는 수순. 첫 수를 두는 쪽에서 본다. last는 바로 앞에 상대가 둔 수."""

    board: chess.Board
    moves: tuple[chess.Move, ...]
    last: chess.Move | None = None
    before: chess.Board | None = None  # last를 두기 전의 판

    @classmethod
    def of(cls, board: chess.Board, moves: Sequence[str], last: str | None = None, before: chess.Board | None = None) -> Line:
        return cls(board, tuple(chess.Move.from_uci(m) for m in moves), None if last is None else chess.Move.from_uci(last), before)

    @property
    def side(self) -> chess.Color:
        return self.board.turn

    @cached_property
    def boards(self) -> list[chess.Board]:
        """수를 하나씩 둔 판. boards[i]는 moves[i]를 두기 직전이다."""
        now, found = self.board.copy(stack=False), [self.board.copy(stack=False)]
        for m in self.moves:
            now.push(m)
            found.append(now.copy(stack=False))
        return found

    @cached_property
    def steps(self) -> list[Step]:
        return [Step(b, m) for b, m in zip(self.boards, self.moves)]

    @cached_property
    def mate(self) -> bool:
        """첫 수를 둔 쪽이 메이트했나."""
        return self.boards[-1].is_checkmate() and self.boards[-1].turn != self.side

    @cached_property
    def course(self) -> list[int]:
        """한 수씩 둘 때마다, 처음보다 기물에서 얼마나 앞섰나."""
        start = material(self.board, self.side)
        return [material(b, self.side) - start for b in self.boards]

    @cached_property
    def gain(self) -> int:
        """끝에 남는 이득. 마지막 판에서 상대가 바로 되잡을 것이 있으면 그만큼 뺀다."""
        end = self.boards[-1]
        owed = 0 if end.turn == self.side or self.mate else max((best_exchange(end, s) for s in chess.SquareSet(end.occupied_co[self.side] & ~end.kings)), default=0)
        return self.course[-1] - max(0, owed)

    @cached_property
    def pays(self) -> bool:
        return self.mate or self.gain >= WORTH

    @property
    def mine(self) -> range:
        """첫 수를 둔 쪽이 두는 차례들."""
        return range(0, len(self.moves), 2)

    def taken(self, ply: int) -> chess.PieceType | None:
        """ply번째 수가 잡은 기물."""
        step = self.steps[ply]
        return PAWN if step.board.is_en_passant(step.move) else step.board.piece_type_at(step.move.to_square)

    def follow(self, square: chess.Square, start: int, stop: int) -> chess.Square | None:
        """start번째 수를 두기 직전에 square에 있던 기물이 stop번째 직전에 있는 칸. 잡혔으면 None."""
        for m in self.moves[start:stop]:
            if m.from_square == square:
                square = m.to_square
            elif m.to_square == square:
                return None
        return square

    def won(self, ply: int) -> bool:
        """ply번째 수로 잡은 것이 남는 장사인가. 폰 하나로는 모자라고, 되잡혀서 본전이어도 아니다."""
        kind = self.taken(ply)
        if kind is None:
            return False
        later = self.course[min(ply + 2, len(self.course) - 1)]
        return later - self.course[ply] >= 80 or self.boards[ply + 1].is_checkmate()


def _paid(look: Callable[[Line], Iterable[Hit]]) -> Callable[[Line], Iterable[Hit]]:
    """끝에 이득이 남는 수순에서만 찾는다."""
    return lambda line: look(line) if line.pays else ()


def prize(line: Line) -> str:
    """무엇을 얻었나."""
    return "메이트가 돼요" if line.mate else f"{line.gain / 100:g}점을 얻어요"


# --- 둘을 함께 노리기 --------------------------------------------------------------------


def _forks(line: Line) -> Iterable[tuple[int, chess.Square, list[chess.Square], chess.Square]]:
    """(몇 번째 수, 포크한 기물의 칸, 노린 것들, 실제로 잡은 칸)."""
    for i in line.mine:
        spot, then = line.moves[i].to_square, line.boards[i + 1]
        kind = then.piece_type_at(spot)
        if kind == KING and not line.taken(i) and len(officers(then, line.side)) > 3:
            continue
        prey = [t for t in hit(then, spot) if then.piece_type_at(t) != PAWN]
        if len(prey) < 2 or best_exchange(then, spot) > 0:
            continue
        if then.is_checkmate():
            continue
        if i + 1 == len(line.moves):  # 수순이 포크에서 끝났다. 작은 쪽이라도 잡으면 이득인가
            yield i, spot, prey, prey[-1]
            return
        if not line.pays:
            continue
        for j in range(i + 2, min(i + 5, len(line.moves)), 2):
            by = line.follow(spot, i + 1, j)
            if by is None or line.moves[j].from_square != by:
                break
            goal = line.moves[j].to_square
            origin = next((t for t in prey if line.follow(t, i + 1, j) == goal), None)
            if origin is not None and line.won(j):
                yield i, spot, prey, origin
                break


def _fork_text(line: Line, i: int, spot: chess.Square, prey: list[chess.Square]) -> str:
    then = line.boards[i + 1]
    return f"{iga(piece(then, spot))} {wa(piece(then, prey[0]))} {eul(piece(then, prey[1]))} 함께 노려서, 하나를 피하면 다른 하나를 잡아요"


@line_word("fork", "포크", "Fork", "기물 하나로 상대 기물 둘 이상을 한꺼번에 노리는 것. 하나를 피하면 다른 하나를 잡는다.", "양수겸장")
def _fork(line: Line) -> Iterable[Hit]:
    for i, spot, prey, _ in _forks(line):
        yield (spot, *prey), line.side, _fork_text(line, i, spot, prey)


@line_word("royal_fork", "로열 포크", "Royal Fork", "나이트로 킹과 퀸을 함께 노리는 포크.")
def _royal(line: Line) -> Iterable[Hit]:
    for i, spot, prey, _ in _forks(line):
        then = line.boards[i + 1]
        if then.piece_type_at(spot) == KNIGHT and {KING, QUEEN} <= {then.piece_type_at(t) for t in prey}:
            yield (spot, *prey), line.side, _fork_text(line, i, spot, prey)


@line_word("family_fork", "패밀리 포크", "Family Fork", "나이트로 킹과 퀸, 그리고 또 다른 기물까지 셋 넘게 함께 노리는 포크.", "패밀리 체크")
def _family(line: Line) -> Iterable[Hit]:
    for i, spot, prey, _ in _forks(line):
        then = line.boards[i + 1]
        if then.piece_type_at(spot) == KNIGHT and {KING, QUEEN} <= {then.piece_type_at(t) for t in prey} and len(prey) >= 3:
            yield (spot, *prey), line.side, f"{iga(piece(then, spot))} 킹과 퀸을 포함해 {len(prey)}개를 함께 노려요"


# --- 줄에서 일어나는 것 -------------------------------------------------------------------


@line_word("skewer", "스큐어", "Skewer", "앞의 귀한 기물을 줄에서 공격해 비키게 하고, 그 뒤의 기물을 잡는 것. 핀을 뒤집은 모양이다.", "꼬치")
@_paid
def _skewer(line: Line) -> Iterable[Hit]:
    for j in line.mine:
        if j < 2 or line.taken(j) is None or line.steps[j].kind not in SLIDERS:
            continue
        a, z, reply = line.moves[j].from_square, line.moves[j].to_square, line.moves[j - 1]
        view = line.boards[j - 1]  # 상대가 비키기 직전
        if view.color_at(a) != line.side or view.color_at(z) == line.side or reply.to_square == z:
            continue
        between = chess.SquareSet(chess.between(a, z)) & view.occupied
        if list(between) != [reply.from_square]:
            continue
        front, back = view.piece_type_at(reply.from_square) or PAWN, view.piece_type_at(z) or PAWN
        if (front == KING or PIECE_VALUES[front] > PIECE_VALUES[back]) and front != PAWN and line.won(j):
            yield (a, reply.from_square, z), line.side, f"{iga(piece(view, a))} {eul(piece(view, reply.from_square))} 공격해 비키게 하고, 그 뒤의 {eul(piece(view, z))} 잡아요"


@line_word("pin", "핀", "Pin", "뒤에 더 귀한 기물이 있어 움직이지 못하는 기물을 이용해 이득을 보는 것.", "핀 이용하기", note="판만 보고 핀이 있는지를 묻는 말은 판의 말에 따로 있다. 여기서는 핀 덕분에 이득을 본 수순만 찾는다.")
def _pin(line: Line) -> Iterable[Hit]:
    for j in line.mine:
        view, move, then = line.boards[j], line.moves[j], line.boards[j + 1]
        # 묶여서 달아나지 못한 기물을 잡는다. 상대가 체크를 막느라 바빴거나 방금 끼어든 기물이면 핀의 몫이 아니다
        if j >= 1 or line.before is not None:
            past, reply = (line.boards[j - 1], line.moves[j - 1]) if j else (line.before, line.last)
            held, kind = move.to_square, view.piece_type_at(move.to_square)
            if past is not None and reply is not None and kind not in (None, PAWN, KING) and reply.to_square != held and not past.is_check() and line.won(j) and line.pays and (found := _bound(past, held)) is not None and past.attacks(held):
                yield (found[0], held, found[1]), line.side, f"{iga(piece(past, found[0]))} {eul(piece(past, held))} {piece(past, found[1])} 앞에 묶어서, 달아나지 못하는 그 기물을 잡아요"
                return
        # 묶인 기물이 지키는 것처럼 보이는 칸에 들어간다
        goal = move.to_square
        if not (line.boards[j + 1].is_check() or line.taken(j) is not None) or not (line.pays or then.is_checkmate()):
            continue
        for held in chess.SquareSet(then.occupied_co[not line.side]):
            if then.piece_type_at(held) in (KING, None) or goal not in then.attacks(held) or (found := _bound(then, held)) is None:
                continue
            if chess.ray(found[0], found[1]) >> goal & 1 or found[0] == goal:
                continue
            if then.is_pinned(not line.side, held) or line.won(j):
                yield (found[0], held, found[1]), line.side, f"{iga(piece(then, held))} {piece(then, found[1])} 앞에 묶여 있어서, {chess.square_name(goal)}에 들어간 기물을 잡지 못해요"
                return


def _bound(b: chess.Board, held: chess.Square) -> tuple[chess.Square, chess.Square] | None:
    """held가 묶여 있으면 (묶은 기물, 뒤의 기물)."""
    side = b.color_at(held)
    if side is None:
        return None
    back = b.king(side) if b.is_pinned(side, held) else _shielding(b, held)
    by = _pinner(b, held, back)
    return None if by is None or back is None else (by, back)


def _shielding(b: chess.Board, held: chess.Square) -> chess.Square | None:
    """held가 비키면 더 귀한 기물이 잡히는가. 그 기물의 칸."""
    side = b.color_at(held)
    for by in b.attackers(not side, held):
        if b.piece_type_at(by) not in SLIDERS:
            continue
        beyond = [t for t in chess.SquareSet(chess.ray(by, held)) & b.occupied if chess.between(by, t) >> held & 1]
        back = min(beyond, key=lambda t: chess.square_distance(by, t), default=None)
        if back is not None and b.color_at(back) == side and PIECE_VALUES.get(b.piece_type_at(back) or PAWN, 0) > max(PIECE_VALUES[b.piece_type_at(held) or PAWN], PIECE_VALUES[b.piece_type_at(by) or PAWN]):
            return back
    return None


def _pinner(b: chess.Board, held: chess.Square, back: chess.Square | None) -> chess.Square | None:
    if back is None:
        return None
    side = b.color_at(held)
    return next((by for by in b.attackers(not side, held) if b.piece_type_at(by) in SLIDERS and chess.between(by, back) >> held & 1 and not chess.between(held, back) & b.occupied), None)


@line_word("x_ray", "엑스레이", "X-Ray Attack", "사이에 낀 기물이 비키거나 잡히면 바로 힘을 쓰는 줄을 이용하는 것.", "엑스레이 공격")
@_paid
def _xray(line: Line) -> Iterable[Hit]:
    """한 칸에서 잡고 잡히고 다시 잡는데, 다시 잡은 기물이 앞서 상대 기물에 가려 있었다."""
    for j in line.mine:
        if j < 2 or line.steps[j].kind not in SLIDERS:
            continue
        a, z, reply = line.moves[j].from_square, line.moves[j].to_square, line.moves[j - 1]
        view = line.boards[j - 1]
        tested = line.taken(j - 1) is not None or view.is_check()
        if tested and reply.to_square == z and view.color_at(a) == line.side and chess.between(a, z) >> reply.from_square & 1 and list(chess.SquareSet(chess.between(a, z)) & view.occupied) == [reply.from_square]:
            yield (a, reply.from_square, z), line.side, f"{iga(piece(view, a))} {piece(view, reply.from_square)} 너머로 {eul(chess.square_name(z))} 보고 있어서, 그 기물이 비키자마자 잡아요"


def _unveilings(line: Line) -> Iterable[tuple[int, chess.Square, chess.Square, chess.Square]]:
    """(비킨 차례, 비킨 기물이 있던 칸, 뒤의 기물, 드러난 것)."""
    for i in line.mine:
        move, then, was = line.moves[i], line.boards[i + 1], line.boards[i]
        if was.is_castling(move):
            continue
        for by in chess.SquareSet(then.occupied_co[line.side]) - chess.SquareSet([move.to_square]):
            if then.piece_type_at(by) not in SLIDERS or move.from_square not in was.attacks(by):
                continue
            fresh = (then.attacks(by) - was.attacks(by)) & chess.SquareSet(chess.ray(by, move.from_square))
            for t in fresh & then.occupied_co[not line.side]:
                yield i, move.from_square, by, t


@line_word("discovered_attack", "디스커버드 어택", "Discovered Attack", "앞의 기물이 비키면서 뒤에 있던 기물의 길을 열어 공격하는 것.", "발견 공격")
@_paid
def _discovered(line: Line) -> Iterable[Hit]:
    for i, origin, by, prey in _unveilings(line):
        was, then = line.boards[i], line.boards[i + 1]
        if then.piece_type_at(prey) == KING:
            good = True
        else:
            good = any(line.moves[j].from_square == by and line.moves[j].to_square == line.follow(prey, i + 1, j) and line.won(j) for j in range(i + 2, min(i + 5, len(line.moves)), 2))
        if good:
            yield (by, origin, prey), line.side, f"{iga(piece(was, origin))} 비키면서 뒤의 {iga(piece(then, by))} {eul(piece(then, prey))} 공격해요"
            return


@line_word("discovered_check", "디스커버드 체크", "Discovered Check", "앞의 기물이 비키면서 뒤에 있던 기물이 체크하는 것. 비킨 기물은 그 틈에 다른 일을 한다.", "디스커버 체크")
def _discovered_check(line: Line) -> Iterable[Hit]:
    for i, origin, by, prey in _unveilings(line):
        if line.boards[i + 1].piece_type_at(prey) == KING:
            yield (by, origin, prey), line.side, f"{iga(piece(line.boards[i], origin))} 비키면서 뒤의 {iga(piece(line.boards[i + 1], by))} 체크해요"
            return


@line_word("double_check", "더블 체크", "Double Check", "기물 둘이 한꺼번에 체크하는 것. 막거나 잡는 것으로는 둘을 풀 수 없어서 킹이 움직여야만 한다.", "이중 체크")
def _double_check(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        then = line.boards[i + 1]
        by = list(then.checkers())
        if len(by) >= 2:
            yield by, line.side, f"{wa(piece(then, by[0]))} {iga(piece(then, by[1]))} 함께 체크해서, 킹이 움직이는 수밖에 없어요"
            return


@line_word("windmill", "윈드밀", "Windmill", "디스커버드 체크를 되풀이하며 기물을 하나씩 거두는 것. 흔히 룩과 비숍이 한다.", "풍차", "시소")
@_paid
def _windmill(line: Line) -> Iterable[Hit]:
    checks = sorted({i for i, _, _, prey in _unveilings(line) if line.boards[i + 1].piece_type_at(prey) == KING})
    if len(checks) >= 2 and sum(line.taken(i) is not None for i in checks) >= 1:
        yield (line.moves[checks[0]].to_square,), line.side, f"디스커버드 체크를 {len(checks)}번 되풀이하면서 기물을 거둬요"


# --- 지키는 기물을 건드리기 -----------------------------------------------------------------


def _defends(b: chess.Board, guard: chess.Square, goal: chess.Square) -> bool:
    """guard가 goal을 지키나. 킹에 묶여 못 가는 것은 세지 않는다."""
    if goal not in b.attacks(guard):
        return False
    side = b.color_at(guard)
    return side is not None and not (b.is_pinned(side, guard) and goal not in b.pin(side, guard))


@line_word("removing_defender", "수비수 제거", "Removing the Defender", "중요한 기물이나 칸을 지키는 기물을 잡거나 바꾸거나 쫓아내는 것.", "수비 기물 잡기", "리무빙 더 디펜더")
@_paid
def _remove(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        if line.taken(i) is None:
            continue
        guard, view = line.moves[i].to_square, line.boards[i]
        for j in range(i + 2, min(i + 5, len(line.moves)), 2):
            goal = line.moves[j].to_square
            there = view.color_at(goal) == (not line.side) and view.piece_type_at(goal) != PAWN and line.follow(goal, i, j) == goal
            if goal != guard and there and _defends(view, guard, goal) and (line.won(j) or line.boards[j + 1].is_checkmate()) and not _defenders(line.boards[j], goal):
                yield (guard, goal), line.side, f"{eul(piece(view, goal))} 지키던 {eul(piece(view, guard))} 먼저 없애고 나서 잡아요"
                return


def _defenders(b: chess.Board, goal: chess.Square) -> list[chess.Square]:
    """goal을 되잡을 수 있는 상대 기물. 킹은 내 기물이 받쳐 주면 못 잡는다."""
    side = b.turn
    backed = len(b.attackers(side, goal)) >= 2
    return [g for g in b.attackers(not side, goal) if _defends(b, g, goal) and not (b.piece_type_at(g) == KING and backed)]


def _leavers(line: Line) -> Iterable[tuple[int, chess.Square, chess.Square, chess.Square, int]]:
    """내 수에 끌려 상대 기물이 자리를 뜬 것. (내 차례, 떠난 칸, 간 칸, 그래서 얻은 칸, 얻은 차례)."""
    for i in line.mine:
        if i + 2 >= len(line.moves):
            return
        reply = line.moves[i + 1]
        view = line.boards[i + 1]
        forced = reply.to_square == line.moves[i].to_square or view.is_check() or len(list(view.legal_moves)) <= 3
        if not forced:
            continue
        fled = view.piece_type_at(reply.from_square) == KING and reply.to_square != line.moves[i].to_square
        for j in range(i + 2, min(i + 5, len(line.moves)), 2):
            goal, now = line.moves[j].to_square, line.follow(reply.to_square, i + 2, j)
            if fled and (line.follow(goal, i + 1, j) != goal or view.piece_type_at(goal) in (PAWN, None)):
                continue  # 체크를 피한 킹은, 지키던 기물을 버리고 갔을 때만 쫓겨났다고 한다
            if goal != reply.to_square and _defends(view, reply.from_square, goal) and (now is None or not _defends(line.boards[j], now, goal)):
                if line.won(j) or line.boards[j + 1].is_checkmate() or line.moves[j].promotion or (line.boards[j + 1].is_check() and line.mate and len(line.moves) - j <= 3):
                    yield i, reply.from_square, reply.to_square, goal, j
                    break


@line_word("deflection", "디플렉션", "Deflection", "지키던 기물을 다른 곳으로 끌어내거나 쫓아서, 맡은 것을 지키지 못하게 하는 것.", "꾀어내기", "수비수 유인")
@_paid
def _deflect(line: Line) -> Iterable[Hit]:
    for i, a, z, goal, j in _leavers(line):
        view = line.boards[i + 1]
        yield (a, z, goal), line.side, f"{eul(chess.square_name(goal))} 지키던 {eul(piece(view, a))} {ro(chess.square_name(z))} 끌어내고, {chess.square_name(goal)}에서 " + ("메이트해요" if line.boards[j + 1].is_checkmate() else "이득을 봐요")
        return


@line_word("overloading", "과부하 이용하기", "Overloading", "지킬 것을 둘 떠맡은 기물에게 하나를 건드려, 다른 하나를 놓치게 하는 것.", "오버로딩")
@_paid
def _overload(line: Line) -> Iterable[Hit]:
    for i, a, z, goal, j in _leavers(line):
        view = line.boards[i]
        if z == line.moves[i].to_square and _defends(view, a, z) and view.piece_at(z) and view.piece_at(goal):
            yield (a, z, goal), line.side, f"{iga(piece(view, a))} {wa(piece(view, z))} {eul(piece(view, goal))} 혼자 지키고 있어서, 하나를 되잡으면 다른 하나를 잃어요"
            return


def _lured(line: Line) -> Iterable[tuple[int, chess.Square, chess.Square]]:
    """기물을 내주어 상대 기물을 나쁜 칸으로 데려온 것. (내 차례, 온 칸, 어디서 왔나)."""
    for i in line.mine:
        if i + 2 >= len(line.moves):
            return
        spot, reply, view = line.moves[i].to_square, line.moves[i + 1], line.boards[i + 1]
        if reply.to_square != spot or view.piece_type_at(reply.from_square) in (None, PAWN):
            continue
        kind, lured, given = view.piece_type_at(reply.from_square), spot, line.course[i + 2] - line.course[i]
        if given >= 0 and line.taken(i) is not None and kind != KING:
            continue
        nxt, after = line.moves[i + 2], line.boards[i + 3]
        struck = lured in after.attackers(line.side, lured) or bool(after.attackers(line.side, lured)) if kind == KING else False
        if kind == KING and struck and after.is_check() or kind != KING and given < 0 and lured in hit(after, nxt.to_square) and (i + 3 >= len(line.moves) or after.is_check() or any(line.moves[j].to_square == line.follow(lured, i + 3, j) for j in range(i + 4, min(i + 7, len(line.moves)), 2))):
            yield i, lured, reply.from_square


for _key, _name, _en, _means, _also in (
    ("decoy", "디코이", "Decoy", "기물을 내주거나 위협해서 상대 기물, 특히 킹을 나쁜 칸으로 데려오는 것.", ("미끼",)),
    ("attraction", "유인", "Attraction", "디코이와 같은 말. 상대 기물을 공격하기 좋은 칸으로 끌어들인다.", ("어트랙션",)),
):

    @line_word(_key, _name, _en, _means, *_also, note="디플렉션과 섞어 쓰는 사람이 있다. 여기서는 나쁜 칸으로 '데려오면' 디코이, 지키던 자리에서 '떼어 내면' 디플렉션이다.")
    @_paid
    def _decoy(line: Line) -> Iterable[Hit]:
        for i, spot, origin in _lured(line):
            view = line.boards[i + 1]
            yield (spot, origin), line.side, f"{eul(piece(view, spot))} 내주어 {eul(piece(view, origin))} {ro(chess.square_name(spot))} 데려온 다음, 그 기물을 바로 공격해요"
            return


@line_word("interference", "인터피어런스", "Interference", "서로 지켜 주는 두 상대 기물 사이에 끼어들어 줄을 끊는 것.", "간섭", "차단")
@_paid
def _interfere(line: Line) -> Iterable[Hit]:
    for j in line.mine:
        if j < 2:
            continue
        goal, now = line.moves[j].to_square, line.boards[j]
        if not (line.won(j) or line.boards[j + 1].is_checkmate() or line.mate and line.boards[j + 1].is_check()):
            continue
        i, view = j - 2, line.boards[j - 2]
        for guard in view.attackers(not line.side, goal):  # 내가 끼어들었다. 지키던 기물이 그 뒤에 움직였어도 마찬가지다
            spot = line.moves[i].to_square
            if view.piece_type_at(guard) in SLIDERS and chess.between(guard, goal) >> spot & 1 and view.color_at(goal) == (not line.side) and line.follow(goal, i, j) == goal:
                yield (spot, guard, goal), line.side, f"{chess.square_name(spot)}에서 {wa(piece(view, guard))} {chess.square_name(goal)} 사이를 끊어서, 지키지 못하게 된 {eul(piece(view, goal))} 잡아요"
                return
        if view.color_at(goal) == (not line.side) and line.follow(goal, i, j) == goal:
            for guard in view.attackers(not line.side, goal):
                if view.piece_type_at(guard) not in SLIDERS or line.follow(guard, i, j) != guard or goal in now.attacks(guard):
                    continue
                spot = line.moves[i + 1].to_square
                if chess.between(guard, goal) >> spot & 1 and now.piece_at(spot):
                    yield (spot, guard, goal), line.side, f"{foe(line.side)}의 {iga(piece(now, spot))} {wa(piece(view, guard))} {chess.square_name(goal)} 사이를 스스로 막아서, 지키지 못하게 된 {eul(piece(view, goal))} 잡아요"
                    return


@line_word("undermining", "언더마이닝", "Undermining", "받쳐 주는 폰이나 지키는 기물을 공격해서, 그 위에 선 기물을 무너뜨리는 것.", "밑동 공략")
@_paid
def _undermine(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        if line.taken(i) != PAWN:
            continue
        view, spot = line.boards[i], line.moves[i].to_square
        for goal in chess.SquareSet(chess.BB_PAWN_ATTACKS[not line.side][spot]) & view.occupied_co[not line.side]:
            j = next((j for j in range(i + 2, min(i + 5, len(line.moves)), 2) if line.moves[j].to_square == goal and line.won(j)), None)
            if j is not None:
                yield (spot, goal), line.side, f"{eul(piece(view, goal))} 받치던 {eul(piece(view, spot))} 없애서, 받침을 잃은 기물을 잡아요"
                return


# --- 차례와 길 -------------------------------------------------------------------------


@line_word("zwischenzug", "츠비셴추크", "Zwischenzug", "되잡거나 피할 차례에, 그보다 급한 수를 먼저 끼워 넣고 나서 하려던 일을 하는 것.", "중간 수", "인터메초", "사이 수")
@_paid
def _between(line: Line) -> Iterable[Hit]:
    for i, spot in _delayed(line):
        yield (line.moves[i].to_square, spot), line.side, f"{chess.square_name(spot)}에서 바로 되잡지 않고 {iga(piece(line.boards[i + 1], line.moves[i].to_square))} 먼저 급한 위협을 하고, 그다음에 되잡아요"
        return


def _delayed(line: Line) -> Iterable[tuple[int, chess.Square]]:
    for i in line.mine:
        if i + 2 >= len(line.moves):
            return
        prior, past = (line.moves[i - 1], line.boards[i - 1]) if i else (line.last, line.before)
        if prior is None or past is None or not past.is_capture(prior):
            continue
        spot = prior.to_square
        ready = any(m.to_square == spot for m in line.boards[i].legal_moves)
        urgent = line.boards[i + 1].is_check() or line.taken(i) is not None or any(line.boards[i + 1].piece_type_at(t) not in (None, PAWN) for t in menaces(line.steps[i]))
        if ready and urgent and line.moves[i].to_square != spot and line.moves[i + 2].to_square == spot and line.moves[i + 1].to_square != spot and line.moves[i + 1].from_square != spot:
            yield i, spot


@line_word("zwischenschach", "츠비셴샤흐", "Zwischenschach", "끼워 넣은 급한 수가 체크인 것.", "중간 체크")
@_paid
def _between_check(line: Line) -> Iterable[Hit]:
    for i, spot in _delayed(line):
        if line.boards[i + 1].is_check():
            yield (line.moves[i].to_square, spot), line.side, f"{chess.square_name(spot)}에서 되잡기 전에 체크부터 끼워 넣어요"
            return


@line_word("clearance", "클리어런스", "Clearance", "제 기물을 비켜서 다른 제 기물이 쓸 칸이나 줄을 내주는 것.", "비켜 주기", "길 열기")
@_paid
def _clear(line: Line) -> Iterable[Hit]:
    for i, origin, by in _cleared(line):
        yield (origin, by), line.side, f"{iga(piece(line.boards[i], origin))} 비켜 준 길로 {iga(piece(line.boards[i], by))} 들어가요"
        return


def _cleared(line: Line) -> Iterable[tuple[int, chess.Square, chess.Square]]:
    for i in line.mine:
        if i + 2 >= len(line.moves):
            return
        gone, nxt, view = line.moves[i], line.moves[i + 2], line.boards[i]
        if nxt.from_square == gone.to_square or view.color_at(nxt.from_square) != line.side or view.is_castling(gone):
            continue
        on = nxt.to_square == gone.from_square
        through = bool(chess.between(nxt.from_square, nxt.to_square) >> gone.from_square & 1)
        blocked = not chess.between(nxt.from_square, nxt.to_square) >> gone.to_square & 1 and nxt.to_square != gone.to_square
        hidden = any(k == i for k, *_ in _unveilings(line))  # 비키자마자 공격이 드러나면 디스커버드 어택이다
        useful = line.won(i + 2) or line.boards[i + 3].is_check()
        if (on or through) and blocked and useful and not hidden and line.course[i + 2] <= line.course[i]:
            yield i, gone.from_square, nxt.from_square


@line_word("vacating_sacrifice", "바케이팅 희생", "Vacating Sacrifice", "다른 제 기물에게 칸이나 길을 내주려고 기물을 희생하는 것.", "비켜 주는 희생")
@_paid
def _vacate(line: Line) -> Iterable[Hit]:
    for i, origin, by in _cleared(line):
        if line.course[i + 2] <= line.course[i] - WORTH:
            yield (origin, by), line.side, f"{eul(piece(line.boards[i], origin))} 내주고 그 자리를 {iga(piece(line.boards[i], by))} 써요"
            return


@line_word("tempo", "템포", "Tempo", "한 수라는 시간의 단위. 위협하면서 할 일을 하면 상대가 막는 동안 한 수를 번다.", "시간 벌기")
def _tempo(line: Line) -> Iterable[Hit]:
    """위협하며 둔 수에 상대가 피하거나 막기만 했고, 내가 둔 것은 그 자리에 남았나."""
    if len(line.moves) < 3:
        return
    prey = [t for t in menaces(line.steps[0]) if line.boards[1].piece_type_at(t) not in (None, PAWN)]
    reply, spot = line.moves[1], line.moves[0].to_square
    if prey and reply.from_square == prey[0] and line.taken(1) is None and line.boards[2].color_at(spot) == line.side and not _hangs(line.boards[2], spot) and not menaces(line.steps[1]):
        yield (spot, prey[0]), line.side, f"{eul(piece(line.boards[1], prey[0]))} 공격해서, {foe(line.side)}이 피하는 동안 한 수를 벌어요"


@line_word("desperado", "데스페라도", "Desperado", "어차피 잡힐 기물이 그냥 죽지 않고 무엇이든 잡거나 체크하고 가는 것.", "어차피 죽을 기물")
def _desperado(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        a, z, view = line.moves[i].from_square, line.moves[i].to_square, line.boards[i]
        kind = line.steps[i].kind
        if kind in (PAWN, KING) or line.taken(i) is None or i + 1 >= len(line.moves) or line.moves[i + 1].to_square != z:
            continue
        if _hangs(view, a) and PIECE_VALUES[line.taken(i) or PAWN] < PIECE_VALUES[kind]:
            yield (a, z), line.side, f"{iga(piece(view, a))} 어차피 잡힐 자리라서, {eul(piece(view, z))} 잡고 가요"
            return


# --- 희생 -----------------------------------------------------------------------------


def _offers(line: Line) -> Iterable[tuple[int, chess.Square, int, int]]:
    """기물을 내준 것. (내 차례, 잡힌 칸, 준 값, 상대가 잡은 차례). 바로 되잡아 본전이면 희생이 아니다."""
    for i in line.mine:
        if i + 1 >= len(line.moves) or line.taken(i + 1) is None:
            continue
        lost = line.course[i] - line.course[i + 2]
        spot = line.moves[i + 1].to_square
        back = i + 2 < len(line.moves) and line.moves[i + 2].to_square == spot
        if back:
            lost = line.course[i] - line.course[min(i + 4, len(line.course) - 1)] if line.taken(i + 2) is not None else lost
        swapped = line.taken(i) is not None and i + 3 < len(line.course) and line.course[i + 3] >= line.course[i]  # 서로 주고받은 것
        if lost >= WORTH - 20 and not swapped:
            yield i, spot, lost, i + 1


def _gives(line: Line, kinds: tuple[chess.PieceType, ...], least: int, most: int = 10_000) -> tuple[chess.Square, str, int] | None:
    for i, spot, lost, j in _offers(line):
        kind = line.boards[j].piece_type_at(spot)
        if kind in kinds and least <= lost <= most:
            return spot, piece(line.boards[j], spot), i
    return None


@line_word("sacrifice", "희생", "Sacrifice", "공격, 메이트, 승격 같은 대가를 바라고 일부러 기물을 내주는 것.", "새크리파이스")
@_paid
def _sacrifice(line: Line) -> Iterable[Hit]:
    if found := _gives(line, (KNIGHT, BISHOP, ROOK, QUEEN), 180):
        yield (found[0],), line.side, f"{eul(found[1])} 내주고 {prize(line)}"


@line_word("queen_sacrifice", "퀸 희생", "Queen Sacrifice", "메이트나 더 큰 이득을 보고 퀸을 내주는 것.")
@_paid
def _queen_sac(line: Line) -> Iterable[Hit]:
    if found := _gives(line, (QUEEN,), 300):
        yield (found[0],), line.side, f"{eul(found[1])} 내주고 {prize(line)}"


@line_word("pawn_sacrifice", "폰 희생", "Pawn Sacrifice", "줄이나 시간, 공격을 얻으려고 폰을 내주는 것.")
@_paid
def _pawn_sac(line: Line) -> Iterable[Hit]:
    if found := _gives(line, (PAWN,), 80, 150):
        yield (found[0],), line.side, f"{eul(found[1])} 내주고 {prize(line)}"


@line_word("exchange_sacrifice", "익스체인지 희생", "Exchange Sacrifice", "룩을 주고 나이트나 비숍을 받는 희생. 상대의 지키는 기물을 없애거나 폰 구조를 부순다.", "교환 희생", "퀄리티 희생")
def _exchange_sac(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        if line.steps[i].kind == ROOK and line.taken(i) in (KNIGHT, BISHOP) and i + 1 < len(line.moves) and line.moves[i + 1].to_square == line.moves[i].to_square:
            spot = line.moves[i].to_square
            yield (spot,), line.side, f"룩을 주고 {eul(piece(line.boards[i], spot))} 없애요"
            return


@line_word("philidor_sacrifice", "필리도르 희생", "Philidor Sacrifice", "작은 기물 하나를 주고 폰 한둘을 받아, 제 폰들이 밀고 올라가게 하는 희생.")
def _philidor_sac(line: Line) -> Iterable[Hit]:
    for i, spot, lost, j in _offers(line):
        if line.boards[j].piece_type_at(spot) in (KNIGHT, BISHOP) and line.taken(i) == PAWN and lost <= 260:
            end = line.boards[-1]
            runs = [p for p in end.pieces(PAWN, line.side) if is_passed(end, p, line.side)]
            was = [p for p in line.board.pieces(PAWN, line.side) if is_passed(line.board, p, line.side)]
            if len(runs) >= len(was) + 1:
                yield (spot, *runs), line.side, f"{eul(piece(line.boards[j], spot))} 주고 폰을 받아, 제 폰이 나아갈 길을 열어요"
                return


@line_word("sham_sacrifice", "가짜 희생", "Sham Sacrifice", "내주는 것처럼 보이지만, 받으면 정해진 수순으로 더 많이 되찾는 희생.", "샴 희생", "유사 희생")
@_paid
def _sham(line: Line) -> Iterable[Hit]:
    if found := _gives(line, (KNIGHT, BISHOP, ROOK, QUEEN), 180):
        yield (found[0],), line.side, f"{eul(found[1])} 내주지만 수순이 끝나면 {prize(line)}"


@line_word("positional_sacrifice", "포지셔널 희생", "Positional Sacrifice", "곧바로 되찾지는 못하지만, 좋은 자리나 열린 줄처럼 오래가는 이득을 보고 내주는 희생.", "장기 희생", note="수순만으로는 나쁜 수와 가를 수 없다. 엔진의 평가가 나쁘지 않은지 함께 보아야 한다(score.py의 compensation).")
def _positional(line: Line) -> Iterable[Hit]:
    if not line.pays and len(line.moves) >= 6 and min(-c for c in line.course[-4:]) >= WORTH - 20 and (found := _gives(line, (PAWN, KNIGHT, BISHOP, ROOK), 80)):
        yield (found[0],), line.side, f"{eul(found[1])} 내주고 {len(line.moves) // 2}수 안에는 되찾지 않아요"


@line_word("greek_gift", "그리스 선물 희생", "Greek Gift Sacrifice", "캐슬링한 킹 앞의 h폰을 비숍으로 잡아 킹을 끌어내고, 나이트와 퀸으로 공격하는 희생.", "그릭 기프트", "클래식 비숍 희생")
@_paid
def _greek(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        spot, view = line.moves[i].to_square, line.boards[i]
        king = view.king(not line.side)
        if line.steps[i].kind == BISHOP and spot == (chess.H7 if line.side else chess.H2) and line.taken(i) == PAWN and king == (chess.G8 if line.side else chess.G1):
            crew = any(line.steps[j].kind in (KNIGHT, QUEEN) for j in line.mine if j > i)
            if crew and i + 1 < len(line.moves) and line.moves[i + 1].to_square == spot:
                yield (spot, king), line.side, f"{chess.square_name(spot)}에서 비숍을 내주어 킹을 끌어내고 {prize(line)}"
                return


@line_word("breakthrough", "돌파", "Breakthrough", "폰이나 기물을 내주어서라도 막힌 곳을 뚫고 들어가는 것. 폰을 내주고 다른 폰을 통과시키는 것이 대표다.", "브레이크스루")
@_paid
def _through(line: Line) -> Iterable[Hit]:
    given = [i for i in line.mine if line.steps[i].kind == PAWN and i + 1 < len(line.moves) and line.taken(i + 1) == PAWN and line.moves[i + 1].to_square == line.moves[i].to_square]
    if given:
        i, end = given[0], line.boards[-1]
        was = {p for p in line.board.pieces(PAWN, line.side) if is_passed(line.board, p, line.side)}
        runs = [p for p in end.pieces(PAWN, line.side) if is_passed(end, p, line.side) and p not in was]
        crowned = any(line.moves[j].promotion and line.follow(line.moves[j].from_square, j, j) for j in line.mine if j > i)
        if is_endgame(line.board) and (crowned or any(rank_of(p, line.side) >= 5 for p in runs)):
            yield (line.moves[i].to_square, *runs), line.side, f"{eul(piece(line.boards[i + 1], line.moves[i].to_square))} 내주고 다른 폰을 통과시켜요"


# --- 킹을 쫓기 -------------------------------------------------------------------------


@line_word("king_hunt", "킹 헌트", "King Hunt", "체크를 이어 가며 상대 킹을 제 진영 밖으로 몰아내는 것.", "킹 사냥")
@_paid
def _hunt(line: Line) -> Iterable[Hit]:
    walk = [b.king(not line.side) for b in line.boards]
    checks = sum(line.boards[i + 1].is_check() for i in line.mine)
    if walk[0] is not None and walk[-1] is not None and checks >= 3 and len(set(walk)) >= 4 and chess.square_distance(walk[0], walk[-1]) >= 2 and force(line.board, line.side) >= 800:
        yield (walk[0], walk[-1]), line.side, f"체크를 {checks}번 이어 가며 킹을 {chess.square_name(walk[0])}에서 {ro(chess.square_name(walk[-1]))} 몰아요"


@line_word("king_walk", "킹 워크", "King Walk", "기물이 많이 남은 때에 킹이 먼 길을 걸어 피하거나 공격에 나서는 것.", "킹 산책")
def _walk(line: Line) -> Iterable[Hit]:
    """첫 수를 둔 쪽의 킹이 수순에서 세 번 넘게, 한 방향으로 움직였나."""
    steps = [i for i in line.mine if line.steps[i].kind == KING and not line.boards[i].is_castling(line.moves[i])]
    start, end = line.board.king(line.side), line.boards[-1].king(line.side)
    if len(steps) >= 3 and start is not None and end is not None and chess.square_distance(start, end) >= 3 and min(force(line.board, c) for c in chess.COLORS) >= 1200:
        yield (start, end), line.side, f"킹이 {chess.square_name(start)}에서 {chess.square_name(end)}까지 걸어가요"


@line_word("perpetual_check", "무한 체크", "Perpetual Check", "상대 킹이 벗어날 수 없는 체크를 되풀이해 비기는 것.", "퍼페추얼 체크", "영구 체크")
def _perpetual(line: Line) -> Iterable[Hit]:
    checks = [i for i in line.mine if line.boards[i + 1].is_check()]
    keys = [b.epd() for b in line.boards]
    again = next((k for k in keys if keys.count(k) >= 2), None)
    if len(checks) >= 3 and len(checks) == len(line.mine) and again is not None:
        yield (line.moves[checks[0]].to_square,), line.side, "계속 체크해서 같은 판이 되풀이돼요"


@line_word("mating_attack", "메이팅 어택", "Mating Attack", "상대 킹을 메이트하려고 기물을 모아 공격하는 것.", "메이트 공격")
def _mating(line: Line) -> Iterable[Hit]:
    if line.mate and len(line.moves) >= 3:
        crew = {line.moves[i].to_square for i in line.mine}
        yield crew, line.side, f"{len(line.mine)}수 만에 메이트로 끝나는 공격이에요"


@line_word("mating_net", "메이팅 넷", "Mating Net", "킹이 달아날 칸을 모두 눌러 메이트를 피할 수 없게 만든 것.", "메이트 그물")
def _net(line: Line) -> Iterable[Hit]:
    quiet = [i for i in line.mine if not line.boards[i + 1].is_check()]
    if line.mate and quiet:
        i = quiet[-1]
        king = line.boards[i + 1].king(not line.side) or 0
        out = [m for m in line.boards[i + 1].legal_moves if m.from_square == king]
        yield (king,), line.side, f"체크 없이 {eul(chess.square_name(line.moves[i].to_square))} 차지하니 {foe(line.side)} 킹이 갈 칸이 {f'{len(out)}곳뿐이에요' if out else '없어요'}"


@line_word("spite_check", "분풀이 체크", "Spite Check", "결과를 바꾸지 못하는데 지기 전에 한 번 해 보는 체크.")
def _spite(line: Line) -> Iterable[Hit]:
    """체크했지만 끝내 메이트당하고, 첫 체크로 얻은 것도 없다."""
    if line.boards[-1].is_checkmate() and line.boards[-1].turn == line.side and line.boards[1].is_check() and line.gain <= 0:
        yield (line.moves[0].to_square,), line.side, f"체크해도 {len(line.moves) // 2}수 뒤에 메이트당하는 것은 그대로예요"


# --- 수순 전체를 부르는 말 ------------------------------------------------------------------


@line_word("combination", "콤비네이션", "Combination", "희생이 들어간, 상대가 벗어나기 어려운 수순으로 이득을 얻는 것.", "컴비네이션", "연속 전술", note="희생이 없어도 콤비네이션이라고 부르는 사람이 있다. 여기서는 보트비닉을 따라 희생이 있을 때만 쓴다.")
@_paid
def _combination(line: Line) -> Iterable[Hit]:
    hard = sum(line.boards[i + 1].is_check() or line.taken(i) is not None for i in line.mine)
    given = next(iter(_offers(line)), None)
    if given is not None and len(line.mine) >= 2 and 2 * hard >= len(line.mine):
        yield (given[1],), line.side, f"{eul(piece(line.boards[given[3]], given[1]))} 내주는 수순 끝에 {prize(line)}"


@line_word("shot", "샷", "Shot", "갑자기 나오는 날카로운 전술의 한 수.", "한 방")
@_paid
def _shot(line: Line) -> Iterable[Hit]:
    given = next(iter(_offers(line)), None)
    if given is not None and given[0] == 0:
        yield (line.moves[0].to_square,), line.side, f"첫 수부터 {eul(piece(line.boards[given[3]], given[1]))} 내주고 {prize(line)}"


@line_word("quiet_blow", "조용한 결정타", "Quiet Move (decisive)", "체크도 잡기도 아닌데 막을 수 없는 위협을 만들어 이득을 보는 수.", "콰이엇 무브")
@_paid
def _quiet(line: Line) -> Iterable[Hit]:
    for i in [i for i in line.mine[:-1] if i <= 4 and (line.mate or line.gain >= 180)]:
        step, then = line.steps[i], line.boards[i + 1]
        if step.kind not in (PAWN, KING) and line.taken(i) is None and not then.is_check() and not step.move.promotion and not step.board.is_check() and not [t for t in menaces(step) if t in then.attacks(step.move.to_square)]:
            yield (step.move.to_square,), line.side, f"{iga(piece(then, step.move.to_square))} 체크도 잡기도 아닌 수로 자리를 잡고 {prize(line)}"
            return


@line_word("refutation", "반박", "Refutation", "상대가 방금 둔 수가 나빴다는 것을 보여 주는 결정적인 응수.", "응징")
def _refute(line: Line) -> Iterable[Hit]:
    if line.last is not None and line.before is not None and line.pays:
        yield (line.moves[0].to_square,), line.side, f"{foe(line.side)}이 방금 둔 {eul(piece(line.board, line.last.to_square))} {iga(piece(line.boards[1], line.moves[0].to_square))} 받아쳐서 {prize(line)}"


@line_word("trap", "함정", "Trap", "상대가 욕심을 내거나 방심하면 걸리게 숨겨 둔 전술.", "트랩")
@_paid
def _trap(line: Line) -> Iterable[Hit]:
    """상대가 잡을 만해 보이는 것을 잡았고, 그래서 내가 이득을 봤나."""
    if line.last is not None and line.before is not None and line.before.is_capture(line.last):
        tempting = best_exchange(line.before, line.last.to_square)
        if tempting >= WORTH:
            yield (line.last.to_square,), line.side, f"{chess.square_name(line.last.to_square)}에서 그냥 얻는 것처럼 보였지만, 잡고 나면 {me(line.side)}이 {prize(line)}"


@line_word("poisoned_pawn", "포이즌드 폰", "Poisoned Pawn", "공짜로 보이지만 잡으면 벌을 받는 폰.", "독 묻은 폰", "독이 든 폰")
@_paid
def _poison(line: Line) -> Iterable[Hit]:
    if line.last is not None and line.before is not None and line.before.piece_type_at(line.last.to_square) == PAWN and line.before.piece_type_at(line.last.from_square) not in (PAWN, None) and best_exchange(line.before, line.last.to_square) >= 80:
        yield (line.last.to_square,), line.side, f"{eul(piece(line.before, line.last.to_square))} 잡은 {iga(piece(line.board, line.last.to_square).split()[-1])} 그 벌로 더 많이 잃어요"


@line_word("chop_wood", "찹 우드", "Chop Wood", "기물을 잇달아 바꿔 판을 간단하게 만드는 것.", "장작 패기")
def _chop(line: Line) -> Iterable[Hit]:
    swaps = [i for i in range(len(line.moves) - 1) if line.taken(i) not in (None, PAWN) and line.taken(i + 1) not in (None, PAWN) and line.moves[i].to_square == line.moves[i + 1].to_square]
    if len(swaps) >= 2 and abs(line.course[-1]) < WORTH:
        yield [line.moves[i].to_square for i in swaps], line.side, f"기물을 {len(swaps)}번 잇달아 바꿔요"


@line_word("regrouping", "재배치", "Regrouping", "기물을 여러 수에 걸쳐 더 좋은 자리로 옮기는 것.", "리그루핑", "기물 재배치")
def _regroup(line: Line) -> Iterable[Hit]:
    from experiments.review_loop.outlook.see import exits

    for s in officers(line.board, line.side):
        path = [s]
        for i in line.mine:
            if line.moves[i].from_square == path[-1] and line.taken(i) is None and not line.boards[i + 1].is_check():
                path.append(line.moves[i].to_square)
        end = line.boards[-1]
        if len(path) >= 3 and path[-1] != s and end.color_at(path[-1]) == line.side and path[-1] not in line.board.attacks(s) and len(exits(end, path[-1])) >= len(exits(line.board, s)):
            yield path, line.side, f"{eul(piece(line.board, s))} {', '.join(chess.square_name(p) for p in path[1:-1])}{josa_path(path)} 거쳐 {ro(chess.square_name(path[-1]))} 옮겨요"
            return


def josa_path(path: list[chess.Square]) -> str:
    return eul(chess.square_name(path[-2]))[2:]


@line_word("triangulation", "트라이앵귤레이션", "Triangulation", "킹이 세모꼴로 돌아 같은 자리에 오면서 한 수를 버려, 상대에게 차례를 넘기는 것.", "삼각 이동", "삼각법")
def _triangle(line: Line) -> Iterable[Hit]:
    """같은 판인데 둘 차례만 바뀌었나."""
    for i in range(len(line.boards)):
        for j in range(i + 3, len(line.boards), 2):
            a, b = line.boards[i], line.boards[j]
            if a.board_fen() == b.board_fen() and a.turn != b.turn:
                king = a.king(line.side) or 0
                moved = [line.moves[k] for k in range(i, j) if line.boards[k].turn == line.side]
                if len(moved) in (2, 3) and all(line.boards[k].piece_type_at(line.moves[k].from_square) == KING for k in range(i, j) if line.boards[k].turn == line.side):
                    yield (king, *(m.to_square for m in moved)), line.side, f"킹이 {', '.join(chess.square_name(m.to_square) for m in moved)}{josa_path([0, moved[-1].to_square, 0])[0:0]}로 돌아와서, 같은 판인데 {me(b.turn)}이 둘 차례가 돼요"
                    return


@line_word("staircase", "스테어케이스 기동", "Staircase Maneuver", "체크와 다가가기를 번갈아 하며 계단처럼 한 칸씩 내려가는 것. 퀸 대 폰에서 많이 쓴다.", "계단 기동")
def _stairs(line: Line) -> Iterable[Hit]:
    for s in line.board.pieces(QUEEN, line.side) | line.board.pieces(ROOK, line.side):
        path, checks = [s], 0
        for i in line.mine:
            if line.moves[i].from_square == path[-1]:
                path.append(line.moves[i].to_square)
                checks += line.boards[i + 1].is_check()
        king = line.boards[-1].king(not line.side)
        if len(path) >= 5 and checks >= 3 and king is not None and len({chess.square_file(p) for p in path}) >= 3 and len({chess.square_rank(p) for p in path}) >= 3 and chess.square_distance(path[-1], king) <= 2:
            gaps = [chess.square_distance(p, q) for p, q in pairwise(path[1:])]
            if sum(g <= 2 for g in gaps) >= 3:
                yield path, line.side, f"체크와 다가가기를 번갈아 {chess.square_name(path[-1])}까지 계단처럼 내려가요"
                return


@line_word("saavedra", "사아베드라 포지션", "Saavedra Position", "퀸으로 승격하면 룩을 내주는 스테일메이트에 걸려서, 룩으로 승격해야 이기는 유명한 엔드게임.")
def _saavedra(line: Line) -> Iterable[Hit]:
    for i in line.mine:
        if line.moves[i].promotion == ROOK and [line.boards[i].piece_type_at(s) for s in officers(line.boards[i], not line.side)] == [ROOK] and not officers(line.boards[i], line.side):
            queen = Step(line.boards[i], chess.Move(line.moves[i].from_square, line.moves[i].to_square, QUEEN)).then
            for reply in queen.legal_moves:
                if queen.piece_type_at(reply.from_square) != ROOK or not queen.gives_check(reply) and not queen.attackers(line.side, reply.to_square):
                    continue
                after = Step(queen, reply).then
                if any(Step(after, m).then.is_stalemate() for m in after.legal_moves if m.to_square == reply.to_square):
                    yield (line.moves[i].to_square,), line.side, f"퀸으로 승격하면 {iga(piece(after, reply.to_square))} 몸을 던져 스테일메이트가 되니, 룩으로 승격해요"
                    return


def repeated(board: chess.Board) -> dict[str, str]:
    """실제로 둔 수가 담긴 판에서, 되풀이와 수 세기 규칙에 걸린 것. {이름: 까닭}."""
    found = {}
    if board.is_repetition(3):
        found["threefold_repetition"] = "같은 판이 세 번 나와서 무승부를 요구할 수 있어요"
    if board.is_repetition(5):
        found["fivefold_repetition"] = "같은 판이 다섯 번 나와서 바로 무승부예요"
    if board.halfmove_clock >= 100:
        found["fifty_move_rule"] = f"폰을 밀거나 기물을 잡지 않은 지 {board.halfmove_clock // 2}수가 지나서 무승부를 요구할 수 있어요"
    if board.halfmove_clock >= 150:
        found["seventy_five_move_rule"] = "폰을 밀거나 기물을 잡지 않은 지 75수가 지나서 바로 무승부예요"
    return found


def _rule(key: str) -> Callable[[Line], Iterable[Hit]]:
    def look(line: Line) -> Iterable[Hit]:
        now = line.board.copy()
        for m in line.moves:
            now.push(m)
        if (why := repeated(now).get(key)) is not None:
            yield (), None, why

    return look


line_word("threefold_repetition", "3회 반복", "Threefold Repetition", "둘 차례와 둘 수 있는 수까지 같은 판이 세 번 나온 것. 무승부를 요구할 수 있다.", "삼회 반복")(_rule("threefold_repetition"))
line_word("fivefold_repetition", "5회 반복", "Fivefold Repetition", "같은 판이 다섯 번 나온 것. 요구하지 않아도 무승부다.", "오회 반복")(_rule("fivefold_repetition"))
line_word("fifty_move_rule", "50수 규칙", "Fifty-Move Rule", "양쪽이 50수씩 두는 동안 폰을 밀지도 기물을 잡지도 않으면 무승부를 요구할 수 있는 규칙.")(_rule("fifty_move_rule"))
line_word("seventy_five_move_rule", "75수 규칙", "Seventy-Five-Move Rule", "양쪽이 75수씩 두는 동안 폰을 밀지도 기물을 잡지도 않으면 저절로 무승부가 되는 규칙.")(_rule("seventy_five_move_rule"))


def tactics(line: Line) -> set[str]:
    """수순에서 확인된 말의 열쇠."""
    return {key for key, word in LINES.items() if word.look(line)}


__all__ = ["Line", "forward", "rank_of", "repeated", "tactics"]
