"""주장이 어디까지 참인지 잰다. 어떤 말이든 같은 사슬을 같은 차례로 묻는다.

1. 둘 수 있나. 약한 칸이나 뒤처진 폰이라는 이름을 댔으면, 판이 그 정의에 맞나.
2. 상대가 쉬면 정말 그 일이 생기나, 그리고 이 수 덕분인가. 아니면 뜻과 수가 이어져 있지 않다.
3. 상대가 가장 잘 받아도 생기나. 아니면 막힌다.
4. 생기면 좋은가. 아니면 이룰 값어치가 없다.
5. 다른 수보다 나은가. 아니면 그 대신 내주는 것이 더 크다.

처음 끊긴 고리가 대답이 된다. 끝까지 이어지면 맞는 말이다. 막으려는 의도는 2~4를 상대 쪽에서 묻는다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from statistics import median

import chess

from app.analyzer.fact_extractor import best_exchange
from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.ask import concept
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import Effect, Idea, Relation, chances, happens, helps, true_at
from experiments.review_loop.ask.terms import Checked, Mark, check, marks, subject, undone, weight
from experiments.review_loop.evidence import after, skip, win


class Link(IntEnum):
    LEGAL = 1
    SEEN = 2  # 판이 말한 이름의 정의와 다르다
    LINKED = 3
    HOLDS = 4
    WORTH = 5
    BEST = 6
    WHOLE = 7  # 끊긴 데가 없다


@dataclass(frozen=True)
class Line:
    moves: tuple[str, ...]
    cp: int  # 묻는 쪽에서 본 점수

    @property
    def win(self) -> float:
        return win(self.cp)


@dataclass(frozen=True)
class Sheet:
    """주장 하나를 잰 표. 말로 옮길 때도, LLM에 넘길 때도 여기 있는 것만 쓴다."""

    claim: Claim
    broken: Link
    best: Line | None = None  # 이 판에서 가장 좋은 수순
    mine: Line | None = None  # 주장한 수로 시작해 서로 가장 잘 둔 수순
    foil: Line | None = None
    at_once: bool = False  # 그 수를 두자마자 생긴다
    before: bool = False  # 이 수를 두지 않아도 그 일을 할 수 있었나. 막으려는 일이면 상대가 할 수 있었나
    idle: Line | None = None  # 상대가 쉬면 그 일을 이루는 수순. 막으려는 일이면 내가 쉴 때 상대가 이루는 수순
    slow: tuple[str, ...] = ()  # 상대가 쉬어도 한 수로는 모자랄 때, 먼저 두어야 할 수와 그 일을 이루는 수
    answer: str | None = None  # 상대의 가장 좋은 응수(또는 주장에서 정한 응수)
    follow: Line | None = None  # 응수 뒤에 그 일을 이루는 수순. 막으려는 일이면 상대가 그래도 이루는 수순
    there: Line | None = None  # 그 대목에서 가장 좋은 수순
    other: Line | None = None  # 같은 뜻을 가진 더 나은 수
    soft: Line | None = None  # 주장에서 정한 응수 말고, 상대의 가장 좋은 응수
    sign: concept.Sign | None = None  # 이름을 댄 주장에서, 판에 정말 있는 그것
    checked: Checked | None = None  # 체스 용어를 쓴 주장에서, 그 용어가 이 판에 맞는지 본 것
    fixed: tuple[int, int] | None = None  # 이 수를 둔 뒤의 점수와, 거기서 그 약점만 고쳤을 때의 점수

    @property
    def lost(self) -> float:
        """견주는 수보다 낮은 승률."""
        against = self.foil or self.best
        return 0.0 if against is None or self.mine is None else against.win - self.mine.win


@dataclass(frozen=True)
class Gauge:
    depth: int = 18
    wide: int = 14  # 같은 뜻의 다른 수를 찾을 때의 깊이
    width: int = 10
    near: float = 3.0  # 승률이 이만큼 안에 있으면 비슷하다


class Scales:
    def __init__(self, engine: StockfishEngine, gauge: Gauge | None = None) -> None:
        self._engine, self.gauge = engine, gauge or Gauge()

    async def ask(self, board: chess.Board, side: chess.Color, only: list[chess.Move] | None = None) -> Line | None:
        """board에서 서로 가장 잘 둔 수순. only를 주면 첫 수를 그 가운데서만 고른다."""
        if board.is_game_over():
            return Line((), (-10_000 if board.turn == side else 10_000) if board.is_checkmate() else 0)
        if only is not None and not only:
            return None
        found = await self._engine.analyze_position(board.fen(), 1, depth=self.gauge.depth, only=[m.uci() for m in only] if only else None)
        if not found.lines:
            return None
        first = found.lines[0]
        return Line(first.pv, first.score_cp if board.turn == side else -first.score_cp)

    async def _after(self, board: chess.Board, move: str) -> Line:
        rest = await self.ask(after(board, move), board.turn)
        assert rest is not None
        return Line((move, *rest.moves), rest.cp)

    async def weigh(self, claim: Claim) -> Sheet:
        board, effect = claim.board, claim.effect
        side = board.turn
        best = await self.ask(board, side)
        if best is None or claim.move is None:
            return Sheet(claim, Link.WHOLE, best)
        if chess.Move.from_uci(claim.move) not in board.legal_moves:
            return Sheet(claim, Link.LEGAL, best)
        mine = await self._after(board, claim.move)
        if mine.cp > best.cp or best.moves[:1] == (claim.move,):
            best = mine  # 한 수 더 들여다본 값이 더 믿을 만하다
        foil = await self._after(board, claim.foil) if claim.foil and claim.foil != claim.move else None
        then, soft = after(board, claim.move), None
        if claim.reply and chess.Move.from_uci(claim.reply) in then.legal_moves:
            soft, rest = mine, await self._after(then, claim.reply)
            mine = Line((claim.move, *rest.moves), -rest.cp)
        sheet = Sheet(claim, Link.WHOLE, best, mine, foil, answer=mine.moves[1] if len(mine.moves) > 1 else None, soft=soft)
        against = foil or best
        met = mine if effect is not None and effect.idea is not None else soft or mine  # 이름을 댄 뜻은, 정해 준 응수 뒤에도 남는지를 묻는다
        pays = against.win - met.win <= self.gauge.near
        if effect is None:
            return _with(sheet, broken=Link.WHOLE if pays else Link.BEST)
        named = effect.idea is not None and not effect.never and effect.relation is not Relation.TAKES
        if effect.idea is not None:
            found = concept.sign(then, effect) or concept.sign(board, effect)
            sheet = _with(sheet, sign=found)
            if found is None and effect.idea is not Idea.SPACE:
                return _with(sheet, broken=Link.SEEN)
        if effect.term is not None and effect.relation is not Relation.BECOMES:
            sheet = _with(sheet, checked=self._checked(effect, board) or self._checked(effect, then))
            if sheet.checked is None or not sheet.checked.holds:
                return _with(sheet, broken=Link.SEEN)
        if effect.relation is Relation.BECOMES and not effect.never:
            sheet = await self._become(sheet, then, effect)
            if sheet.broken is Link.HOLDS and not pays:
                sheet = _with(sheet, broken=Link.BEST)
            if sheet.broken is Link.WHOLE and not pays:
                sheet = _with(sheet, broken=Link.BEST)
            if sheet.broken is not Link.WHOLE or best.win - mine.win > self.gauge.near:
                sheet = _with(sheet, other=await self._other(board, claim.move, effect, mine))
            return sheet
        sheet = await (self._deny(sheet, then, effect) if effect.never else self._name(sheet, then, effect) if named else self._reach(sheet, then, effect))
        if sheet.broken is Link.HOLDS and named and not pays and sheet.answer and not concept.answers(board, claim.move, sheet.answer, effect):
            sheet = _with(sheet, broken=Link.BEST)  # 뜻을 막은 것이 아니라 다른 데서 더 큰 것을 얻는다
        if sheet.broken is Link.HOLDS and effect.idea is not None and soft is not None and mine.win - soft.win > self.gauge.near:
            sheet = _with(sheet, broken=Link.WHOLE)  # 그렇게 막으면 상대가 더 큰 것을 잃는다
        if sheet.broken is Link.WORTH and sheet.at_once and sheet.checked is not None:  # 당장의 위협은 아니어도, 오래가는 약점을 겨누는 것은 값이 있다
            sheet = _with(sheet, checked=(one := await self.measured(then, sheet.checked.mark)), broken=Link.WHOLE if abs(one.matters or 0) >= 30 else Link.WORTH)
        if sheet.broken is Link.WHOLE and not pays:
            sheet = _with(sheet, broken=Link.BEST)
        if sheet.broken is not Link.WHOLE or best.win - mine.win > self.gauge.near:
            sheet = _with(sheet, other=await self._other(board, claim.move, effect, mine))
        return sheet

    async def _reach(self, sheet: Sheet, then: chess.Board, effect: Effect) -> Sheet:
        """내가 이루려는 일."""
        claim, mine = sheet.claim, sheet.mine
        assert claim.move is not None and mine is not None
        side = then.turn ^ True
        if happens(effect, claim.board, chess.Move.from_uci(claim.move)):
            return await self._threat(_with(sheet, at_once=True), then, effect)
        if effect.relation is Relation.TAKES and claim.move[2:4] == chess.square_name(effect.square or 0):
            return _with(sheet, broken=Link.HOLDS)  # 잡을 수는 있지만 되잡혀서 남는 것이 없다
        if chances(effect, claim.board):
            sheet = _with(sheet, before=True)
            if not helps(effect, claim.board, chess.Move.from_uci(claim.move)):
                return _with(sheet, broken=Link.LINKED)
        free = skip(then)
        idle = None if free is None else await self.ask(free, side, chances(effect, free))
        spare = None if free is None or idle is None else await self.ask(free, side)
        if idle is None:
            # 체크라서 쉬어 볼 수 없으면 상대가 받은 뒤의 판으로만 본다
            if free is not None:
                return _with(sheet, broken=Link.LINKED, slow=await self._plan(free, effect))
            if sheet.answer is None or not chances(effect, after(then, sheet.answer)):
                return _with(sheet, broken=Link.LINKED)
        sheet = _with(sheet, idle=idle)
        if sheet.answer is None:
            return sheet
        met = after(then, sheet.answer)
        there, follow = await self.ask(met, side), await self.ask(met, side, chances(effect, met))
        sheet = _with(sheet, there=there, follow=follow)
        if follow is None or (there is not None and there.win - follow.win > self.gauge.near):
            return _with(sheet, broken=Link.HOLDS)
        if idle is not None and spare is not None and spare.win - idle.win > self.gauge.near:
            return _with(sheet, broken=Link.WORTH)  # 차례가 와도 그 일보다 나은 일이 있다
        return sheet

    async def _name(self, sheet: Sheet, then: chess.Board, effect: Effect) -> Sheet:
        """약한 칸, 뒤처진 폰, 공간을 쓰려는 일. 위협이 아니라 오래가는 것이라, 상대가 받은 뒤에도 남는지로 잰다."""
        board, mine = sheet.claim.board, sheet.mine
        assert sheet.claim.move is not None and mine is not None
        move, side = chess.Move.from_uci(sheet.claim.move), board.turn
        if effect.idea is Idea.SPACE and effect.square is not None and concept.rank_of(effect.square, side) < 3:
            return _with(sheet, at_once=True, broken=Link.LINKED)  # 아직 제 진영 안이다
        if happens(effect, board, move):
            sheet = _with(sheet, at_once=True)
            sheet = _with(sheet, fixed=await self._fixed(then, sheet.sign, side))
            return sheet if concept.kept(board, mine.moves, effect) else _with(sheet, broken=Link.HOLDS)
        if effect.relation is Relation.STANDS and move.from_square == effect.square:
            return _with(sheet, broken=Link.LINKED)  # 이미 선 자리를 떠난다
        if move.to_square == effect.square and effect.kind in (None, board.piece_type_at(move.from_square)):
            return _with(sheet, broken=Link.HOLDS)  # 그 자리에 갔지만 거저 잡힌다
        free = skip(then)
        near = 3 if free is None else min(self._steps(free, effect), self._steps(free, effect, move.to_square))
        was, own = self._steps(board, effect), self._steps(board, effect, move.from_square)
        now_own = 3 if free is None else self._steps(free, effect, move.to_square)
        helped = helps(effect, board, move)
        if was == 1:
            sheet = _with(sheet, before=True)
        if not helped and (near == 3 or (near >= was and now_own >= own)):
            return _with(sheet, broken=Link.LINKED)
        if helped and near == 3:
            return sheet if concept.sign(then, effect) else _with(sheet, broken=Link.HOLDS)
        assert free is not None
        if near == 1:
            sheet = _with(sheet, idle=await self.ask(free, side, chances(effect, free)))
        else:
            sheet = _with(sheet, slow=await self._plan(free, effect))
        sheet = _with(sheet, fixed=await self._fixed(then, sheet.sign, side))
        if sheet.answer is None:
            return sheet
        met = after(then, sheet.answer)
        if effect.idea is not Idea.SPACE and concept.sign(met, effect) is None:
            return _with(sheet, broken=Link.HOLDS)
        there = await self.ask(met, side)
        if self._steps(met, effect) == 1:
            follow = await self.ask(met, side, chances(effect, met))
        else:
            plan = await self._plan(met, effect) if near == 2 else ()
            follow = await self._after(met, plan[0]) if plan else None
        sheet = _with(sheet, there=there, follow=follow)
        room = self.gauge.near * (1 if near == 1 else 2)  # 천천히 하는 일은 조금 미뤄도 된다
        if follow is None or (there is not None and there.win - follow.win > room):
            return _with(sheet, broken=Link.HOLDS)
        if near == 1 and not concept.kept(met, follow.moves, effect):
            return _with(sheet, broken=Link.HOLDS, follow=None)
        return sheet

    def _checked(self, effect: Effect, board: chess.Board) -> Checked | None:
        """말한 용어를 이 판에서 확인한다. 주인공이 없으면 None."""
        assert effect.term is not None
        weak = effect.term.good is False
        side = (effect.who ^ weak) if effect.term.where == "king" else effect.who if effect.term.where == "cell" else None
        found = subject(effect.term, board, effect.square, side)
        return None if found is None else check(effect.term, board, *found)

    async def measured(self, board: chess.Board, mark: Mark) -> Checked:
        """용어를 확인하고, 그것이 이 판에서 얼마나 중요한지까지 잰다."""
        scores = []
        for then in (board, *undone(mark, board)):
            lines = (await self._engine.analyze_position(then.fen(), 1, depth=self.gauge.wide)).lines
            if lines:
                scores.append(lines[0].score_cp if then.turn == mark.side else -lines[0].score_cp)
        found = check(mark.term, board, mark.square, mark.side)
        return replace(found, matters=weight(scores[1:], scores[0]) if len(scores) > 1 and found.holds else None)

    async def telling(self, board: chess.Board, least: int = 30) -> list[Checked]:
        """이 판에서 참이고, 형세를 정말 바꾸는 용어. 중요한 차례로."""
        told = [m for m in marks(board) if m.term.told]
        finer = {"protected_passer": "passed", "connected_passers": "passed"}
        hidden = {(finer[m.term.key], m.square) for m in told if m.term.key in finer}
        found = [await self.measured(board, m) for m in told if (m.term.key, m.square) not in hidden]
        fits = [c for c in found if c.matters is not None and abs(c.matters) >= least and (c.mark.term.good is None or c.mark.term.good == (c.matters > 0))]
        return sorted(fits, key=lambda c: -abs(c.matters or 0))

    async def _become(self, sheet: Sheet, then: chess.Board, effect: Effect) -> Sheet:
        """체스 용어로 부른 모양을 만들려는 일. 상대가 잘 받아도 그 이름이 맞는지로 잰다."""
        board, mine = sheet.claim.board, sheet.mine
        assert sheet.claim.move is not None and mine is not None
        move = chess.Move.from_uci(sheet.claim.move)
        sheet = _with(sheet, checked=self._checked(effect, then))
        if true_at(effect, board):
            return _with(sheet, before=True, broken=Link.LINKED if true_at(effect, then) else Link.HOLDS)
        if true_at(effect, then):
            sheet = _with(sheet, at_once=True)
            met, n = then, 1
            took = len(mine.moves) > 1 and then.is_capture(chess.Move.from_uci(mine.moves[1]))
            # 상대가 잡고 들어오면 주고받기가 끝날 때까지 본다. 그러지 않았는데 이쪽이 스스로 바꾸는 것은 상대가 푼 것이 아니다.
            while n < len(mine.moves) and (n < 2 or (took and met.is_capture(chess.Move.from_uci(mine.moves[n])))) and n < 5:
                met, n = after(met, mine.moves[n]), n + 1
            if not true_at(effect, met):
                return _with(sheet, broken=Link.HOLDS)
            if sheet.checked is not None and sheet.checked.holds:
                sheet = _with(sheet, checked=await self.measured(then, sheet.checked.mark))
            return sheet
        free = skip(then)
        ways = [] if free is None else chances(effect, free)
        if not ways or free is None:
            return _with(sheet, broken=Link.LINKED, slow=await self._plan(free, effect) if free is not None else ())
        sheet = _with(sheet, before=bool(chances(effect, board)), idle=await self.ask(free, board.turn, ways))
        if sheet.before and not any(m.from_square == move.to_square for m in ways):
            return _with(sheet, broken=Link.LINKED)
        if sheet.answer is None:
            return sheet
        met = after(then, sheet.answer)
        there, follow = await self.ask(met, board.turn), await self.ask(met, board.turn, chances(effect, met))
        late = follow is None or (there is not None and there.win - follow.win > self.gauge.near)
        return _with(sheet, there=there, follow=follow, broken=Link.HOLDS if late else Link.WHOLE)

    async def good(self, board: chess.Board) -> list[chess.Move]:
        """가장 좋은 수와 비슷한 수들."""
        found = (await self._engine.analyze_position(board.fen(), self.gauge.width, depth=self.gauge.wide)).lines
        return [chess.Move.from_uci(x.move) for x in found if win(found[0].score_cp) - win(x.score_cp) <= self.gauge.near]

    def nearer(self, effect: Effect, board: chess.Board, move: chess.Move) -> bool:
        """두고 나면 그 일을 바로 이루거나, 다음 수에 이룰 수 있게 되는가."""
        if happens(effect, board, move):
            return True
        free = skip(after(board, move.uci()))
        return free is not None and not chances(effect, board) and bool(chances(effect, free))

    def _steps(self, board: chess.Board, effect: Effect, by: chess.Square | None = None) -> int:
        """상대가 쉬기만 하면 몇 수 만에 이루나. 1, 2, 그보다 멀면 3. by를 주면 그 기물 혼자서."""
        if any(by in (None, m.from_square) for m in chances(effect, board)):
            return 1
        for move in board.legal_moves:
            if by not in (None, move.from_square) or _loses(board, move) or (later := skip(after(board, move.uci()))) is None:
                continue
            if any(by is None or m.from_square == move.to_square for m in chances(effect, later)):
                return 2
        return 3

    async def _fixed(self, then: chess.Board, found: concept.Sign | None, side: chess.Color) -> tuple[int, int] | None:
        """그것만 고치면 형세가 얼마나 달라지나."""
        boards = [] if found is None else concept.mended(then, found)[:4]
        if not boards:
            return None
        scores = []
        for board in (then, *boards):
            lines = (await self._engine.analyze_position(board.fen(), 1, depth=self.gauge.wide)).lines
            if lines:
                scores.append(lines[0].score_cp if board.turn == side else -lines[0].score_cp)
        return (scores[0], int(median(scores[1:]))) if len(scores) > 1 else None

    async def _threat(self, sheet: Sheet, then: chess.Board, effect: Effect) -> Sheet:
        """두자마자 생긴 일이 그래서 무엇을 가져오나. 잡거나 캐슬링한 것은 그 자체로 끝난 일이다."""
        free, mine = skip(then), sheet.mine
        if effect.relation not in (Relation.HITS, Relation.STANDS, Relation.OPENS) or free is None or mine is None:
            return sheet
        idle = await self.ask(free, not then.turn)
        if idle is None:
            return sheet
        sheet = _with(sheet, idle=idle)
        return _with(sheet, broken=Link.WORTH) if idle.win - mine.win <= self.gauge.near / 2 else sheet

    async def _plan(self, free: chess.Board, effect: Effect) -> tuple[str, ...]:
        """상대가 두 번 쉬면 이루어지는가. 한 수를 더 준비하는 계획이다."""
        steps = {}
        for move in free.legal_moves:
            later = skip(after(free, move.uci()))
            if later is not None and not _loses(free, move) and (ends := chances(effect, later)):
                steps[move] = (later, ends)
        first = await self.ask(free, free.turn, list(steps))
        if first is None:
            return ()
        later, ends = steps[chess.Move.from_uci(first.moves[0])]
        last = await self.ask(later, free.turn, ends)
        return (first.moves[0], last.moves[0]) if last is not None else ()

    async def _deny(self, sheet: Sheet, then: chess.Board, effect: Effect) -> Sheet:
        """상대가 못 하게 하려는 일."""
        board, mine = sheet.claim.board, sheet.mine
        assert mine is not None
        side = board.turn
        free = skip(board)
        idle = None if free is None else await self.ask(free, side, chances(effect, free))
        sheet = _with(sheet, before=idle is not None, idle=idle)
        if idle is None:
            return _with(sheet, broken=Link.LINKED)
        follow = await self.ask(then, side, chances(effect, then))
        sheet = _with(sheet, follow=follow)
        if follow is not None and follow.win - mine.win <= self.gauge.near:
            return _with(sheet, broken=Link.HOLDS)  # 상대가 그래도 그 일을 하고, 손해도 없다
        assert sheet.best is not None
        if sheet.best.win - idle.win <= self.gauge.near:
            return _with(sheet, broken=Link.WORTH)  # 내버려 두어도 나빠지지 않는다
        return sheet

    async def _other(self, board: chess.Board, move: str, effect: Effect, mine: Line) -> Line | None:
        """같은 일을 이루면서 더 나은 수. 상대가 쉴 때만이 아니라, 가장 잘 받아도 이루는 수를 먼저 찾는다."""
        found = await self._engine.analyze_position(board.fen(), self.gauge.width, depth=self.gauge.wide)
        for line in found.lines:
            if line.move == move:
                continue
            step, then = chess.Move.from_uci(line.move), after(board, line.move)
            if effect.never:
                fits = not chances(effect, then)
            elif effect.relation is Relation.BECOMES:
                fits = happens(effect, board, step)
            elif effect.idea is Idea.SPACE:
                fits = concept.grown(board, step) is not None
            elif effect.idea is not None:
                fits = self.nearer(effect, board, step)
            else:
                free = skip(then)
                fits = happens(effect, board, step) or helps(effect, board, step)
                fits = fits or (free is not None and not chances(effect, board) and bool(chances(effect, free)))
            if fits:
                deep = await self._after(board, line.move)
                if deep.win - mine.win > self.gauge.near:
                    return deep
        return None


def _loses(board: chess.Board, move: chess.Move) -> bool:
    return best_exchange(after(board, move.uci()), move.to_square) > 0


def _with(sheet: Sheet, **slots: object) -> Sheet:
    return Sheet(**{**sheet.__dict__, **slots})


__all__ = ["Gauge", "Line", "Link", "Scales", "Sheet"]
