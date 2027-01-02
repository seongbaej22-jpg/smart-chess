"""주장이 어디까지 참인지 잰다. 어떤 말이든 같은 사슬을 같은 차례로 묻는다.

1. 둘 수 있나.
2. 상대가 쉬면 정말 그 일이 생기나, 그리고 이 수 덕분인가. 아니면 뜻과 수가 이어져 있지 않다.
3. 상대가 가장 잘 받아도 생기나. 아니면 막힌다.
4. 생기면 좋은가. 아니면 이룰 값어치가 없다.
5. 다른 수보다 나은가. 아니면 그 대신 내주는 것이 더 크다.

처음 끊긴 고리가 대답이 된다. 끝까지 이어지면 맞는 말이다. 막으려는 의도는 2~4를 상대 쪽에서 묻는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import chess

from app.analyzer.fact_extractor import best_exchange
from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import Effect, Relation, chances, happens, helps
from experiments.review_loop.evidence import after, skip, win


class Link(IntEnum):
    LEGAL = 1
    LINKED = 2
    HOLDS = 3
    WORTH = 4
    BEST = 5
    WHOLE = 6  # 끊긴 데가 없다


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
        pays = against.win - (soft or mine).win <= self.gauge.near
        if effect is None:
            return _with(sheet, broken=Link.WHOLE if pays else Link.BEST)
        sheet = await (self._deny(sheet, then, effect) if effect.never else self._reach(sheet, then, effect))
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
