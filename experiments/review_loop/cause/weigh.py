"""바꿔 본 판을 얕은 탐색으로 다시 재서, 이 판의 우세가 무엇에 기대고 있는지 찾는다.

하나씩 재서 큰 것을 추리고, 깊게 다시 재고, 함께 바꿔 보며 셋까지 고른다. 까닭은 겹칠 수 있어서 몫을 더하지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import median

import chess

from app.analyzer.fact_extractor import best_exchange
from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.cause.change import Put, Thing, put_on, skip_turn, things
from experiments.review_loop.outlook.measure import tidy

Params = Mapping[str, float]
START: dict[str, float] = {
    "depth": 14,  # 누가 얼마나 좋은지
    "scan": 10, "check": 14, "keep": 8,  # 모두 얕게 재고, 큰 것 몇 개만 깊게 다시 잰다
    "even": 50,  # 이보다 작은 우세는 호각으로 본다
    "tempo": 130,  # 한 수를 더 주면 어느 판에서나 달라지는 만큼
    "first": 0.15, "more": 0.08, "most": 3, "near": 0.3,  # 첫 까닭의 크기, 보탤 때 늘어야 하는 몫, 까닭의 수, 첫 까닭에 견준 크기
    "ahead": 12, "faint": 15,  # 상대가 쉬었을 때의 위협을 재는 깊이와, 위협으로 치지 않는 크기
}  # fmt: skip
_CAP = 1500


def odds(cp: float) -> float:
    """나은 쪽이 볼 때 호각 0, 이긴 판 1."""
    return 2 / (1 + math.exp(-0.00368 * cp)) - 1


@dataclass(frozen=True)
class Cause:
    thing: Thing
    alone: float  # 이것만 바꾸면 사라지는 우세의 몫
    cp: int  # 바꾼 판에서 줄어든 점수
    steady: float = 0.0  # 바꾸는 방법마다 사라진 몫의 평균. 어떻게 바꿔도 크면 더 믿을 만하다
    to: Put = ()  # 가운데 값을 낸 바꾸는 방법
    near: tuple[tuple[Put, float], ...] = ()  # 우세가 비슷하게 줄어드는 다른 방법과 그때 사라지는 몫
    looms: int = 0  # 상대가 한 수 쉬었을 때의 우세가 이것 없이는 얼마나 줄어드나


@dataclass(frozen=True)
class Weighed:
    board: chess.Board
    good: chess.Color
    edge: int
    causes: tuple[Cause, ...]
    together: float  # 댄 까닭을 모두 함께 바꾸면 사라지는 몫
    line: tuple[str, ...]
    every: tuple[Cause, ...] = ()


Speaks = Callable[[Weighed, Cause], bool]


class Scale:
    def __init__(self, engine: StockfishEngine, board: chess.Board, good: chess.Color, p: Params, speaks: Speaks | None = None) -> None:
        self._speaks = speaks
        self._engine, self.board, self.good, self._p = engine, board, good, p
        self._base: dict[int, int] = {}
        self._usual: dict[str, float] = {}
        self._reply: chess.Move | None = None
        self._stage: tuple[chess.Board, int] | None = None

    async def cp(self, board: chess.Board, depth: int) -> int:
        line = (await self._engine.analyze_position(board.fen(), 1, depth=depth)).lines[0]
        cp = max(-_CAP, min(_CAP, line.score_cp))
        return cp if board.turn == self.good else -cp

    async def base(self, depth: int) -> int:
        if depth not in self._base:
            self._base[depth] = max(int(self._p["even"]), await self.cp(self.board, depth))
        return self._base[depth]

    def share(self, base: int, drop: float) -> float:
        return max(0.0, min(1.0, (odds(base) - odds(base - drop)) / odds(base)))

    async def drops(self, thing: Thing, depth: int) -> list[tuple[int, Put]]:
        base, found = await self.base(depth), []
        if thing.kind == "time":
            view = skip_turn(self.board, self.good, self._reply)
            return [] if view is None or await self._grabs(view, depth) else [(base - await self.cp(view, depth), ())]
        for put in thing.puts:
            view = put_on(self.board, put)
            if view is not None:
                found.append((base - await self.cp(view, depth), put))
        return sorted(found, key=lambda f: f[0])

    async def _grabs(self, view: chess.Board, depth: int) -> bool:
        """더 준 한 수로 그냥 잡아 버리나. 그것은 여유가 아니라 공짜로 기물을 준 것이다."""
        move = chess.Move.from_uci((await self._engine.analyze_position(view.fen(), 1, depth=depth)).lines[0].pv[0])
        return view.is_capture(move) and best_exchange(view, move.to_square) >= 80

    async def alone(self, thing: Thing, depth: int) -> Cause | None:
        found = await self.drops(thing, depth)
        if not found:
            return None
        middle = median(d for d, _ in found)
        over = middle - self._over(thing)
        base = await self.base(depth)
        steady = sum(self.share(base, d - self._over(thing)) for d, _ in found) / len(found)
        return Cause(thing, self.share(base, over), round(middle), steady, found[len(found) // 2][1], tuple((q, self.share(base, d - self._over(thing))) for d, q in found if d >= 0.7 * middle))

    def _over(self, thing: Thing) -> float:
        if thing.kind == "time":
            return self._p["tempo"]
        return self._usual.get(thing.kind, 0.0) if thing.side == self.good else 0.0

    async def _ahead(self, line: tuple[str, ...]) -> None:
        """나쁜 쪽 차례인 판과, 거기서 한 수 쉬었을 때의 점수. 지금 당장이 아니라 앞으로 무엇을 노리는지를 본다."""
        board = self.board.copy(stack=False)
        if board.turn == self.good and line:
            board.push_uci(line[0])
        view = waited(board) if board.turn != self.good and not board.is_game_over() else None
        self._stage = (board, await self.cp(view, int(self._p["ahead"]))) if view is not None else None

    async def looms(self, thing: Thing) -> int:
        if self._stage is None or thing.kind == "time":
            return 0
        board, passed = self._stage
        found = []
        for put in thing.puts[:4]:
            if any(p is None and board.piece_at(s) != self.board.piece_at(s) for s, p in put):
                continue
            then = put_on(board, put)
            view = waited(then) if then is not None else None
            if view is not None:
                found.append(passed - await self.cp(view, int(self._p["ahead"])))
        drop = round(median(found)) if found else 0
        return drop if drop > self._p["faint"] else 0

    def _matters(self, cause: Cause) -> bool:
        """지금 우세의 몫이 뚜렷하거나, 상대가 쉬면 커지는 위협을 받치는가."""
        return cause.alone >= self._p["first"] or cause.looms >= self._p["even"]

    async def joint(self, causes: Sequence[Cause], depth: int) -> float:
        """함께 바꾼 판에서 사라지는 몫. 바꾸는 방법을 셋까지 달리해 본다."""
        if len(causes) == 1:
            return causes[0].alone
        base, found = await self.base(depth), []
        for turn in range(3):
            put, used = Put(), set[chess.Square]()
            for cause in causes:
                for step in range(len(cause.thing.puts)):
                    one = cause.thing.puts[(turn + step) % len(cause.thing.puts)]
                    if not used & {s for s, _ in one} and put_on(self.board, (*put, *one)) is not None:
                        put, used = (*put, *one), used | {s for s, _ in one}
                        break
            view = put_on(self.board, put)
            if view is not None and any(c.thing.kind == "time" for c in causes):
                view = skip_turn(view, self.good, self._reply)
            if view is not None:
                found.append(base - await self.cp(view, depth))
        over = sum(self._over(c.thing) for c in causes)
        return self.share(base, median(found) - over) if found else max(c.alone for c in causes)

    async def weigh(self, edge: int, line: tuple[str, ...]) -> Weighed:
        p, scan, check = self._p, int(self._p["scan"]), int(self._p["check"])
        if self.board.turn != self.good and line:
            self._reply = chess.Move.from_uci(line[0])
        every = [*things(self.board, self.good), Thing("time", not self.good, (), ((),))]
        raw = {t.key: d for t in every if (d := await self.drops(t, scan))}
        for kind in ("piece", "pawn"):  # 잘 놓인 기물이 어느 판에서나 하는 만큼
            worth = [median(d for d, _ in raw[t.key]) * (1 if t.side == self.good else -1) for t in every if t.kind == kind and t.key in raw]
            self._usual[kind] = max(0.0, median(worth)) if worth else 0.0
        base = await self.base(scan)
        rough = sorted((t for t in every if t.key in raw), key=lambda t: -self.share(base, median(d for d, _ in raw[t.key]) - self._over(t)))
        found = [c for t in rough[: int(p["keep"])] if (c := await self.alone(t, check)) is not None]
        await self._ahead(line)
        found = [replace(c, looms=await self.looms(c.thing)) for c in found]
        most = max((c.alone + c.steady for c in found), default=0) or 1
        far = max((c.looms for c in found), default=0) or 1
        found.sort(key=lambda c: -((c.alone + c.steady) / most + c.looms / far))  # 지금의 몫과 앞으로의 위협을 같은 무게로 본다
        every_one = tuple(found)
        if self._speaks is not None:  # 말로 풀 수 있는 까닭을 먼저 쓴다. 하나도 없으면 그대로 둔다
            whole = Weighed(self.board, self.good, edge, (), 0.0, line)
            told = [c for c in found if self._speaks(whole, c)]
            found = told if told and self._matters(told[0]) else found
        chosen, held = [c for c in found if self._matters(c)][:1], 0.0
        if chosen:
            held = chosen[0].alone
        while chosen and len(chosen) < p["most"] and held < 0.98:
            tried = [(await self.joint([*chosen, c], check), c) for c in found if c not in chosen and c.alone >= p["near"] * chosen[0].alone and not _same(c, chosen)]
            if not tried:
                break
            best, cause = max(tried, key=lambda t: t[0])
            if best < held + p["more"]:
                break
            chosen, held = [*chosen, cause], best
        return Weighed(self.board, self.good, edge, tuple(chosen), held, line, every_one)


def waited(board: chess.Board) -> chess.Board | None:
    """둘 차례인 쪽이 한 수 쉰 판."""
    if board.is_check():
        return None
    then = board.copy(stack=False)
    then.turn = not then.turn
    then.ep_square = None
    return tidy(then)


def _same(cause: Cause, chosen: Sequence[Cause]) -> bool:
    """이미 댄 까닭에 든 기물인가."""
    return any(set(cause.thing.squares) & set(c.thing.squares) for c in chosen)


async def weigh(engine: StockfishEngine, board: chess.Board, p: Params | None = None, speaks: Speaks | None = None) -> Weighed | None:
    """어느 쪽이 왜 좋은가. 호각이면 None."""
    p = {**START, **(p or {})}
    line = (await engine.analyze_position(board.fen(), 1, depth=int(p["depth"]))).lines[0]
    good = board.turn if line.score_cp >= 0 else not board.turn
    if abs(line.score_cp) < p["even"]:
        return None
    return await Scale(engine, board, good, p, speaks).weigh(min(_CAP, abs(line.score_cp)), line.pv)
