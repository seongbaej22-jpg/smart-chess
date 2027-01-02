"""1층이 빠른 까닭: 묻기 전에 미리 계산해 둔다.

본선에 수가 놓일 때마다 내 실수를 찾고, 실수마다 복기 글과 꼬리 질문의 답에 필요한 분석을 끝내 둔다. 마지막으로
복기 장면에서 둘 수 있는 모든 수를 봐 두어 "이렇게 두면?"에도 바로 답하게 한다. 결과는 EngineMemory에 남는다.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import FactExtractor, grade_move
from app.analyzer.move_advice import MoveAdvice, MoveAdvisor
from app.analyzer.move_reasons import MoveReasoner, MoveReasons
from app.analyzer.stockfish_engine import EngineError, StockfishEngine
from app.coach.review import GameMistake, PreparedReview, ReviewWriter, WrittenReview
from app.core.schemas import AnalysisFactBundle, MoveGrade, Side, UciMove

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PrepareConfig:
    scan_depth: int = 12  # 실수를 찾을 때의 깊이
    grades: tuple[MoveGrade, ...] = (MoveGrade.MISTAKE, MoveGrade.BLUNDER)
    what_ifs: bool = True  # 복기 장면의 모든 수를 미리 본다


class Preparer:
    """분석 엔진을 따로 하나 쓴다. 대답하는 엔진을 기다리게 하지 않으려는 것이다."""

    def __init__(
        self,
        engine: StockfishEngine,
        writer: ReviewWriter | None,
        *,
        depth: int | None = None,
        config: PrepareConfig | None = None,
        reasoner: MoveReasoner | None = None,
        advisor: MoveAdvisor | None = None,
        on_change: Callable[[], None] = lambda: None,
    ) -> None:
        self._engine = engine
        self._writer = writer
        self._depth = depth
        self._config = config if config is not None else PrepareConfig()
        self._extractor = FactExtractor(engine)
        self._reasoner, self._advisor = reasoner, advisor
        self.on_change = on_change
        self._start = ""
        self._moves: tuple[UciMove, ...] = ()
        self._side = Side.WHITE
        self._scanned = 0  # 본선의 몇 번째 수까지 실수인지 보았나
        self._mistakes: list[GameMistake] = []
        self._reviews: dict[GameMistake, asyncio.Task[PreparedReview]] = {}
        self._explored: set[str] = set()
        self._advice: dict[tuple[str, UciMove], MoveAdvice] = {}
        self._reasons: dict[tuple[str, UciMove], MoveReasons] = {}
        self._generation = 0
        self._free = asyncio.Event()
        self._free.set()
        self._worker: asyncio.Task[None] | None = None
        self._caught_up = asyncio.Event()
        self._caught_up.set()

    @property
    def mistakes(self) -> tuple[GameMistake, ...]:
        return tuple(self._mistakes)

    @property
    def searching(self) -> bool:
        """아직 보지 않은 수가 있으면 True."""
        return not self._caught_up.is_set()

    def is_ready(self, mistake: GameMistake) -> bool:
        task = self._reviews.get(mistake)
        return task is not None and task.done() and not task.cancelled() and task.exception() is None

    def peek(self, mistake: GameMistake) -> PreparedReview:
        """is_ready()일 때만 부른다."""
        return self._reviews[mistake].result()

    def advice(self, fen: str, move: UciMove) -> MoveAdvice | None:
        """추천 수가 꼭 필요한 까닭. 아직 준비하지 않았으면 None."""
        return self._advice.get((fen, move))

    def reasons(self, fen: str, move: UciMove) -> MoveReasons | None:
        """추천 수를 다른 수와 견준 결과. 아직 준비하지 않았으면 None."""
        return self._reasons.get((fen, move))

    def watch(self, start: str, moves: Sequence[UciMove], side: Side) -> None:
        """본선이 바뀔 때마다 부른다. 이어진 수만 새로 본다."""
        moves = tuple(moves)
        if (start, moves, side) == (self._start, self._moves, self._side):
            return
        same = (start, side) == (self._start, self._side)
        kept = 0
        if same:
            while kept < min(len(moves), len(self._moves)) and moves[kept] == self._moves[kept]:
                kept += 1
        self._start, self._moves, self._side = start, moves, side
        self._scanned = min(self._scanned, kept)
        self._mistakes = [m for m in self._mistakes if m.ply < kept]
        for gone in [m for m in self._reviews if m not in self._mistakes]:
            self._reviews.pop(gone).cancel()
        self._generation += 1
        if self._scanned < len(moves):
            self._caught_up.clear()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._work())
        self.on_change()

    async def search(self) -> tuple[GameMistake, ...]:
        """본선을 끝까지 볼 때까지 기다린다."""
        await self._caught_up.wait()
        return self.mistakes

    async def review(self, mistake: GameMistake) -> PreparedReview:
        """이미 준비했으면 바로, 아니면 지금 만들어 돌려준다."""
        return await asyncio.shield(self._reviewing(mistake))

    def _reviewing(self, mistake: GameMistake) -> asyncio.Task[PreparedReview]:
        task = self._reviews.get(mistake)
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            task = self._reviews[mistake] = asyncio.create_task(self._write(mistake))
        return task

    def hold(self) -> None:
        """질문에 답하는 동안은 새 계산을 시작하지 않는다."""
        self._free.clear()

    def release(self) -> None:
        self._free.set()

    async def close(self) -> None:
        tasks = [*self._reviews.values(), *([self._worker] if self._worker else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._engine.close()

    # --- 뒤에서 하는 일 ---

    async def _work(self) -> None:
        """급한 것부터 하나씩: 실수 찾기 → 복기 글 → 복기 장면의 다른 수들."""
        while True:
            await self._free.wait()
            try:
                if not await self._one_step():
                    return
            except (EngineError, ValueError):
                logger.exception("미리 계산하지 못했습니다")
                self._caught_up.set()
                return

    async def _one_step(self) -> bool:
        if self._scanned < len(self._moves):
            await self._scan(self._scanned, self._generation)
            return True
        self._caught_up.set()
        for mistake in self._mistakes:
            if mistake not in self._reviews:
                task = self._reviewing(mistake)
                await asyncio.wait({task})
                if not task.cancelled() and (problem := task.exception()) is not None:
                    logger.warning("복기를 준비하지 못했습니다: %s", mistake.mine, exc_info=problem)
                    self._explored.add(mistake.fen)
                return True
        for mistake in self._mistakes:
            if self._config.what_ifs and mistake.fen not in self._explored:
                await self._explore(mistake.fen)
                return True
        return False

    async def _scan(self, index: int, generation: int) -> None:
        board = chess.Board(self._start)
        for uci in self._moves[:index]:
            board.push_uci(uci)
        mine = (board.turn == chess.WHITE) == (self._side is Side.WHITE)
        found = None
        if mine and index > 0:  # 상대의 수가 있어야 그 아이디어부터 복기할 수 있다
            uci, fen = self._moves[index], board.fen()
            judged = await self._engine.evaluate_move(fen, uci, depth=self._config.scan_depth)
            grade = grade_move(judged.before.lines[0], judged.played)
            if grade in self._config.grades:
                theirs = board.pop()
                found = GameMistake(
                    ply=index, before=board.fen(), theirs=theirs.uci(), fen=fen, mine=uci, grade=grade
                )
        if generation != self._generation:
            return  # 그사이 본선이 바뀌었다. 바뀐 곳부터 다시 본다
        self._scanned = index + 1
        if found is not None:
            self._mistakes.append(found)
            self.on_change()

    async def _write(self, mistake: GameMistake) -> PreparedReview:
        started = time.perf_counter()
        written = WrittenReview(cells={})
        if self._writer is not None:
            written = await self._writer.write(
                self._engine, mistake.before, mistake.theirs, mistake.mine
            )
        mine = await self._facts(mistake.fen, mistake.mine)
        best = await self._facts(mistake.fen, written.best or mine.best_moves[0].move)
        done = PreparedReview(
            mistake=mistake, review=written, mine=mine, best=best,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )  # fmt: skip
        asyncio.get_running_loop().call_soon(self.on_change)
        return done

    async def _facts(self, fen: str, uci: UciMove) -> AnalysisFactBundle:
        facts = await self._extractor.extract(fen, uci, depth=self._depth)
        if not isinstance(facts, AnalysisFactBundle):
            raise ValueError(f"복기할 수 없는 수입니다: {uci} ({fen})")
        return facts

    async def _explore(self, fen: str) -> None:
        """"왜 꼭 이 수야?"와 "이렇게 두면?"의 답에 필요한 분석. 눈에 띄는 수부터 본다."""
        board = chess.Board(fen)
        mistake = next(m for m in self._mistakes if m.fen == fen)
        best = (await self.review(mistake)).best
        generation = self._generation
        if self._advisor is not None:
            self._advice[fen, best.move] = await self._advisor.examine(best)
        if self._reasoner is not None and best.mate_in is None and best.game_end is None:
            self._reasons[fen, best.move] = await self._reasoner.explain(fen, best.move, None)
        forcing = sorted(
            board.legal_moves, key=lambda m: (not board.is_capture(m), not board.gives_check(m), m.uci())
        )
        for move in forcing:
            await self._free.wait()
            if generation != self._generation:
                return
            await self._extractor.extract(fen, move.uci(), depth=self._depth)
        self._explored.add(fen)
        self.on_change()
