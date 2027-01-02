"""한 번 계산한 것을 기억하는 Stockfish.

미리 계산하는 엔진과 질문에 답하는 엔진은 서로 다른 프로세스지만 EngineMemory를 함께 쓴다. 미리 본 국면을 물으면
엔진을 부르지 않고 바로 답한다. 같은 것을 동시에 계산하지도 않는다.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Sequence

import chess
import chess.engine

from app.analyzer.stockfish_engine import EngineConfig, StockfishEngine
from app.core.schemas import PositionAnalysis

Key = tuple[str, int, int, tuple[str, ...]]  # 국면, 수순의 수, 깊이, 첫 수로 허락한 수들


class EngineMemory:
    def __init__(self, limit: int = 20_000) -> None:
        self._limit = limit
        self._found: OrderedDict[Key, PositionAnalysis] = OrderedDict()
        self._running: dict[Key, asyncio.Event] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._found)

    def recall(self, key: Key) -> PositionAnalysis | None:
        found = self._found.get(key)
        if found is not None:
            self._found.move_to_end(key)
        return found

    def keep(self, key: Key, found: PositionAnalysis) -> None:
        self._found[key] = found
        while len(self._found) > self._limit:
            self._found.popitem(last=False)

    def running(self, key: Key) -> asyncio.Event | None:
        return self._running.get(key)

    def begin(self, key: Key) -> None:
        self._running[key] = asyncio.Event()

    def finish(self, key: Key) -> None:
        self._running.pop(key).set()


class RememberedEngine(StockfishEngine):
    def __init__(
        self, memory: EngineMemory, path: str | None = None, config: EngineConfig | None = None
    ) -> None:
        super().__init__(path, config)
        self._memory = memory

    async def _search(
        self,
        board: chess.Board,
        multipv: int,
        limit: chess.engine.Limit,
        root_moves: Sequence[chess.Move] | None = None,
    ) -> PositionAnalysis:
        if limit.depth is None or limit.time is not None:
            return await super()._search(board, multipv, limit, root_moves)  # 잴 때마다 답이 다르다
        roots = tuple(sorted(move.uci() for move in root_moves)) if root_moves else ()
        key: Key = (board.fen(), multipv, limit.depth, roots)
        memory = self._memory
        while True:
            if (found := memory.recall(key)) is not None:
                memory.hits += 1
                return found
            other = memory.running(key)
            if other is None:
                break
            await other.wait()  # 실패했으면 기억에 없으므로 직접 계산한다
        memory.begin(key)
        memory.misses += 1
        try:
            found = await super()._search(board, multipv, limit, root_moves)
            memory.keep(key, found)
            return found
        finally:
            memory.finish(key)
