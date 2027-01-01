"""한 번 물은 것을 기억하는 Stockfish.

루프는 같은 국면을 수치만 바꿔 수백 번 다시 묻는다. 답과 함께 처음 걸린 시간도 적어 두어, 저장해 둔 답을 쓸 때도
실제로 걸릴 시간을 셀 수 있게 한다.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path

import chess
import chess.engine

from app.analyzer.stockfish_engine import StockfishEngine, find_stockfish
from app.core.schemas import PositionAnalysis


class RememberingEngine(StockfishEngine):
    def __init__(self, store: Path, path: str | None = None) -> None:
        super().__init__(path)
        self._name = Path(path or find_stockfish()).name
        if str(store) != ":memory:":
            store.parent.mkdir(parents=True, exist_ok=True)
        self._store = sqlite3.connect(store, timeout=60, isolation_level=None)
        self._store.execute("PRAGMA journal_mode=WAL")
        self._store.execute("PRAGMA synchronous=OFF")
        self._store.execute("CREATE TABLE IF NOT EXISTS asked (key TEXT PRIMARY KEY, answer TEXT, ms REAL)")
        self.calls = 0
        self.ms = 0.0

    async def _search(
        self,
        board: chess.Board,
        multipv: int,
        limit: chess.engine.Limit,
        root_moves: Sequence[chess.Move] | None = None,
    ) -> PositionAnalysis:
        if limit.depth is None:
            raise ValueError("깊이로 끊은 분석만 기억할 수 있습니다")
        only = ",".join(sorted(m.uci() for m in root_moves)) if root_moves else ""
        key = f"{self._name}|{board.fen()}|{multipv}|{limit.depth}|{only}"
        row = self._store.execute("SELECT answer, ms FROM asked WHERE key = ?", (key,)).fetchone()
        if row is None:
            start = time.perf_counter()
            found = await super()._search(board, multipv, limit, root_moves)
            row = (found.model_dump_json(), 1000 * (time.perf_counter() - start))
            self._store.execute("INSERT OR IGNORE INTO asked VALUES (?, ?, ?)", (key, *row))
        self.calls += 1
        self.ms += row[1]
        return PositionAnalysis.model_validate_json(row[0])
