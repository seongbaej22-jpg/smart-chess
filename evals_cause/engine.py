"""같은 물음에 늘 같은 답을 내는 Stockfish. 깊이가 아니라 노드 수로 끊어 국면마다 드는 시간을 고르게 한다."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import TracebackType
from typing import Self

import chess
import chess.engine

WINDOWS_ENGINE = Path(r"C:\tools\stockfish\stockfish.exe")
MATE_CP = 10_000


def engine_path() -> str:
    named = os.environ.get("STOCKFISH_PATH")
    if named:
        return named
    if WINDOWS_ENGINE.exists():
        return str(WINDOWS_ENGINE)
    found = shutil.which("stockfish") or shutil.which("stockfish", path="/usr/games")
    if found is None:
        raise FileNotFoundError("Stockfish를 찾을 수 없습니다. STOCKFISH_PATH를 지정해 주세요.")
    return found


class Engine:
    def __init__(self) -> None:
        self._engine = chess.engine.SimpleEngine.popen_uci(engine_path())
        self._engine.configure({"Threads": 1, "Hash": 64})
        self.name = str(self._engine.id.get("name", "Stockfish"))
        self._seen: dict[tuple[str, int, chess.Move | None], int] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._engine.quit()

    def white_cp(self, board: chess.Board, nodes: int, barred: chess.Move | None = None) -> int:
        """백이 볼 때의 점수(cp). 메이트는 ±(10000 - 남은 수). barred는 둘 수 없다고 치는 수."""
        key = (board.fen(), nodes, barred)
        if key not in self._seen:
            allowed = [m for m in board.legal_moves if m != barred] if barred else None
            limit = chess.engine.Limit(nodes=nodes)
            info = self._engine.analyse(board, limit, game=object(), root_moves=allowed)
            score = info["score"].white().score(mate_score=MATE_CP)
            assert score is not None
            self._seen[key] = score
        return self._seen[key]

    def best_line(self, board: chess.Board, nodes: int) -> list[chess.Move]:
        info = self._engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object())
        return list(info.get("pv", []))

    def choices(self, board: chess.Board, nodes: int, count: int) -> list[tuple[chess.Move, int, list[chess.Move]]]:
        """가장 좋은 수부터 count개. 점수는 둘 차례인 쪽에서 보고 ±1000으로 자른다."""
        infos = self._engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object(), multipv=count)
        found = []
        for info in infos:
            score, line = info["score"].relative.score(mate_score=MATE_CP), list(info.get("pv", []))
            if score is not None and line:
                found.append((line[0], max(-1000, min(1000, score)), line))
        return found
