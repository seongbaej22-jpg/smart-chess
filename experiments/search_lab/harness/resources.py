"""전략이 쓰는 도구. Stockfish 호출 수와 기다린 시간을 심판이 직접 잰다."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from types import TracebackType
from typing import Self

import chess
import chess.engine

from experiments.search_lab.harness.schema import EngineLine

WINDOWS_ENGINE = Path(r"C:\tools\stockfish\stockfish.exe")
MATE_CP = 10_000


def engine_path() -> str:
    """STOCKFISH_PATH, 제품이 쓰는 Windows 기본 위치, PATH 순서로 찾는다."""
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
    """같은 물음에 늘 같은 답을 내도록, 스레드 하나로 깊이만 정해 돌리고 매번 해시를 비운다."""

    def __init__(self, *, hash_mb: int = 64) -> None:
        self._engine = chess.engine.SimpleEngine.popen_uci(engine_path())
        self._engine.configure({"Threads": 1, "Hash": hash_mb})
        self.name = str(self._engine.id.get("name", "Stockfish"))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._engine.quit()

    def lines(self, fen: str, *, depth: int, multipv: int = 1) -> list[EngineLine]:
        board = chess.Board(fen)
        if board.is_game_over():
            return []
        found = self._engine.analyse(
            board, chess.engine.Limit(depth=depth), multipv=multipv, game=object()
        )
        return [_line(info) for info in found]


def _line(info: chess.engine.InfoDict) -> EngineLine:
    score = info["score"].white()
    return EngineLine(
        cp=score.score(mate_score=MATE_CP),
        mate_in=score.mate(),
        pv=[move.uci() for move in info.get("pv", [])],
    )


class MeteredResources:
    """문항 하나를 푸는 동안의 사용량. schema.Resources를 만족한다."""

    def __init__(self, engine: Engine | None) -> None:
        self._engine = engine
        self.sf_calls = 0
        self.lut_calls = 0
        self.waited_s = 0.0

    def analyse(self, fen: str, *, depth: int = 12, multipv: int = 1) -> list[EngineLine]:
        if self._engine is None:
            raise RuntimeError("이 실행에는 Stockfish가 연결되어 있지 않습니다.")
        self.sf_calls += 1
        started = time.perf_counter()
        try:
            return self._engine.lines(fen, depth=depth, multipv=multipv)
        finally:
            self.waited_s += time.perf_counter() - started

    def count_lut(self, calls: int = 1) -> None:
        self.lut_calls += calls
