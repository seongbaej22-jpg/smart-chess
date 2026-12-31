"""채점 기준이 되는 고깊이 Stockfish.

제품의 엔진 래퍼(app/)를 거치지 않고 python-chess로 직접 부른다. 스레드 1개에 고정 깊이로
검색하고 결과를 파일에 저장해, 같은 시험은 언제 채점해도 같은 점수가 나온다.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

DEPTH = 18
MATE_CP = 10_000
BOUNDARIES = (40, 120, 250)  # 0.4 / 1.2 / 2.5
SEVERITIES = ("equal", "slight", "clear", "winning")
CACHE = Path(__file__).parent / ".cache" / "stockfish.json"
WINDOWS_PATH = r"C:\tools\stockfish\stockfish.exe"


@dataclass(frozen=True)
class Line:
    white_cp: int  # 메이트는 ±(MATE_CP - 수)로 환산한다
    white_mate: int | None
    pv: tuple[str, ...]

    @property
    def severity(self) -> str:
        return severity_of(self.white_cp)

    @property
    def leader(self) -> str | None:
        return leader_of(self.white_cp)


def severity_of(white_cp: int) -> str:
    return SEVERITIES[sum(abs(white_cp) >= b for b in BOUNDARIES)]


def leader_of(white_cp: int) -> str | None:
    if abs(white_cp) < BOUNDARIES[0]:
        return None
    return "white" if white_cp > 0 else "black"


def find_stockfish() -> str:
    for candidate in (os.environ.get("STOCKFISH_PATH"), WINDOWS_PATH, "stockfish", "/usr/games/stockfish"):
        if candidate and (found := shutil.which(candidate)):
            return found
    raise FileNotFoundError("Stockfish를 찾을 수 없습니다. STOCKFISH_PATH를 지정하세요.")


class Reference:
    """캐시를 가진 Stockfish. 스레드마다 엔진을 하나씩 띄운다."""

    def __init__(self, path: str | None = None, *, workers: int = 4, cache: Path | None = CACHE) -> None:
        self._path = path or find_stockfish()
        self._workers = workers
        self._cache_file = cache
        self._local = threading.local()
        self._engines: list[chess.engine.SimpleEngine] = []
        self._lock = threading.Lock()
        with chess.engine.SimpleEngine.popen_uci(self._path) as probe:
            self.name = probe.id.get("name", "Stockfish")
        self._data: dict[str, list[list[object]]] = {}
        if cache is not None and cache.exists():
            self._data = json.loads(cache.read_text(encoding="utf-8"))

    def __enter__(self) -> Reference:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for engine in self._engines:
            engine.quit()
        self._engines.clear()
        self._local = threading.local()
        if self._cache_file is not None:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(dict(sorted(self._data.items())), ensure_ascii=False, indent=0)
            self._cache_file.write_text(text, encoding="utf-8")

    def lines(self, fen: str, *, multipv: int = 1, depth: int = DEPTH) -> tuple[Line, ...]:
        """점수가 좋은 순서의 수순. 끝난 국면이면 비어 있다."""
        key = f"{self.name}|{depth}|{multipv}|{fen}"
        if key not in self._data:
            self._data[key] = self._search(fen, multipv, depth)
        return tuple(
            Line(int(str(cp)), None if mate is None else int(str(mate)), tuple(str(pv).split()))
            for cp, mate, pv in self._data[key]
        )

    def best(self, fen: str, *, depth: int = DEPTH) -> Line | None:
        found = self.lines(fen, depth=depth)
        return found[0] if found else None

    def prefetch(self, requests: Iterable[tuple[str, int, int]]) -> None:
        """(fen, multipv, depth) 목록을 여러 엔진으로 나누어 미리 계산한다."""
        with ThreadPoolExecutor(self._workers) as pool:
            list(pool.map(lambda r: self.lines(r[0], multipv=r[1], depth=r[2]), dict.fromkeys(requests)))

    def _engine(self) -> chess.engine.SimpleEngine:
        engine: chess.engine.SimpleEngine | None = getattr(self._local, "engine", None)
        if engine is None:
            engine = chess.engine.SimpleEngine.popen_uci(self._path)
            engine.configure({"Threads": 1, "Hash": 128})
            self._local.engine = engine
            with self._lock:
                self._engines.append(engine)
        return engine

    def _search(self, fen: str, multipv: int, depth: int) -> list[list[object]]:
        board = chess.Board(fen)
        if board.is_game_over():
            return []
        infos = self._engine().analyse(
            board, chess.engine.Limit(depth=depth), multipv=multipv, game=object()
        )
        rows: list[list[object]] = []
        for info in infos:
            score = info["score"].white()
            pv = " ".join(move.uci() for move in info.get("pv", []))
            rows.append([score.score(mate_score=MATE_CP), score.mate(), pv])
        return rows


def passed(fen: str) -> str | None:
    """둘 차례인 쪽이 한 수 쉰 국면. 체크 중이거나 성립하지 않으면 None."""
    board = chess.Board(fen)
    if board.is_check():
        return None
    board.push(chess.Move.null())
    after = chess.Board(board.fen())
    return after.fen() if after.is_valid() else None
