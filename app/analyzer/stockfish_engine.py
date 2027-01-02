"""Stockfish 비동기 래퍼.

같은 입력에 항상 같은 결과를 내기 위해 스레드 1개, 고정 깊이를 기본으로 쓰고 검색마다
해시를 초기화한다. time_limit이나 여러 스레드를 쓰면 결과가 실행마다 달라질 수 있다.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import chess
import chess.engine

from app.core.schemas import (
    MATE_SCORE_CP,
    EngineLine,
    MoveEvaluation,
    PositionAnalysis,
    UciMove,
)

logger = logging.getLogger(__name__)

ENV_VAR = "STOCKFISH_PATH"
DEFAULT_WINDOWS_PATH = r"C:\tools\stockfish\stockfish.exe"

# 둔 수 + 상대 반박 수순 4플라이
MIN_LINE_PLIES = 5


class EngineError(RuntimeError):
    pass


class EngineNotFoundError(EngineError):
    pass


class InvalidPositionError(ValueError):
    pass


def find_stockfish() -> str:
    """STOCKFISH_PATH → 기본 설치 경로 → PATH 순서로 실행 파일을 찾는다."""
    configured = os.environ.get(ENV_VAR)
    if configured:
        # 지정한 경로가 틀렸는데 다른 엔진을 조용히 쓰면 원인을 찾기 어렵다.
        if found := shutil.which(configured):
            return found
        raise EngineNotFoundError(f"{ENV_VAR}가 가리키는 실행 파일이 없습니다: {configured}")
    for candidate in (DEFAULT_WINDOWS_PATH, "stockfish"):
        if found := shutil.which(candidate):
            return found
    raise EngineNotFoundError(
        f"Stockfish를 찾을 수 없습니다. {ENV_VAR} 환경변수에 경로를 지정하세요."
    )


def load_board(fen: str) -> chess.Board:
    """엔진에 넘겨도 안전한 국면인지 확인한다."""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise InvalidPositionError(f"FEN 형식 오류: {exc}") from exc
    if not board.is_valid():
        raise InvalidPositionError(f"성립할 수 없는 국면입니다: {fen}")
    return board


@dataclass(frozen=True)
class EngineConfig:
    depth: int = 14
    threads: int = 1
    hash_mb: int = 64
    response_timeout_s: float = 60.0


class StockfishEngine:
    """첫 분석 때 엔진을 띄운다. 엔진이 죽으면 다음 호출에서 새로 띄운다."""

    def __init__(
        self, path: str | None = None, config: EngineConfig | None = None
    ) -> None:
        self._path = path
        self._config = config if config is not None else EngineConfig()
        self._transport: asyncio.SubprocessTransport | None = None
        self._protocol: chess.engine.UciProtocol | None = None
        # python-chess는 새 명령이 오면 진행 중인 분석을 취소하므로 순서대로 실행한다.
        self._lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._protocol is not None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        async with self._lock:
            if self._protocol is not None:
                try:
                    async with asyncio.timeout(3):
                        await self._protocol.quit()
                except (TimeoutError, chess.engine.EngineError):
                    logger.warning("Stockfish가 정상 종료되지 않아 강제로 끝냅니다")
            self._discard()

    async def analyze_position(
        self,
        fen: str,
        multipv: int = 3,
        *,
        depth: int | None = None,
        time_limit: float | None = None,
        only: Sequence[UciMove] | None = None,
    ) -> PositionAnalysis:
        """둘 차례인 쪽 관점에서 상위 multipv개의 수순을 구한다. only를 주면 그 첫 수들만 견준다."""
        if multipv < 1:
            raise ValueError("multipv는 1 이상이어야 합니다")
        board = load_board(fen)
        roots = [chess.Move.from_uci(uci) for uci in only] if only is not None else None
        return await self._search(board, multipv, self._limit(depth, time_limit), roots)

    async def evaluate_move(
        self,
        fen: str,
        move_uci: str,
        *,
        multipv: int = 3,
        depth: int | None = None,
        time_limit: float | None = None,
    ) -> MoveEvaluation:
        """둔 수를 최선의 수와 비교한다.

        둔 뒤의 국면을 따로 분석하지 않고 같은 국면에서 그 수만 후보로 두어 검색한다.
        그래야 두 점수의 탐색 깊이와 관점이 같아 바로 뺄 수 있다.
        """
        board = load_board(fen)
        move = chess.Move.from_uci(move_uci)
        if move not in list(board.legal_moves):
            raise ValueError(f"불법 수입니다: {move_uci} ({fen})")
        limit = self._limit(depth, time_limit)
        before = await self._search(board, multipv, limit)
        played = next((line for line in before.lines if line.move == move_uci), None)
        if played is None:
            played = (await self._search(board, 1, limit, [move])).lines[0]
        played = await self._complete(board, played, limit)
        return MoveEvaluation(
            before=before,
            played=played,
            cp_loss=max(0, before.lines[0].score_cp - played.score_cp),
        )

    async def analyze_null_move(
        self,
        fen: str,
        *,
        depth: int | None = None,
        time_limit: float | None = None,
    ) -> PositionAnalysis | None:
        """둘 차례인 쪽이 한 수 쉰 국면을 상대 관점에서 분석한다.

        체크 상태에서는 한 수 쉬는 것이 불법이므로 None을 반환한다. 쉬고 나면 상대가
        둘 수 없는 국면도 마찬가지다.
        """
        board = load_board(fen)
        if board.is_check():
            return None
        board.push(chess.Move.null())
        if not any(board.legal_moves):
            return None
        # 엔진에 null move 기록이 전달되지 않도록 결과 국면만 넘긴다.
        passed = chess.Board(board.fen())
        limit = self._limit(depth, time_limit)
        analysis = await self._search(passed, 1, limit)
        line = await self._complete(passed, analysis.lines[0], limit)
        return analysis.model_copy(update={"lines": (line,)})

    async def _complete(
        self, board: chess.Board, line: EngineLine, limit: chess.engine.Limit
    ) -> EngineLine:
        """너무 짧거나 잡는 수에서 끊긴 수순을 이어서 분석한다.

        엔진의 수순은 가끔 교환 도중에 끝난다. 그대로 쓰면 바로 되잡는 기물을 잃은
        것으로 잘못 계산하게 된다. 점수는 원래 검색의 값을 유지한다.
        """
        end = board.copy()
        pv: list[str] = []
        pending = line.pv
        while True:
            quiet = True
            for uci in pending:
                move = chess.Move.from_uci(uci)
                quiet = not end.is_capture(move)
                end.push(move)
                pv.append(uci)
            if (quiet and len(pv) >= MIN_LINE_PLIES) or end.is_game_over():
                return line.model_copy(update={"pv": tuple(pv)})
            pending = (await self._search(end, 1, limit)).lines[0].pv

    def _limit(self, depth: int | None, time_limit: float | None) -> chess.engine.Limit:
        if depth is None and time_limit is None:
            depth = self._config.depth
        return chess.engine.Limit(depth=depth, time=time_limit)

    async def _search(
        self,
        board: chess.Board,
        multipv: int,
        limit: chess.engine.Limit,
        root_moves: Sequence[chess.Move] | None = None,
    ) -> PositionAnalysis:
        if not any(board.legal_moves):
            return PositionAnalysis(fen=board.fen(), depth=0, lines=())
        async with self._lock:
            try:
                async with asyncio.timeout(self._config.response_timeout_s):
                    protocol = await self._start()
                    search = asyncio.create_task(
                        protocol.analyse(
                            board,
                            limit,
                            multipv=multipv,
                            game=object(),  # 매번 새 게임으로 취급해 해시를 비운다
                            root_moves=root_moves,
                        )
                    )
                    try:
                        infos = await asyncio.shield(search)
                    except asyncio.CancelledError:
                        await self._halt(protocol, search)
                        raise
            except TimeoutError as exc:
                self._discard()
                raise EngineError("Stockfish 응답 시간 초과") from exc
            except (chess.engine.EngineError, OSError) as exc:
                self._discard()
                raise EngineError(f"Stockfish 오류: {exc}") from exc
        lines = tuple(
            _to_line(board, info) for info in infos if info.get("pv") and "score" in info
        )
        if not lines:
            raise EngineError("Stockfish가 수순을 반환하지 않았습니다")
        return PositionAnalysis(
            fen=board.fen(), depth=infos[0].get("depth", 0), lines=lines
        )

    async def _start(self) -> chess.engine.UciProtocol:
        if self._protocol is None:
            path = self._path if self._path is not None else find_stockfish()
            self._transport, self._protocol = await chess.engine.popen_uci(path)
            await self._protocol.configure(
                {"Threads": self._config.threads, "Hash": self._config.hash_mb}
            )
        return self._protocol

    async def _halt(self, protocol: chess.engine.UciProtocol, search: asyncio.Task[Any]) -> None:
        """그만둔 분석이 끝난 뒤에 다음 분석을 받게 한다.

        분석을 그냥 취소하면 python-chess가 아직 시작하지 않은 다음 명령에 지난 답을 넘겨 엔진이 멈춘다.
        """
        try:
            for _ in range(40):  # 아직 시작하지 않은 분석은 stop을 못 듣는다. 들을 때까지 다시 말한다
                if search.done():
                    break
                protocol.send_line("stop")
                await asyncio.wait({search}, timeout=0.05)
        finally:
            if not search.done():
                search.cancel()
                self._discard()
            elif not search.cancelled():
                search.exception()  # 아무도 보지 않을 오류라고 알린다

    def _discard(self) -> None:
        if self._transport is not None:
            self._transport.close()  # 프로세스가 살아 있으면 종료시킨다
        self._transport = None
        self._protocol = None


def _to_line(board: chess.Board, info: chess.engine.InfoDict) -> EngineLine:
    pv = info["pv"]
    score = info["score"].pov(board.turn)
    return EngineLine(
        move=pv[0].uci(),
        san=board.san(pv[0]),
        score_cp=score.score(mate_score=MATE_SCORE_CP),
        mate_in=score.mate(),
        pv=tuple(move.uci() for move in pv),
    )
