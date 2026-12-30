from __future__ import annotations

import asyncio
from pathlib import Path

import chess
import pytest

from app.analyzer import stockfish_engine
from app.analyzer.stockfish_engine import (
    ENV_VAR,
    EngineError,
    EngineNotFoundError,
    StockfishEngine,
    find_stockfish,
)

CHECKMATED = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


def test_environment_variable_has_priority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = tmp_path / "my_engine.exe"
    fake.touch(mode=0o755)
    monkeypatch.setenv(ENV_VAR, str(fake))
    assert Path(find_stockfish()) == fake


def test_wrong_environment_variable_is_not_silently_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "없음.exe"))
    with pytest.raises(EngineNotFoundError, match="없음"):
        find_stockfish()


def test_missing_engine_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.setattr(stockfish_engine, "DEFAULT_WINDOWS_PATH", str(tmp_path / "x"))
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(EngineNotFoundError, match=ENV_VAR):
        find_stockfish()


async def test_search_results_and_lifecycle() -> None:
    async with StockfishEngine() as engine:
        assert not engine.running
        analysis = await engine.analyze_position(chess.STARTING_FEN, multipv=3, depth=8)
        assert engine.running
        assert (analysis.depth, len(analysis.lines)) == (8, 3)
        assert analysis.classic_eval_breakdown is None
        scores = [line.score_cp for line in analysis.lines]
        assert scores == sorted(scores, reverse=True)

        # 순위에 없는 수도 같은 기준으로 평가된다.
        evaluation = await engine.evaluate_move(chess.STARTING_FEN, "g2g4", depth=8)
        assert evaluation.played.move == "g2g4"
        assert evaluation.cp_loss > 0

        timed = await engine.analyze_position(chess.STARTING_FEN, time_limit=0.05)
        assert timed.lines
        assert (await engine.analyze_position(CHECKMATED)).lines == ()
        with pytest.raises(ValueError, match="불법 수"):
            await engine.evaluate_move(chess.STARTING_FEN, "e2e5")
    assert not engine.running


async def test_engine_survives_cancellation_and_concurrent_calls() -> None:
    async with StockfishEngine() as engine:
        await engine.analyze_position(chess.STARTING_FEN, depth=1)
        endless = asyncio.create_task(
            engine.analyze_position(chess.STARTING_FEN, time_limit=30)
        )
        await asyncio.sleep(0.1)
        endless.cancel()
        with pytest.raises(asyncio.CancelledError):
            await endless
        async with asyncio.timeout(10):
            results = await asyncio.gather(
                *(engine.analyze_position(chess.STARTING_FEN, depth=6) for _ in range(3))
            )
        assert results[0] == results[1] == results[2]


async def test_crashed_engine_is_restarted_on_next_call() -> None:
    async with StockfishEngine() as engine:
        await engine.analyze_position(chess.STARTING_FEN, depth=1)
        assert engine._transport is not None
        search = asyncio.create_task(
            engine.analyze_position(chess.STARTING_FEN, time_limit=30)
        )
        await asyncio.sleep(0.1)
        engine._transport.kill()
        with pytest.raises(EngineError):
            await asyncio.wait_for(search, 10)
        assert (await engine.analyze_position(chess.STARTING_FEN, depth=1)).lines
