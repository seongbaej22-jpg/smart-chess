"""수순에서 누가 무엇을 얻는지 읽는 법과, 그것을 말로 옮기는 법."""

from __future__ import annotations

import shutil
import os
from pathlib import Path

import chess
import pytest

from evals_cause.review.contract import Mistake
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.evidence import Prize, haul
from experiments.review_loop.parts import Slot
from experiments.review_loop.structure import EXISTING, Structure, write
from experiments.review_loop.words import aim, can, sent, worth

ENGINE = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or shutil.which("stockfish", path="/usr/games")


def test_a_free_piece_is_what_was_won() -> None:
    board = chess.Board("4k3/8/8/3n4/8/8/3R4/4K3 w - - 0 1")
    got = haul(board, ["d2d5", "e8e7"], chess.WHITE)
    assert got is not None and got.prize is Prize.MATERIAL
    assert (got.target, got.taken, got.at, got.hunter) == (chess.D5, chess.KNIGHT, 1, chess.D2)
    assert worth(got) == "나이트"


def test_an_even_trade_wins_nothing() -> None:
    board = chess.Board("4k3/8/2p5/3n4/8/2N5/8/4K3 w - - 0 1")
    got = haul(board, ["c3d5", "c6d5", "e1d2", "e8d7"], chess.WHITE)
    assert got is None or got.prize is Prize.FACTOR


def test_the_target_is_what_stays_won_not_the_piece_that_was_traded() -> None:
    # 나이트를 맞바꾸고 나서 남는 것은 a7 폰이다
    board = chess.Board("4k3/p7/2p5/3n4/8/2N5/8/R3K3 w - - 0 1")
    got = haul(board, ["c3d5", "c6d5", "a1a7", "e8d8"], chess.WHITE)
    assert got is not None and (got.target, got.taken, got.amount, got.at) == (chess.A7, chess.PAWN, 100, 3)


def test_taking_back_is_not_a_gain() -> None:
    before = 0  # 상대가 방금 나이트를 잡기 전에는 기물이 같았다
    board = chess.Board("4k3/8/8/8/8/3b4/2P5/4K3 w - - 0 1")
    assert haul(board, ["c2d3", "e8e7"], chess.WHITE, since=before) is not None  # 폰 하나가 앞선 만큼은 이득이다
    even = chess.Board("4k3/p7/8/8/8/3b4/2P5/4K3 w - - 0 1")
    got = haul(even, ["c2d3", "e8e7"], chess.WHITE, since=0)
    assert got is None or got.prize is Prize.FACTOR


def test_staying_ahead_counts_even_when_the_board_never_calms_down() -> None:
    # b 파일의 두 룩이 서로 걸려 있어 끝까지 조용해지지 않는다
    board = chess.Board("3qk3/1r6/8/8/3N4/8/8/1R2K3 b - - 0 1")
    got = haul(board, ["d8d4", "e1e2"], chess.BLACK)
    assert got is not None and (got.prize, got.target) == (Prize.MATERIAL, chess.D4)
    assert haul(board, ["d8d4"], chess.BLACK) is None  # 다음 수에 룩을 잃으므로 아직 얻었다고 하지 않는다


def test_mate_names_the_king() -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w Q - 0 1")
    got = haul(board, ["a1a8"], chess.WHITE)
    assert got is not None and (got.prize, got.target) == (Prize.MATE, chess.G8)
    assert aim(board, got, "상대") == "상대 g8 킹을 메이트하려고"


def test_sentences_name_the_piece_and_its_square() -> None:
    board = chess.Board("4r1k1/8/8/8/4N3/8/8/4K3 b - - 0 1")
    assert sent(board, "e8e4") == "e8 룩으로 e4 나이트를 잡아"
    assert sent(board, "e8d8") == "e8 룩을 d8로 보내"
    assert (can("킹을 압박하려고"), can("약점으로 만들려고"), can("한 쌍을 얻으려고")) == (
        "킹을 압박할 수 있어요", "약점으로 만들 수 있어요", "한 쌍을 얻을 수 있어요",
    )  # fmt: skip


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없습니다")
async def test_one_story_runs_through_the_four_cells(tmp_path: Path) -> None:
    """나이트가 h6으로 나와 g5 나이트가 퀸에게 걸렸는데 그대로 둔 판."""
    fen = "r1bqk1nr/pppp1ppp/2n5/2b1p1N1/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq - 5 4"
    mistake = Mistake(id="t", fen=fen, theirs="g8h6", mine="b1c3")
    parts = {Slot.IDEA: "pass", Slot.BEST: "engine", Slot.MISTAKE: "replay", Slot.ANSWER: "classify", Slot.GAIN: "line_or_kept"}
    async with RememberingEngine(tmp_path / "asked.sqlite", ENGINE) as engine:
        review = await write(Structure(parts=parts), mistake, engine)
        asked = engine.calls
        again = await write(Structure(parts=parts), mistake, engine)
    assert review == again and engine.calls == 2 * asked
    assert review.best == "g5f3"
    for cell in (review.idea, review.mistake, review.answer, review.gain):
        assert cell is not None and "g5 나이트" in cell.text
    assert review.idea is not None and review.idea.line == ("d8g5",)
    board = chess.Board(fen)
    board.push_uci("g8h6")
    for uci in (review.answer.line if review.answer else ()):
        board.push_uci(uci)  # 보여 줄 수순은 상대 수 뒤에서 그대로 둘 수 있어야 한다


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없습니다")
async def test_the_existing_structure_never_recommends_the_mistake(tmp_path: Path) -> None:
    fen = "r1bqk1nr/pppp1ppp/2n5/2b1p1N1/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq - 5 4"
    async with RememberingEngine(tmp_path / "asked.sqlite", ENGINE) as engine:
        review = await write(EXISTING, Mistake(id="t", fen=fen, theirs="g8h6", mine="g5f3"), engine)
    assert review.best is not None and review.best != "g5f3"


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없습니다")
async def test_a_mistake_of_my_own_making_invents_no_plan(tmp_path: Path) -> None:
    """상대는 노리는 것이 없었는데 내가 나이트를 폰에게 잡히는 칸으로 옮긴 판."""
    fen = "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1"
    parts = {Slot.IDEA: "pass", Slot.BEST: "responding", Slot.MISTAKE: "replay_any", Slot.ANSWER: "classify_or_avoid",
             Slot.GAIN: "line_kept_or_avoid"}  # fmt: skip
    async with RememberingEngine(tmp_path / "asked.sqlite", ENGINE) as engine:
        review = await write(Structure(parts=parts), Mistake(id="t", fen=fen, theirs="d7d6", mine="f3e5"), engine)
    assert review.idea is None
    assert review.mistake is not None and "e5 나이트를 잡아" in review.mistake.text
    assert review.gain is not None and "f3 나이트를 잃지 않아요" in review.gain.text
    assert review.best != "f3e5"


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없습니다")
def test_the_sealed_writer_leaves_no_trace_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments.review_loop import bench

    monkeypatch.setattr(bench, "STORE", tmp_path / "must_not_exist.sqlite")
    monkeypatch.setattr(bench, "_engine", None)
    fen = "r1bqk1nr/pppp1ppp/2n5/2b1p1N1/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq - 5 4"
    config = {"parts": {str(slot): name for slot, name in zip(Slot, ("pass", "engine", "replay", "classify", "line"), strict=True)}}
    review = bench.write_one(Mistake(id="t", fen=fen, theirs="g8h6", mine="b1c3"), config)
    assert review.idea is not None and "g5 나이트" in review.idea.text
    assert list(tmp_path.iterdir()) == []
