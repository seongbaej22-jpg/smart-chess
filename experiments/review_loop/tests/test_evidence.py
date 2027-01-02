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
from experiments.review_loop.words import acts, aim, can, given, hit_together, loses, role, sent, shut_in, worth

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


def test_a_loss_is_told_by_the_pieces_that_come_and_go() -> None:
    # 폰이 나이트를 잡고, 퀸이 되잡는다
    board = chess.Board("4k3/8/8/8/4p3/5N2/8/3QK3 b - - 0 1")
    got = haul(board, ["e4f3", "d1f3", "e8d7"], chess.BLACK)
    assert got is not None and got.settled
    assert loses(board, got) == "f3 나이트를 잃고 폰만 얻어요"
    free = chess.Board("4k3/8/8/8/4p3/5N2/8/4K3 b - - 0 1")
    got = haul(free, ["e4f3", "e1f2"], chess.BLACK)
    assert got is not None and loses(free, got) == "f3 나이트를 잃어요"


def test_even_trades_are_not_told_as_losses() -> None:
    # 비숍이 나이트를 잡고 폰이 되잡은 뒤, 나이트가 폰을 거저 얻는다
    board = chess.Board("4k3/8/4p3/3p1n2/8/2N5/2B5/4K3 w - - 0 1")
    got = haul(board, ["c2f5", "e6f5", "c3d5", "e8d7"], chess.WHITE)
    assert got is not None and (got.target, got.swapped) == (chess.D5, ((chess.KNIGHT, chess.BISHOP),))
    assert loses(board, got) == "나이트와 비숍을 맞바꾸고 d5 폰을 잃어요"


def test_two_catchers_are_not_told_as_one() -> None:
    # 룩이 나이트를 잡고, 그 룩을 잡은 폰을 퀸이 잡는다
    board = chess.Board("6k1/8/8/5p2/8/5Rn1/8/3Q2K1 w - - 0 1")
    got = haul(board, ["f3g3", "f5f4", "g3g4", "g8h8"], chess.WHITE)
    assert got is not None and got.alone
    board = chess.Board("6k1/8/8/5p2/6n1/5N2/8/3Q2K1 w - - 0 1")
    got = haul(board, ["f3h2", "g4h2", "d1d5", "g8h8", "d5f5", "h2f1", "g1f1", "h8g8"], chess.WHITE)
    assert got is not None and not got.alone


def test_a_piece_is_given_only_a_job_the_board_shows() -> None:
    assert role(chess.Board("4k3/8/8/8/8/5N2/8/6K1 w - - 0 1"), chess.F3) == "이 나이트는 중앙의 d4와 e5를 지키고 있어요"
    pinned_to_guarding = chess.Board("r3k3/8/8/8/B7/1P6/8/7K w - - 0 1")
    assert role(pinned_to_guarding, chess.B3) == "이 폰은 a4 비숍을 혼자 지키고 있어요"
    assert role(chess.Board("2r1k3/8/8/5B2/8/8/8/7K w - - 0 1"), chess.F5) == "이 비숍은 c8 룩을 겨누고 있어요"
    assert role(chess.Board("4k3/8/8/8/8/8/8/N6K w - - 0 1"), chess.A1) is None  # 할 말이 없으면 지어내지 않는다
    assert role(chess.Board("4k3/8/8/8/8/8/8/Q6K w - - 0 1"), chess.A1) is None


def test_moves_read_as_conditions_and_actions() -> None:
    board = chess.Board("4r1k1/8/8/8/4N3/8/8/4K2R b K - 0 1")
    assert (given(board, "e8e4"), given(board, "e8d8")) == ("e8 룩으로 e4 나이트를 잡으면", "e8 룩을 d8로 보내면")
    board.turn = chess.WHITE
    assert (acts(board, "e1g1"), given(board, "e1g1"), acts(board, "e4f6")) == ("캐슬링해요", "캐슬링하면", "e4 나이트를 f6으로 보내요")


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
    assert review.mistake is not None and "d6 폰에게 e5 나이트를 잃어요" in review.mistake.text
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


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없습니다")
async def test_a_piece_that_can_still_be_taken_is_not_called_safe(tmp_path: Path) -> None:
    """퀸이 노리던 나이트를 폰으로 지킨 판. 상대가 잡을 수는 있으므로 잡으면 어떻게 되는지까지 말한다."""
    fen = "r3kb1r/pbq1n1pp/1p2pp2/3p3n/3P1P2/2PB1NPP/PP2Q2K/RNB2R2 w kq - 0 15"
    parts = {Slot.IDEA: "pass", Slot.BEST: "engine", Slot.MISTAKE: "replay", Slot.ANSWER: "classify", Slot.GAIN: "kept_with_role"}
    async with RememberingEngine(tmp_path / "asked.sqlite", ENGINE) as engine:
        review = await write(Structure(parts=parts), Mistake(id="t", fen=fen, theirs="f3e1", mine="b7c8"), engine)
    assert review.best == "g7g6" and review.gain is not None
    assert review.gain.text == "그래서 나는 h5 나이트를 그냥 잃지 않아요. 상대가 잡으면 퀸을 내주게 돼요."
    assert review.gain.line == ("g7g6", "e2h5", "g6h5")  # 말한 것을 수순으로도 보여 준다


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없음")
@pytest.mark.asyncio
@pytest.mark.parametrize(("fen", "theirs", "mine", "expected"), [
    # 잡힌 비숍을 되잡지 않고 폰을 밀었다
    ("6k1/5ppp/8/3n4/8/2B5/1P3PPP/6K1 b - - 0 1", "d5c3", "h2h3", "방금 잡힌 비숍을 되찾지 못해요"),
    # 비숍으로 나이트를 잡았지만 룩이 되잡는다. h6이면 나이트를 거저 얻는다
    ("4br1k/4r2p/p1p1p3/1p1p1pRN/3P1P2/PPP4R/6PP/6K1 w - - 6 30", "h3f3", "e8h5", "맞바꾸기만"),
])  # fmt: skip
async def test_a_bad_capture_is_told_as_it_is(fen: str, theirs: str, mine: str, expected: str, tmp_path: Path) -> None:
    parts = {Slot.IDEA: "pass_far", Slot.BEST: "engine", Slot.MISTAKE: "replay_any", Slot.ANSWER: "classify_or_avoid", Slot.GAIN: "kept_with_role"}
    async with RememberingEngine(tmp_path / "e.sqlite") as engine:
        review = await write(Structure(parts=parts, params={"mistake.missed": 3}), Mistake(id="t", fen=fen, theirs=theirs, mine=mine), engine)
    assert review.mistake is not None and expected in review.mistake.text


@pytest.mark.skipif(ENGINE is None, reason="Stockfish가 없음")
@pytest.mark.asyncio
async def test_the_obvious_questions_are_answered(tmp_path: Path) -> None:
    """사용자가 물은 세 가지: 왜 룩으로 잡아야 하나, 되잡으면 안 되나, 둘이 걸린 것을 뭐라고 하나."""
    parts = {Slot.IDEA: "pass_told", Slot.BEST: "engine", Slot.MISTAKE: "replay_why", Slot.ANSWER: "classify_or_avoid", Slot.GAIN: "kept_both"}
    async with RememberingEngine(tmp_path / "e.sqlite") as engine:

        async def texts(fen: str, theirs: str, mine: str) -> tuple[str, str, str]:
            r = await write(Structure(parts=parts), Mistake(id="t", fen=fen, theirs=theirs, mine=mine), engine)
            return r.idea.text if r.idea else "", r.mistake.text if r.mistake else "", r.gain.text if r.gain else ""

        both = await texts("r1bq1rk1/1p1n1pp1/p3pn1p/4N3/3PN3/6P1/PP1Q1PBP/R3R1K1 b - - 0 14", "f6e4", "g2e4")
        assert "d4 폰으로 되잡으면 d2 퀸을 잃어요" in both[1]
        assert "d2 퀸도 e5 나이트도 잃지 않아요" in both[2] and "e4 룩으로 되잡아요" in both[2]
        traded = await texts("r4rk1/pp2ppbp/4Bnp1/2q5/8/2N5/PPP2PPP/R1BQR1K1 b - - 0 14", "f7e6", "c3e4")
        assert traded[0] == "상대는 f7 폰으로 e6 비숍을 잡았어요."
        assert "e1 룩으로 되잡으면 메이트를 당해요" in traded[1]


def test_double_attacks_and_forks_are_named() -> None:
    board = chess.Board("6k1/6p1/2p1p1p1/R4p2/1Pqrp3/2P3PP/2Q2P2/6K1 w - - 0 28")
    line = ["a5c5", "d4d1", "c2d1", "c4c5", "b4c5"]
    got = haul(board, line, chess.WHITE)
    assert got is not None and hit_together(board, line[0], got) == "c4 퀸과 d4 룩이 이중 공격을 받아"
    board = chess.Board("7k/8/2q1r3/8/8/1N6/8/4K3 w - - 0 1")
    got = haul(board, ["b3d4", "h8h7", "d4c6", "e6c6"], chess.WHITE)
    assert got is not None and hit_together(board, "b3d4", got) == "c6 퀸과 e6 룩이 포크에 걸려"


def test_a_piece_losing_its_way_out_is_named() -> None:
    board = chess.Board("r4r1k/pb1nbppB/1pq1p2p/2pp4/3P1B2/1PP1P2P/P1QN1PP1/R4RK1 b - - 0 15")
    assert (chess.H7, "h7 비숍의 퇴로를 끊고") in shut_in(board, "f7f5")
    assert chess.H7 not in dict(shut_in(board, "a7a6"))
