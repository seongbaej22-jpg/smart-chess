"""용어 사전: 맞는 판에서는 붙고, 비슷하지만 아닌 판에서는 붙지 않는지."""

from __future__ import annotations

import chess
import pytest

from app.analyzer.stockfish_engine import (
    EngineNotFoundError,
    StockfishEngine,
    find_stockfish,
)
from experiments.review_loop.lexicon.find import (
    PLAIN,
    SHELVES,
    holds,
    look_up,
    words_for,
)
from experiments.review_loop.lexicon.line import Line
from experiments.review_loop.lexicon.openings import Game, book
from experiments.review_loop.lexicon.score import measure
from experiments.review_loop.lexicon.word import Step


def test_every_word_has_its_own_meaning_and_name() -> None:
    for shelf in SHELVES:
        for key, w in shelf.items():
            assert w.key == key and w.name and w.en and len(w.means) >= 8, key
            assert w in look_up(w.name) and w in look_up(w.en), key


def test_plain_words_exist() -> None:
    assert PLAIN <= {key for shelf in SHELVES for key in shelf}


def test_names_and_synonyms() -> None:
    assert {w.key for w in look_up("전치")} == {"transposition"}
    assert look_up("back rank mate")[0].key == "back_rank_mate"
    assert look_up("없는 말") == ()


@pytest.mark.parametrize(
    ("call", "yes", "no"),
    [
        ("오포지션", "8/8/4k3/8/4K3/4P3/8/8 b - - 0 1", "8/8/4k3/8/3K4/4P3/8/8 b - - 0 1"),
        ("오포지션", "8/8/4k3/8/4K3/4P3/8/8 b - - 0 1", "8/8/4k3/8/4K3/4P3/8/6R1 b - - 0 1"),
        ("루세나 포지션", "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1", "3k4/8/1K6/1P6/8/8/r7/2R5 w - - 0 1"),
        ("스머더드 메이트", "6rk/5Npp/8/8/8/8/8/6K1 b - - 0 1", "5r1k/5Npp/8/8/8/8/8/6K1 b - - 0 1"),
        ("백랭크 메이트", "R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1", "R5k1/5pp1/7p/8/8/8/8/6K1 b - - 0 1"),
    ],
)
def test_board_words(call: str, yes: str, no: str) -> None:
    assert holds(call, chess.Board(yes))
    assert holds(call, chess.Board(no)) == []


@pytest.mark.parametrize(
    ("call", "fen", "moves", "expected"),
    [
        ("스큐어", "6k1/8/8/8/3k4/8/8/K2B3q w - - 0 1", None, None),
        ("스큐어", "4q3/8/8/4k3/8/8/8/K5R1 w - - 0 1", "g1e1 e5d6 e1e8", True),
        ("스큐어", "4q3/8/3k4/8/8/8/8/K5R1 w - - 0 1", "g1e1 e8e1", False),  # 모양은 비슷해도 룩만 잃는다
        ("포크", "4k3/8/8/1N6/8/8/8/r3K3 w - - 0 1", None, None),
        ("포크", "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", "b5c7 e8d7 c7a8", True),
        ("더블 체크", "4k3/8/8/8/4N3/8/8/K3R3 w - - 0 1", "e4f6 e8d8", True),
        ("더블 체크", "4k3/8/8/8/4N3/8/8/K3R3 w - - 0 1", "e4c5 e8d8", False),
    ],
)
def test_line_words_need_the_gain(call: str, fen: str, moves: str | None, expected: bool | None) -> None:
    if moves is None:
        assert holds(call, Step(chess.Board(fen), chess.Move.null())) is None
        return
    assert bool(holds(call, Line.of(chess.Board(fen), moves.split()))) is expected


def test_illegal_move_is_only_called_illegal() -> None:
    found = words_for(Step(chess.Board(), chess.Move.from_uci("e2e5")))
    assert [w.key for w, _ in found] == ["illegal_move"]


def test_openings_are_found_by_position() -> None:
    usual, other = Game.of("d4 Nf6 c4 e6 Nf3 d5 Nc3"), Game.of("Nf3 d5 c4 e6 d4 Nf6 Nc3")
    assert usual.name == other.name and usual.name is not None
    assert holds("전치", other) and not holds("전치", usual)
    assert holds("퀸스 갬빗", other) and not holds("잉글리시 오프닝", other)
    assert holds("북 무브", usual)
    assert Game.of("e4 e5 Ke2 Ke7 Ke1").left is not None


def test_reversed_opening_and_table() -> None:
    assert holds("색 반전", Game.of("c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5"))
    assert len(book().named) > 3500


async def test_words_from_scores() -> None:
    try:
        find_stockfish()
    except EngineNotFoundError:
        pytest.skip("Stockfish가 없습니다")
    async with StockfishEngine() as engine:
        squeezed = await measure(engine, chess.Board("8/8/8/3pK3/2kP4/8/8/8 b - - 0 1"), depth=16)
        assert holds("추크츠방", squeezed) and holds("상호 추크츠방", squeezed)
        start = await measure(engine, chess.Board(), depth=12)
        assert holds("선공 우위", start) and not holds("위닝 포지션", start)
        hung = await measure(engine, chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"), "d1g4", depth=12)
        assert holds("보테즈 갬빗", hung) == [] or hung.replies[0].move == "d7d5"
        lost = await measure(engine, chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"), "d1h5", depth=12)
        assert holds("블런더", lost) or holds("실수", lost) or holds("부정확한 수", lost)
        queen = await measure(engine, chess.Board("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5Q2/PPPP1PPP/RNB1KBNR w KQkq - 2 3"), "f3f6", depth=12)
        assert holds("블런더", queen) and holds("보테즈 갬빗", queen) and not holds("최선의 수", queen)
