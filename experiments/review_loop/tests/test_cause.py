"""바꿔 보는 법이 하나만 바꾸는지, 잰 까닭이 말과 같은 것을 가리키는지. 판은 모두 이 시험을 위해 손으로 놓았다."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import chess
import pytest

from experiments.review_loop.cause.change import put_on, skip_turn, things
from experiments.review_loop.cause.say import say, speaks
from experiments.review_loop.cause.weigh import Cause, Weighed, odds, weigh
from experiments.review_loop.cause.write import told
from experiments.review_loop.engine import RememberingEngine

W, B = chess.WHITE, chess.BLACK
KNIGHT_UP = "r1bqkb1r/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1"  # 백이 나이트 하나 앞선다
LOCKED_IN = "rn3rk1/pbppqppp/1p2p3/8/3PN3/3B1N2/PPP2PPP/R2QK2R w KQ - 0 1"
LEVEL = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

needs_engine = pytest.mark.skipif(not (os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")), reason="Stockfish 필요")


@pytest.mark.parametrize("fen", [KNIGHT_UP, LOCKED_IN])
def test_change_keeps_everything_else(fen: str) -> None:
    board = chess.Board(fen)
    found = things(board, W)
    assert found
    for thing in found:
        for put in thing.puts:
            view = put_on(board, put)
            assert view is not None
            touched = {s for s, _ in put}
            assert all(view.piece_at(s) == board.piece_at(s) for s in chess.SQUARES if s not in touched)
            if thing.kind != "material" and thing.kind != "file":
                assert {k: len(view.pieces(k, c)) for k in chess.PIECE_TYPES for c in chess.COLORS} == {
                    k: len(board.pieces(k, c)) for k in chess.PIECE_TYPES for c in chess.COLORS
                }


def test_material_is_evened_out() -> None:
    board = chess.Board(KNIGHT_UP)
    material = next(t for t in things(board, W) if t.kind == "material")
    for put in material.puts:
        view = put_on(board, put)
        assert view is not None and len(view.pieces(chess.KNIGHT, W)) == len(view.pieces(chess.KNIGHT, B))


def test_level_material_is_no_cause() -> None:
    assert all(t.kind != "material" for t in things(chess.Board(LEVEL), W))


def test_skip_turn_gives_the_worse_side_a_move() -> None:
    board = chess.Board(LEVEL)
    view = skip_turn(board, W, None)
    assert view is not None and view.turn == B
    again = skip_turn(board, B, chess.Move.from_uci("e2e4"))
    assert again is not None and again.turn == W and again.piece_at(chess.E4) is not None


def test_odds() -> None:
    assert odds(0) == 0 and 0 < odds(100) < odds(300) < 1 and odds(-100) == pytest.approx(-odds(100))


def _weighed(fen: str, kind: str, square: str, good: bool, together: float = 0.9) -> Weighed:
    board = chess.Board(fen)
    thing = next(t for t in things(board, good) if t.kind == kind and chess.parse_square(square) in t.squares)
    cause = Cause(thing, together, 200, together, thing.puts[0])
    return Weighed(board, good, 200, (cause,), together, ())


def test_says_the_term_that_holds() -> None:
    w = _weighed("4k3/pp4pp/4p3/4N3/3P4/8/PP3PPP/4K3 w - - 0 1", "piece", "e5", W)
    said = say(w)
    assert "백의 e5 나이트" in said.text and "전초기지" in said.text
    assert said.reasons == ({"kind": "piece", "squares": ["e5"]},)


def test_says_what_is_left_over() -> None:
    text = say(_weighed("4k3/pp4pp/4p3/4N3/3P4/8/PP3PPP/4K3 w - - 0 1", "piece", "e5", W, together=0.3)).text
    assert "짚지 못했어요" in text and "3분의 1" in text


def test_admits_when_there_is_no_word() -> None:
    w = _weighed("4k3/8/8/8/8/8/4P3/R3K3 w - - 0 1", "piece", "a1", W)
    if not speaks(w, w.causes[0]):
        assert "말로 풀지 못했어요" in say(w).text


def test_nothing_found_is_not_made_up() -> None:
    assert say(Weighed(chess.Board(LEVEL), W, 80, (), 0.0, ())).reasons == ()


@needs_engine
async def test_finds_the_extra_knight(tmp_path: Path) -> None:
    async with RememberingEngine(tmp_path / "m.sqlite") as engine:
        board = chess.Board(KNIGHT_UP)
        said = await told(engine, board)
        assert said.reasons[0]["kind"] == "material"
        assert "백이 좋아요" in said.text and "나이트 하나를 더 가졌어요" in said.text
        for reason in said.reasons:
            squares = reason["squares"]
            assert isinstance(squares, list) and all(s in said.text for s in squares)
        assert await weigh(engine, chess.Board(LEVEL)) is None


@needs_engine
async def test_level_board_is_called_level(tmp_path: Path) -> None:
    async with RememberingEngine(tmp_path / "m.sqlite") as engine:
        assert (await told(engine, chess.Board(LEVEL))).reasons == ()
