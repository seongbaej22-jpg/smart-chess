"""바꿔 보는 법이 하나만 바꾸는지, 잰 까닭이 말과 같은 것을 가리키는지. 판은 모두 이 시험을 위해 손으로 놓았다."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import chess
import pytest

from experiments.review_loop.ask.terms import TERMS, holds
from experiments.review_loop.cause.argue import argue, breaks, only
from experiments.review_loop.cause.born import _related, born, plainly, turned
from experiments.review_loop.cause.brief import brief
from experiments.review_loop.cause.change import put_on, skip_turn, slow, things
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


QUEEN_OUT = "r1bq1rk1/1p3pp1/pbn2n1p/3pp3/1P6/P1NBP2N/2P2PPP/R1BQ1RK1 w - - 0 12"


def _piece_cause(board: chess.Board, square: str, to: str) -> Cause:
    at, goal = chess.parse_square(square), chess.parse_square(to)
    thing = next(t for t in things(board, B) if t.kind == "piece" and t.squares == (at,))
    return Cause(thing, 0.5, 100, to=((at, None), (goal, board.piece_at(at))))


def test_guard_is_only_said_of_the_other_side() -> None:
    """제 기물이 제 기물이 갈 칸을 '지켜 줄 수 있었다'고 하지 않는다."""
    board = chess.Board(QUEEN_OUT)
    cause = _piece_cause(board, "f6", "e8")
    there = put_on(board, cause.to)
    here = turned(board, B)
    assert there is not None and here is not None
    assert _related(here, there, cause, ["d8c7"], True) is None
    assert _related(board, there, cause, ["d1h5", "f6h5"]) == ""


def test_pieces_not_on_the_board_are_not_named_by_square() -> None:
    board = chess.Board(QUEEN_OUT)
    assert plainly(board, "백은 d1 퀸을 h5로 보내요. 흑이 h5 퀸을 잡아요") == "백은 d1 퀸을 h5로 보내요. 흑이 그 퀸을 잡아요"


@needs_engine
async def test_tells_what_follows_from_the_cause(tmp_path: Path) -> None:
    """f6 나이트가 막는 수를 말하고, 그 수순을 판에서 둘 수 있어야 한다."""
    board = chess.Board(QUEEN_OUT)
    async with RememberingEngine(tmp_path / "e.sqlite") as engine:
        w = await weigh(engine, board, None, speaks)
        assert w is not None
        _, found = await born(engine, w, _piece_cause(board, "f6", "e7"))
    assert found is not None
    view = found.board.copy()
    for uci in found.line:
        view.push(view.parse_uci(uci))


def test_development_is_only_evened_out() -> None:
    """못 나온 기물을 모두 옮기지 않는다. 그러면 여러 수를 거저 주는 셈이다."""
    board = chess.Board("rnbqkb1r/ppp2ppp/4pn2/3p4/3P1B2/2N1PN2/PPP2PPP/R2QKB1R b KQkq - 0 5")
    late = slow(board, chess.BLACK)
    behind = len(late) - len(slow(board, chess.WHITE))
    thing = next(t for t in things(board, chess.WHITE) if t.kind == "develop")
    assert behind < len(late)
    for put in thing.puts:
        then = put_on(board, put)
        assert then is not None and len(late) - len(slow(then, chess.BLACK)) <= behind


def test_each_story_about_a_weak_pawn_is_broken_alone() -> None:
    board = chess.Board("2rq1rk1/pp3ppp/1b2bn2/3pn3/3N3P/1BN1BP2/PPPQ2P1/1K1R3R b - - 2 14")
    views = breaks(board, chess.D5)
    isolated = TERMS["isolated"]
    assert views["shape"] and all(v.piece_at(chess.D5) == board.piece_at(chess.D5) and not holds(isolated, v, chess.D5, chess.BLACK) for v in views["shape"])
    for view in views["place"]:
        (pawn,) = [s for s in view.pieces(chess.PAWN, chess.BLACK) if s not in board.pieces(chess.PAWN, chess.BLACK)]
        assert view.piece_at(chess.D5) is None and holds(isolated, view, pawn, chess.BLACK)
    assert all(view.pieces(chess.PAWN, chess.BLACK) == board.pieces(chess.PAWN, chess.BLACK) for view in views["attack"])


def test_a_sound_pawn_has_nothing_to_break() -> None:
    assert breaks(chess.Board(), chess.D2) == {}


@needs_engine
@pytest.mark.asyncio
async def test_argument_says_what_waiting_costs(tmp_path: Path) -> None:
    """흑이 쉬면 백이 나이트를 잡는 판."""
    board = chess.Board("r1bqkb1r/2pp1ppp/2n2n2/4P3/8/5N2/PPPP1PPP/RNBQKB1R b KQkq - 0 5")
    async with RememberingEngine(tmp_path / "s.sqlite") as engine:
        found = await argue(engine, board, depth=10)
    assert found is not None and found.good == "white" and found.must_answer and found.wins > 0
    assert found.sources and any(s in t.squares for t in found.sources[:3] for s in ("e5", "f6"))


@needs_engine
@pytest.mark.asyncio
async def test_the_only_good_move_and_what_carries_it(tmp_path: Path) -> None:
    """Qh4+가 h1 룩까지 얻는 판. 그 수를 통하게 하는 것에 갇힌 백 킹이 들어 있어야 한다."""
    board = chess.Board("rnbqk2r/ppp2ppp/4p3/3p4/2PPn3/P1PQ1P2/4P1PP/R1B1KBNR b KQkq - 0 7")
    async with RememberingEngine(tmp_path / "s.sqlite") as engine:
        found = await only(engine, board, chess.BLACK, depth=10)
        calm = await only(engine, chess.Board(), chess.WHITE, depth=8)
    assert calm is None
    assert found is not None and found.move == "d8h4" and found.wins > 0
    assert any("e1" in t.squares for t in found.sources)


@needs_engine
@pytest.mark.asyncio
async def test_brief_only_names_what_is_on_the_board(tmp_path: Path) -> None:
    board = chess.Board("2r2rk1/pp1q1ppp/4bn2/3p4/3Q4/1PN1PB2/P4PPP/2RR2K1 w - - 3 18")
    async with RememberingEngine(tmp_path / "s.sqlite") as engine:
        text = await brief(engine, board)
    assert "d5 폰이 약한 까닭 가르기" in text
    kinds = {"킹": chess.KING, "퀸": chess.QUEEN, "룩": chess.ROOK, "비숍": chess.BISHOP, "나이트": chess.KNIGHT, "폰": chess.PAWN}
    for side, square, name in re.findall(r"(백|흑) ([a-h][1-8]) (킹|퀸|룩|비숍|나이트|폰)", text):
        assert board.piece_at(chess.parse_square(square)) == chess.Piece(kinds[name], side == "백")
