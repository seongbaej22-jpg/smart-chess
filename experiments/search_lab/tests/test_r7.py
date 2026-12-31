"""R7이 원인을 알아보는 규칙. 문제은행과 무관하게 손으로 만든 판에서 확인한다."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import chess
import pytest

from experiments.search_lab.harness.schema import EngineLine
from experiments.search_lab.strategies import r7_evolved as r7
from experiments.search_lab.strategies.common import Scene, follow
from experiments.search_lab.strategies.translate import Candidate

OPEN_FILE = "2k5/pp3ppp/8/8/8/8/PP3PPP/3R2K1 w - - 0 1"  # 백 룩이 d줄을 혼자 차지했다
SHARED_FILE = "2kr4/pp3ppp/8/8/8/8/PP3PPP/3R2K1 w - - 0 1"  # 두 룩이 맞서 있다
HOLE = "1n2k3/pp3p2/3p2p1/8/2P1P3/2N5/1P3PP1/4K3 w - - 0 1"  # 흑 폰이 d5를 다시는 지킬 수 없다
GUARDED = "1n2k3/pp2pp2/2p5/8/2P1P3/2N5/1P3PP1/4K3 w - - 0 1"  # c6 폰이 d5를 지킨다
LOCKED_BISHOP = "4k3/3b1p2/4p3/2ppP3/3P4/2P2N2/5PPP/4K3 w - - 0 1"  # e6, d5, f7에 갇힌 백칸 비숍
CASTLING = "r3k2r/ppp2ppp/8/8/8/1Q6/PP3PPP/R5K1 b kq - 0 1"


class Told:
    """정해진 수순과 점수를 돌려주는 엔진."""

    def __init__(self, cp: int, pv: list[str]) -> None:
        self.line = EngineLine(cp=cp, mate_in=None, pv=pv)

    def analyse(self, fen: str, *, depth: int = 12, multipv: int = 1) -> list[EngineLine]:
        return [self.line]

    def count_lut(self, calls: int = 1) -> None: ...


def scene(fen: str, cp: int, pv: list[str]) -> Scene:
    found = Scene(fen, Told(cp, pv), {})
    found.ask(12)
    return found


Finder = Callable[[chess.Board, chess.Color], Iterator[Candidate]]


@pytest.mark.parametrize(
    ("find", "yes", "no", "target"),
    [(r7.open_files, OPEN_FILE, SHARED_FILE, "d8"), (r7.supported_holes, HOLE, GUARDED, "d5")],
)
def test_standing_causes_are_seen_from_both_colours(find: Finder, yes: str, no: str, target: str) -> None:
    square = chess.parse_square(target)
    board = chess.Board(yes)
    assert square in {t for c in find(board, chess.WHITE) for t in c.targets}
    assert chess.square_mirror(square) in {t for c in find(board.mirror(), chess.BLACK) for t in c.targets}
    assert not list(find(chess.Board(no), chess.WHITE))


def test_a_locked_in_bishop_is_seen_and_a_free_one_is_not() -> None:
    board = chess.Board(LOCKED_BISHOP)
    assert list(r7.hemmed(board, chess.BLACK)) == [chess.D7]
    assert list(r7.hemmed(board.mirror(), chess.WHITE)) == [chess.D2]
    board.remove_piece_at(chess.E5)  # 막던 폰이 사라지면 풀려난다
    assert not list(r7.hemmed(board, chess.BLACK))


def test_a_blocked_castling_counts_until_the_king_castles() -> None:
    assert not r7.castles(scene(CASTLING, 200, ["e8f8", "a1d1"]))
    assert r7.castles(scene(CASTLING, 200, ["e8g8", "a1d1"]))


def test_standing_weaknesses_are_silent_when_pieces_are_being_won() -> None:
    assert r7.is_calm(scene(HOLE, 120, ["c3d5", "e8d7"]))
    assert not r7.is_calm(scene(HOLE, 900, ["c3d5", "e8d7"]))
    up_a_knight = "1n2k3/pp3p2/3p2p1/8/2P1P3/2N1N3/1P3PP1/4K3 w - - 0 1"
    assert not r7.is_calm(scene(up_a_knight, 300, ["c3d5", "e8d7"]))


def test_a_free_piece_nobody_takes_is_a_bluff() -> None:
    """혼자서 노리는 기물을 유리한 쪽이 차례가 와도 두고 간다면 잡으면 안 되는 까닭이 있다."""
    fen = "4k3/5ppp/8/3n4/8/8/5PPP/3RK3 w - - 0 1"
    hit = Candidate("pile_up", (chess.D5,), (chess.D1,), ("breach_forecast",), 3.0)
    for pv, bluff in ((["g2g3", "g7g6"], True), (["d1d5", "g7g6"], False)):
        now = scene(fen, 300, pv)
        assert r7.bluffed(hit, now, follow(now.board, pv, chess.WHITE, now.knobs)) is bluff


def test_unreliable_causes_stay_below_the_bar() -> None:
    board = chess.Board(HOLE)
    knobs = scene(HOLE, 120, ["c3d5"]).knobs
    for concept in ("doubled", "post", "seventh"):
        one = Candidate(concept, (chess.D6,), (chess.C3,), ("positional_bind",), 9.0)
        assert r7.trust(board, one, calm=True) < knobs.min_trust
    hole = Candidate("hole", (chess.D5,), (chess.D5,), ("positional_bind",), 1.0)
    assert r7.trust(board, hole, calm=True) > knobs.min_trust > r7.trust(board, hole, calm=False)
