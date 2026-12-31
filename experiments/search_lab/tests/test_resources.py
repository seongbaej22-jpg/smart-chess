"""네 자원의 검산. 신경망 표는 Stockfish의 `eval` 명령, 교환 계산은 python-chess로 견준다."""

from __future__ import annotations

import random
from collections.abc import Iterator

import chess
import pytest

from experiments.search_lab.harness.resources import engine_path
from experiments.search_lab.resources import classical_hce, nnue_lut, symbolic_physics as phys
from experiments.search_lab.resources.sf_nnue import UciEval


def boards(count: int, seed: int) -> list[chess.Board]:
    """아무 수나 둔 판. 문제은행과 상관없고, 체크 중인 판은 뺀다."""
    picker = random.Random(seed)
    found: list[chess.Board] = []
    while len(found) < count:
        board = chess.Board()
        for _ in range(picker.randrange(8, 70)):
            if board.is_game_over():
                break
            board.push(picker.choice(list(board.legal_moves)))
        if not board.is_game_over() and not board.is_check():
            found.append(board)
    return found


@pytest.fixture(scope="module")
def lut() -> nnue_lut.NnueLut:
    try:
        return nnue_lut.NnueLut()
    except nnue_lut.NnueUnavailable as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def engine() -> Iterator[UciEval]:
    try:
        path = engine_path()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
    with UciEval(path) as found:
        if "16" not in found.name:
            pytest.skip(f"표의 신경망은 Stockfish 16의 것이라 {found.name}과는 견줄 수 없습니다")
        yield found


def test_the_table_agrees_with_the_engine(lut: nnue_lut.NnueLut, engine: UciEval) -> None:
    for board in boards(60, seed=1):
        shown, ours = engine.table(board.fen()), lut.evaluate(board)
        assert shown.psqt is not None and shown.layers is not None
        assert ours.psqt == pytest.approx(shown.psqt * 100, abs=1.1), board.fen()
        assert ours.positional == pytest.approx(shown.layers * 100, abs=1.1), board.fen()


def test_ablation_is_the_same_as_removing_the_piece(lut: nnue_lut.NnueLut) -> None:
    for board in boards(20, seed=2):
        _, without = lut.ablations(board, chess.SQUARES)
        for square, found in without.items():
            view = board.copy(stack=False)
            view.remove_piece_at(square)
            assert found.total == pytest.approx(lut.evaluate(view).total, abs=0.01)


def test_the_evaluation_does_not_depend_on_colour(lut: nnue_lut.NnueLut) -> None:
    for board in boards(40, seed=3):
        other = board.mirror()
        assert lut.evaluate(board).total == pytest.approx(-lut.evaluate(other).total, abs=0.01)
        assert classical_hce.evaluate(board).total == pytest.approx(-classical_hce.evaluate(other).total, abs=0.01)


def _best_capture(board: chess.Board, square: chess.Square) -> int:
    """한 칸에서만 주고받을 때 둘 차례인 쪽이 버는 점수. 합법 수를 모두 둬 본다."""
    best = 0
    for move in list(board.legal_moves):
        if move.to_square != square or (move.promotion and move.promotion != chess.QUEEN):
            continue
        won = phys.VALUE[board.piece_type_at(square) or 0]
        if move.promotion:
            won += phys.VALUE[chess.QUEEN] - phys.VALUE[chess.PAWN]
        board.push(move)
        best = max(best, won - _best_capture(board, square))
        board.pop()
    return best


def test_exchange_gain_against_playing_it_out() -> None:
    """핀이 도중에 풀리는 드문 판만 다를 수 있다."""
    same = total = 0
    for board in boards(150, seed=4):
        for square in chess.scan_forward(board.occupied_co[not board.turn] & ~board.kings):
            if not board.attackers_mask(board.turn, square):
                continue
            total += 1
            same += phys.exchange_gain(board, square, board.turn) == _best_capture(board.copy(stack=False), square)
    assert total > 200
    assert same / total >= 0.97, f"{same}/{total}"


def test_pressure_lists_every_attacker_and_defender() -> None:
    for board in boards(60, seed=5):
        for square in chess.scan_forward(board.occupied):
            by = not board.color_at(square)
            found = phys.target_pressure(board, square, by)
            assert set(found.attackers) == set(board.attackers(by, square))
            assert set(found.defenders) == set(board.attackers(not by, square))
            assert not set(found.xray) & set(found.attackers)


def test_escape_map_matches_the_legal_king_moves() -> None:
    for board in boards(80, seed=6):
        king = board.king(board.turn)
        assert king is not None
        legal = {m.to_square for m in board.legal_moves if m.from_square == king and not board.is_castling(m)}
        captures = {s for s in legal if board.piece_at(s)}
        assert legal == set(phys.king_escape_map(board, board.turn).free) | captures


def test_dirty_squares_cover_every_square_whose_piece_changed() -> None:
    for board in boards(60, seed=7):
        after = board.copy(stack=False)
        after.push(next(iter(board.legal_moves)))
        changed = phys.dirty_squares(board, after)
        for square in chess.SQUARES:
            assert (board.piece_at(square) != after.piece_at(square)) == bool(changed & chess.BB_SQUARES[square])
