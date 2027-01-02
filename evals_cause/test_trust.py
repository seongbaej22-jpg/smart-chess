from __future__ import annotations

from pathlib import Path

import chess
import pytest

from evals_cause.seals import NotReady, Seal, add, boards, overlap, print_of, read, use
from evals_cause.verdict import Verdict, against, compare, sign_test


def _split(up: int, down: int, both: int, items: int) -> tuple[dict[str, bool], dict[str, bool]]:
    before = {str(i): up <= i < up + down + both for i in range(items)}
    after = {str(i): i < up or up + down <= i < up + down + both for i in range(items)}
    return before, after


def test_small_gaps_are_not_called_better() -> None:
    got = compare(*_split(8, 5, 24, 67))  # 셋째 라운드의 포지셔널 시험: 29판에서 32판
    assert (got.before, got.after, got.verdict) == (29, 32, Verdict.SAME)
    assert got.needed is not None and got.needed > 500


def test_clear_gaps_are_called() -> None:
    assert compare(*_split(7, 0, 7, 20)).verdict is Verdict.BETTER
    assert compare(*_split(0, 7, 7, 20)).verdict is Verdict.WORSE


def test_nearly_even_gaps_do_not_overflow() -> None:
    got = compare(*_split(12, 13, 20, 69))
    assert (got.verdict, got.needed) == (Verdict.SAME, None)


def test_trying_many_methods_makes_luck_likelier() -> None:
    before, after = _split(7, 0, 7, 20)
    assert compare(before, after, tried=6).verdict is Verdict.SAME
    assert sign_test(0, 0) == 1


def test_only_the_same_items_are_compared() -> None:
    with pytest.raises(ValueError):
        compare({"a": True}, {"b": True})


def test_a_line_is_passed_only_when_the_whole_range_is_above() -> None:
    assert against(44, 60, 0.6).verdict == "합격"
    assert "가릴 수 없음" in against(42, 60, 0.6).verdict
    assert against(20, 60, 0.6).verdict == "불합격"
    assert (against(0, 10, 0.5).low, against(10, 10, 0.5).high) == (0, 1)


def _seal(path: Path, name: str = "one") -> Seal:
    return Seal(name=name, sha=print_of(path), items=2, line="60%", why="사람끼리의 일치", truth="해설", at="2027-01-02")


def test_a_seal_is_used_once_and_only_as_written(tmp_path: Path) -> None:
    book, sealed = tmp_path / "book.jsonl", tmp_path / "sealed.json"
    sealed.write_text("판", encoding="utf-8")
    with pytest.raises(NotReady):
        use("one", print_of(sealed), "커밋", "1/2", book)
    add(_seal(sealed), book)
    with pytest.raises(NotReady):
        add(_seal(sealed, "two"), book)
    with pytest.raises(NotReady):
        use("one", "바뀐 지문", "커밋", "1/2", book)
    use("one", print_of(sealed), "커밋", "1/2", book)
    assert read(book)["one"].result == "1/2"
    with pytest.raises(NotReady):
        use("one", print_of(sealed), "다른 커밋", "2/2", book)


def test_overlap_counts_scenes_of_the_same_game() -> None:
    board = chess.Board("r1bq1rk1/pp2n1bp/2pp1n2/3P1p2/2P1p3/2N3P1/PP1N1PBP/1RBQ1RK1 w - - 0 13")
    later = board.copy()
    later.push(next(iter(later.legal_moves)))
    other = "4k3/p1p2r1p/1p4p1/n2p3P/P2P1P2/2PB2P1/6K1/R7 b - - 0 27"
    assert overlap([later.fen(), other], [board.fen()]) == (1, 2)
    assert overlap([board.mirror().fen()], [board.fen()]) == (1, 1)
    assert boards(f'[{{"fen": "{other}"}}, {{"fen": "{other}"}}]') == [other]
