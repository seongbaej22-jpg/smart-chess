"""python -m pytest evals_cause/commentary"""

from __future__ import annotations

import chess

from evals_cause.commentary.run import MODERN, grade, load_passages
from evals_cause.worth.changes import Reason

PASSAGES = [*load_passages(), *load_passages(MODERN)]


def test_passages_match_their_boards() -> None:
    assert len({p.id for p in PASSAGES}) == len(PASSAGES)
    for p in PASSAGES:
        board = chess.Board(p.fen)
        assert board.is_valid() and p.named and p.url.startswith("https://")
        assert all((cp > 0) == (p.better == "white") and abs(cp) >= 30 for cp in p.cp)
        for r in p.named:
            if r.kind == "pawn" and r.squares:
                assert any(board.piece_type_at(chess.parse_square(s)) == chess.PAWN for s in r.squares), p.id


def test_decoys_never_name_the_truth() -> None:
    for p in PASSAGES:
        assert not {r.kind for r in p.named} & {r.kind for r in p.decoy}, p.id


def test_right_reasons_win_and_near_ones_are_only_counted() -> None:
    right, near = grade(PASSAGES, {p.fen: p.named[:1] for p in PASSAGES})
    assert right.passed == len(PASSAGES) and near == 0
    only_squares = {}
    for p in PASSAGES:
        other = [k for k in ("piece", "pawn", "file") if k not in {r.kind for r in p.named}]
        only_squares[p.fen] = (Reason(kind=other[0], squares=p.related[:1]),) if other else ()
    wrong, near = grade(PASSAGES, only_squares)
    assert wrong.passed == 0 and near > 50


def test_tacking_on_a_false_reason_costs() -> None:
    told = {p.fen: (*p.named[:1], *p.decoy[:1]) for p in PASSAGES}
    worse, _ = grade(PASSAGES, told)
    assert worse.passed == sum(not p.decoy for p in PASSAGES)
