from __future__ import annotations

import json

import chess
import pytest

from evals_cause.positional import baselines
from evals_cause.positional.grade import ANY, Item, report, score
from evals_cause.positional.run import PRACTICE
from evals_cause.worth.changes import WHOLE, Reason

ITEMS = [Item(**x) for x in json.loads(PRACTICE.read_text(encoding="utf-8"))]
PIN = Item(
    id="pin",
    theme="핀",
    source="game",
    fen="a",
    twin="b",
    truth=(Reason(kind="piece", squares=("g5", "f6")),),
    decoy=(Reason(kind="develop"),),
)
RIGHT, WRONG = Reason(kind="piece", squares=("g5",)), Reason(kind="develop")


def test_order_and_trap() -> None:
    assert score(PIN, [RIGHT]).passes
    assert score(PIN, [Reason(kind="king"), RIGHT]).score == 60
    assert score(PIN, [WRONG, RIGHT]).score == 0
    assert score(PIN, [RIGHT, WRONG]).score == 70
    assert not score(PIN, [RIGHT], [RIGHT]).passes


def _told(writer: str) -> float:
    explain = getattr(baselines, writer)
    boards = {f for i in ITEMS for f in (i.fen, i.twin) if f}
    return report(ITEMS, {f: [Reason(**r) for r in explain(chess.Board(f))["reasons"]] for f in boards}).total


@pytest.mark.parametrize(("writer", "most"), [("always_develop", 0), ("always_king", 0), ("anything", 15), ("looks", 35)])
def test_shallow_answers_score_little(writer: str, most: float) -> None:
    assert _told(writer) <= most


def test_truth_scores_full_and_trap_scores_nothing() -> None:
    def first(item: Item) -> Reason:
        kind = "piece" if item.truth[0].kind == ANY else item.truth[0].kind
        return Reason(kind=kind, squares=item.truth[0].squares)

    empty: dict[str, list[Reason]] = {i.twin: [] for i in ITEMS if i.twin}
    assert report(ITEMS, {**empty, **{i.fen: [first(i)] for i in ITEMS}}).passed == len(ITEMS)
    traps = [i for i in ITEMS if i.decoy]
    assert report(traps, {**empty, **{i.fen: [i.decoy[0]] for i in traps}}).passed == 0


def test_items_are_sound() -> None:
    assert len({i.fen for i in ITEMS}) == len(ITEMS)
    for item in ITEMS:
        board = chess.Board(item.fen)
        assert board.is_valid() and (item.twin is None or chess.Board(item.twin).is_valid())
        for wanted in item.truth:
            if wanted.kind in ("piece", "pawn"):
                assert any(board.piece_at(chess.parse_square(s)) for s in wanted.squares), item.id
        for trap in item.decoy:
            assert trap.kind in WHOLE or trap.kind in ("king", "pawn"), item.id
