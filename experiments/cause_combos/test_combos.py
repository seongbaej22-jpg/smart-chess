"""조건을 바르게 읽는지, 심어 둔 조합을 배우는 코드가 찾아내는지 확인한다. Stockfish는 쓰지 않는다.

    python -m pytest experiments/cause_combos
"""

from __future__ import annotations

from random import Random

import chess
import pytest

from experiments.cause_combos.conditions import conditions, holders
from experiments.cause_combos.games import openings
from experiments.cause_combos.learn import Model, castling_check, explained, fitted, grow, split
from experiments.cause_combos.values import Swap, Value

E_FILE = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"
NAMES = ("king_on_file", "king_can_castle", "king_stuck_in_centre", "doubled", "contested", "queens_on")


def test_reads_the_users_position() -> None:
    board = chess.Board(E_FILE)
    assert list(holders(board)) == [(chess.FILE_NAMES.index("e"), chess.BLACK)]
    found = conditions(board, chess.FILE_NAMES.index("e"), chess.BLACK)
    assert found["king_on_file"] and found["king_stuck_in_centre"] and found["king_at_home"]
    assert not (found["king_can_castle"] or found["doubled"] or found["contested"] or found["to_move"])


def test_openings_are_playable() -> None:
    assert len(openings()) == 16 and all(board.ply() >= 6 for board in openings().values())


def made_up(rule: str, rows: int = 600) -> list[Value]:
    random, made = Random(3), []
    for i in range(rows):
        seen = {name: random.random() < 0.5 for name in NAMES}
        seen["king_stuck_in_centre"] = not seen["king_can_castle"]
        together = seen["king_on_file"] and seen["king_stuck_in_centre"]
        worth = {"조합": 80.0 * together, "소음": 0.0}[rule] + random.gauss(20, 25)
        made.append(
            Value(
                game=f"op{i % 8}/{i // 4}", fen=E_FILE, file="e", side="black", lead=0,
                worth=(round(worth), round(worth)), conditions=seen,
                swap=Swap(with_rights=(0, 0), without_rights=(80, 80)) if seen["king_on_file"] else None,
            )
        )  # fmt: skip
    return made


def test_learns_a_planted_combination() -> None:
    train, test = split(made_up("조합"), lambda r: r.game, 0.3, 0)
    terms = grow(train)
    assert any(len(term) == 2 and "king_on_file" in term for term in terms)
    plain = fitted((), train)
    alone = fitted(tuple(t for t in terms if len(t) == 1), train)
    assert explained(fitted(terms, train), plain, test) > explained(alone, plain, test) + 0.1


def test_finds_nothing_in_noise() -> None:
    train, test = split(made_up("소음"), lambda r: r.game, 0.3, 0)
    assert explained(fitted(grow(train), train), fitted((), train), test) < 0.05


def test_games_never_cross_the_split() -> None:
    train, test = split(made_up("소음"), lambda r: r.game, 0.3, 1)
    assert train and test and not {r.game for r in train} & {r.game for r in test}


def test_castling_check_compares_the_table_with_the_real_swap() -> None:
    train, test = split(made_up("조합"), lambda r: r.game, 0.3, 0)
    found = castling_check(fitted(grow(train), train), test)["킹이 그 줄에 있음"]
    assert isinstance(found, dict)
    assert found["실제로 잰 값"][0] == 80 and found["배운 표의 값"] == pytest.approx(80, abs=25)
