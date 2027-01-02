"""체스 용어의 풀이가 맞을 때만 이름이 붙는지, 틀리면 어디가 다른지 말하는지. 판은 모두 이 시험을 위해 손으로 놓았다."""

from __future__ import annotations

import chess
import pytest

from experiments.review_loop.ask.acts import acts, changes
from experiments.review_loop.ask.claim import Claim, from_json, to_json
from experiments.review_loop.ask.effect import Effect, Relation, wish
from experiments.review_loop.ask.facts import FACTS
from experiments.review_loop.ask.tell import describe, tell
from experiments.review_loop.ask.terms import TERMS, check, custom, holds, marks, undone
from experiments.review_loop.ask.weigh import Gauge, Link, Scales
from experiments.review_loop.engine import RememberingEngine

W, B = chess.WHITE, chess.BLACK

# 용어, 판, 칸, 편, 맞는가
CASES = [
    ("outpost", "4k3/pp3ppp/8/3pN3/3P4/8/PP3PPP/4K3 w - - 0 1", "e5", W, False),  # f7 폰이 f6으로 와서 쫓는다
    ("outpost", "4k3/pp4pp/4p3/4N3/3P4/8/PP3PPP/4K3 w - - 0 1", "e5", W, True),
    ("outpost", "4k3/pp4pp/4p3/4N3/8/8/PP3PPP/4K3 w - - 0 1", "e5", W, False),  # 받쳐 주는 폰이 없다
    ("weak_square", "4k3/pp4pp/4p3/4N3/8/8/PP3PPP/4K3 w - - 0 1", "e5", W, True),
    ("blockade", "4k3/8/8/3p4/3N4/8/8/4K3 w - - 0 1", "d4", W, True),
    ("blockade", "4k3/8/4p3/3p4/3N4/8/4P3/4K3 w - - 0 1", "d4", W, False),  # 통과한 폰이 아니다
    ("bad_bishop", "4k3/pp1b1ppp/2p1p3/3pP3/3P4/8/PP3PPP/4K3 w - - 0 1", "d7", B, True),
    ("bad_bishop", "4k3/pp3ppp/4p3/3pPb2/3P4/8/PP3PPP/4K3 w - - 0 1", "f5", B, False),  # 폰들 바깥에 있다
    ("fianchetto", "4k3/8/8/8/8/6P1/5PBP/4K3 w - - 0 1", "g2", W, True),
    ("fianchetto", "4k3/8/8/8/4P3/6P1/5PBP/4K3 w - - 0 1", "g2", W, False),
    ("isolated", "4k3/pp3ppp/8/3p4/8/8/PP3PPP/4K3 w - - 0 1", "d5", B, True),
    ("isolated", "4k3/pp2pppp/8/3p4/8/8/PP3PPP/4K3 w - - 0 1", "d5", B, False),
    ("iqp", "4k3/pp3ppp/8/3p4/8/8/PP3PPP/4K3 w - - 0 1", "d5", B, True),
    ("backward", "4k3/8/3p4/2p1p3/4P3/2N5/8/4K3 w - - 0 1", "d6", B, True),
    ("backward", "4k3/2p5/3p4/4p3/4P3/2N5/8/4K3 w - - 0 1", "d6", B, False),
    ("doubled", "4k3/2p5/2p5/8/8/8/8/4K3 w - - 0 1", "c6", B, True),
    ("passed", "4k3/p7/8/3P4/8/8/8/4K3 w - - 0 1", "d5", W, True),
    ("passed", "4k3/2p5/8/3P4/8/8/8/4K3 w - - 0 1", "d5", W, False),
    ("protected_passer", "4k3/p7/8/3P4/4P3/8/8/4K3 w - - 0 1", "d5", W, True),
    ("connected_passers", "4k3/p7/8/3PP3/8/8/8/4K3 w - - 0 1", "d5", W, True),
    ("hanging_pawns", "3rk3/p4ppp/8/2pp4/8/8/PP3PPP/3RK3 w - - 0 1", "c5", B, True),
    ("hanging_pawns", "3rk3/pp3ppp/8/2pp4/8/8/PP3PPP/3RK3 w - - 0 1", "c5", B, False),
    ("chain_base", "4k3/8/4P3/3P4/2P5/8/8/4K3 w - - 0 1", "c4", W, True),
    ("chain_base", "4k3/8/4P3/3P4/2P5/8/8/4K3 w - - 0 1", "d5", W, False),
    ("open_file", "4k3/pp3ppp/8/8/8/8/PP3PPP/4K3 w - - 0 1", "d4", W, True),
    ("half_open_file", "4k3/ppp2ppp/8/8/8/8/PP3PPP/4K3 w - - 0 1", "c1", W, True),
    ("half_open_file", "4k3/ppp2ppp/8/8/8/8/PP3PPP/4K3 w - - 0 1", "c1", B, False),
    ("rook_open_file", "4k3/pp3ppp/8/8/8/8/PP3PPP/3RK3 w - - 0 1", "d1", W, True),
    ("rook_seventh", "6k1/3R1ppp/8/8/8/8/5PPP/6K1 w - - 0 1", "d7", W, True),
    ("battery", "6k1/5ppp/8/8/8/3B4/2Q2PPP/6K1 w - - 0 1", "d3", W, True),
    ("battery", "6k1/5ppp/8/8/8/3N4/2Q2PPP/6K1 w - - 0 1", "c2", W, False),
    ("pin", "4k3/8/2n5/1B6/8/8/8/4K3 w - - 0 1", "c6", B, True),
    ("bishop_pair", "4k1n1/8/8/8/8/8/8/2B1KB2 w - - 0 1", "e1", W, True),
    ("opposite_bishops", "2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1", "e1", W, True),
    ("opposite_bishops", "4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", "e1", W, False),
    ("king_center", "3qk3/8/8/8/8/8/8/3QK3 w - - 0 1", "e8", B, True),
    ("king_center", "3q2k1/8/8/8/8/8/8/3QK3 w - - 0 1", "g8", B, False),
    ("exposed_king", "3q2k1/5p1p/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "g8", B, True),
    ("exposed_king", "3q2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "g8", B, False),
    ("back_rank", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "g8", B, True),
    ("back_rank", "6k1/5pp1/7p/8/8/8/5PPP/3R2K1 w - - 0 1", "g8", B, False),
    ("overloaded", "3rk3/3b4/8/8/8/3R4/8/4K3 w - - 0 1", "e8", B, False),
    ("loose", "4k3/8/8/2b5/8/8/8/4K3 w - - 0 1", "c5", B, True),
]  # fmt: skip


@pytest.mark.parametrize(("key", "fen", "cell", "side", "right"), CASES)
def test_name_only_when_definition_holds(key: str, fen: str, cell: str, side: chess.Color, right: bool) -> None:
    board, found = chess.Board(fen), check(TERMS[key], chess.Board(fen), chess.parse_square(cell), side)
    assert found.holds is right, found.why
    assert right or found.why  # 틀리면 어디가 다른지 말한다
    text = describe(found, board)
    assert text.endswith("요.") and ".." not in text and "  " not in text
    mirror = check(TERMS[key], board.mirror(), chess.square_mirror(chess.parse_square(cell)), not side)
    assert mirror.holds is right  # 흑과 백을 바꾸어도 같다


def test_every_term_is_built_from_known_facts() -> None:
    assert all(part in FACTS for term in TERMS.values() for part in term.parts)
    assert len({t.name for t in TERMS.values()}) == len(TERMS)


MOVES = [
    ("pawn_break", "4k3/pp3ppp/4p3/3p4/8/2P5/PP3PPP/4K3 w - - 0 1", "c3c4"),
    ("minority_attack", "r5k1/pp3ppp/2p5/3p4/8/4P3/PP3PPP/R5K1 w - - 0 1", "b2b4"),
    ("rook_lift", "6k1/5ppp/8/8/8/8/1P3PPP/R5K1 w - - 0 1", "a1a3"),
    ("luft", "3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "h2h3"),
    ("fork", "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", "b5c7"),
    ("discovered_attack", "3qk3/8/8/8/3B4/8/8/3RK3 w - - 0 1", "d4a7"),
    ("exchange_sacrifice", "2r1k3/1p4pp/2b5/8/8/8/6PP/2R1K3 w - - 0 1", "c1c6"),
    ("pawn_storm", "r4rk1/5ppp/8/8/8/8/1PP3P1/2K4R w - - 0 1", "g2g4"),
]  # fmt: skip


@pytest.mark.parametrize(("key", "fen", "move"), MOVES)
def test_moves_get_their_names(key: str, fen: str, move: str) -> None:
    assert key in [a.key for a in acts(chess.Board(fen), move)]


def test_ordinary_move_has_no_name() -> None:
    assert acts(chess.Board(), "g1f3") == [] and acts(chess.Board(), "e2e4") == []


def test_trade_leaves_isolated_pawn() -> None:
    board = chess.Board("4k3/pp3ppp/4p3/3p4/2P5/8/PP3PPP/4K3 w - - 0 1")
    new, _ = changes(board, ("c4d5", "e6d5"))
    assert ("isolated", "d5") in [(c.mark.term.key, chess.square_name(c.mark.square)) for c in new]


def test_moved_piece_keeps_its_name() -> None:
    new, gone = changes(chess.Board("6k1/5pp1/7p/8/8/7P/5PP1/3R2K1 w - - 0 1"), ("d1d2",))
    assert not [c for c in (*new, *gone) if c.mark.term.key == "rook_open_file"]


def test_undone_boards_lose_only_the_name() -> None:
    board = chess.Board("3r2k1/pp3ppp/8/3p4/8/2N5/PP3PPP/3R2K1 w - - 0 1")
    for mark in marks(board, [TERMS["isolated"], TERMS["rook_open_file"]]):
        for then in undone(mark, board):
            assert then.is_valid() and len(then.piece_map()) == len(board.piece_map())
            assert not holds(mark.term, then, mark.square, mark.side)


def test_unlisted_word_is_checked_by_facts() -> None:
    term = custom("문어 나이트", ["knight", "pawn_backed", "unchased", "foe_half"])
    board = chess.Board("4k3/pp4pp/4p3/4N3/3P4/8/PP3PPP/4K3 w - - 0 1")
    assert check(term, board, chess.E5, W).holds
    with pytest.raises(ValueError):
        custom("느낌 좋은 기물", ["feels_good"])


def test_claims_with_terms_survive_json() -> None:
    fen = chess.Board().fen()
    for term in (TERMS["battery"], custom("문어 나이트", ["knight", "unchased"])):
        claim = Claim(fen, "g1f3", Effect(Relation.BECOMES, W, chess.F3, term=term))
        assert from_json(to_json(claim)) == claim
    with pytest.raises(ValueError):
        from_json({"fen": fen, "move": "g1f3", "effect": {"relation": "becomes", "who": "white", "square": "f3"}})


@pytest.fixture
async def scales(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    async with RememberingEngine(tmp_path_factory.mktemp("terms") / "t.sqlite") as engine:
        yield Scales(engine, Gauge(depth=13, wide=11))


async def test_intent_named_by_term(scales: Scales) -> None:
    fen = "r4rk1/pp3ppp/2n1p3/3p4/2P5/5N2/PP3PPP/R4RK1 w - - 0 1"
    leave = Claim(fen, "c4d5", Effect(Relation.BECOMES, W, chess.D5, term=TERMS["isolated"]))
    sheet = await scales.weigh(leave)
    assert sheet.checked is not None and sheet.broken in (Link.WHOLE, Link.BEST)
    assert "고립된 폰" in wish(leave.effect or Effect(Relation.HITS, W), leave.board)
    wrong = await scales.weigh(Claim(fen, "a1d1", Effect(Relation.HITS, W, chess.D5, term=TERMS["isolated"])))
    assert wrong.broken is Link.SEEN and "고립된 폰이 아니에요" in tell(wrong)
