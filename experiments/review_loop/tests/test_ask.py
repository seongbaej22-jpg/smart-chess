"""문답의 뿌리: 말이 주장의 칸으로 옮겨지는지, 주장이 끊기는 고리가 판의 사실과 맞는지."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import chess
import pytest
import pytest_asyncio

from experiments.review_loop.ask.claim import Claim, from_json, to_json
from experiments.review_loop.ask.effect import Effect, Relation, chances, happens, wish
from experiments.review_loop.ask.listen import Ear
from experiments.review_loop.ask.talk import Talk
from experiments.review_loop.ask.tell import barred
from experiments.review_loop.ask.weigh import Gauge, Link, Scales
from experiments.review_loop.engine import RememberingEngine

_LINE = ("a6a5", "d1c2", "e8g8", "f1c1", "a5a4", "b2b4")
_WEAK = "r1bqk2r/5ppp/p1p1pn2/3p4/3P1P2/5N2/PP1N1PPP/R2Q1RK1 b kq - 0 11"
_READY = "r1bq1rk1/5ppp/2p1pn2/p2p4/3P1P2/5N2/PPQN1PPP/R4RK1 w - - 2 13"
_CHASE = "r3k2r/ppp1qppp/1b1p4/2nPp3/8/2P2B1P/PP1P1PP1/R1BQR1K1 w kq - 1 13"
_TAKE_C6 = Effect(Relation.TAKES, chess.WHITE, chess.C6)


@pytest_asyncio.fixture
async def scales(tmp_path: Path) -> AsyncIterator[Scales]:
    async with RememberingEngine(tmp_path / "ask.sqlite") as engine:
        yield Scales(engine, Gauge(depth=14, wide=12))


def test_story_before_the_question_picks_the_position() -> None:
    ear = Ear(chess.Board(_WEAK), _LINE, chess.C6)
    told = "D1에 있던 퀸이 C2로 가잖아. 그 다음에 캐슬링을 하는데 여기서 그냥 퀸이 먹어버리면 되는 거 아니야?"
    claim = ear.hear(told).claim
    assert claim.fen.split()[0] == _READY.split()[0]
    assert (claim.move, claim.effect) == ("c2c6", _TAKE_C6)


def test_only_spoken_slots_change() -> None:
    ear = Ear(chess.Board(_READY))
    first = ear.hear("퀸으로 c6 폰을 잡으면?").claim
    ear.mention(first.fen, "f1c1")
    second = ear.hear("그럼 룩을 c1로 먼저 보내면?", first).claim
    assert (second.move, second.effect) == ("f1c1", _TAKE_C6)
    third = ear.hear("상대가 퀸을 b6으로 보내면?", second).claim
    assert (third.move, third.reply, third.effect) == ("f1c1", "d8b6", _TAKE_C6)
    assert third.turned(move="f3e5").reply is None


def test_unclear_moves_are_asked_back_not_guessed() -> None:
    heard = Ear(chess.Board(_READY)).hear("룩을 c1로 보내면 어때?")
    assert set(heard.options) == {"a1c1", "f1c1"} and heard.claim.move is None
    assert Ear(chess.Board(_READY)).hear("음 글쎄").vague


def test_unread_intention_does_not_borrow_the_last_one() -> None:
    ear = Ear(chess.Board(_CHASE))
    first = ear.hear("나이트를 쫓으려고 b4로 밀면?").claim
    assert first.effect is not None
    assert ear.hear("비숍을 e2로 빼서 나이트 막으면 안 되나?", first).vague
    broad = ear.hear("그냥 편하게 두려고 a3으로 민 거야", first)
    assert broad.ask and broad.claim.effect is None


def test_blocking_and_guarding_are_what_the_opponent_cannot_do() -> None:
    ear = Ear(chess.Board(_CHASE))
    claim = ear.hear("나는 나이트가 d3에 못 오게 하려고 비숍을 e2에 둔 거야. 왜 별로야?").claim
    assert claim.move == "f3e2"
    assert claim.effect == Effect(Relation.STANDS, chess.BLACK, chess.D3, chess.KNIGHT, never=True)
    assert wish(claim.effect, claim.board) == "흑의 나이트가 d3으로 가지 못하게 하려는"
    guard = ear.hear("d5 폰을 지키려고 c4로 밀면?").claim
    assert guard.effect == Effect(Relation.TAKES, chess.BLACK, chess.D5, never=True)


def test_instead_of_fills_the_move_compared_with() -> None:
    claim = Ear(chess.Board(_CHASE)).hear("d4 대신 b4로 나이트를 쫓으면 왜 안 돼?").claim
    assert (claim.move, claim.foil) == ("b2b4", "d2d4")


def test_piece_not_there_yet_means_a_later_position() -> None:
    board = chess.Board(_CHASE)
    heard = Ear(board).hear("비숍으로 d3 나이트 잡으면 안 돼?")
    assert heard.claim.board.piece_type_at(chess.D3) == chess.KNIGHT or heard.barred == (chess.BISHOP, chess.D3)


def test_relations_are_read_from_the_board() -> None:
    board = chess.Board(_READY)
    assert happens(_TAKE_C6, board, chess.Move.from_uci("c2c6"))
    assert not happens(Effect(Relation.TAKES, chess.WHITE, chess.H7), board, chess.Move.from_uci("c2h7"))  # 킹이 되잡는다
    assert [m.uci() for m in chances(_TAKE_C6, board)] == ["c2c6"]


def test_json_round_trip_and_refusal() -> None:
    claim = Claim(_READY, "c2c6", _TAKE_C6, foil="f1c1")
    assert from_json(to_json(claim)) == claim
    with pytest.raises(ValueError):
        from_json({"fen": _READY, "move": "c2c6", "effect": {"relation": "takes", "who": "white"}})
    with pytest.raises(ValueError):
        from_json({"fen": _READY, "effect": {"relation": "feels_good", "who": "white"}})


def test_barred_names_the_wall() -> None:
    board = chess.Board("4k3/8/8/8/8/4P3/8/2B1K3 w - - 0 1")
    assert barred(board, chess.BISHOP, chess.G5) == "c1 비숍이 g5로 가는 길을 e3 폰이 막고 있어요."


async def test_chain_breaks_where_the_board_says(scales: Scales) -> None:
    async def broken(move: str, effect: Effect | None, fen: str = _READY) -> Link:
        return (await scales.weigh(Claim(fen, move, effect))).broken

    post = Effect(Relation.STANDS, chess.WHITE, chess.E5, chess.KNIGHT)
    assert await broken("c2c8", _TAKE_C6) is Link.LEGAL
    assert await broken("b2b4", post) is Link.LINKED  # b4가 없어도 갈 수 있다
    assert await broken("c2h7", Effect(Relation.TAKES, chess.WHITE, chess.H7)) is Link.HOLDS
    chase = Effect(Relation.HITS, chess.WHITE, chess.C5)
    assert await broken("b2b4", chase, _CHASE) is Link.BEST  # 쫓기지만 d3으로 들어온다
    assert await broken("d2d4", chase, _CHASE) is Link.WHOLE


async def test_same_claim_gets_the_same_answer_however_it_is_said(scales: Scales) -> None:
    texts = []
    for told in ("나이트를 쫓으려고 b4로 미는 건 왜 안 돼?", "b4로 민 건 c5 나이트를 공격하려는 생각이었어. 별로야?"):
        texts.append((await Talk(scales._engine, chess.Board(_CHASE), gauge=scales.gauge).say(told)).text)
    assert texts[0] == texts[1]
    assert "d3으로 보내 백의 e1 룩을 쫓고" in texts[0]
