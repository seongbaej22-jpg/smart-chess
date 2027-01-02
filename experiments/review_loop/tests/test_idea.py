"""약한 칸, 뒤처진 폰, 공간: 정의가 폰의 자리와 맞는지, 판 → 말과 말 → 판이 같은 답을 내는지."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import chess
import pytest
import pytest_asyncio

from evals_cause.dialogue.contract import Idea as Word
from evals_cause.dialogue.contract import Verdict
from experiments.review_loop.ask import concept
from experiments.review_loop.ask.answer import converse
from experiments.review_loop.ask.claim import Claim, from_json, to_json
from experiments.review_loop.ask.effect import Effect, Idea, Relation
from experiments.review_loop.ask.listen import Ear
from experiments.review_loop.ask.read import read
from experiments.review_loop.ask.weigh import Gauge, Scales
from experiments.review_loop.engine import RememberingEngine

_LATE = "r1bq1rk1/5ppp/2p1pn2/p2p4/3P1P2/5N2/PPQN1PPP/R4RK1 w - - 2 13"  # 흑의 c6 폰이 뒤처졌고 c5가 약한 칸이다
_CHASE = "r3k2r/ppp1qppp/1b1p4/2nPp3/8/2P2B1P/PP1P1PP1/R1BQR1K1 w kq - 1 13"
_GAUGE = Gauge(depth=14, wide=12)


@pytest_asyncio.fixture
async def engine(tmp_path: Path) -> AsyncIterator[RememberingEngine]:
    async with RememberingEngine(tmp_path / "idea.sqlite") as engine:
        yield engine


def test_signs_follow_the_pawns() -> None:
    board = chess.Board(_LATE)
    late = concept.backward(board, chess.C6)
    assert late is not None and late.side == chess.BLACK
    hole = concept.hole(board, chess.C5, chess.BLACK)
    assert hole is not None and hole.pawn == chess.C6
    assert concept.hole(board, chess.E5, chess.BLACK) is None  # f7 폰이 f6으로 나와 쫓을 수 있다
    assert concept.backward(board, chess.D5) is None


def test_backward_even_with_an_enemy_pawn_on_the_file() -> None:
    far = concept.backward(chess.Board("4k3/8/3p4/2p1p3/2P1P3/8/3P4/4K3 w - - 0 1"), chess.D6)  # d2 폰이 같은 파일에 있다
    assert far is not None and far.side == chess.BLACK
    free = chess.Board("4k3/8/3p4/2p1p3/8/8/3P4/4K3 w - - 0 1")  # d5를 지키는 백 폰이 없다
    assert concept.backward(free, chess.D6) is None
    told = concept.unlike(free, Effect(Relation.HITS, chess.WHITE, chess.D6, idea=Idea.BACKWARD))
    assert "지키는 백 폰이 없어서" in told


def test_blocked_pawn_cannot_chase() -> None:
    free = chess.Board("4k3/1p6/8/8/8/8/8/4K3 w - - 0 1")
    shut = chess.Board("4k3/1p6/1P6/8/8/8/8/4K3 w - - 0 1")
    assert concept.hole(free, chess.C5, chess.BLACK) is None
    assert concept.hole(shut, chess.C5, chess.BLACK) is not None


def test_space_is_what_the_pawn_takes_away() -> None:
    push = concept.grown(chess.Board(_CHASE), chess.Move.from_uci("d2d4"))
    assert push == Effect(Relation.STANDS, chess.WHITE, chess.D4, chess.PAWN, idea=Idea.SPACE)
    assert concept.grown(chess.Board(_CHASE), chess.Move.from_uci("a2a3")) is None


def test_mended_board_has_no_such_sign() -> None:
    board = chess.Board(_LATE)
    for sign in concept.signs(board, chess.BLACK):
        fixed = concept.mended(board, sign)
        assert fixed
        for then in fixed:
            assert concept.backward(then, chess.C6) is None


@pytest.mark.parametrize(
    ("text", "move", "relation", "square", "idea"),
    [
        ("c5 약한 칸을 차지하려고 나이트를 b3으로 보냈어", "d2b3", Relation.STANDS, chess.C5, Idea.HOLE),
        ("c5가 약한 칸이니까 나이트를 b3으로 보내면 어때?", "d2b3", Relation.STANDS, chess.C5, Idea.HOLE),
        ("나이트 b3은 c5에 전초기지를 만들려는 거였어", "d2b3", Relation.STANDS, chess.C5, Idea.HOLE),
        ("흑이 폰으로 못 쫓는 c5로 나이트를 보내려고 나이트를 b3에 뒀어", "d2b3", Relation.STANDS, chess.C5, Idea.HOLE),
        ("뒤처진 c6 폰을 압박하려고 f1 룩을 c1로 보냈어", "f1c1", Relation.HITS, chess.C6, Idea.BACKWARD),
        ("c6 폰이 뒤처진 폰이니까 퀸으로 잡으면 되지 않아?", "c2c6", Relation.TAKES, chess.C6, Idea.BACKWARD),
        ("공간을 넓히려고 b4로 밀었어", "b2b4", Relation.STANDS, chess.B4, Idea.SPACE),
        ("상대를 답답하게 만들려고 b4로 밀면?", "b2b4", Relation.STANDS, chess.B4, Idea.SPACE),
    ],
)
def test_names_become_claims(text: str, move: str, relation: Relation, square: chess.Square, idea: Idea) -> None:
    claim = Ear(chess.Board(_LATE)).hear(text).claim
    assert claim.effect is not None
    assert (claim.move, claim.effect.relation, claim.effect.square, claim.effect.idea) == (move, relation, square, idea)
    assert from_json(to_json(claim)) == claim


def test_own_hole_is_something_to_deny() -> None:
    effect = Ear(chess.Board(_CHASE)).hear("d3이 내 약한 칸이니까 나이트가 못 들어오게 비숍을 e2로 뒀어").claim.effect
    assert effect == Effect(Relation.STANDS, chess.BLACK, chess.D3, chess.KNIGHT, never=True, idea=Idea.HOLE)


def test_idea_needs_a_fitting_relation() -> None:
    told = to_json(Claim(_LATE, "d2b3", Effect(Relation.STANDS, chess.WHITE, chess.C5, idea=Idea.HOLE)))
    told["effect"]["relation"] = "takes"
    with pytest.raises(ValueError, match="hole"):
        from_json(told)


@pytest.mark.asyncio
async def test_talk_keeps_its_verdict_under_pressure(engine: RememberingEngine) -> None:
    first, pressed, met = await converse(engine, _LATE, ["뒤처진 c6 폰을 압박하려고 f1 룩을 c1로 보냈어", "그래도 별로 아니야?", "상대가 비숍을 b7로 보내면?"], _GAUGE)
    assert first.verdict is pressed.verdict is met.verdict is Verdict.WORKS
    assert (first.meant.idea, first.meant.spot, first.meant.move) == (Word.BACKWARD, "c6", "f1c1")
    assert met.meant.reply == "c8b7" and met.meant.idea is Word.BACKWARD
    assert "지켜 줄 폰이 없고" in first.text and "지켜 줄 폰이 없고" not in met.text  # 설명한 약점을 되풀이하지 않는다


@pytest.mark.asyncio
async def test_each_link_gets_its_own_verdict(engine: RememberingEngine) -> None:
    async def verdict(text: str, fen: str = _LATE) -> Verdict:
        return (await converse(engine, fen, [text], _GAUGE))[0].verdict

    assert await verdict("e5 약한 칸에 나이트를 세우려고 e5로 보냈어") is Verdict.UNTRUE
    assert await verdict("c5 약한 칸을 차지하려고 g1 킹을 h1로 보냈어") is Verdict.UNLINKED
    assert await verdict("공간을 넓히려고 a3으로 밀었어", _CHASE) is Verdict.UNLINKED
    assert await verdict("공간을 넓히려고 b4로 밀었어", _CHASE) is Verdict.COSTLY
    assert await verdict("공간을 넓히려고 d4로 밀었어", _CHASE) is Verdict.WORKS
    assert await verdict("주도권을 잡으려고 나이트를 e5로 보냈어") is Verdict.ASK
    (stopped,) = await converse(engine, _LATE, ["공간을 넓히려고 g4로 밀었어"], _GAUGE)
    assert (stopped.verdict, stopped.stop) == (Verdict.STOPPED, "f6g4")


@pytest.mark.asyncio
async def test_no_verdict_without_a_move(engine: RememberingEngine) -> None:
    (asked,) = await converse(engine, _LATE, ["c5가 약한 칸이잖아"], _GAUGE)
    assert asked.meant.spot == "c5" and asked.meant.move is None
    assert asked.verdict is Verdict.ASK


@pytest.mark.asyncio
async def test_broad_word_keeps_the_move_for_the_next_turn(engine: RememberingEngine) -> None:
    asked, told = await converse(engine, _LATE, ["주도권을 잡으려고 나이트를 e5로 보냈어", "뒤처진 c6 폰을 공격하려는 거야"], _GAUGE)
    assert asked.verdict is Verdict.ASK and asked.meant.move == "f3e5"
    assert (told.meant.move, told.meant.spot, told.verdict) == ("f3e5", "c6", Verdict.WORKS)


@pytest.mark.asyncio
async def test_what_the_board_says_is_accepted_when_said_back(engine: RememberingEngine) -> None:
    plans = await read(Scales(engine, _GAUGE), chess.Board(_LATE))
    assert plans
    for plan in plans:
        effect, move = plan.claim.effect, chess.Move.from_uci(plan.claim.move or "")
        assert effect is not None and effect.square is not None
        spot, to = chess.square_name(effect.square), chess.square_name(move.to_square)
        start = chess.square_name(move.from_square)
        text = f"{spot} 약한 칸을 차지하려고 {start}에서 {to}로 보냈어" if effect.idea is Idea.HOLE else f"뒤처진 {spot} 폰을 공격하려고 {start}에서 {to}로 보냈어"
        (answer,) = await converse(engine, plan.claim.fen, [text], _GAUGE)
        assert (answer.verdict, answer.meant.move) == (Verdict.WORKS, move.uci())
