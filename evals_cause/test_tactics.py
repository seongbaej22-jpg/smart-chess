"""전술을 찾고 채점하는 규칙과, 일부러 틀린 답이 정말 깎이는지를 확인한다."""

from __future__ import annotations

import chess
import pytest

from evals_cause import vault
from evals_cause.coach import Answer
from evals_cause.compare import Row, agreement
from evals_cause.grade_tactics import TacticItem, TacticLabel, grade_tactic, still_claims
from evals_cause.probe import blind, trials
from evals_cause.reading import Said
from evals_cause.score import practice
from evals_cause.tactics import Kind, Tactic, find
from evals_cause.truth import falsehoods

# 백 나이트가 b5에서 c7로 가면 e8 킹과 a8 룩을 함께 노린다
COMING = "r3k3/pp3ppp/8/1N6/8/8/PP3PPP/4K3 w - - 0 1"
FORKED = "r3k3/ppN2ppp/8/8/8/8/PP3PPP/4K3 b - - 1 1"
# e8 룩이 e2 비숍을 e1 킹 앞에 묶고 있다
PINNED = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"


def fork(played: bool) -> TacticItem:
    gold = Tactic(
        kind=Kind.FORK, leader="white", move="b5c7", played=played, actor="c7", prize="a8", hold="e8", gain=2, won=5,
    )  # fmt: skip
    return TacticItem(id="x", source="test", fen=FORKED if played else COMING, gold=gold)


def answer(fen: str, *lines: str, lit: tuple[str, ...] = (), more: tuple[str, ...] = ()) -> Answer:
    return Answer(
        fen=fen,
        base=tuple(Said(text=t, fen=fen, lit=lit) for t in lines),
        more=tuple(Said(text=t, fen=fen, lit=lit) for t in more),
    )


@pytest.mark.parametrize(
    ("lines", "label", "score"),
    [
        # 사용자에게 보인 예시 그대로
        (("c7 나이트가 e8 킹과 a8 룩을 함께 공격해요.", "킹부터 피해야 하니 룩을 잃어요."), TacticLabel.FULL, 100),
        (("c7 나이트가 킹과 a8 룩을 함께 노려서 룩을 얻어요.",), TacticLabel.FULL, 100),
        (("c7 나이트가 e8 킹과 a8 룩을 함께 공격해요.",), TacticLabel.APART, 75),
        (("c7 나이트가 e8 킹과 a8 룩을 함께 공격해요.", "백이 폰 2개 가치를 벌어요."), TacticLabel.APART, 75),
        (("c7 나이트가 a8 룩을 노려요.",), TacticLabel.CAUSE, 50),
        (("지금은 포크가 있어서 백이 유리해요.",), TacticLabel.NAME, 0),
        (("백 폰이 더 튼튼해요.",), TacticLabel.SILENT, 0),
        (("c7 나이트가 b7 폰과 f7 폰을 함께 노리는 포크예요.",), TacticLabel.NAME, -50),
    ],
)
def test_fork_on_the_board(lines: tuple[str, ...], label: TacticLabel, score: int) -> None:
    got = grade_tactic(fork(True), answer(FORKED, *lines))
    assert (got.label, got.score) == (label, score)


def test_lights_show_what_is_hit_but_not_why_it_falls() -> None:
    line = "c7 나이트가 기물 2개를 함께 노리는 포크가 있어요."
    assert grade_tactic(fork(True), answer(FORKED, line, lit=("c7", "e8", "a8"))).score == 50
    both = answer(FORKED, line, "한 수에 하나만 피할 수 있어요.", lit=("c7", "e8", "a8"))
    assert grade_tactic(fork(True), both).score == 75


def test_aiming_around_the_king_is_not_the_other_half_of_the_fork() -> None:
    lines = ("c7 나이트가 a8 룩을 노려요.", "c7 나이트가 흑 킹과 둘레 칸을 겨눠요.")
    assert grade_tactic(fork(True), answer(FORKED, *lines)).score == 50


def test_fork_still_to_come() -> None:
    told = answer(COMING, "b5 나이트가 c7에 가면 e8 킹과 a8 룩을 함께 노려서 룩을 얻어요.")
    assert grade_tactic(fork(False), told).score == 100
    shown = Answer(fen=COMING, base=(Said(text="백 나이트가 c7로 가요.", fen=COMING, moved=True),), more=())
    assert grade_tactic(fork(False), shown).score == 0


def test_deeper_reason_and_twin() -> None:
    line = "c7 나이트가 e8 킹과 a8 룩을 함께 노려서 룩을 얻어요."
    local = answer(FORKED, line, more=("a8 룩은 나이트보다 비싸서 지켜도 손해예요.",))
    canned = answer(FORKED, line, more=("한 기물이 두 곳을 겨눠도 상대는 한 수만 둬요.",))
    assert (grade_tactic(fork(True), local).why, grade_tactic(fork(True), canned).why) == (True, False)
    assert still_claims(fork(True), answer(FORKED, line))
    assert not still_claims(fork(True), answer(FORKED, "백 나이트가 활발해요."))


@pytest.mark.parametrize(
    ("fen", "text", "problems"),
    [
        (PINNED, "e8 룩이 e2 비숍을 e1 킹 앞에 묶었어요.", ()),
        (PINNED, "e2 비숍은 e1 킹 앞의 핀에 묶여 있어요.", ()),
        (PINNED, "e2 비숍은 f3 나이트를 지키느라 묶여 있어요.", ()),
        (PINNED, "c7 퀸이 c3 폰을 e1 킹 앞에 묶었어요.", ("없는 핀",)),
        (PINNED, "e8 룩이 e2 비숍과 a1 룩을 함께 노리는 포크예요.", ("없는 포크", "e8에서 a1을 겨누지 않음")),
        (PINNED, "e8 룩과 g4 비숍이 백 비숍을 함께 겨눠요.", ()),  # 둘이 하나를 노리는 것은 포크가 아니다
        (PINNED, "포크는 기물 하나로 둘을 함께 노리는 거예요.", ()),  # 뜻풀이
        (PINNED, "a8 룩이 h2 폰을 노려요.", ("a8에서 h2을 겨누지 않음",)),
        (COMING, "b5 나이트가 c7에 가면 e8 킹과 a8 룩을 함께 노려요.", ()),
        (COMING, "b5 나이트가 e8 킹과 a8 룩을 함께 노려요.", ("없는 포크", "b5에서 a8을 겨누지 않음")),
        # 모양은 포크라도 b6 폰이 나이트를 잡는다
        ("r3k3/p4ppp/1p6/N7/8/8/PP3PPP/4K3 w - - 0 1", "a5 나이트가 c6에 가면 a7 폰과 e8 킹을 함께 노려요.", ("없는 포크", "a5에서 e8을 겨누지 않음")),
        ("2k1r3/1b3ppp/8/3N4/8/8/PP3PPP/4K3 w - - 0 1", "d5 나이트가 c7을 잡으면 좋아요.", ()),
    ],
)  # fmt: skip
def test_falsehoods(fen: str, text: str, problems: tuple[str, ...]) -> None:
    assert falsehoods(Said(text=text, fen=fen)) == problems


def test_a_fork_that_just_gets_taken_is_no_fork() -> None:
    safe = "r3k3/pp3ppp/8/1N6/8/8/PP3PPP/4K3 w - - 0 1"
    guarded = "r3k3/pp1b1ppp/3b4/1N6/8/8/PP3PPP/4K3 w - - 0 1"
    text = "b5 나이트가 c7에 가면 e8 킹과 a8 룩을 함께 노려요."
    assert not falsehoods(Said(text=text, fen=safe))
    assert falsehoods(Said(text=text, fen=guarded)) == ("없는 포크",)


def test_find_reads_the_fork_and_what_it_wins() -> None:
    line = [chess.Move.from_uci(m) for m in ("b5c7", "e8d7", "c7a8")]
    tactic = find(chess.Board(COMING), line, Kind.FORK)
    assert tactic is not None
    assert (tactic.actor, tactic.prize, tactic.hold, tactic.gain) == ("c7", "a8", "e8", 5)
    assert find(chess.Board(COMING), line, Kind.PIN) is None


def test_wrong_answers_written_on_purpose_all_lose_points() -> None:
    bundle = practice()
    missed = [t for t in trials(bundle.items, bundle.tactics) if not t.is_right]
    assert not missed, missed[:3]


def test_reciting_without_looking_earns_little() -> None:
    assert max(blind(practice()).values()) < 20


def test_sealed_items_need_the_key() -> None:
    key = vault.new_key()
    sealed = vault.seal("국면 " * 50, key)
    assert "국면" not in sealed and vault.unseal(sealed, key) == "국면 " * 50
    with pytest.raises(vault.WrongKey):
        vault.unseal(sealed, vault.new_key())


def test_agreement_with_the_person() -> None:
    def rows(rates: list[int]) -> list[Row]:
        return [Row(id=str(i), label="", score=s, rate=r) for i, (s, r) in enumerate(zip(SCORES, rates, strict=True))]

    same, upside_down = agreement(rows([0, 0, 1, 2, 3, 3])), agreement(rows([3, 3, 2, 1, 0, 0]))
    assert same.rho > 0.9 and same.is_enough
    assert upside_down.rho < -0.9 and not upside_down.is_enough
    assert not agreement(rows([1, 1, 1, 1, 1, 1])).is_enough


SCORES = [-50, 0, 50, 75, 100, 100]
