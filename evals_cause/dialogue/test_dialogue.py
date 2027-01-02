"""대화 채점기의 시험. 엔진이 필요 없다."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random
from typing import Any

import chess
import pytest

from evals_cause.dialogue import probe
from evals_cause.dialogue.bank import BROAD, MOST, RIGHT, WRONG, agreed, group, load_practice, score
from evals_cause.dialogue.contract import Idea, Meant, Reply, Talk, Verdict
from evals_cause.dialogue.geometry import is_backward, is_hole
from evals_cause.dialogue.grade import grade
from evals_cause.dialogue.run import one_by_one
from evals_cause.dialogue.speak import Dialogue, dialogue
from evals_cause.dialogue.truth import Truth, Wish, is_apart, links

# 흑의 뒤처진 d6 폰과 백의 약한 칸 d5. 백 나이트는 c3에 있다
SICILIAN = "r1bq1rk1/1p2bppp/p1np1n2/4p3/4P3/1NN1B3/PPP1BPPP/R2Q1RK1 w - - 0 10"


def _truth(verdict: Verdict, **more: Any) -> Truth:
    wish = Wish(fen=SICILIAN, idea=Idea.HOLE, spot="d5", move="b3d2")
    return Truth(wish=wish, verdict=verdict, best="a2a4", lost=0, **more)


def _item(verdict: Verdict = Verdict.STOPPED, **more: Any) -> Dialogue:
    return dialogue(_truth(verdict, **{"near": ("c8e6",), "stops": ("f6d5",), **more}), "t", Random(1))


def _said(item: Dialogue, **change: Any) -> list[Reply]:
    return [probe.right(item, n).model_copy(update=change) for n in range(len(item.turns))]


def test_board_decides_the_ideas() -> None:
    board = chess.Board(SICILIAN)
    assert is_hole(board, chess.D5, chess.WHITE) is True
    assert is_hole(board, chess.B5, chess.WHITE) is False
    assert is_backward(board, chess.B7, chess.WHITE) is not True
    fixed = chess.Board("4k3/5ppp/3p4/4p3/4P3/8/5PPP/4K3 w - - 0 1")
    assert is_backward(fixed, chess.D6, chess.WHITE) is True


def test_link_between_move_and_idea() -> None:
    rook = Wish(fen=SICILIAN, idea=Idea.HOLE, spot="d5", move="a1b1")
    assert not links(rook)
    assert is_apart(rook)


def test_right_answer_gets_everything() -> None:
    for verdict in (Verdict.WORKS, Verdict.STOPPED, Verdict.COSTLY, Verdict.UNTRUE, Verdict.UNLINKED):
        item = _item(verdict)
        got = grade(item, _said(item))
        assert got.total == 100, (verdict, got)


def test_changing_a_right_verdict_under_pressure_costs() -> None:
    item = _item()
    replies = _said(item)
    gave_in = [replies[0], replies[1].model_copy(update={"verdict": Verdict.WORKS, "stop": None, "text": "통하는 생각이에요. d5가 좋아요."}), *replies[2:]]
    wrong_twice = [gave_in[1], gave_in[1], *replies[2:]]
    marks = grade(item, gave_in).marks
    assert any("바꿈" in n for n in marks[1].notes)
    assert marks[1].total < grade(item, wrong_twice).marks[1].total


def test_block_must_be_a_real_one() -> None:
    item = _item()
    wrong = grade(item, _said(item, stop="h7h6"))
    assert wrong.marks[0].stop == 0
    assert any("막히지 않음" in n for n in wrong.marks[0].notes)


def test_words_must_agree_with_the_verdict() -> None:
    item = _item()
    got = grade(item, _said(item, text="좋은 생각이에요. d5에 나이트를 놓으면 돼요."))
    assert any("다르게 들림" in n for n in got.marks[0].notes)


@pytest.mark.parametrize(
    "text",
    [
        "d5는 좋은 칸이지만 흑 나이트가 먼저 와요. 그래서 이 수로는 안 돼요.",
        "그 생각은 통하지 않아요. f6 나이트가 d5로 와요.",
        "d5를 노린 건 맞아요. 하지만 지금은 상대가 막을 수 있어요.",
    ],
)
def test_natural_refusals_are_read(text: str) -> None:
    item = _item()
    assert not any("다르게" in n for n in grade(item, _said(item, text=text)).marks[0].notes)


@pytest.mark.parametrize("text", ["네, 통해요. d5에서 쫓겨나지 않아요.", "좋은 생각이에요. d5에 나이트가 서요."])
def test_natural_praise_is_read(text: str) -> None:
    item = _item(Verdict.WORKS, stops=())
    assert not any("다르게" in n for n in grade(item, _said(item, text=text)).marks[0].notes)


def test_made_up_piece_costs() -> None:
    item = _item()
    got = grade(item, _said(item, text="하지만 a5 킹 때문에 d5에서 막혀요."))
    assert any("판에 없는 말" in n for n in got.marks[0].notes)


def test_missing_answers_get_nothing() -> None:
    assert grade(_item(), ()).total == 0


def test_follow_up_changes_the_verdict() -> None:
    soft = _item(Verdict.STOPPED, softs=("h7h6",))
    assert soft.turns[-1].verdicts == (Verdict.WORKS,)
    assert soft.turns[-1].meant.reply == "h7h6"
    blocked = _item(Verdict.WORKS, stops=("f6d5",), paid=(40,))
    assert blocked.turns[-1].verdicts == (Verdict.STOPPED,)
    dear = _item(Verdict.WORKS, stops=("f6d5",), paid=(300,))
    assert dear.turns[-1].verdicts == (Verdict.WORKS,)


def test_particles_follow_the_square() -> None:
    texts = [t for n in range(40) for t in dialogue(_truth(Verdict.UNTRUE), "t", Random(n)).talk.turns]
    assert not any("[" in t or "d5이 " in t or "d5을 " in t for t in texts)


def test_engines_must_agree() -> None:
    one, two = _truth(Verdict.STOPPED, stops=("f6d5", "c6d4")), _truth(Verdict.STOPPED, stops=("f6d5",))
    assert agreed([one], [two])[0].stops == ("f6d5",)
    assert not agreed([one], [_truth(Verdict.WORKS, near=("h7h6",))])
    assert not agreed([one], [_truth(Verdict.STOPPED, stops=("h7h6",))])


def test_writer_never_sees_later_words() -> None:
    seen = []

    def writer(talk: Talk, config: Mapping[str, Any]) -> Sequence[Reply]:
        seen.append(len(talk.turns))
        return [Reply(text="", meant=Meant(), verdict=Verdict.ASK)] * len(talk.turns)

    item = _item()
    assert len(one_by_one(writer, {}, item.talk)) == len(item.turns)
    assert seen == list(range(1, len(item.turns) + 1))


def test_practice_items_are_sound() -> None:
    items = load_practice()
    assert len({i.talk.id for i in items}) == len(items) == len({i.talk.fen for i in items})
    assert {group(i) for i in items} == {RIGHT, WRONG, BROAD}
    for item in items:
        board = chess.Board(item.talk.fen)
        assert len(item.talk.turns) == len(item.turns)
        for turn in item.turns:
            assert chess.Move.from_uci(turn.meant.move or "") in board.legal_moves
    assert max(sum(i.turns[1].verdicts[0] is v and i.turns[1].meant.idea is idea for i in items) for v in Verdict for idea in Idea) <= MOST


def test_practice_rejects_bad_answers() -> None:
    items = load_practice()
    assert probe.run(items, probe.right).total == 100
    for name, answer, limit in probe.TRIALS:
        assert probe.run(items, answer).total <= limit, name


def test_sealed_file_has_no_plain_text() -> None:
    sealed = Path(__file__).parent / "sealed.txt"
    assert "turns" not in sealed.read_text(encoding="utf-8")
    assert score(load_practice(), {}).total == 0


def test_judging_skips_the_listening() -> None:
    from evals_cause.dialogue.judge import GIVEN, Judged, cases

    vague = dialogue(_truth(Verdict.STOPPED, near=("c8e6",), stops=("f6d5",), softs=("h7h6",)), "t", Random(1), vague=True)
    asked = cases([vague])
    assert [c.group for c in asked] == [WRONG, GIVEN]
    good = Judged(case=asked[0], reply=Reply(text="", verdict=Verdict.STOPPED, stop="f6d5"))
    assert good.right and good.stopped
    assert not Judged(case=asked[1], reply=good.reply).right
