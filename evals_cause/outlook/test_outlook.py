"""구도 채점기가 정한 대로 점수를 주는지 본다. 엔진 없이 연습용 문항의 정답만 쓴다."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest

from evals_cause.outlook.bank import PASS_WRONG, load_practice, score
from evals_cause.outlook.compare import answers, rows
from evals_cause.outlook.contract import Outlook
from evals_cause.outlook.facts import Facts, Kind, merge
from evals_cause.outlook.grade import PASS, Graded, grade
from evals_cause.outlook.probe import run
from evals_cause.outlook.run import claim_sealed
from evals_cause.outlook.write import causes, write
from evals_cause.vault import new_key, seal, unseal

# 사용자가 괜찮다고 한 세 설명(2027-01-01). 채점기는 적어도 이 셋을 합격시켜야 한다
APPROVED = {
    "ol-example-1": (
        "백이 e5로 나이트를 밀어내면 세 가지가 달라져요. 첫째, e5 폰이 d6과 f6을 지켜서 나이트가 f6으로 못 돌아와요. "
        "d4 폰도 c5와 e5를 지키니 d7 나이트는 b8과 f8로만 갈 수 있어요. 이게 공간 우위예요. "
        "둘째, e4가 비면서 d3 퀸이 h7을 바로 겨눠요. 나이트가 떠나서 h7은 이제 킹만 지켜요. "
        "셋째, 다음은 f4, f5, f6이에요. 그때 g7 폰은 잡아도, g6으로 피해도 더는 h6을 못 지켜요. "
        "킹 앞이 열린다는 건 이 h6이 비는 거예요. 흑은 a, b폰이 통과 폰이라 퀸이 없으면 오히려 좋아요. "
        "그래서 백은 퀸을 바꾸지 않고 서둘러야 해요."
    ),
    "ol-example-2": (
        "당장 얻는 건 없지만 백은 할 일이 많아요. 나이트를 c5나 f3으로 보내도 되고, a4로 퀸사이드를 밀어도 돼요. "
        "흑은 b4, d4, e5, f4 폰 때문에 a5, c5, d6, f6, g5에 기물을 놓기 어려워요. c8 비숍도 갈 곳이 d7뿐이에요. "
        "백은 서두를 필요 없이 기물을 더 좋은 자리로 옮기면 돼요."
    ),
    "ol-example-3": (
        "백의 c4, d4, e4 폰이 c5, d5, f5를 지켜서 흑 나이트와 비숍이 앞으로 나갈 칸이 적어요. "
        "기물이 많이 남을수록 흑은 자리가 모자라니, 백은 기물을 바꾸지 않는 편이 좋아요. "
        "그래서 흑은 exd4로 d4 폰을 없애려고 해요. 그러면 c5와 e5를 다시 쓸 수 있거든요."
    ),
}


@pytest.fixture(scope="module")
def items() -> dict[str, Facts]:
    return {f.position.id: f for f in load_practice()}


def said(items: dict[str, Facts], name: str, text: str) -> Graded:
    return grade(items[name], Outlook(text=text))


@pytest.mark.parametrize("name", APPROVED)
def test_approved_explanations_pass(items: dict[str, Facts], name: str) -> None:
    got = said(items, name, APPROVED[name])
    assert got.total >= PASS and not got.wrong


def test_golden_answers_pass_and_bad_answers_stay_under_their_ceilings(items: dict[str, Facts]) -> None:
    scores, broken = run(list(items.values()))
    assert broken == []
    assert max(scores["막연한 말만"]) == max(scores["비유만"]) == max(scores["점수만"]) == 0


def test_every_item_has_a_cause_and_no_material_edge(items: dict[str, Facts]) -> None:
    for facts in items.values():
        assert causes(facts)
        assert 60 <= facts.cp <= 220
        assert chess.Board(facts.position.fen).is_valid()


def test_false_statement_costs_points(items: dict[str, Facts]) -> None:
    good = said(items, "ol-example-1", APPROVED["ol-example-1"])
    bad = said(items, "ol-example-1", APPROVED["ol-example-1"] + " 백의 d4 폰이 a8을 지켜요.")
    assert bad.wrong and bad.total <= good.total - 25


def test_going_to_guard_is_not_guarding(items: dict[str, Facts]) -> None:
    board = chess.Board(items["ol-example-1"].position.fen)
    knight = next(s for s in chess.SQUARES if board.piece_type_at(s) == chess.KNIGHT)
    far = next(chess.square_name(s) for s in chess.SQUARES if not board.attacks_mask(knight) & chess.BB_SQUARES[s] and s != knight)
    name = chess.square_name(knight)
    assert said(items, "ol-example-1", f"{name} 나이트가 {far}을 지켜요.").wrong
    assert not said(items, "ol-example-1", f"{name} 나이트가 {far}을 지키러 가는 데 2수 걸려요.").wrong


def test_engines_must_agree_on_the_better_side(items: dict[str, Facts]) -> None:
    facts = items["ol-example-1"]
    flipped = facts.model_copy(update={"leader": not facts.leader})
    assert merge(facts, flipped) is None


def test_piece_placement_must_beat_a_free_move(items: dict[str, Facts]) -> None:
    """상대 기물을 옮겨 주는 것은 한 수를 거저 주는 것이기도 하다."""
    for facts in items.values():
        tempo = next((s.low for s in facts.supports if s.kind is Kind.TEMPO), 0.0)
        for support in facts.supports:
            if support.kind is Kind.THEIRS and support.is_main:
                assert support.low >= tempo + 0.25


def test_score_passes_only_without_many_falsehoods(items: dict[str, Facts]) -> None:
    facts = list(items.values())
    good = {f.position.id: write(f) for f in facts}
    assert score(facts, good).passed
    lies = int(len(facts) * PASS_WRONG) + 1
    for f in facts[:lies]:
        pawn = next(s for s in chess.SQUARES if chess.Board(f.position.fen).piece_type_at(s) == chess.PAWN)
        far = "a1" if chess.square_file(pawn) > 3 else "h1"
        good[f.position.id] = Outlook(text=f"{good[f.position.id].text} {chess.square_name(pawn)} 폰이 {far}을 지켜요.")
    got = score(facts, good)
    assert got.wrong == lies and not got.passed


def test_rating_answers_cover_the_scale(items: dict[str, Facts]) -> None:
    """사용자가 평가할 글에는 높은 답과 낮은 답이 다 있고, 같은 판의 글이 잇달아 나오지 않는다."""
    given = answers()
    table = rows({a.id: 0 for a in given})
    assert len(table) == 12
    assert sum(r.score >= 75 for r in table) >= 3 and sum(r.score <= 25 for r in table) >= 3
    assert all(a.position != b.position for a, b in zip(given, given[1:], strict=False))


def test_sealed_set_is_used_once(tmp_path: Path) -> None:
    sealed, ledger = tmp_path / "sealed.txt", tmp_path / "runs.jsonl"
    key = new_key()
    sealed.write_text(seal("문항", key), encoding="utf-8")
    assert unseal(sealed.read_text(encoding="utf-8"), key) == "문항"
    sha = claim_sealed(ledger, sealed)
    ledger.write_text(f'{{"sha": "{sha}"}}\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        claim_sealed(ledger, sealed)


def rated(items: dict[str, Facts], name: str) -> Graded:
    answer = next(a for a in answers() if a.id == name)
    return grade(items[answer.position], answer.said)


def test_answer_without_a_cause_is_capped(items: dict[str, Facts]) -> None:
    """사용자는 사실과 계획만 맞고 까닭이 없는 글(o06)을 0으로 평가했다."""
    assert rated(items, "o06").total <= 40


def test_facts_must_lead_somewhere(items: dict[str, Facts]) -> None:
    """ "e4 폰이 f5를 지켜요"에서 멈추면 "뭐 어쩌라는 건지 모르겠다"가 남는다(o05의 메모)."""
    got = rated(items, "o05")
    assert got.ground < 25 and any("그래서 무엇이 좋은지는 빠짐 (b3, e4)" in n for n in got.notes)
    alone = said(items, "ol-example-1", "백의 d4 폰이 c5를 지켜요.")
    led = said(items, "ol-example-1", "백의 d4 폰이 c5를 지켜서 흑 나이트가 c5로 못 가요.")
    assert alone.ground == 0 < led.ground


def test_outpost_is_checked_on_the_board(items: dict[str, Facts]) -> None:
    knight = "백은 f3 나이트를 e5로 보내요. d4 폰이 지켜 줘서 e5 나이트는 전초기지에 서요."
    assert not said(items, "ol-L5CJP73l", knight).wrong
    assert "전초기지가 아님" in said(items, "ol-L5CJP73l", "백은 f3 나이트를 h4로 보내요. h4는 전초기지예요.").wrong


def test_open_file_and_loose_pawn_are_checked(items: dict[str, Facts]) -> None:
    assert not said(items, "ol-HGZAoSjG", "흑은 g파일이 열려 있어요. h6 폰을 지켜 주는 기물이 없어요.").wrong
    assert said(items, "ol-HGZAoSjG", "c파일이 열려 있어요.").wrong
    assert said(items, "ol-HGZAoSjG", "e5 폰을 지켜 주는 기물이 없어요.").wrong
