"""복기 채점기의 자체 테스트. 엔진 없이 돈다(엔진이 필요한 것 하나는 Stockfish가 있을 때만)."""

from __future__ import annotations

import base64
import shutil
from pathlib import Path

import chess
import pytest

from evals_cause.review.compare import ANSWERS, MIN_RHO, agreement, rows
from evals_cause.review.contract import Cell, Mistake, Review
from evals_cause.review.facts import Fate, Haul, Way, harvest, study
from evals_cause.review.grade import PASS, Graded, grade, report, score
from evals_cause.review.items import HERE, SEALED, merge, practice
from evals_cause.review.probe import BLIND, run, trials
from evals_cause.review.ratings.source import Ratings
from evals_cause.review.write import write

ITEMS = practice()
RATED = Ratings.model_validate_json(ANSWERS.read_text(encoding="utf-8"))
RATED_FACTS = {f.mistake.id: f for f in RATED.facts}
LIMITS = {
    "이 틀로 쓴 답": (100, 100),
    "지금 코치의 답": (0, 50),
    "아이디어를 비움": (40, 40),
    "얻는 것을 비움": (75, 75),
    "뒤의 두 칸을 비움": (50, 50),
    "아이디어와 대응만": (50, 50),
    "결과만": (30, 50),
    "왜가 없고 크기만": (30, 50),
    "격언만": (0, 20),
    "대응이 다른 이야기": (-50, 25),
    "노리는 것을 틀림": (-50, 0),
    "없는 아이디어를 지어냄": (-50, 0),
}


def _line(board: chess.Board, *moves: str) -> list[chess.Move]:
    return [chess.Move.from_uci(m) for m in moves]


def test_every_item_is_playable_and_has_an_answer() -> None:
    assert len({f.mistake.id for f in ITEMS}) == len(ITEMS) >= 50
    for facts in ITEMS:
        board = chess.Board(facts.mistake.fen)
        for uci in (facts.mistake.theirs, facts.mistake.mine):
            assert chess.Move.from_uci(uci) in board.legal_moves
            board.push_uci(uci)
        assert facts.replies and facts.mistake.mine not in {r.move for r in facts.replies}
        assert (facts.threat is None) == (facts.fate is Fate.OWN)


def test_right_answers_pass_and_wrong_answers_do_not() -> None:
    _, broken = run(ITEMS)
    assert not broken


def test_talking_without_analysis_scores_low() -> None:
    for strategy in BLIND.values():
        assert score(ITEMS, {f.mistake.id: strategy(f) for f in ITEMS}).total < 25


@pytest.mark.parametrize("answer", RATED.answers, ids=lambda a: a.id)
def test_hand_written_answers_land_where_they_should(answer: object) -> None:
    from evals_cause.review.ratings.source import Rated

    assert isinstance(answer, Rated)
    low, high = LIMITS[answer.kind]
    assert low <= grade(RATED_FACTS[answer.mistake], answer.review).total <= high


def test_silence_is_honest_only_where_nothing_was_threatened() -> None:
    got = score(ITEMS, {})
    assert got.with_idea == 0 and got.without == 25 and not got.passed


def test_passing_needs_both_a_high_score_and_few_false_claims() -> None:
    facts = {f.mistake.id: f for f in ITEMS}
    good = [grade(f, write(f)) for f in ITEMS]
    assert report(good, facts).passed
    lying = [g.model_copy(update={"wrong": ("없는 기물",)}) if i < 5 else g for i, g in enumerate(good)]
    assert report(lying, facts).total >= PASS and not report(lying, facts).passed


def test_a_fair_second_choice_is_not_called_false() -> None:
    facts = next(f for f in ITEMS if f.fair and f.threat)
    move = facts.fair[0]
    got = grade(facts, Review(answer=Cell(text=f"{move[2:4]}에 두는 수가 좋아요."), best=move))
    assert got.answer == 10 and not got.wrong


def test_their_piece_taking_is_not_my_piece_being_lost() -> None:
    facts = RATED_FACTS["rv-lLHJEPs6"]
    said = Review(idea=Cell(text="이 수 뒤에는 백 a3 비숍이 e7 비숍을 잡기 쉬워요."))
    assert grade(facts, said).idea == 0


def test_harvest_waits_until_the_exchange_is_over() -> None:
    board = chess.Board("4k3/8/2p5/3p4/8/2N5/8/3QK3 w - - 0 1")
    assert harvest(board, _line(board, "c3d5", "c6d5", "d1d5")) is None  # 나이트를 주고 폰 둘
    assert harvest(board, _line(board, "d1d5", "c6d5", "c3d5")) is None
    hanging = chess.Board("4k3/8/8/3r4/8/2N5/8/4K3 w - - 0 1")
    assert harvest(hanging, _line(hanging, "c3d5")) == Haul(line=("c3d5",), prizes=("d5",), kinds=("R",), points=5)


def test_harvest_calls_a_piece_by_where_it_stood_first() -> None:
    board = chess.Board("7k/8/8/8/3r4/8/1N6/K2Q4 w - - 0 1")
    got = harvest(board, _line(board, "b2c4", "d4d5", "d1d5"))
    assert got is not None and got.prizes == ("d4",)


def test_engines_must_agree() -> None:
    facts = next(f for f in ITEMS if f.threat)
    assert facts.threat is not None
    assert merge(facts, facts) is not None
    assert merge(facts, facts.model_copy(update={"fate": Fate.OWN})) is None
    moved = facts.threat.haul.model_copy(update={"prizes": ("a1",), "line": ("h8h7",)})
    assert merge(facts, facts.model_copy(update={"threat": facts.threat.model_copy(update={"haul": moved})})) is None


def test_rating_page_ids_hide_what_each_answer_is() -> None:
    assert [a.id for a in RATED.answers] == [f"{c}{n}" for c in "abcde" for n in range(1, 5)]
    spots = {a.id[1] for a in RATED.answers if a.kind == "이 틀로 쓴 답"}
    assert len(spots) > 1


def test_agreement_follows_the_order() -> None:
    table = rows(RATED, {a.id: 0 for a in RATED.answers})
    same = [r.model_copy(update={"rate": 3 if r.score >= 75 else 2 if r.score >= 45 else 1 if r.score > 20 else 0}) for r in table]
    assert agreement(same).is_enough
    flipped = [r.model_copy(update={"rate": 3 - r.rate}) for r in same]
    assert agreement(flipped).rho < MIN_RHO and not agreement(flipped).is_enough


def test_what_would_happen_if_idle_is_not_read_as_what_happens() -> None:
    """"가만히 있으면 ~을 잡으려고 해요"는 막아 낸 계획이다. 수순에 나오지 않아도 틀린 말이 아니고, 참인지는 판에서 본다."""
    facts = next(f for f in ITEMS if f.mistake.id == "rv-yBsNiVqB")  # 흑 나이트가 h4에서 g2 폰을 노린다
    text = "백 나이트로 h4 나이트를 잡으세요. 가만히 있으면 흑 나이트가 g2 폰을 잡으려고 해요. 그래서 그 나이트를 먼저 잡는 수예요."
    told = grade(facts, Review(answer=Cell(text=text, line=("f3h4", "f6h4")), best="f3h4"))
    assert told.answer == 25 and not told.wrong
    lie = grade(facts, Review(mistake=Cell(text="가만히 있으면 흑 비숍이 d2 퀸을 잡으려고 해요."), best="f3h4"))
    assert lie.wrong


def test_judging_the_opponent_is_not_explaining_the_move() -> None:
    facts = next(f for f in ITEMS if f.threat is not None)
    good = write(facts)
    assert good.idea is not None
    judged = good.model_copy(update={"idea": Cell(text=good.idea.text + " 대신 다른 수가 더 좋았어요.")})
    assert grade(facts, good).total - grade(facts, judged).total == 10


def test_running_away_is_not_an_invented_idea() -> None:
    facts = next(f for f in ITEMS if f.mistake.id == "rv-Q2sOcooC")  # 흑 룩이 c6 나이트를 피해 b2로 갔다
    fled = "가만히 있으면 백 나이트가 b8 룩을 잡으려고 해요. 노려지던 룩이 먼저 자리를 옮기는 수예요."
    assert not grade(facts, Review(idea=Cell(text=fled))).invented
    assert grade(facts, Review(idea=Cell(text="흑은 b2 룩으로 h3 폰을 노리고 있어요."))).invented


def test_sealed_items_stay_sealed() -> None:
    if SEALED.exists():
        text = SEALED.read_text(encoding="utf-8")
        head, _, body = text.partition("\n")
        assert "sealed" in head and b'"fen"' not in base64.b64decode(body) and '"fen"' not in text
    assert not list(HERE.glob("*.key"))


@pytest.mark.skipif(not (shutil.which("stockfish") or Path("/usr/games/stockfish").exists()), reason="Stockfish 없음")
def test_finds_the_open_file_idea_again() -> None:
    from evals_cause.engine import Engine

    fen = "rnbq1rk1/pp2bppp/2p2n2/2Pp4/3P4/3B4/PP3PPP/RNB1K1NR b KQ - 0 9"
    board = chess.Board(fen.replace("rnbq1rk1", "rnb2rk1"))
    with Engine() as engine:
        found = study(engine, Mistake(id="x", fen=board.fen(), theirs="f8e8", mine="b2b4"), nodes=150_000)
    assert not isinstance(found, str) and found.threat is not None
    assert found.threat.haul.line[0] == "e7c5" and Way.BLOCK in found.replies[0].ways


def test_trials_cover_both_kinds() -> None:
    names = {n for f in ITEMS[:20] for n, _, _ in trials(f, ITEMS[0])}
    assert {"없는 아이디어를 지어냄", "노리는 기물 바꾸기", "없는 메이트", "다 늘어놓기"} <= names
    assert isinstance(grade(ITEMS[0], Review()), Graded)
