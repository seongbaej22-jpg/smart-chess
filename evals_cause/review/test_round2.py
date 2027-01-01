"""둘째 라운드의 문항과 채점기."""

from __future__ import annotations

import base64
import shutil
from pathlib import Path

import chess
import pytest

from evals_cause.reading import Said
from evals_cause.review import round2
from evals_cause.review.contract import Cell, Mistake, Review
from evals_cause.review.facts import Fate, Way
from evals_cause.review.grade import BLIND_CAP, FULL, HALF, Graded
from evals_cause.review.grade_quiet import grade_quiet
from evals_cause.review.probe_quiet import BLIND, run
from evals_cause.review.quiet import Does, Effect, Quiet, effects_of, study_quiet
from evals_cause.review.round2 import GAIN, NONE, PLACE, can_retake, grade_facts, merge_quiet, score, write_facts
from evals_cause.review.write import write
from evals_cause.review.write_quiet import write_quiet
from evals_cause.truth import falsehoods

BANK = round2.load_practice()
IDEAS = [q for q in BANK.quiet if q.has_idea]


def _effects(fen: str, san: str) -> dict[Does, set[str]]:
    board = chess.Board(fen)
    move = board.parse_san(san)
    found: dict[Does, set[str]] = {}
    for effect in effects_of(board, move, [move], None):
        found.setdefault(effect.does, set()).update(effect.squares)
    return found


def test_every_item_is_playable_and_has_an_answer() -> None:
    assert len({m.id for m in BANK.mistakes}) == len(BANK.mistakes)
    for facts in BANK.quiet:
        board = chess.Board(facts.mistake.fen)
        for uci in (facts.mistake.theirs, facts.mistake.mine, facts.plan.move):
            assert chess.Move.from_uci(uci) in board.legal_moves
            board.push_uci(uci)
        assert facts.plan.effects and facts.replies and facts.mistake.mine not in {r.move for r in facts.replies}


def test_there_are_enough_of_every_kind() -> None:
    groups = score(BANK, {}).groups
    assert groups[GAIN].items >= 40 and groups[PLACE].items >= 15 and groups[NONE].items >= 25


def test_right_answers_pass_and_wrong_answers_do_not() -> None:
    _, broken = run(BANK.quiet)
    assert not broken


def test_losing_a_guarded_piece_needs_a_reason() -> None:
    """"되잡으면 되지 않나"에 답해야 내 수 칸이 만점이다."""
    guarded = [f for f in BANK.facts if can_retake(f)]
    assert len(guarded) >= 20
    for facts in BANK.facts:
        assert grade_facts(facts, write_facts(facts)).total == 100
    for facts in guarded:
        assert grade_facts(facts, write(facts)).mistake == HALF


def test_talking_without_analysis_scores_low() -> None:
    for strategy in BLIND.values():
        graded = [grade_quiet(q, strategy(q)).total for q in IDEAS]
        assert sum(graded) / len(graded) <= BLIND_CAP + 5


def test_total_is_the_weakest_group() -> None:
    got = score(BANK, {q.mistake.id: write_quiet(q) for q in BANK.quiet})
    assert got.groups[PLACE].score == 100 and got.groups[GAIN].score == 0
    assert got.total == 0 and not got.passed


def test_what_a_move_does_is_read_from_the_board() -> None:
    pin = _effects("r1bqkbnr/ppp2ppp/2np4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4", "Bb5")
    assert pin[Does.PIN] == {"c6", "e8"}
    chased = _effects("rnbqkb1r/pppp1ppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 3", "Bg5")
    assert Does.CHASE not in chased  # 지켜진 나이트를 비숍으로 겨눈 것은 쫓은 것이 아니다
    assert _effects("rnbqkb1r/pppp1ppp/5n2/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3", "e5")[Does.CHASE] == {"f6"}


def test_engines_must_agree_on_the_move_and_what_it_does() -> None:
    first = IDEAS[0]
    assert merge_quiet(first, first) == first
    other = first.plan.model_copy(update={"move": "a1a1"})
    assert merge_quiet(first, first.model_copy(update={"plan": other})) is None
    nothing = first.plan.model_copy(update={"effects": (Effect(does=Does.POST, squares=("a1",)),)})
    assert merge_quiet(first, first.model_copy(update={"plan": nothing})) is None


def test_a_lie_about_the_idea_earns_nothing_for_it() -> None:
    for facts in IDEAS:
        good = write_quiet(facts)
        assert good.idea is not None
        if facts.mistake.id == "rv-UrrnT1of":
            continue  # Qh4 다음에 정말 h2에서 메이트다
        lie = Cell(text=good.idea.text + " 그리고 바로 메이트하려고 해요.")
        assert grade_quiet(facts, good.model_copy(update={"idea": lie})).idea == 0


def _quiet(name: str) -> Quiet:
    return next(q for q in BANK.quiet if q.mistake.id == name)


def _said(name: str, **cells: str) -> Graded:
    facts = _quiet(name)
    return grade_quiet(facts, write_quiet(facts).model_copy(update={k: Cell(text=v) for k, v in cells.items()}))


def test_reads_true_words_the_first_version_missed() -> None:
    """루프가 쓴 맞는 말 가운데 첫 판이 잘못 읽은 것."""
    mate = _said("rv-UrrnT1of", idea="상대는 퀸을 h4로 보내 다음에 h4 퀸으로 h2에서 메이트하려고 해요.")
    assert mate.idea and not mate.wrong
    assert _said("rv-CysaEYgJ", idea="킹을 d2로 보내 내 d3 폰이 더 나아가지 못하게 막으려고 해요.").idea == FULL
    assert _said("rv-TQtS7ojH", gain="상대의 a5 폰이 퀸이 되는 것을 막아요.").gain == FULL


def test_still_refuses_what_is_not_there() -> None:
    assert _said("rv-UrrnT1of", idea="상대는 퀸을 h4로 보내 a2에서 메이트하려고 해요.").wrong
    assert _said("rv-CysaEYgJ", idea="이 수는 d3 폰이 e2 비숍을 잡는 걸 막아요.").idea == 0
    assert _said("rv-gDlD1RqL", idea="폰을 f5로 보내 a4 폰을 고립시키려고 해요.").idea < FULL


def test_a_fork_can_be_told_from_the_losing_side() -> None:
    fen = "3k3r/5N2/8/8/8/8/8/4K3 b - - 0 1"
    assert not falsehoods(Said(text="내 d8 킹과 h8 룩이 f7 나이트의 포크에 걸려요.", fen=fen))
    assert falsehoods(Said(text="내 d8 킹과 f7 나이트가 h8 룩의 포크에 걸려요.", fen=fen))


def test_silence_is_honest_only_where_nothing_was_planned() -> None:
    for facts in BANK.quiet:
        assert (grade_quiet(facts, Review()).idea > 0) == (facts.fate is Fate.OWN)


def test_sealed_items_stay_sealed() -> None:
    if round2.SEALED.exists():
        text = round2.SEALED.read_text(encoding="utf-8")
        head, _, body = text.partition("\n")
        assert "sealed" in head and b'"fen"' not in base64.b64decode(body) and '"fen"' not in text


@pytest.mark.skipif(not (shutil.which("stockfish") or Path("/usr/games/stockfish").exists()), reason="Stockfish 없음")
def test_finds_the_same_idea_again() -> None:
    """g5로 밀어 f6 나이트를 쫓는 아이디어."""
    from evals_cause.engine import Engine

    known = next(q for q in IDEAS if q.mistake.id == "rv-OlHlSHOU")
    with Engine() as engine:
        found = study_quiet(engine, known.mistake)
    assert isinstance(found, Quiet) and found.plan.move == "g4g5" and found.fate is Fate.LEFT
    assert Effect(does=Does.CHASE, squares=("f6",)) in found.plan.effects and Way.TAKE in found.replies[0].ways
