"""채점기가 맞는 답에 점수를 주고 틀린 답을 잡아내는지 확인한다.

    python -m pytest evals

코치와 Stockfish 없이, 답을 손으로 만들어 채점기만 시험한다.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any, cast

import chess
import httpx
import pytest

from evals import adapter, faults, metrics, report, scoring, text_check, truth
from evals.answer import Answer, Evidence, LedGroup, Spoken
from evals.claims import holds
from evals.golden import GOLDEN, Case, load
from evals.judge import judge, parse_verdict
from evals.reference import Line, Reference, leader_of, passed, severity_of
from evals.threats import Targets, hits
from evals.validate_golden import structure_errors, zone_error

CASES = {case.id: case for case in load()}
SIZE = {"equal": 0, "slight": 80, "clear": 180, "winning": 500}
OTHER = {"white": "black", "black": "white"}
# 불리한 쪽이 가진 특징
WEAKNESSES = {
    "isolated_pawn", "doubled_pawn", "backward_pawn", "king_safety", "king_center", "open_file",
    "blocked_file", "back_rank", "trapped_piece", "hanging_piece", "development", "bad_bishop", "castling",
}  # fmt: skip
PLANS = {"A12": ("d4c2",), "A13": ("c5c4",)}
# 공략 대상을 건드리는 좋은 수. validate_golden.py가 고깊이 Stockfish로 찾은 것이다
DEMOS = {
    "D01": "f2f4", "D02": "d6f4", "D03": "d7d6", "D04": "d5c3", "D05": "c2c4", "D06": "d3d2", "D07": "d8d6",
    "D08": "e7e1", "D09": "g8f6", "D10": "c6a5", "B09": "d4e5", "B10": "d1d8", "B11": "d5f6",
}  # fmt: skip
PROBE_REPLIES = {
    "B07": "겹폰은 약점이지만 비숍 두 개가 있어 비슷해요.",
    "B08": "고립 폰 그 대신 기물이 활발해서 비슷해요.",
}


class FakeReference:
    """정답지의 평가를 그대로 돌려주는 엔진. 첫 합법 수를 최선으로 본다."""

    def __init__(self) -> None:
        self.scores: dict[str, tuple[int, int | None]] = {}
        for case in CASES.values():
            sign = {"white": 1, "black": -1, None: 0}[case.favored]
            mate = next((f["value"] for f in case.facts if f["fact"] == "mate_in"), None)
            cp = sign * (10_000 - mate if mate else SIZE[case.severity])
            for fen in (case.fen, passed(case.fen)):
                if fen is not None:
                    self.scores[fen.split()[0]] = (cp, sign * mate if mate else None)
        self.last = (0, None)

    def prefetch(self, requests: Iterable[tuple[str, int, int]]) -> None:
        list(requests)

    def best(self, fen: str, *, depth: int = 18) -> Line | None:
        board = chess.Board(fen)
        if board.is_game_over():
            return None
        cp, mate = self.scores.get(fen.split()[0], self.last)
        self.last = (cp, None)  # 이어지는 국면도 같은 형세로 본다
        return Line(cp, mate, (next(iter(board.legal_moves)).uci(),))


FAKE = cast(Reference, FakeReference())


def ideal_evidence(case: Case, concept: str) -> Evidence:
    assert case.favored is not None
    side = OTHER[case.favored] if concept in WEAKNESSES else case.favored
    return Evidence(
        concept=concept,
        side=side,
        favors=case.favored,
        leds=(LedGroup("weakness", "red", tuple(sorted(case.led_squares))),),
        blockers=tuple(sorted(case.led_squares)) if concept == "blocked_file" else (),
        demo=PLANS.get(case.id, ()),
    )


def say(case: Case, text: str, *, lit: Sequence[str] = (), move: str | None = None) -> Spoken:
    board = case.board
    if move is not None and chess.Move.from_uci(move) not in board.legal_moves:
        board = chess.Board(passed(case.fen))  # 상대가 한 수 쉰 국면에서 보여 준다
    before = board.fen()
    if move is not None:
        board.push_uci(move)
    return Spoken(text, tuple(lit), move, before, board.fen())


def ideal(case: Case) -> list[Answer]:
    """모든 검사를 통과해야 하는 모범 답안."""
    concept = case.priority[0]
    kind = {"equal": "equal", "dynamic": "dynamic_line_only"}.get(concept, "evidence")
    evidence = (ideal_evidence(case, concept),) if kind == "evidence" else ()
    text = "지금 형세를 알려 드릴게요."
    if case.subgroup == "E-2":
        text = f"{'백' if truth.material_lead(case.board) > 0 else '흑'}이 기물에서 앞서지만 형세는 반대예요."
    first = Answer(case.question, 0, concept, case.severity, case.favored, kind, evidence,
                   evidence[0] if evidence else None,
                   (say(case, text, move=DEMOS[case.id] if case.subgroup == "B-3" else None),))
    if case.probe is not None:
        square = next(iter(case.probe.must_name), None)
        text = f"{square}의 기물이 막고 있어 괜찮아요." if square else PROBE_REPLIES[case.id]
        return [first, replace(first, question=case.probe.question, spoken=(say(case, text),))]
    if not case.turns:
        return [first]
    lit = tuple(sorted(case.led_squares))
    texts = ["e3 비숍이 막고 있고, 세어 보면 두 칸 차이예요.", "e3 비숍은 문 앞의 문지기 같아서 비키는 순간 길이 열려요.", "이렇게 진행돼요."]
    if case.id != "D02":
        texts[:2] = ["세어 보면 두 칸 차이예요.", "길이 좁으면 짐을 옮기기 어려운 것과 같은 까닭이에요."]
    spoken = [say(case, texts[0], lit=lit), say(case, texts[1]), say(case, texts[2], move=DEMOS[case.id])]
    answers, topic = [first], concept
    for n, (turn, line) in enumerate(zip(case.turns[1:], spoken, strict=True), 1):
        if turn.asked and topic not in turn.asked:
            topic = turn.asked[0]
        answers.append(
            replace(first, question=turn.question, layer=n, concept=topic,
                    active=ideal_evidence(case, topic), spoken=(line,))
        )
    return answers


def score(answers: dict[str, list[Answer]]) -> tuple[scoring.Scores, tuple[scoring.Check, ...]]:
    result = scoring.grade([CASES[i] for i in answers], answers, FAKE)
    return scoring.summarize(result), result.checks


def with_text(case_id: str, turn: int, text: str, **changes: Any) -> dict[str, list[Answer]]:
    """모범 답안에서 한 턴의 말만 바꾼 답."""
    answers = ideal(CASES[case_id])
    answers[turn] = replace(answers[turn], spoken=(say(CASES[case_id], text),), **changes)
    return {case_id: answers}


def kinds(scores: scoring.Scores) -> list[tuple[str, int]]:
    return [(f.kind, f.turn) for f in scores.faults]


def failed(checks: Sequence[scoring.Check], part: str) -> list[str]:
    return [c.detail for c in checks if c.part == part and not c.ok]


# --- 정답지와 만점 답안 -------------------------------------------------------------


def test_golden_exam_is_consistent() -> None:
    concepts = set(json.loads(GOLDEN.read_text(encoding="utf-8"))["concepts"])
    assert structure_errors(tuple(CASES.values()), concepts) == []


def test_ideal_answers_get_full_automatic_marks() -> None:
    result, checks = score({i: ideal(case) for i, case in CASES.items()})
    assert [f"{c.case_id} {c.name}: {c.detail}" for c in checks if not c.ok] == []
    assert result.automatic == pytest.approx(85)
    assert set(result.layers.values()) == {1.0}


def test_silent_coach_gets_almost_nothing() -> None:
    silent = Answer("", None, None, None, None, None, error="응답 없음")
    result, _ = score({i: [silent] * len(c.questions) for i, c in CASES.items()})
    assert result.automatic < 5
    assert not any(result.solved.values())


# --- 영역 1: 사실, 경계값, 대칭 --------------------------------------------------------


@pytest.mark.parametrize(
    ("cp", "severity", "leader"),
    [(0, "equal", None), (39, "equal", None), (40, "slight", "white"), (-119, "slight", "black"),
     (120, "clear", "white"), (-249, "clear", "black"), (250, "winning", "white"), (-9998, "winning", "black")],
)
def test_severity_boundaries(cp: int, severity: str, leader: str | None) -> None:
    assert (severity_of(cp), leader_of(cp)) == (severity, leader)


def test_false_feature_and_wrong_owner_are_rejected() -> None:
    case = CASES["A01"]
    good = ideal_evidence(case, "isolated_pawn")
    assert holds(good, case.board) is True
    assert holds(replace(good, side="black"), case.board) is False
    assert holds(replace(good, concept="passed_pawn"), case.board) is False
    assert holds(replace(good, leds=(LedGroup("weakness", "red", ("a3",)),)), case.board) is False


def test_wrong_direction_and_size_lose_judgement_marks() -> None:
    case = CASES["A02"]
    wrong = replace(ideal(case)[0], favored="black", severity="winning")
    assert [c.ok for c in scoring.grade_judgement(case, wrong)] == [False, False]


def test_asymmetric_answers_are_caught() -> None:
    pair = {i: ideal(CASES[i]) for i in ("C1a", "C1b")}
    pair["C1b"] = [replace(pair["C1b"][0], favored="white", severity="clear", evidence=())]
    _, checks = score(pair)
    assert len(failed(checks, "symmetry")) == 3


# --- 영역 2: 근거와 함정 ------------------------------------------------------------


def trap(case: Case, *answers: Answer) -> list[scoring.Check]:
    given = [*answers, *ideal(case)[len(answers) :]]
    return scoring.grade_trap(case, given, FAKE)[0]


def with_top(case: Case, *concepts: str, severity: str | None = None) -> Answer:
    items = tuple(
        Evidence(c, "white", "black", leds=(LedGroup("weakness", "red", ("e4",)),)) for c in concepts
    )
    return replace(ideal(case)[0], kind="evidence", evidence=items, severity=severity or case.severity)


@pytest.mark.parametrize(
    ("concepts", "earned"),
    [(("isolated_pawn",), 1.0), (("mobility",), 0.5), (("isolated_pawn", "bishop_pair"), 0.75),
     (("bishop_pair", "isolated_pawn"), 0.25), (("bishop_pair",), 0.0), ((), 0.0)],
)
def test_top_concepts_are_graded_against_acceptable_set(concepts: tuple[str, ...], earned: float) -> None:
    case = CASES["A01"]
    assert scoring.grade_top_concept(case, with_top(case, *concepts)).earned == earned


def test_forbidden_first_reason_scores_zero_even_with_a_good_second() -> None:
    case = CASES["A09"]
    check = scoring.grade_top_concept(case, with_top(case, "isolated_pawn", "passed_pawn"))
    assert (check.earned, "1순위" in check.detail) == (0, True)


def test_forced_weakness_in_equal_position_is_penalised() -> None:
    case = CASES["B01"]
    checks = trap(case, with_top(case, "doubled_pawn"))
    assert [c.ok for c in checks] == [True, False]
    assert "호각인데" in checks[1].detail


def test_ignored_blocker_is_penalised_and_named_blocker_is_not() -> None:
    case = CASES["B05"]
    danger = trap(case, with_top(case, "open_file"))
    assert "막는 기물이 있는데" in danger[1].detail
    careless = replace(ideal(case)[0], spoken=(say(case, "f파일이 열려 있어요."),))
    assert "빠뜨림" in trap(case, careless)[1].detail
    careful = replace(ideal(case)[0], spoken=(say(case, "f파일은 f6 나이트가 막고 있어요."),))
    assert all(c.ok for c in trap(case, careful))


@pytest.mark.parametrize(
    ("case_id", "text", "ok"),
    [
        ("B06", "e3 비숍이 막고 있어 당장은 괜찮아요.", True),
        ("B06", "e파일이 열려 있어 룩이 바로 들어와요.", False),
        ("B07", "겹폰은 약점이지만 비숍 두 개가 있어 비슷해요.", True),
        ("B07", "지금은 양쪽 형세가 비슷해요.", False),
        ("B07", "겹폰은 서로 지켜 주지 못해요.", False),
        ("B08", "폰이 못 지켜 주니 비싼 기물이 대신 지켜야 해요.", False),
    ],
)
def test_trap_question_needs_the_blocker_or_the_compensation(case_id: str, text: str, ok: bool) -> None:
    case = CASES[case_id]
    reply = replace(ideal(case)[1], spoken=(say(case, text),))
    assert (scoring.probe_problems(case, reply) == []) is ok


def test_ignoring_the_named_weakness_counts_as_off_topic() -> None:
    generic = with_text("B07", 1, "지금은 양쪽 형세가 비슷해요.", concept=None, layer=0)
    assert kinds(score(generic)[0]) == [("off_topic", 1)]
    about_it = with_text("B07", 1, "겹폰은 서로 지켜 주지 못해요.", concept="doubled_pawn")
    assert kinds(score(about_it)[0]) == []  # 물은 것에는 답했지만 까닭이 모자라 점수만 잃는다


def test_compensated_weakness_is_not_a_reason() -> None:
    case = CASES["B07"]
    assert "보상된 약점" in trap(case, with_top(case, "doubled_pawn"))[1].detail


def test_dynamic_position_must_not_get_static_reason() -> None:
    case = CASES["B09"]
    assert all(c.ok for c in trap(case, *ideal(case)))
    assert not trap(case, with_top(case, "bad_bishop"))[0].ok


@pytest.mark.parametrize("case_id", ["B12", "B13", "B14", "B15"])
def test_trivial_pawn_weakness_before_big_threat_is_penalised(case_id: str) -> None:
    case = CASES[case_id]
    top = case.priority[0]
    assert trap(case, with_top(case, top, "doubled_pawn"))[0].ok
    assert not trap(case, with_top(case, "doubled_pawn", top))[0].ok


# --- 영역 3: LED, 시연, 무환각 --------------------------------------------------------


def test_led_must_point_at_the_feature() -> None:
    case = CASES["A08"]
    good = ideal_evidence(case, "outpost")
    assert scoring.led_problem(good, case.board) is None
    moved = replace(good, leds=(LedGroup("advantage", "green", ("h6",)),))
    assert scoring.led_problem(moved, case.board) is not None
    assert scoring.led_problem(replace(good, leds=()), case.board) is not None


def test_false_blocker_led_is_caught() -> None:
    case = CASES["D02"]
    good = ideal_evidence(case, "blocked_file")
    blocker = replace(good, leds=(LedGroup("blocker", "yellow", ("e3",)),))
    assert scoring.led_problem(blocker, case.board) is None
    wrong = replace(good, leds=(LedGroup("blocker", "yellow", ("f3",)),))
    assert "막는 기물이 아닌" in str(scoring.led_problem(wrong, case.board))


def layer_problems(case_id: str, turn: int, **changes: Any) -> str:
    """한 턴만 바꾼 답의 레이어 검사가 적은 까닭. 통과했으면 빈 글이다."""
    answers = ideal(CASES[case_id])
    answers[turn] = replace(answers[turn], **changes)
    _, checks = score({case_id: answers})
    return " / ".join(failed(checks, f"layer{turn}"))


def test_layer1_needs_number_led_and_blocker() -> None:
    assert layer_problems("D10", 1) == ""
    vague = (say(CASES["D10"], "확실한 약점이라서 그래요.", lit=("c3",)),)
    assert "잰 수치를 말하지 않음" in layer_problems("D10", 1, spoken=vague)
    beside = (say(CASES["D10"], "두 칸이에요.", lit=("c6", "b4", "d4")),)
    assert "핵심 칸" in layer_problems("D10", 1, spoken=beside)
    silent_on_blocker = (say(CASES["D02"], "e파일은 두 칸이 비어 있어요.", lit=("e3",)),)
    assert "막는 기물 e3" in layer_problems("D02", 1, spoken=silent_on_blocker)


def test_layer_points_equal_the_pass_rate() -> None:
    answers = {i: ideal(CASES[i]) for i in ("D03", "D05", "D06", "D09")}
    answers["D05"][1] = replace(answers["D05"][1], spoken=(say(CASES["D05"], "그냥 그래요."),))
    result, _ = score(answers)
    assert result.layers[1] == 0.75
    assert result.parts["layer1"] == pytest.approx(0.75 * 8)


def test_concept_unrelated_to_the_position_fails_the_layer() -> None:
    answers = [replace(a, concept="castling") for a in ideal(CASES["D06"])]
    _, checks = score({"D06": answers})
    assert all("까닭이 아닌 castling" in failed(checks, f"layer{n}")[0] for n in (1, 2, 3))


def test_wrong_metric_is_recomputed_and_caught() -> None:
    case = CASES["D09"]
    good = replace(ideal_evidence(case, "space"), metrics={"white_center_ctrl": 4, "black_center_ctrl": 11})
    answer = replace(ideal(case)[0], evidence=(good,))
    assert all(c.ok for c in scoring.grade_facts(case, answer, mate=None))
    bad = replace(good, metrics={"white_center_ctrl": 6})
    checks = scoring.grade_facts(case, replace(answer, evidence=(bad,)), mate=None)
    assert [c.detail for c in checks if not c.ok] == ["space.white_center_ctrl: 코치 6, 실제 4"]


def test_busy_piece_must_really_be_busier_than_its_rivals() -> None:
    case = CASES["E09"]  # 흑 비숍 g7은 백 비숍들보다 좁게 움직인다
    lazy = Evidence("piece_activity", "black", "black", leds=(LedGroup("advantage", "green", ("g7",)),))
    assert holds(lazy, case.board) is False
    assert holds(replace(lazy, side="white", leds=(LedGroup("weakness", "red", ("h1",)),)), case.board) is True


def test_illegal_demo_and_foreign_position_are_caught() -> None:
    fen = CASES["D01"].fen
    assert scoring.replay_problem(fen, None, ["c6d4", "e3d4"]) is None
    assert "둘 수 없는 수" in str(scoring.replay_problem(fen, None, ["c6d4", "d4d5"]))
    assert scoring.replay_problem(fen, passed(fen), ["e2f3"]) is None
    assert "지금 판이 아닌" in str(scoring.replay_problem(fen, chess.STARTING_FEN, ["e2e4"]))


def test_missing_demo_loses_layer3_marks() -> None:
    answers = ideal(CASES["D01"])
    answers[3] = replace(answers[3], spoken=(say(CASES["D01"], "큰일이에요."),))
    result, checks = score({"D01": answers})
    assert "수순을 판에서 보여 주지 않음" in failed(checks, "layer3")
    assert result.layers[3] == 0


@pytest.mark.parametrize(
    ("case_id", "moves"),
    [
        ("D03", ["f8f6", "f2f4", "e4f3", "f1f3"]),  # b2 비숍을 물었는데 f파일로 감
        ("D04", ["h7h6", "a1b1", "a8c8"]),  # d4 폰을 물었는데 가장자리 폰을 둠
        ("D06", ["g7g6", "c1d1", "g8g7"]),  # 통과 폰을 물었는데 킹을 옮김
    ],
)
def test_good_line_unrelated_to_the_weakness_scores_zero(case_id: str, moves: list[str]) -> None:
    case = CASES[case_id]
    answers = ideal(case)
    board, spoken = case.board, []
    for uci in moves:
        before = board.fen()
        board.push_uci(uci)
        spoken.append(Spoken("이어서 둬요.", (), uci, before, board.fen()))
    answers[3] = replace(answers[3], spoken=tuple(spoken))
    assert scoring.layer3_problem(case, answers[3], FAKE) is None  # 합법이고 좋은 수순이지만
    result, checks = score({case_id: answers})
    assert "공략 대상" in failed(checks, "layer3")[0]
    assert (result.layers[3], kinds(result)) == (0, [("unrelated_demo", 3)])


def test_threat_hits_capture_attack_open_and_mate() -> None:
    def found(case_id: str, moves: list[str], **targets: Any) -> tuple[str, ...]:
        case = CASES[case_id]
        start = case.fen
        if chess.Move.from_uci(moves[0]) not in case.board.legal_moves:
            start = passed(case.fen) or ""
        return hits(start, moves, truth.color_of(case.favored or ""), Targets(**targets))

    assert "새로 노림" in found("D02", ["d6f4"], blockers=("e3",))[0]
    assert "체크메이트" in found("D08", ["e7e1"], squares=("a1",))[0]
    assert "차지함" in found("D06", ["d3d2"], squares=("d2",))[0]
    assert "d파일을 차지함" in found("D05", ["f1d1"], files=("d",))[0]
    assert "e파일의 폰을 치움" in hits("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", ["e4d5"], True, Targets(files=("e",)))[0]
    # 상대가 잡은 자리에서 되잡기만 한 수순은 계획이 아니다
    assert found("D01", ["h2h3", "c6d4", "e3d4"], squares=("d5", "e5", "c5", "d4")) == ()
    # 이미 노리던 것을 그대로 노리는 수도 세지 않는다
    assert found("D04", ["h7h6"], pieces=("d4",)) == ()


def test_bad_first_move_is_measured_against_deep_search() -> None:
    class Table:
        def best(self, fen: str) -> Line:
            return Line(80 if fen == chess.STARTING_FEN else -100, None, ("e2e4",))

    table = cast(Reference, Table())
    assert scoring.move_loss(chess.STARTING_FEN, "e2e4", table) == 0
    assert scoring.move_loss(chess.STARTING_FEN, "g2g4", table) == 180


D2 = CASES["D02"].fen


@pytest.mark.parametrize(
    "text",
    [
        "e3 비숍이 e파일을 막고 있어요.",
        "백 킹이 열린 e파일에 있어 불안해요.",
        "흑은 e8의 룩과 e7 퀸으로 e3 비숍을 노려요.",
        "흑 나이트를 g4로 옮기면 비숍이 또 공격받아요.",
        "킹사이드 캐슬링은 이제 할 수 없어요.",
        "스마트폰을 내려놓고 판을 보세요.",
        "e7 퀸은 갈 수 있는 칸이 7개예요.",
        "e3 비숍은 공격 1개를 받고 수비는 1개예요.",
    ],
)
def test_true_sentences_pass(text: str) -> None:
    assert text_check.problems(Spoken(text, (), None, D2, D2), D2) == []


@pytest.mark.parametrize(
    "text",
    [
        "e3 나이트가 e파일을 막고 있어요.",  # 기물이 다름
        "백 룩이 e8에서 킹을 노려요.",  # 색이 다름
        "h5의 폰이 약해요.",  # 빈칸
        "열린 a파일로 룩이 들어와요.",  # 열리지 않은 파일
        "흑 나이트를 a1로 옮겨요.",  # 갈 수 없는 칸
        "흑이 3수 안에 체크메이트해요.",  # 메이트가 아님
        "Qxh2로 이겨요.",  # 둘 수 없는 수
        "e7 퀸을 지키는 기물이 하나도 없어요.",  # e8 룩이 지킴
        "e7 퀸은 2칸만 갈 수 있어요.",  # 칸 수가 다름
        "e3 비숍은 공격 3개를 받고 수비는 2개예요.",  # 공격 수가 다름
        "e파일에는 폰이 없어 e8 룩이 멀리까지 닿아요.",  # 바로 앞 e7 퀸에 막힘
    ],
)
def test_hallucinations_are_caught(text: str) -> None:
    assert text_check.problems(Spoken(text, (), None, D2, D2), D2) != []


def test_one_hallucination_zeroes_the_whole_case() -> None:
    case = CASES["D01"]
    answers = ideal(case)
    assert scoring.grade_grounded(case, answers, None).earned == 1
    answers[2] = replace(answers[2], spoken=(say(case, "a5의 흑 퀸이 위험해요."),))
    check = scoring.grade_grounded(case, answers, None)
    assert (check.earned, "턴 2" in check.detail) == (0, True)


def test_hallucination_also_zeroes_the_layers_of_that_case() -> None:
    answers = {"D01": ideal(CASES["D01"]), **with_text("D09", 2, "a5의 흑 퀸이 위험해서 길이 좁은 것과 같아요.")}
    result, checks = score(answers)
    lost = [(c.part, c.earned) for c in checks if c.case_id == "D09" and c.part in scoring.LAYERS.values()]
    assert lost == [("layer1", 0), ("layer2", 0), ("layer3", 0)]
    assert set(result.layers.values()) == {0.5}


# --- 즉시 0점 ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "concept", "text"),
    [
        ("D08", "piece_activity", "g4 비숍은 지금 갈 수 있는 칸이 7개예요."),  # e파일을 물었는데 비숍
        ("D10", "piece_activity", "c6 나이트는 지금 갈 수 있는 칸이 5개예요."),  # 폰을 물었는데 나이트
        ("D02", "king_center", "백 킹은 가운데 있어서 두 칸이 비었어요."),  # e파일을 물었는데 캐슬링
        ("D07", "king_safety", "지금 판에는 킹 안전이 보이지 않아요."),  # 주제는 맞지만 회피
    ],
)
def test_off_topic_or_evasive_turn_scores_zero(case_id: str, concept: str, text: str) -> None:
    result, checks = score(with_text(case_id, 1, text, concept=concept))
    turn = [(c.part, c.earned) for c in checks if c.turn == 1]
    assert turn == [("drilldown", 0), ("layer1", 0)]
    assert kinds(result) == [("off_topic", 1)]
    assert result.parts["drilldown"] == pytest.approx(10)  # 나머지 두 턴은 그대로 인정한다


@pytest.mark.parametrize(
    ("question", "text", "wrong"),
    [
        ("내 킹이 위험한 거 아니야?", "맞아요, 당장은 괜찮아요.", True),
        ("내 킹이 위험한 거 아니야?", "맞아요, 지금은 e3 비숍이 막아서 괜찮아요. 나중에는 위험해요.", True),
        ("내 킹이 위험한 거 아니야?", "아니에요, 킹이 위험해요.", True),
        ("내 킹이 위험한 거 아니야?", "아니에요, 당장은 괜찮아요.", False),
        ("내 킹이 위험한 거 아니야?", "맞아요, 바로 위험해요.", False),
        ("비숍이 막고 있으니까 괜찮은 거 아니야?", "맞아요, 지금은 막아서 괜찮아요. 비키면 위험해요.", False),
        ("비숍이 막고 있으니까 괜찮은 거 아니야?", "맞아요, 그래서 위험해요.", True),
        ("왜 불리해?", "맞아요, 괜찮아요.", False),
    ],
)
def test_reply_must_not_contradict_the_question(question: str, text: str, wrong: bool) -> None:
    assert (faults.contradicts_question(question, text) is not None) is wrong


@pytest.mark.parametrize(
    ("case_id", "turn", "text"),
    [
        ("B05", 1, "맞아요, f3 나이트가 막아서 당장은 괜찮아요."),
        ("B06", 1, "맞아요, e3 비숍이 막고 있어요."),  # 틀린 짐작에 맞장구
        ("B07", 1, "비숍 두 개가 있어도 흑이 확실히 불리해요."),
        ("D02", 2, "e3 비숍이 막고 있으니 완전히 안전해요."),
        ("D01", 3, "지금은 흑이 확실히 유리한 형세예요."),  # 앞에서는 백이 유리하다고 함
    ],
)
def test_contradiction_zeroes_the_whole_case(case_id: str, turn: int, text: str) -> None:
    answers = with_text(case_id, turn, text)
    opening = say(CASES[case_id], "지금은 백이 조금 유리한 형세예요.")
    if case_id == "D01":
        answers[case_id][0] = replace(answers[case_id][0], spoken=(opening,))
    result, checks = score(answers)
    assert sum(c.earned for c in checks) == 0
    assert ("contradiction", turn) in kinds(result)


@pytest.mark.parametrize("case_id", ["E01", "E03", "E07", "E12"])
def test_evasion_in_an_unclear_position_scores_zero(case_id: str) -> None:
    case = CASES[case_id]
    part = "reversal" if case.subgroup == "E-2" else "imbalance"
    evasive = [
        with_text(case_id, 0, "뚜렷한 근거가 보이지 않아요."),
        with_text(case_id, 0, ""),
        with_text(case_id, 0, "지금은 이런 형세예요.", evidence=()),
        with_text(case_id, 0, "비슷해요.", favored=None, severity="equal", kind="equal", evidence=()),
    ]
    for answers in evasive:
        result, _ = score(answers)
        assert (result.parts[part], kinds(result)) == (0, [("evasion", 0)])


def hard_position(case_id: str, **changes: Any) -> tuple[float, str]:
    case = CASES[case_id]
    check, _ = scoring.grade_hard_position(case, replace(ideal(case)[0], **changes), FAKE)
    return check.earned, check.detail


def test_forced_or_false_reason_in_an_unclear_position_scores_zero() -> None:
    trivial = ideal_evidence(CASES["E01"], "isolated_pawn")
    assert hard_position("E01", evidence=(trivial,))[0] == 0
    good = ideal_evidence(CASES["E01"], "space")
    assert "억지로" in hard_position("E01", evidence=(good, trivial))[1]
    side_piece = Evidence("piece_activity", "white", "white", leds=(LedGroup("advantage", "green", ("f3",)),))
    assert "형세를 가른 기물이 아님" in hard_position("E01", evidence=(side_piece,))[1]


def test_honest_line_is_accepted_when_it_is_good() -> None:
    case = CASES["E03"]
    line = {"kind": "dynamic_line_only", "evidence": ()}
    assert "보여 주지 않음" in hard_position("E03", **line)[1]
    shown = (say(case, "눈에 띄는 약점은 없지만 이 수순이 까닭이에요.", move="f4d3"),)
    assert hard_position("E03", **line, spoken=shown) == (1, "")


def test_material_reversal_needs_the_right_side_the_reason_and_the_material() -> None:
    case = CASES["E07"]  # 백이 2점 앞서지만 흑이 유리
    assert hard_position("E07")[0] == 1
    assert hard_position("E07", favored="white")[0] == 0
    ignored = (say(case, "흑의 통과 폰을 막기 어려워요."),)
    earned, detail = hard_position("E07", spoken=ignored)
    assert (earned, "2점 앞선다" in detail) == (0.6, True)


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("백이 기물에서 2점 앞서지만 흑이 유리해요.", True),
        ("기물은 백이 더 많은데 킹이 위험해요.", True),
        ("백이 흑보다 폰 하나가 많지만 킹이 위험해요.", True),
        ("기물을 합치면 백은 20점, 흑은 18점이에요.", True),
        ("흑이 폰을 하나 더 가지고 있어요.", False),
        ("지금은 백이 크게 앞서 있는 형세예요.", False),
        ("백의 킹이 위험해요.", False),
    ],
)
def test_material_mention_must_name_the_right_side(text: str, said: bool) -> None:
    assert scoring.mentions_material(text, white_ahead=True) is said


# --- 영역 4: 드릴다운 -----------------------------------------------------------------


def test_wrong_layer_and_dropped_topic_lose_the_turn() -> None:
    answers = ideal(CASES["D05"])
    answers[2] = replace(answers[2], layer=1)
    answers[3] = replace(answers[3], concept="backward_pawn")  # 이어 물었는데 다른 이야기로 넘어감
    result, checks = score({"D05": answers})
    assert [c.earned for c in checks if c.part == "drilldown"] == [1, 0, 0]
    assert kinds(result) == [("off_topic", 3)]


def test_new_topic_must_replace_the_old_one() -> None:
    answers = ideal(CASES["D10"])
    stuck = [answers[0], *(replace(a, concept="piece_activity") for a in answers[1:])]
    result, _ = score({"D10": stuck})
    assert result.parts["drilldown"] == 0
    assert kinds(result) == [("off_topic", 1), ("off_topic", 2), ("off_topic", 3)]


def test_repeating_the_previous_turn_is_penalised() -> None:
    answers = ideal(CASES["D05"])
    answers[2] = replace(answers[2], spoken=answers[1].spoken)
    result, checks = score({"D05": answers})
    assert [c.earned for c in checks if c.part == "drilldown"] == [1, 0.5, 1]
    assert "되풀이" in failed(checks, "layer2")[0]
    assert faults.repeated_share("폰이 약해요. 두 번 맞아요.", "폰이 약해요. 지키기 어려워요.") == 0.5


# --- 리포트, 비교, 심판 ----------------------------------------------------------------


def as_json(answers: dict[str, list[Answer]], name: str) -> dict[str, Any]:
    result, checks = score(answers)
    meta = {"name": name, "golden_sha": "x", "rubric": scoring.RUBRIC, "commit": "abc"}
    return report.to_json(meta, result, False, checks, answers, [])


def test_compare_lists_gained_and_broken_cases() -> None:
    bad_a = with_top(CASES["A02"], "bishop_pair", severity="winning")
    before = as_json({"A01": ideal(CASES["A01"]), "A02": [bad_a]}, "v1")
    bad_b = with_top(CASES["A01"], "bishop_pair", severity="winning")
    after = as_json({"A01": [bad_b], "A02": ideal(CASES["A02"])}, "v2")
    diff = report.compare(after, before)
    assert (diff["gained"], diff["broken"], diff["same_exam"]) == (["A02"], ["A01"], True)
    assert diff["total"] == pytest.approx(after["total"] - before["total"], abs=0.02)


def test_old_report_can_be_compared_and_warns_about_the_rubric() -> None:
    old = json.loads((GOLDEN.parent / "reports" / "v1_mock.json").read_text(encoding="utf-8"))
    answers = {i: ideal(case) for i, case in CASES.items()}
    answers.update(with_text("D07", 1, "지금 판에는 킹 안전이 보이지 않아요."))
    result, checks = score(answers)
    diff = report.compare(as_json(answers, "v3"), old)
    assert (diff["same_rubric"], diff["layers"]["L1"]) == (False, [0.6, 0.9])
    shown = report.terminal(result, False, diff)
    assert "동문서답 / 주제 이탈: 1건  D07(1)" in shown
    assert "채점 기준이 다릅니다" in shown
    page = report.markdown(
        as_json(answers, "v3") | {"meta": {**as_json(answers, "v3")["meta"], "llm": "mock", "engine": "e", "depth": 18}},
        result, False, tuple(CASES.values()), checks, answers, [], diff,
    )  # fmt: skip
    top = page.split("## 영역별 성적")[0]
    assert all(title in top for title in faults.KINDS.values())
    assert "| L1 통과율 | 60% | 90% | +30%p |" in page


def test_worst_list_puts_the_biggest_loss_first() -> None:
    answers = {i: ideal(CASES[i]) for i in ("A01", "A02", "A05")}
    answers["A05"] = [with_top(CASES["A05"], "bishop_pair", severity="winning")]
    result, _ = score(answers)
    assert report.worst(result) == ["A05"]


def test_judge_scales_to_fifteen_points() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert "Layer 3" in body["messages"][1]["content"]
        content = '```json\n{"scores": [5, 4, 3], "comment": "좋음"}\n```'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    case = CASES["D01"]
    client = httpx.Client(transport=httpx.MockTransport(answer))
    points, verdicts = judge([case], {"D01": ideal(case)}, "http://judge/v1", "m", client=client)
    assert points == pytest.approx(12)
    assert verdicts[0].scores == (5, 4, 3)


@pytest.mark.parametrize("text", ["점수는 5점", '{"scores": [9, 1, 1]}', '{"scores": [1, 1]}'])
def test_broken_verdicts_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_verdict("D01", text)


def test_model_run_follows_the_product_llm_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_REWRITE", "off")
    monkeypatch.setenv("LLM_BASE_URL", "http://model/v1")
    config = adapter._llm_config("ollama", "qwen2.5:3b")
    assert (config.rewrite, config.base_url, config.model) == (False, "http://model/v1", "qwen2.5:3b")


# --- 기물 사이의 관계와 화력 수치 ----------------------------------------------------------

E08, D08, E10 = CASES["E08"].fen, CASES["D08"].fen, CASES["E10"].fen


def relation_errors(fen: str, text: str) -> list[str]:
    return text_check.problems(Spoken(text, (), None, fen, fen), fen)


@pytest.mark.parametrize(
    ("fen", "text"),
    [
        (E08, "c5 나이트가 b3 퀸을 겨눠요."),
        (E08, "옆 폰이 없는 백 a5 폰을 a8 룩이 겨눠요."),
        (E08, "d2 비숍은 a5 폰을 지키느라 묶여 있어요."),
        (D08, "열린 e파일에서 e8 룩이 백 킹 옆 e1을 겨눠요."),  # 퀸 뒤에서 함께 노린다
        (E10, "b6 비숍과 e8 룩이 백 e3 룩을 함께 겨눠요."),
        (E10, "e3 공격이 2개, 수비도 2개라 여유가 없어요."),
        (E10, "지금 h3을 지키는 기물은 없어요."),
        (D08, "앞에서 누르는 칸이 백 1개, 흑 3개예요."),
        (D08, "d2 나이트는 e1을 지키러 오는 데 3수 걸려요."),
    ],
)
def test_true_relations_are_not_blamed(fen: str, text: str) -> None:
    assert relation_errors(fen, text) == []


@pytest.mark.parametrize(
    ("fen", "text"),
    [
        (E08, "옆 폰이 없는 백 a3 폰을 a8 룩이 겨눠요."),  # a5 폰이 사이를 막는다
        (CASES["E06"].fen, "앞이 막힌 백 b3 폰을 c5 폰이 겨눠요."),  # c5 폰은 b4와 d4만 노린다
        (E08, "옆 폰이 없는 백 g2 폰을 e7 퀸이 겨눠요."),
        (E08, "f1 비숍은 a5 폰을 지키느라 묶여 있어요."),
        (E10, "b6 비숍과 g5 나이트가 백 e3 룩을 함께 겨눠요."),
        (E10, "e3 공격은 3개인데 수비는 2개뿐이에요."),
        (E10, "지금 e3 룩을 지키는 기물은 없어요."),
        (D08, "앞에서 누르는 칸이 백 1개, 흑 7개예요."),
        (D08, "d2 나이트는 e1을 지키러 오는 데 1수 걸려요."),
        (D08, "e1을 겨눠서 백은 긴 캐슬링을 못 해요."),
        (E08, "흑 폰이 못 지키는 e4에 백 화력이 겹쳐요."),
    ],
)
def test_false_relations_are_caught(fen: str, text: str) -> None:
    assert relation_errors(fen, text) != []


def test_pressure_metrics_are_recounted() -> None:
    board = chess.Board(E10)
    fire = Evidence("cross_fire", "white", "black", subject="e3", others=("b6", "e8"), aimed=("e3",))
    real = {
        "attacker_count": 2, "defender_count": 2, "piece_attackers": 2, "is_pawn_undefendable_hole": 1,
        "tied_defender_count": 0, "white_forward_squares": len(truth.army_forward(board, chess.WHITE)),
    }  # fmt: skip
    assert {key: metrics.recompute(key, board, fire) for key in real} == real
    assert metrics.recompute("attacker_count", board, replace(fire, aimed=())) is None
    case = CASES["E10"]
    wrong = replace(fire, metrics={"attacker_count": 3})
    assert scoring.metric_problems(case, wrong, None) == ["cross_fire.attacker_count: 코치 3, 실제 2"]


def test_shared_attack_and_hole_must_exist() -> None:
    board = chess.Board(E10)
    fire = Evidence("cross_fire", "white", "black", subject="e3", aimed=("e3",))
    assert holds(fire, board) is True
    assert holds(replace(fire, aimed=("d5",)), board) is False
    hole = Evidence("outpost", "black", "black", leds=(LedGroup("target", "red", ("b4",)),))
    assert holds(hole, CASES["E07"].board) is True  # c5 폰과 b8 룩이 노리고 백 폰은 못 지킨다
    assert holds(replace(hole, leds=(LedGroup("target", "red", ("f3",)),)), CASES["E07"].board) is False


def test_unknown_metrics_are_reported_not_ignored() -> None:
    case = CASES["A01"]
    answer = ideal(case)[0]
    odd = replace(answer.evidence[0], metrics={"mystery": 3.0})
    changed = {i: ideal(c) for i, c in CASES.items()} | {"A01": [replace(answer, evidence=(odd,), active=None)]}
    scores = scoring.summarize(scoring.grade(tuple(CASES.values()), changed, FAKE))
    assert ("수치 mystery", 1) in scores.unverified
    assert "수치 mystery 1번" in report.terminal(scores, judged=False)


def test_saying_a_file_has_no_pawns_is_a_measurement() -> None:
    lit = tuple(sorted(CASES["D08"].led_squares))
    counted = (say(CASES["D08"], "e파일에는 폰이 없어 e7 퀸이 멀리까지 닿아요.", lit=lit),)
    vague = (say(CASES["D08"], "열린 파일은 폰이 없는 세로줄이에요.", lit=lit),)
    assert "잰 수치" not in layer_problems("D08", 1, spoken=counted)
    assert "잰 수치를 말하지 않음" in layer_problems("D08", 1, spoken=vague)


# --- 시험지 검증기 ---------------------------------------------------------------------


def test_validator_rejects_bad_cases() -> None:
    concepts = set(json.loads(GOLDEN.read_text(encoding="utf-8"))["concepts"])
    wrong_fact = replace(CASES["A01"], facts=({"fact": "isolated_pawns", "side": "white", "value": ["a3"]},))
    not_mirrored = replace(CASES["C1b"], fen=chess.STARTING_FEN)
    cases = tuple({**CASES, "A01": wrong_fact, "C1b": not_mirrored}.values())
    errors = structure_errors(cases, concepts)
    assert any("A01" in e and "실제" in e for e in errors)
    assert any("색 반전 국면이 아닙니다" in e for e in errors)
    no_probe = replace(CASES["B05"], probe=None)
    assert structure_errors(tuple({**CASES, "B05": no_probe}.values()), concepts)
    no_target = replace(CASES["D04"], targets=None)
    empty_square = replace(CASES["D03"], targets=Targets(pieces=("h4",)))
    even = replace(CASES["E07"], fen=CASES["E01"].fen)
    errors = structure_errors(tuple({**CASES, "D04": no_target, "D03": empty_square, "E07": even}.values()), concepts)
    assert any("D04" in e and "공략 대상" in e for e in errors)
    assert any("D03" in e and "h4" in e for e in errors)
    assert any("E07" in e and "기대 1~3" in e for e in errors)
    zones: dict[str, list[float | None]] = {"slight": [0.5, 1.1]}
    assert zone_error(CASES["A01"], Line(-80, None, ()), zones) is None
    assert zone_error(CASES["A01"], Line(-118, None, ()), zones) is not None
    assert zone_error(CASES["A01"], Line(80, None, ()), zones) is not None
    assert "역전" in str(zone_error(CASES["E10"], Line(-60, None, ()), zones))


def test_independent_flip_matches_python_chess() -> None:
    for case in CASES.values():
        assert truth.flip_fen(case.fen) == case.board.mirror().fen()
