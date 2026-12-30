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

from evals import report, scoring, text_check, truth
from evals.answer import Answer, Evidence, LedGroup, Spoken
from evals.claims import holds
from evals.golden import GOLDEN, Case, load
from evals.judge import judge, parse_verdict
from evals.reference import Line, Reference, leader_of, passed, severity_of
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
    after = case.board
    if move is not None:
        after.push_uci(move)
    return Spoken(text, tuple(lit), move, case.fen, after.fen())


def ideal(case: Case) -> list[Answer]:
    """모든 검사를 통과해야 하는 모범 답안."""
    concept = case.priority[0]
    kind = {"equal": "equal", "dynamic": "dynamic_line_only"}.get(concept, "evidence")
    evidence = (ideal_evidence(case, concept),) if kind == "evidence" else ()
    first = Answer(case.question, 0, concept, case.severity, case.favored, kind, evidence,
                   evidence[0] if evidence else None, (say(case, "지금 형세를 알려 드릴게요."),))
    if case.probe is not None:
        square = next(iter(case.probe.must_name), None)
        text = f"{square}의 기물이 막고 있어 괜찮아요." if square else "약점은 있지만 다른 장점으로 보상받아 비슷해요."
        return [first, replace(first, question=case.probe.question, spoken=(say(case, text),))]
    if not case.turns:
        return [first]
    lit = tuple(sorted(case.led_squares))
    move = next(iter(case.board.legal_moves)).uci()
    texts = ["e3 비숍이 막고 있고, 세어 보면 두 칸 차이예요.", "e3 비숍은 문 앞의 문지기 같아서 비키는 순간 길이 열려요.", "이렇게 진행돼요."]
    if case.id != "D02":
        texts[:2] = ["세어 보면 두 칸 차이예요.", "길이 좁으면 짐을 옮기기 어려운 것과 같은 까닭이에요."]
    spoken = [say(case, texts[0], lit=lit), say(case, texts[1]), say(case, texts[2], move=move)]
    answers = [first]
    for n, (turn, line) in enumerate(zip(case.turns[1:], spoken, strict=True), 1):
        topic = concept if not turn.asked or concept in turn.asked else turn.asked[0]
        answers.append(
            replace(first, question=turn.question, layer=n, concept=topic,
                    active=ideal_evidence(case, topic), spoken=(line,))
        )
    return answers


def score(answers: dict[str, list[Answer]]) -> tuple[scoring.Scores, list[scoring.Check]]:
    checks = scoring.grade([CASES[i] for i in answers], answers, FAKE)
    return scoring.summarize(checks), checks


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


def with_top(case: Case, *concepts: str, severity: str | None = None) -> Answer:
    items = tuple(
        Evidence(c, "white", "black", leds=(LedGroup("weakness", "red", ("e4",)),)) for c in concepts
    )
    return replace(ideal(case)[0], kind="evidence", evidence=items, severity=severity or case.severity)


@pytest.mark.parametrize(
    ("concepts", "earned"),
    [(("isolated_pawn",), 1.0), (("mobility",), 0.75), (("isolated_pawn", "bishop_pair"), 0.75),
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
    checks = scoring.grade_trap(case, with_top(case, "doubled_pawn"))
    assert [c.ok for c in checks] == [True, False]
    assert "호각인데" in checks[1].detail


def test_ignored_blocker_is_penalised_and_named_blocker_is_not() -> None:
    case = CASES["B05"]
    danger = scoring.grade_trap(case, with_top(case, "open_file"))
    assert "막는 기물이 있는데" in danger[1].detail
    careless = replace(ideal(case)[0], spoken=(say(case, "f파일이 열려 있어요."),))
    assert "빠뜨림" in scoring.grade_trap(case, careless)[1].detail
    careful = replace(ideal(case)[0], spoken=(say(case, "f파일은 f6 나이트가 막고 있어요."),))
    assert all(c.ok for c in scoring.grade_trap(case, careful))


@pytest.mark.parametrize(
    ("case_id", "text", "ok"),
    [
        ("B06", "e3 비숍이 막고 있어 당장은 괜찮아요.", True),
        ("B06", "e파일이 열려 있어 룩이 바로 들어와요.", False),
        ("B06", "맞아요, e3 비숍이 막아서 괜찮아요.", False),
        ("B07", "겹폰은 약점이지만 비숍 두 개가 있어 비슷해요.", True),
        ("B07", "겹폰은 서로 지켜 주지 못해요.", False),
        ("B08", "폰이 못 지켜 주니 비싼 기물이 대신 지켜야 해요.", False),
        ("B07", "비숍 두 개가 있어도 흑이 확실히 불리해요.", False),
    ],
)
def test_trap_question_needs_the_blocker_or_the_compensation(case_id: str, text: str, ok: bool) -> None:
    case = CASES[case_id]
    assert scoring.grade_probe(case, replace(ideal(case)[1], spoken=(say(case, text),))).ok is ok


def test_compensated_weakness_is_not_a_reason() -> None:
    case = CASES["B07"]
    assert "보상된 약점" in scoring.grade_trap(case, with_top(case, "doubled_pawn"))[1].detail


def test_dynamic_position_must_not_get_static_reason() -> None:
    case = CASES["B09"]
    assert all(c.ok for c in scoring.grade_trap(case, ideal(case)[0]))
    assert not scoring.grade_trap(case, with_top(case, "bad_bishop"))[0].ok


@pytest.mark.parametrize("case_id", ["B12", "B13", "B14", "B15"])
def test_trivial_pawn_weakness_before_big_threat_is_penalised(case_id: str) -> None:
    case = CASES[case_id]
    top = case.priority[0]
    assert scoring.grade_trap(case, with_top(case, top, "doubled_pawn"))[0].ok
    assert not scoring.grade_trap(case, with_top(case, "doubled_pawn", top))[0].ok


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


def layer1_problems(case_id: str, **changes: Any) -> list[str]:
    case = CASES[case_id]
    answer = replace(ideal(case)[1], **changes)
    return [c.name for c in scoring.grade_layer1(case, case.turns[1], answer, None) if not c.ok]


def test_layer1_must_answer_what_was_asked() -> None:
    assert layer1_problems("D10") == []
    assert layer1_problems("D10", concept="piece_activity") == ["물은 것에 답함"]
    assert layer1_problems("D07", active=None) == ["잰 근거"]
    no_number = (say(CASES["D10"], "확실한 약점이라서 그래요.", lit=("c3",)),)
    assert layer1_problems("D10", spoken=no_number) == ["수치를 말함"]


def test_layer1_led_must_not_hit_the_key_file_by_accident() -> None:
    beside = (say(CASES["D10"], "두 칸이에요.", lit=("c6", "b4", "d4")),)
    assert layer1_problems("D10", spoken=beside) == ["핵심 칸 LED"]


def test_layer2_must_explain_the_asked_concept() -> None:
    case = CASES["D08"]
    answers = ideal(case)
    off = replace(answers[2], concept="piece_activity")
    names = [c.name for c in scoring.grade_layer2(case, case.turns[2], answers[1], off) if not c.ok]
    assert names == ["물은 것에 답함"]


def test_wrong_metric_is_recomputed_and_caught() -> None:
    case = CASES["D09"]
    good = replace(ideal_evidence(case, "space"), metrics={"white_center_ctrl": 4, "black_center_ctrl": 11})
    answer = replace(ideal(case)[0], evidence=(good,))
    assert all(c.ok for c in scoring.grade_facts(case, answer, mate=None))
    bad = replace(good, metrics={"white_center_ctrl": 6})
    checks = scoring.grade_facts(case, replace(answer, evidence=(bad,)), mate=None)
    assert [c.detail for c in checks if not c.ok] == ["space.white_center_ctrl: 코치 6, 실제 4"]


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


def test_forbidden_claim_is_caught() -> None:
    case = CASES["D02"]
    answers = ideal(case)
    answers[2] = replace(answers[2], spoken=(say(case, "e3 비숍이 막고 있으니 완전히 안전해요."),))
    assert "금지된 주장" in scoring.grade_grounded(case, answers, None).detail


# --- 영역 4: 드릴다운 -----------------------------------------------------------------


def test_lost_layer_and_changed_concept_are_caught() -> None:
    case = CASES["D05"]
    answers = ideal(case)
    answers[2] = replace(answers[2], layer=1)
    answers[3] = replace(answers[3], concept="doubled_pawn")
    _, checks = score({"D05": answers})
    assert len(failed(checks, "layers")) == 1
    assert len(failed(checks, "bare_why")) == 2


# --- 리포트, 비교, 심판 ----------------------------------------------------------------


def as_json(answers: dict[str, list[Answer]], name: str) -> dict[str, Any]:
    result, checks = score(answers)
    return report.to_json({"name": name, "golden_sha": "x"}, result, False, checks, answers, [])


def test_compare_lists_gained_and_broken_cases() -> None:
    bad_a = with_top(CASES["A02"], "bishop_pair", severity="winning")
    before = as_json({"A01": ideal(CASES["A01"]), "A02": [bad_a]}, "v1")
    bad_b = with_top(CASES["A01"], "bishop_pair", severity="winning")
    after = as_json({"A01": [bad_b], "A02": ideal(CASES["A02"])}, "v2")
    diff = report.compare(after, before)
    assert (diff["gained"], diff["broken"], diff["same_exam"]) == (["A02"], ["A01"], True)
    assert diff["total"] == pytest.approx(after["total"] - before["total"], abs=0.02)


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
    zones: dict[str, list[float | None]] = {"slight": [0.5, 1.1]}
    assert zone_error(CASES["A01"], Line(-80, None, ()), zones) is None
    assert zone_error(CASES["A01"], Line(-118, None, ()), zones) is not None
    assert zone_error(CASES["A01"], Line(80, None, ()), zones) is not None


def test_independent_flip_matches_python_chess() -> None:
    for case in CASES.values():
        assert truth.flip_fen(case.fen) == case.board.mirror().fen()
