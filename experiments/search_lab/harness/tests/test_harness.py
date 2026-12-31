"""심판 자체의 검증. 여기 있는 전략 둘은 심판을 시험하는 더미이며, 분석은 하지 않는다."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, get_args

import chess
import pytest

from experiments.search_lab.harness import dataset, proofs, run_eval, validate_dataset
from experiments.search_lab.harness.dataset import Case, Category, Split
from experiments.search_lab.harness.geometry import guards, names, xray
from experiments.search_lab.harness.resources import engine_path
from experiments.search_lab.harness.schema import (
    AnalysisResult,
    BudgetUsage,
    ConsequenceSummary,
    EvidenceItem,
)
from experiments.search_lab.harness.scorer import (
    CaseScore,
    Outcome,
    Usage,
    on_target,
    percentile,
    score_case,
    summarize,
)
from experiments.search_lab.harness.verifier import ViolationKind, verify

MANDATED = "4r1k1/ppq2ppp/2pb1n2/3p4/3Pr1b1/2PQBN2/PP2BPPP/R3K2R w KQ - 1 15"
SPLITS: tuple[Split, ...] = get_args(Split)
FREE = Usage(0.0, 0, 0)
# holdout은 전략을 만드는 동안 저장소 밖에 둘 수 있다. 그동안 holdout이 필요한 시험만 건너뛴다
SEALED = not dataset.path_of("holdout").exists()
needs_holdout = pytest.mark.skipif(SEALED, reason="holdout.json을 저장소 밖에 보관 중")
STORED = [split for split in SPLITS if split == "dev" or not SEALED]


class AlwaysAbstain:
    """늘 기권한다."""

    name = "dummy_abstain"

    def analyze(self, fen: str, resources: Any, params: dict[str, Any] | None = None) -> AnalysisResult:
        return AnalysisResult(explanation_mode="dynamic_line_only")


class Hallucinator:
    """빈칸을 범인 기물로, 판에 없는 좌표를 타깃으로 댄다."""

    name = "dummy_hallucination"

    def analyze(self, fen: str, resources: Any, params: dict[str, Any] | None = None) -> AnalysisResult:
        board = chess.Board(fen)
        empty = next(s for s in chess.SQUARES if board.piece_at(s) is None)
        return AnalysisResult(
            explanation_mode="causal_explained",
            primary_targets=["z9"],
            culprit_pieces=[chess.square_name(empty)],
            consequence_summary=[ConsequenceSummary(kind="mate_net", involved_squares=["i0"])],
        )


class Crasher:
    name = "dummy_crash"

    def analyze(self, fen: str, resources: Any, params: dict[str, Any] | None = None) -> AnalysisResult:
        raise RuntimeError("고장")


@pytest.fixture(scope="module")
def dev() -> tuple[Case, ...]:
    return dataset.load("dev")


@pytest.fixture(scope="module")
def pressure(dev: tuple[Case, ...]) -> Case:
    return next(c for c in dev if c.fen == MANDATED)


def answer(case: Case, **changes: Any) -> AnalysisResult:
    """정답지를 그대로 옮긴 답. 채점기가 맞는 답에 +5를 주는지 보는 데만 쓴다."""
    content: dict[str, Any] = {
        "explanation_mode": "causal_explained",
        "primary_targets": case.valid_target_squares[:2],
        "culprit_pieces": case.valid_culprit_pieces[:2],
        "consequence_summary": [ConsequenceSummary(kind=case.expected_consequence_types[0])],
    }
    return AnalysisResult.model_validate(content | changes)


def judged(case: Case, result: AnalysisResult) -> tuple[Outcome, float]:
    score = score_case(case, result, FREE)
    return score.outcome, score.points


# --- 더미 전략으로 보는 심판 전체 ------------------------------------------------------


def test_always_abstaining_earns_three_on_traps_and_loses_one_elsewhere(dev: tuple[Case, ...]) -> None:
    scores = run_eval.evaluate(AlwaysAbstain(), dev, None, None)
    for score in scores:
        assert score.points == (3.0 if score.category is Category.TRAP else -1.0), score
    metrics = summarize(scores)
    traps = sum(c.category is Category.TRAP for c in dev)
    assert metrics.total_score == 3 * traps - (len(dev) - traps)
    assert metrics.trap_abstention_acc == 1.0
    assert metrics.tactical_acc == metrics.quiet_positional_acc == metrics.complex_pressure_acc == 0.0
    assert metrics.hallucination_count == 0
    assert metrics.false_positive_rate == 0.0
    assert metrics.mean_explained_ply is None


def test_hallucinating_costs_fifteen_everywhere(dev: tuple[Case, ...]) -> None:
    scores = run_eval.evaluate(Hallucinator(), dev, None, None)
    assert {s.points for s in scores} == {-15.0}
    assert {s.outcome for s in scores} == {Outcome.HALLUCINATION}
    metrics = summarize(scores)
    assert metrics.hallucination_count == len(dev) > 0
    assert metrics.total_score == -15 * len(dev)
    assert metrics.false_positive_rate == 1.0


def test_a_crashing_strategy_fails_the_case_but_not_the_run(dev: tuple[Case, ...]) -> None:
    scores = run_eval.evaluate(Crasher(), dev[:3], None, None)
    assert [s.outcome for s in scores] == [Outcome.ERROR] * 3
    assert summarize(scores).error_count == 3
    assert summarize(scores).total_score == -45


# --- 채점 ------------------------------------------------------------------------------


def test_the_answer_key_itself_scores_full_marks(dev: tuple[Case, ...]) -> None:
    for case in dev:
        if case.category is Category.TRAP:
            continue
        assert judged(case, answer(case)) == (Outcome.CORRECT, 5.0), case.id


def test_explaining_a_trap_is_punished_even_when_every_fact_is_true(dev: tuple[Case, ...]) -> None:
    trap = next(c for c in dev if c.category is Category.TRAP)
    king = chess.square_name(chess.Board(trap.fen).pieces(chess.KING, chess.WHITE).pop())
    result = AnalysisResult(
        explanation_mode="causal_explained",
        primary_targets=[king],
        culprit_pieces=[king],
        consequence_summary=[ConsequenceSummary(kind="positional_bind")],
    )
    assert judged(trap, result) == (Outcome.TRAP_EXPLAINED, -15.0)


@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        ({"primary_targets": ["a8"]}, Outcome.WRONG_ANSWER),
        ({"culprit_pieces": ["a1"]}, Outcome.WRONG_ANSWER),
        ({"consequence_summary": [ConsequenceSummary(kind="mate_net")]}, Outcome.WRONG_ANSWER),
        ({"consequence_summary": []}, Outcome.INCOMPLETE),
        ({"primary_targets": []}, Outcome.INCOMPLETE),
        ({"culprit_pieces": []}, Outcome.INCOMPLETE),
        ({"culprit_pieces": ["e4", "a5"]}, Outcome.HALLUCINATION),
    ],
)
def test_wrong_explanations_cost_fifteen(pressure: Case, changes: dict[str, Any], outcome: Outcome) -> None:
    assert judged(pressure, answer(pressure, **changes)) == (outcome, -15.0)


def test_a_false_fact_is_punished_even_when_abstaining(pressure: Case) -> None:
    lie = EvidenceItem(concept_id="pin", target_square="e3", attackers=["a7"])
    result = AnalysisResult(explanation_mode="dynamic_line_only", evidence_items=[lie])
    assert judged(pressure, result) == (Outcome.HALLUCINATION, -15.0)


def test_scattering_squares_does_not_count_as_a_hit() -> None:
    assert on_target(["e3"], ["e3", "h2"])
    assert on_target(["e3", "a1"], ["e3", "h2"])
    assert not on_target(["e3", "a1", "b1"], ["e3", "h2"])
    assert not on_target([], ["e3"])
    assert not on_target(["e3", "e3", "a1", "b1"], ["e3"])  # 같은 칸을 되풀이해도 한 번이다


# --- 사실 검증기 -----------------------------------------------------------------------


def evidence(**fields: Any) -> AnalysisResult:
    item = EvidenceItem.model_validate({"concept_id": "x", "target_square": "e3"} | fields)
    return AnalysisResult(explanation_mode="dynamic_line_only", evidence_items=[item])


def kinds(fen: str, result: AnalysisResult) -> set[ViolationKind]:
    return {v.kind for v in verify(fen, result).violations}


def test_the_mandated_position_is_counted_as_a_person_would() -> None:
    board = chess.Board(MANDATED)
    assert names(guards(board, chess.E3, chess.BLACK).must) == ["e4"]
    assert names(guards(board, chess.E3, chess.WHITE).must) == ["f2", "d3"]
    assert names(xray(board, chess.E3, chess.BLACK)) == ["e8"]


def test_true_evidence_passes() -> None:
    told = evidence(attackers=["e4"], defenders=["f2", "d3"], xray_attackers=["e8"])
    assert verify(MANDATED, told).truthful
    assert verify(MANDATED, evidence(attackers=["e4"], defenders=["f2", "d3"])).truthful
    assert verify(MANDATED, evidence()).truthful  # 화력을 말하지 않으면 틀릴 것도 없다


@pytest.mark.parametrize(
    ("fields", "kind"),
    [
        ({"attackers": ["e4", "g4"], "defenders": ["f2", "d3"]}, ViolationKind.WRONG_ATTACKERS),
        ({"attackers": [], "defenders": ["f2", "d3"]}, ViolationKind.WRONG_ATTACKERS),
        ({"attackers": ["e4"], "defenders": ["f2"]}, ViolationKind.WRONG_DEFENDERS),
        ({"attackers": ["e4"], "defenders": ["f2", "d3", "e2"]}, ViolationKind.WRONG_DEFENDERS),
        (
            {"attackers": ["e4"], "defenders": ["f2", "d3"], "xray_attackers": ["c7"]},
            ViolationKind.WRONG_XRAY,
        ),
        ({"potential_attackers": ["a7"]}, ViolationKind.WRONG_POTENTIAL),
        ({"attackers": ["k4"]}, ViolationKind.INVALID_SQUARE),
        ({"target_square": "e9"}, ViolationKind.INVALID_SQUARE),
        ({"target_square": None, "attackers": ["e4"]}, ViolationKind.WRONG_ATTACKERS),
    ],
)
def test_false_evidence_is_caught(fields: dict[str, Any], kind: ViolationKind) -> None:
    assert kind in kinds(MANDATED, evidence(**fields))


def test_a_pinned_defender_may_be_listed_or_left_out() -> None:
    fen = "4r1k1/8/8/8/8/2n5/4B3/4K3 b - - 0 1"  # e2 비숍은 킹에 묶여 d1을 지키지 못한다
    for defenders in (["e1"], ["e1", "e2"]):
        told = evidence(target_square="d1", attackers=["c3"], defenders=defenders)
        assert ViolationKind.WRONG_DEFENDERS not in kinds(fen, told)


def test_future_evidence_is_checked_on_the_board_it_talks_about() -> None:
    claim = {"target_square": "e3", "attackers": ["e4"], "defenders": ["f2", "d3", "d2"]}
    item = EvidenceItem.model_validate({"concept_id": "x"} | claim)
    later = {"explanation_mode": "dynamic_line_only", "evidence_items": [item], "explained_ply": 1}
    reached = AnalysisResult.model_validate(later | {"explained_line": ["e1d2"]})
    # 킹이 d2로 오면 e3를 더 지키지만, f4로 이어지는 공격이 있어 킹은 적어도 빼도 된다
    assert ViolationKind.WRONG_DEFENDERS not in kinds(MANDATED, reached)
    assert ViolationKind.WRONG_DEFENDERS in kinds(MANDATED, evidence(**claim))
    illegal = AnalysisResult.model_validate(later | {"explained_line": ["e1e5"]})
    assert kinds(MANDATED, illegal) == {ViolationKind.BROKEN_LINE}
    silent = verify(MANDATED, AnalysisResult.model_validate(later))
    assert silent.truthful and silent.unverified == 1


# --- 예산 ------------------------------------------------------------------------------


def usage_metrics(pressure: Case, ms: list[float], calls: list[int]) -> tuple[bool, bool]:
    scores: list[CaseScore] = [
        score_case(pressure, answer(pressure), Usage(m, c, 0)) for m, c in zip(ms, calls, strict=True)
    ]
    metrics = summarize(scores)
    return metrics.passes_rpi5, metrics.passes_pc


def test_both_budgets_are_judged_at_once(pressure: Case) -> None:
    assert usage_metrics(pressure, [25.0, 25.0], [2, 2]) == (True, True)
    assert usage_metrics(pressure, [25.1, 25.1], [2, 2]) == (False, True)
    assert usage_metrics(pressure, [1.0, 1.0], [2, 3]) == (False, True)
    assert usage_metrics(pressure, [100.0, 100.0], [5, 5]) == (False, True)
    assert usage_metrics(pressure, [100.1, 100.1], [0, 0]) == (False, False)
    assert usage_metrics(pressure, [1.0, 1.0], [5, 6]) == (False, False)


def test_percentile_ignores_only_the_slowest_five_percent() -> None:
    assert percentile([1.0] * 95 + [900.0] * 5, 95) == 1.0
    assert percentile([1.0] * 94 + [900.0] * 6, 95) == 900.0


def test_underreported_usage_is_replaced_by_what_the_judge_measured(pressure: Case) -> None:
    class Modest:
        name = "dummy_modest"

        def analyze(self, fen: str, resources: Any, params: dict[str, Any] | None = None) -> AnalysisResult:
            resources.count_lut(7)
            sum(range(200_000))
            return AnalysisResult(
                explanation_mode="dynamic_line_only", budget_used=BudgetUsage(sf_calls=3)
            )

    (score,) = run_eval.evaluate(Modest(), [pressure], None, None)
    assert score.usage.lut_calls == 7
    assert score.usage.sf_calls == 3
    assert score.usage.python_ms > 0


# --- 문제은행 --------------------------------------------------------------------------


@needs_holdout
def test_splits_are_balanced_disjoint_and_seventy_thirty() -> None:
    banks = {split: dataset.load(split) for split in SPLITS}
    assert validate_dataset.split_errors(dict(banks)) == []
    assert sum(map(len, banks.values())) >= 80


def test_the_mandated_position_is_in_dev(dev: tuple[Case, ...]) -> None:
    assert MANDATED in {c.fen for c in dev if c.category is Category.PRESSURE}


@pytest.mark.parametrize("split", ["dev", pytest.param("holdout", marks=needs_holdout)])
def test_every_label_follows_from_the_board_and_the_stored_line(split: Split) -> None:
    """Stockfish 없이, 저장한 수순과 판만으로 라벨을 다시 만들어 견준다."""
    problems = {c.id: found for c in dataset.load(split) if (found := validate_dataset.case_errors(c, None))}
    assert problems == {}


def test_traps_have_no_labels_and_the_rest_do() -> None:
    for case in (c for split in STORED for c in dataset.load(split)):
        labels = (case.valid_target_squares, case.valid_culprit_pieces, case.expected_consequence_types)
        if case.category is Category.TRAP:
            assert labels == ([], [], [])
        else:
            assert all(labels)


def test_a_wrong_label_is_caught(pressure: Case) -> None:
    for changes in (
        {"valid_target_squares": ["a7"]},
        {"valid_culprit_pieces": [*pressure.valid_culprit_pieces, "a1"]},
        {"expected_consequence_types": ["mate_net"]},
        {"favored_side": "white"},
        {"expected_mode": "dynamic_line_only"},
    ):
        assert validate_dataset.case_errors(pressure.model_copy(update=changes), None), changes


def test_an_edited_bank_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("dev.json", "manifest.json"):
        (tmp_path / name).write_bytes((dataset.DATASETS / name).read_bytes())
    monkeypatch.setattr(dataset, "DATASETS", tmp_path)
    monkeypatch.setattr(dataset, "MANIFEST", tmp_path / "manifest.json")
    assert dataset.load("dev")
    edited = json.loads((tmp_path / "dev.json").read_text(encoding="utf-8"))
    edited["cases"][0]["title"] += "!"
    (tmp_path / "dev.json").write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        dataset.load("dev")


def test_static_edges_see_an_obvious_advantage() -> None:
    assert proofs.static_edges(chess.Board(MANDATED), chess.BLACK)
    assert not proofs.static_edges(chess.Board(), chess.WHITE)


# --- 실행기 ----------------------------------------------------------------------------


def test_the_holdout_stays_locked_without_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "result.json"
    spec = f"{__name__}:AlwaysAbstain"
    assert run_eval.main(["--strategy", spec, "--split", "holdout", "--out", str(out)]) == 2
    assert "--allow-holdout" in capsys.readouterr().err
    assert not out.exists()


def test_the_cli_writes_every_metric(tmp_path: Path) -> None:
    try:
        engine_path()
    except FileNotFoundError:
        pytest.skip("Stockfish가 없는 환경")
    out = tmp_path / "result.json"
    spec = f"{__name__}:AlwaysAbstain"
    assert run_eval.main(["--strategy", spec, "--split", "dev", "--params-json", "{}", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["metrics"]) >= {
        "total_score", "normalized_score", "false_positive_rate", "hallucination_count",
        "tactical_acc", "quiet_positional_acc", "complex_pressure_acc", "trap_abstention_acc",
        "mean_explained_ply", "p95_python_ms", "avg_sf_calls", "avg_lut_calls",
        "passes_rpi5", "passes_pc",
    }  # fmt: skip
    assert Counter(r["category"] for r in report["results"]).keys() == {c.value for c in Category}


@needs_holdout
def test_an_allowed_holdout_run_keeps_the_case_results_out(tmp_path: Path) -> None:
    try:
        engine_path()
    except FileNotFoundError:
        pytest.skip("Stockfish가 없는 환경")
    out = tmp_path / "result.json"
    spec = f"{__name__}:AlwaysAbstain"
    assert run_eval.main(
        ["--strategy", spec, "--split", "holdout", "--allow-holdout", "--out", str(out)]
    ) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["results"] is None
