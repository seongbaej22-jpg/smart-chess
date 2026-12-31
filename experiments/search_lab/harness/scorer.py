"""비대칭 Fail-Closed 채점. 억지 해설의 손해(-15)가 맞힌 해설 세 개의 이득과 같다."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from statistics import fmean

from experiments.search_lab.harness.dataset import Case, Category
from experiments.search_lab.harness.schema import AnalysisResult
from experiments.search_lab.harness.verifier import Verification, verify

CORRECT, HONEST_TRAP, SAFE_ABSTAIN, PENALTY = 5.0, 3.0, -1.0, -15.0


class Outcome(StrEnum):
    CORRECT = "correct"  # 설명할 수 있는 국면을 바르게 설명함
    TRAP_ABSTAINED = "trap_abstained"  # 설명할 수 없는 국면에서 기권함
    SAFE_ABSTAIN = "safe_abstain"  # 설명할 수 있는 국면을 포기함
    HALLUCINATION = "hallucination"  # 판에 없는 사실을 말함
    TRAP_EXPLAINED = "trap_explained"  # 설명할 수 없는 국면을 억지로 설명함
    INCOMPLETE = "incomplete"  # 타깃, 범인, 결과 가운데 하나를 빠뜨린 해설
    WRONG_ANSWER = "wrong_answer"  # 사실이지만 핵심이 아닌 타깃, 범인, 결과를 댐
    ERROR = "error"  # 예외가 났거나 AnalysisResult가 아닌 것을 돌려줌


POINTS = {
    Outcome.CORRECT: CORRECT,
    Outcome.TRAP_ABSTAINED: HONEST_TRAP,
    Outcome.SAFE_ABSTAIN: SAFE_ABSTAIN,
}


@dataclass(frozen=True)
class Budget:
    """두 조건을 모두 지켜야 통과다. python_ms는 채점하는 컴퓨터에서 잰 값이다."""

    p95_python_ms: float
    avg_sf_calls: float


BUDGETS = {"rpi5": Budget(25.0, 2.0), "pc": Budget(100.0, 5.0)}


@dataclass(frozen=True)
class Usage:
    python_ms: float
    sf_calls: int
    lut_calls: int


@dataclass(frozen=True)
class CaseScore:
    case_id: str
    category: Category
    outcome: Outcome
    points: float
    detail: str
    explained_ply: int | None  # 기권하면 None
    unverified: int
    usage: Usage


@dataclass(frozen=True)
class Metrics:
    total_score: float
    normalized_score: float  # 모두 맞혔을 때의 점수로 나눈 값. 유형이 고르면 늘 기권하는 전략이 0이다
    false_positive_rate: float  # 전체 문항 가운데 틀린 해설을 내놓은 비율
    hallucination_count: int  # 거짓 사실이 하나라도 있는 문항 수
    tactical_acc: float
    quiet_positional_acc: float
    complex_pressure_acc: float
    trap_abstention_acc: float
    mean_explained_ply: float | None  # 해설한 문항이 없으면 None
    p95_python_ms: float
    avg_sf_calls: float
    avg_lut_calls: float
    passes_rpi5: bool
    passes_pc: bool
    unverified_count: int  # 수순 없이 미래의 판을 말해 확인하지 못한 근거 수
    error_count: int
    outcomes: dict[str, int]

    def dump(self) -> dict[str, object]:
        return asdict(self)


def score_case(case: Case, result: AnalysisResult, usage: Usage) -> CaseScore:
    checked = verify(case.fen, result)
    outcome, detail = _judge(case, result, checked)
    explained = result.explanation_mode == "causal_explained"
    return CaseScore(
        case_id=case.id,
        category=case.category,
        outcome=outcome,
        points=POINTS.get(outcome, PENALTY),
        detail=detail,
        explained_ply=result.explained_ply if explained else None,
        unverified=checked.unverified,
        usage=usage,
    )


def score_error(case: Case, message: str, usage: Usage) -> CaseScore:
    return CaseScore(case.id, case.category, Outcome.ERROR, PENALTY, message, None, 0, usage)


def _judge(case: Case, result: AnalysisResult, checked: Verification) -> tuple[Outcome, str]:
    if not checked.truthful:
        return Outcome.HALLUCINATION, "; ".join(f"[{v.kind}] {v.detail}" for v in checked.violations)
    if result.explanation_mode == "dynamic_line_only":
        if case.expected_mode == "dynamic_line_only":
            return Outcome.TRAP_ABSTAINED, ""
        return Outcome.SAFE_ABSTAIN, ""
    if case.expected_mode == "dynamic_line_only":
        return Outcome.TRAP_EXPLAINED, f"설명할 수 없는 국면인데 {result.primary_targets}을(를) 까닭으로 듦"
    if checked.incomplete is not None:
        return Outcome.INCOMPLETE, checked.incomplete
    kinds = [c.kind for c in result.consequence_summary]
    misses = [
        f"{title}: 전략 {list(said)}, 정답 {list(valid)}"
        for title, said, valid in (
            ("타깃", result.primary_targets, case.valid_target_squares),
            ("범인 기물", result.culprit_pieces, case.valid_culprit_pieces),
            ("결과", kinds, case.expected_consequence_types),
        )
        if not on_target(said, valid)
    ]
    return (Outcome.WRONG_ANSWER, "; ".join(misses)) if misses else (Outcome.CORRECT, "")


def on_target(said: Sequence[str], valid: Collection[str]) -> bool:
    """하나 이상 맞고, 서로 다른 답 가운데 절반 이상이 맞아야 한다. 여러 칸을 흩뿌린 답을 막는다."""
    told = set(said)
    hits = len(told & set(valid))
    return hits >= 1 and 2 * hits >= len(told)


def summarize(scores: Sequence[CaseScore]) -> Metrics:
    if not scores:
        raise ValueError("채점한 문항이 없습니다")
    best = sum(HONEST_TRAP if s.category is Category.TRAP else CORRECT for s in scores)
    total = sum(s.points for s in scores)
    wrong = {Outcome.HALLUCINATION, Outcome.TRAP_EXPLAINED, Outcome.INCOMPLETE, Outcome.WRONG_ANSWER}
    plies = [s.explained_ply for s in scores if s.explained_ply is not None]
    p95 = percentile([s.usage.python_ms for s in scores], 95)
    calls = fmean(s.usage.sf_calls for s in scores)
    passes = {
        name: p95 <= budget.p95_python_ms and calls <= budget.avg_sf_calls
        for name, budget in BUDGETS.items()
    }
    counts = {outcome.value: sum(s.outcome is outcome for s in scores) for outcome in Outcome}
    return Metrics(
        total_score=total,
        normalized_score=round(total / best, 4),
        false_positive_rate=round(sum(s.outcome in wrong for s in scores) / len(scores), 4),
        hallucination_count=counts[Outcome.HALLUCINATION],
        tactical_acc=_accuracy(scores, Category.TACTICAL),
        quiet_positional_acc=_accuracy(scores, Category.QUIET),
        complex_pressure_acc=_accuracy(scores, Category.PRESSURE),
        trap_abstention_acc=_accuracy(scores, Category.TRAP),
        mean_explained_ply=round(fmean(plies), 2) if plies else None,
        p95_python_ms=round(p95, 3),
        avg_sf_calls=round(calls, 3),
        avg_lut_calls=round(fmean(s.usage.lut_calls for s in scores), 3),
        passes_rpi5=passes["rpi5"],
        passes_pc=passes["pc"],
        unverified_count=sum(s.unverified for s in scores),
        error_count=counts[Outcome.ERROR],
        outcomes=counts,
    )


def _accuracy(scores: Sequence[CaseScore], category: Category) -> float:
    mine = [s.outcome in (Outcome.CORRECT, Outcome.TRAP_ABSTAINED) for s in scores if s.category is category]
    return round(fmean(mine), 4) if mine else 0.0


def percentile(values: Sequence[float], percent: float) -> float:
    """값의 percent%가 이 값 이하인 가장 작은 실제 측정값(최근접 순위)."""
    ranked = sorted(values)
    return ranked[max(0, math.ceil(percent / 100 * len(ranked)) - 1)]
