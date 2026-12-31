"""전략 하나를 문제은행으로 채점한다.

python -m experiments.search_lab.harness.run_eval \\
    --strategy <module:Class> --split dev --params-json '{}' --out result.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.search_lab.harness import dataset
from experiments.search_lab.harness.dataset import Case, Category, Split
from experiments.search_lab.harness.resources import Engine, MeteredResources
from experiments.search_lab.harness.schema import AnalysisResult
from experiments.search_lab.harness.scorer import (
    CaseScore,
    Metrics,
    Outcome,
    Usage,
    score_case,
    score_error,
    summarize,
)

JUDGE_FILES = ("schema.py", "geometry.py", "resources.py", "verifier.py", "scorer.py", "run_eval.py")


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    split: Split = args.split
    if split == "holdout" and not args.allow_holdout:
        print("holdout은 최종 확인용입니다. 정말 실행하려면 --allow-holdout을 함께 넘겨 주세요.", file=sys.stderr)
        return 2
    strategy = load_strategy(args.strategy)
    cases = dataset.load(split)
    with Engine() as engine:
        scores = evaluate(strategy, cases, args.params_json, engine)
        engine_name = engine.name
    metrics = summarize(scores)
    report = {
        "strategy": args.strategy,
        "strategy_name": str(getattr(strategy, "name", "")),
        "params": args.params_json,
        "split": split,
        "cases": len(cases),
        "engine": engine_name,
        "dataset_sha256": dataset.digest(split),
        "judge_sha256": judge_digest(),
        "metrics": metrics.dump(),
        # holdout은 문항별 결과를 남기지 않는다. 남기면 다음 전략이 그것을 보고 맞추게 된다
        "results": [_row(s) for s in scores] if split == "dev" else None,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(table(str(report["strategy_name"]), split, metrics))
    return 0


def evaluate(
    strategy: Any, cases: Sequence[Case], params: dict[str, Any] | None, engine: Engine | None
) -> list[CaseScore]:
    return [_run_case(strategy, case, params, engine) for case in cases]


def _run_case(
    strategy: Any, case: Case, params: dict[str, Any] | None, engine: Engine | None
) -> CaseScore:
    tools = MeteredResources(engine)
    result: object = None
    problem = ""
    started = time.perf_counter()
    try:
        # 전략이 params를 고쳐도 다음 문항에 번지지 않도록 사본을 준다
        result = strategy.analyze(case.fen, tools, json.loads(json.dumps(params or {})))
    except Exception as error:  # 전략의 어떤 오류도 채점을 멈추지 않고 그 문항의 오답이 된다
        problem = f"{type(error).__name__}: {error}"
    own_ms = max(0.0, (time.perf_counter() - started - tools.waited_s) * 1000)
    if not isinstance(result, AnalysisResult):
        problem = problem or f"AnalysisResult가 아니라 {type(result).__name__}을(를) 돌려줌"
        return score_error(case, problem, Usage(own_ms, tools.sf_calls, tools.lut_calls))
    told = result.budget_used
    usage = Usage(
        python_ms=max(own_ms, told.python_ms),
        sf_calls=max(tools.sf_calls, told.sf_calls),
        lut_calls=max(tools.lut_calls, told.lut_calls),
    )
    return score_case(case, result, usage)


def load_strategy(spec: str) -> Any:
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"전략은 module:Class로 적어야 합니다: {spec!r}")
    return getattr(importlib.import_module(module), name)()


def judge_digest() -> str:
    """심판 코드의 해시. 이 값이 다른 두 결과는 견줄 수 없다."""
    found = hashlib.sha256()
    for name in JUDGE_FILES:
        text = (Path(__file__).parent / name).read_text(encoding="utf-8")
        found.update(text.encode())
    return found.hexdigest()


def _row(score: CaseScore) -> dict[str, Any]:
    return {
        "id": score.case_id,
        "category": score.category.value,
        "outcome": score.outcome.value,
        "points": score.points,
        "detail": score.detail,
        "explained_ply": score.explained_ply,
        "unverified": score.unverified,
        "python_ms": round(score.usage.python_ms, 3),
        "sf_calls": score.usage.sf_calls,
        "lut_calls": score.usage.lut_calls,
    }


def table(name: str, split: str, metrics: Metrics) -> str:
    accuracy = {
        Category.TACTICAL: metrics.tactical_acc,
        Category.QUIET: metrics.quiet_positional_acc,
        Category.PRESSURE: metrics.complex_pressure_acc,
        Category.TRAP: metrics.trap_abstention_acc,
    }
    ply = "없음" if metrics.mean_explained_ply is None else f"{metrics.mean_explained_ply:g}"
    lines = [
        f"{name} ({split}): {metrics.total_score:+.1f}점, 정규화 {metrics.normalized_score:+.3f}",
        *(f"  {category.value:<18} {value:6.1%}" for category, value in accuracy.items()),
        f"  틀린 해설 비율 {metrics.false_positive_rate:.1%}, 환각 {metrics.hallucination_count}문항, "
        f"오류 {metrics.error_count}문항",
        f"  확인하지 못한 근거 {metrics.unverified_count}개, 평균 t* {ply}",
        f"  python p95 {metrics.p95_python_ms:.1f}ms, Stockfish 평균 {metrics.avg_sf_calls:.2f}번, "
        f"LUT 평균 {metrics.avg_lut_calls:.1f}번",
        f"  예산: rpi5 {_mark(metrics.passes_rpi5)}, pc {_mark(metrics.passes_pc)}",
        "  " + ", ".join(f"{o} {metrics.outcomes[o]}" for o in Outcome if metrics.outcomes[o]),
    ]
    return "\n".join(lines)


def _mark(passed: bool) -> str:
    return "통과" if passed else "초과"


def _params(text: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("--params-json은 JSON 객체여야 합니다")
    return value


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="형세 해설 전략 채점")
    parser.add_argument("--strategy", required=True, help="module:Class")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--allow-holdout", action="store_true", help="잠긴 holdout을 실행한다")
    parser.add_argument("--params-json", type=_params, default={}, help="전략에 넘길 JSON 객체")
    parser.add_argument("--out", type=Path, help="결과 JSON을 저장할 곳")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
