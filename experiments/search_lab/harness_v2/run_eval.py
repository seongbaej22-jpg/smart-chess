"""전략 하나를 2판 문제은행으로 채점한다. 채점 규칙은 1판과 같다.

    python -m experiments.search_lab.harness_v2.run_eval \\
        --strategy <module:Class> --split dev --params-json '{}' --out result.json

묶음마다 돌려주는 것이 다르다.
- dev: 문항별 결과와 틀린 까닭까지 모두. 몇 번이든 돌린다.
- validation: 총점과 통과 여부만. 좋아진 후보만 가끔 돌리고, 횟수를 기록한다.
- holdout: 라운드 끝에 한 번. 유형별 점수까지 내고 문항별 결과는 내지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

from experiments.search_lab.harness import run_eval as first
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.scorer import Metrics, summarize
from experiments.search_lab.harness_v2 import dataset, ledger, vault
from experiments.search_lab.harness_v2.dataset import Split

# 통과 기준. 틀린 해설 하나가 맞힌 해설 넷을 지우므로(-15와 +5), 점수와 틀린 비율을 함께 본다
PASS_SCORE = 0.5
PASS_FALSE_POSITIVES = 0.05
VALIDATION_METRICS = ("total_score", "normalized_score", "passes_rpi5", "passes_pc", "avg_sf_calls")
JUDGE_FILES = ("run_eval.py", "dataset.py", "ledger.py", "vault.py")


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    split: Split = args.split
    if split == "holdout" and not args.allow_holdout:
        return _refuse("holdout은 최종 확인용입니다. 정말 실행하려면 --allow-holdout을 함께 넘겨 주세요.")
    sha, sealed = dataset.digest(split), split != "dev"
    if sealed and ledger.left(split, sha) <= 0:
        limit = ledger.LIMITS[split]
        return _refuse(f"이 문제은행의 {split}은(는) 이미 {limit}번 실행했습니다. 새 라운드의 문항이 필요합니다.")
    try:
        cases = dataset.load(split, dataset.take_key(split))
    except vault.WrongKey as error:
        return _refuse(str(error))
    strategy = first.load_strategy(args.strategy)
    with Engine() as engine:
        metrics = summarize(scores := first.evaluate(strategy, cases, args.params_json, engine))
        engine_name = engine.name
    report: dict[str, Any] = {
        "strategy": args.strategy,
        "strategy_name": str(getattr(strategy, "name", "")),
        "params": args.params_json,
        "split": split,
        "cases": len(cases),
        "engine": engine_name,
        "dataset_sha256": sha,
        "judge_sha256": judge_digest(),
        "metrics": visible(split, metrics),
        "results": None if sealed else [first._row(s) for s in scores],
    }
    if sealed:
        ledger.write(
            ledger.Run(
                at=ledger.now(),
                split=split,
                dataset_sha256=sha,
                strategy=args.strategy,
                params=args.params_json,
                engine=engine_name,
                total_score=metrics.total_score,
                passed=passed(metrics),
            )
        )
        report["runs_left"] = ledger.left(split, sha)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(summary(report["strategy_name"], split, metrics))
    if sealed:
        print(f"  이 문제은행에서 남은 {split} 실행: {report['runs_left']}번")
    return 0


def passed(metrics: Metrics) -> bool:
    return (
        metrics.normalized_score >= PASS_SCORE
        and metrics.false_positive_rate <= PASS_FALSE_POSITIVES
        and metrics.hallucination_count == 0
        and metrics.error_count == 0
        and metrics.passes_rpi5
    )


def visible(split: Split, metrics: Metrics) -> dict[str, object]:
    """validation에서는 무엇을 틀렸는지 짐작할 수 있는 값(유형별 점수, 틀린 해설 수)을 뺀다."""
    every = metrics.dump()
    shown = {name: every[name] for name in VALIDATION_METRICS} if split == "validation" else every
    return shown | {"passed": passed(metrics)}


def summary(name: str, split: Split, metrics: Metrics) -> str:
    verdict = "통과" if passed(metrics) else "미달"
    if split != "validation":
        return first.table(name, split, metrics) + f"\n  판정: {verdict}"
    return f"{name} (validation): {metrics.total_score:+.1f}점, 정규화 {metrics.normalized_score:+.3f}, {verdict}"


def judge_digest() -> str:
    """1판의 채점 코드와 2판의 실행 코드를 함께 본 해시. 이 값이 다른 두 결과는 견줄 수 없다."""
    found = hashlib.sha256(first.judge_digest().encode())
    for name in JUDGE_FILES:
        found.update((Path(__file__).parent / name).read_text(encoding="utf-8").encode())
    return found.hexdigest()


def _refuse(why: str) -> int:
    print(why, file=sys.stderr)
    return 2


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="형세 해설 전략 채점(2판)")
    parser.add_argument("--strategy", required=True, help="module:Class")
    parser.add_argument("--split", choices=get_args(Split), default="dev")
    parser.add_argument("--allow-holdout", action="store_true", help="holdout을 한 번 실행한다")
    parser.add_argument("--params-json", type=first._params, default={}, help="전략에 넘길 JSON 객체")
    parser.add_argument("--out", type=Path, help="결과 JSON을 저장할 곳")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
