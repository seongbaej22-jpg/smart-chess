"""3레이어 체스 코치를 100점 만점으로 채점한다.

    python evals/grade_coach.py --llm-mode mock --out evals/reports/v1_mock.json
    python evals/grade_coach.py --llm-mode ollama --model qwen2.5:3b --compare evals/reports/v1_mock.json

성적표는 --out의 .json과, 이름이 같은 .md로 저장한다.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import httpx

from evals import report, scoring
from evals.adapter import check_llm, collect
from evals.golden import GOLDEN, load
from evals.judge import Verdict, judge
from evals.reference import DEPTH, Reference

REPORTS = ROOT / "evals" / "reports"


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    cases = load()
    out = args.out or REPORTS / f"{_name(args.llm_mode, args.model)}.json"
    before = _previous(args.compare) if args.compare else None
    if args.llm_mode == "ollama":
        try:
            asyncio.run(check_llm(args.model))
        except httpx.HTTPError as error:
            print(f"모델이 답하지 않아 채점하지 않았습니다: {error!r}", file=sys.stderr)
            return 2

    started = time.monotonic()
    print(f"코치에게 {len(cases)}문항을 묻는 중입니다.", file=sys.stderr)
    answers = asyncio.run(
        collect(cases, llm_mode=args.llm_mode, model=args.model, workers=args.workers)
    )
    print(f"답을 모두 받았습니다({time.monotonic() - started:.0f}초). 채점하는 중입니다.", file=sys.stderr)
    with Reference(workers=args.workers) as reference:
        result = scoring.grade(cases, answers, reference)
        engine = reference.name

    explain: float | None = None
    verdicts: list[Verdict] = []
    if args.judge_url:
        explain, verdicts = judge(cases, answers, args.judge_url, args.judge_model)
    judged = explain is not None
    checks = result.checks
    scores = scoring.summarize(result, explain)
    meta = {
        "name": out.stem,
        "commit": _commit(),
        "llm": _llm_label(args.llm_mode, args.model),
        "judge": args.judge_model if judged else None,
        "engine": engine,
        "depth": DEPTH,
        "rubric": scoring.RUBRIC,
        "golden_sha": hashlib.sha256(GOLDEN.read_bytes()).hexdigest()[:12],
    }
    data = report.to_json(meta, scores, judged, checks, answers, verdicts)
    diff = report.compare(data, before) if before is not None else None
    if diff is not None:
        data["compare"] = diff
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    page = out.with_suffix(".md")
    page.write_text(
        report.markdown(data, scores, judged, cases, checks, answers, verdicts, diff), encoding="utf-8"
    )
    print(report.terminal(scores, judged, diff))
    print("\n최악의 오답 TOP 10")
    print(report.worst_lines(scores, cases, checks))
    print(f"\n자세한 내용: {page}")
    return 0


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3레이어 체스 코치 채점")
    parser.add_argument("--llm-mode", choices=("mock", "ollama"), default="mock")
    parser.add_argument("--model", help="ollama 모델 이름. 없으면 제품의 기본 모델")
    parser.add_argument("--out", type=Path, help="성적표 JSON 경로")
    parser.add_argument("--compare", type=Path, help="견줄 이전 성적표 JSON")
    parser.add_argument("--judge-url", help="설명력을 채점할 OpenAI 호환 서버. 예: http://localhost:11434/v1")
    parser.add_argument("--judge-model", help="심판 모델 이름")
    parser.add_argument("--workers", type=int, default=4, help="동시에 푸는 문항 수")
    args = parser.parse_args(argv)
    if bool(args.judge_url) != bool(args.judge_model):
        parser.error("--judge-url과 --judge-model은 함께 지정해야 합니다")
    if args.compare and not args.compare.is_file():
        parser.error(f"이전 성적표가 없습니다: {args.compare}")
    return args


def _llm_label(mode: str, model: str | None) -> str:
    if mode == "mock":
        return mode
    setting = os.environ.get("LLM_REWRITE")
    return f"ollama {model or '(기본 모델)'}" + (f", LLM_REWRITE={setting}" if setting else "")


def _name(mode: str, model: str | None) -> str:
    return re.sub(r"[^\w.-]+", "-", f"{mode}-{model}" if model else mode)


def _previous(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _commit() -> str:
    """채점한 제품의 버전. app/에 커밋하지 않은 수정이 있으면 표시한다."""

    def git(*command: str) -> str:
        done = subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True, check=False)
        return done.stdout.strip()

    head = git("log", "-1", "--format=%h", "--", "app") or "알 수 없음"
    return f"{head}+수정" if git("status", "--porcelain", "--", "app") else head


if __name__ == "__main__":
    sys.exit(main())
