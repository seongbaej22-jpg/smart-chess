"""전략을 고치고 채점받는 한 바퀴. 연습에서 좋아진 후보만 모의고사를 보고, 더 오르지 않으면 멈춘다.

python -m experiments.search_lab.loop.closed_loop --root R6 --tuned reports/tuned_R6.json
python -m experiments.search_lab.loop.closed_loop --root R6 --tune 200
python -m experiments.search_lab.loop.closed_loop --status

- 연습(dev)은 몇 번이든 본다. 틀린 문항과 까닭을 모두 돌려주어 다음에 고칠 것을 정하게 한다.
- 모의고사(validation)는 연습에서 지금 1위를 분명히 앞선 후보만 본다. 총점과 통과 여부만 받고, 볼 수 있는 횟수를
  정해 둔다. 문항은 심판이 잠가 두었고, 여는 열쇠는 환경 변수로만 넘긴다. 점수를 자주 볼수록 그 문항에도 맞춰지기 때문이다.
- 최종 시험은 이 고리가 부르지 않는다. 멈춘 뒤 심판 쪽에서 한 번만 채점한다.

지금까지의 시도는 장부(reports/closed_loop.json)에 남는다. 심판이나 모의고사가 바뀌면 점수를 견줄 수 없으므로 새 라운드를
연다. 연습 문항만 늘었으면 1위를 새 문항으로 다시 재고 이어 간다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Protocol

from experiments.search_lab.harness.scorer import BUDGETS
from experiments.search_lab.loop.bench import LAB, REPORTS, ROOTS, SPLIT, V2, RememberingEngine, run
from experiments.search_lab.loop.optimizer import SPACE, Bench, tune

LEDGER = REPORTS / "closed_loop.json"
EXAM = "validation"


@dataclass(frozen=True)
class Rules:
    confidence: float = 0.9  # 연습 문항을 다시 뽑아 봐도 1위를 앞서는 비율이 이만큼은 되어야 모의고사를 본다
    max_exams: int = 8  # 한 라운드에서 모의고사를 보는 횟수
    patience: int = 3  # 모의고사 점수가 이만큼 잇달아 오르지 않으면 멈춘다


@dataclass(frozen=True)
class Candidate:
    root: str
    params: dict[str, Any]
    code: str  # 전략과 자원 코드의 지문. 수치가 같아도 코드가 바뀌면 다른 후보다

    @property
    def key(self) -> str:
        text = json.dumps([self.root, self.params, self.code], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Practice:
    """연습 결과. 점수는 문항마다 이웃한 세 깊이의 평균이다."""

    points: dict[str, float]
    hallucinations: int
    avg_sf_calls: float
    in_budget: bool
    misses: list[dict[str, str]] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(self.points.values())


@dataclass(frozen=True)
class Exam:
    """모의고사 결과. 심판이 문항별 결과나 유형별 점수를 주더라도 읽지 않는다."""

    total: float
    normalized: float
    passed: bool  # 심판이 정한 합격 기준. 환각과 틀린 해설의 비율이 여기에 들어 있다
    in_budget: bool
    questions: str  # 문제 묶음의 지문


class Judge(Protocol):
    def version(self) -> str: ...

    def drill(self) -> str:
        """연습 문항의 지문."""

    def practice(self, candidate: Candidate) -> Practice: ...

    def exam(self, candidate: Candidate) -> Exam: ...


class ExamFailed(RuntimeError):
    """모의고사를 끝까지 보지 못했다."""


class RoundChanged(RuntimeError):
    """문제나 심판이 바뀌어 장부의 점수와 견줄 수 없다."""


# --- 장부 ---------------------------------------------------------------------------


@dataclass
class Ledger:
    version: str = ""
    drill: str = ""
    best: dict[str, Any] | None = None  # {"candidate", "practice", "exam"}
    turns: list[dict[str, Any]] = field(default_factory=list)
    exams: int = 0
    stale: int = 0  # 잇달아 오르지 않은 모의고사 수

    @classmethod
    def read(cls, path: Path) -> Ledger:
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else cls()

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def stopped(self, rules: Rules) -> str | None:
        if self.stale >= rules.patience:
            return f"모의고사 점수가 {self.stale}번 잇달아 오르지 않음"
        if self.exams >= rules.max_exams:
            return f"이번 라운드의 모의고사 {rules.max_exams}번을 모두 씀"
        return None


# --- 한 바퀴 ------------------------------------------------------------------------


def chance_better(new: Mapping[str, float], old: Mapping[str, float], rounds: int = 4000) -> float:
    """같은 문항끼리 짝지어 다시 뽑았을 때, 새 후보의 총점이 더 높은 비율."""
    if new.keys() != old.keys():
        raise RoundChanged("연습 문항이 장부와 다릅니다")
    gaps, picker = [new[k] - old[k] for k in sorted(new)], random.Random(0)
    return sum(sum(picker.choices(gaps, k=len(gaps))) > 0 for _ in range(rounds)) / rounds


def turn(ledger: Ledger, judge: Judge, candidate: Candidate, rules: Rules) -> dict[str, Any]:
    """후보 하나를 채점하고 장부에 적는다. 돌려주는 decision이 다음에 할 일을 말한다."""
    if ledger.version and ledger.version != judge.version():
        raise RoundChanged("문제나 심판이 바뀌었습니다. --new-round로 새 라운드를 여세요")
    if ledger.best is not None and ledger.drill != judge.drill():
        remeasure(ledger, judge, candidate.code)
    ledger.version, ledger.drill = judge.version(), judge.drill()
    if done := next((t for t in ledger.turns if t["key"] == candidate.key), None):
        return {**done, "decision": "seen", "why": "이미 채점한 후보"}
    if why := ledger.stopped(rules):
        return {"key": candidate.key, "decision": "stop", "why": why}

    practice = judge.practice(candidate)
    entry: dict[str, Any] = {
        "key": candidate.key,
        "candidate": asdict(candidate),
        "drill": ledger.drill,
        "dev_total": round(practice.total, 1),
        "hallucinations": practice.hallucinations,
        "avg_sf_calls": round(practice.avg_sf_calls, 3),
        "chance_better": None,
        "exam": None,
    }
    entry["decision"], entry["why"] = _gate(ledger, practice, entry, rules)
    if entry["decision"] == "exam":
        exam = judge.exam(candidate)  # 끝까지 보지 못하면 여기서 멈추고, 장부에는 아무것도 남지 않는다
        entry["exam"] = asdict(exam)
        entry["decision"], entry["why"] = _decide(ledger, exam)
        ledger.exams += 1
        ledger.stale = 0 if entry["decision"] == "promoted" else ledger.stale + 1
        if entry["decision"] == "promoted":
            ledger.best = {"candidate": asdict(candidate), "practice": practice.points, "exam": asdict(exam)}
    ledger.turns.append(entry)
    return entry


def remeasure(ledger: Ledger, judge: Judge, code: str) -> None:
    """연습 문항이 늘었을 때 1위를 새 문항으로 다시 잰다. 1위가 채점받던 때의 코드로만 잴 수 있다."""
    if ledger.best is None:
        return
    best = Candidate(**ledger.best["candidate"])
    if best.code != code:
        raise RoundChanged("연습 문항이 늘었는데 1위의 코드가 지금과 다릅니다. 1위의 커밋에서 --remeasure로 다시 재세요")
    ledger.best["practice"] = judge.practice(best).points
    ledger.drill = judge.drill()


def _gate(ledger: Ledger, practice: Practice, entry: dict[str, Any], rules: Rules) -> tuple[str, str]:
    if practice.hallucinations:
        return "rejected", f"연습에서 환각 {practice.hallucinations}개"
    if not practice.in_budget:
        return "rejected", f"라즈베리파이 예산을 넘음(평균 {practice.avg_sf_calls:.2f}회)"
    if ledger.best is None:
        return ("exam", "") if practice.total > 0 else ("rejected", "늘 기권하는 전략보다 낮음")
    chance = chance_better(practice.points, ledger.best["practice"])
    entry["chance_better"] = round(chance, 3)
    if chance < rules.confidence:
        return "rejected", f"1위를 앞선다고 보기 어려움({chance:.0%})"
    return "exam", ""


def _decide(ledger: Ledger, exam: Exam) -> tuple[str, str]:
    if not exam.in_budget:
        return "failed", "모의고사에서 라즈베리파이 예산을 넘음"
    if ledger.best is None:
        return "promoted", "첫 기준"
    before = ledger.best["exam"]
    if before["questions"] != exam.questions:
        raise RoundChanged("모의고사 문항이 바뀌었습니다. --new-round로 새 라운드를 여세요")
    if exam.total > before["total"]:
        return "promoted", f"모의고사 {before['total']:+.0f}점에서 {exam.total:+.0f}점으로 오름"
    return "failed", f"모의고사 {exam.total:+.0f}점으로 1위의 {before['total']:+.0f}점을 넘지 못함"


# --- 진짜 심판 ----------------------------------------------------------------------


class HarnessJudge:
    def __init__(self, engine: RememberingEngine) -> None:
        self._engine = engine

    def version(self) -> str:
        judge = importlib.import_module(f"experiments.search_lab.{V2}.run_eval").judge_digest()
        return f"{judge[:12]}/{self._engine.name}"

    def drill(self) -> str:
        found: str = importlib.import_module(f"experiments.search_lab.{V2}.dataset").digest(SPLIT)
        return found[:12]

    def practice(self, candidate: Candidate) -> Practice:
        full = run(candidate.root, candidate.params, self._engine, V2)
        _, points = Bench(candidate.root, self._engine, V2).measure({"depth": 12, **candidate.params})
        self._engine.save()
        # 연습에는 함정이 적다. 모의고사처럼 네 유형에 같은 비중을 두어 부른 횟수를 잰다
        kinds = {s.category for s in full.scores}
        calls = fmean(fmean(s.usage.sf_calls for s in full.scores if s.category == k) for k in kinds)
        rpi5 = BUDGETS["rpi5"]
        return Practice(
            points={s.case_id: p for s, p in zip(full.scores, points, strict=True)},
            hallucinations=full.metrics.hallucination_count,
            avg_sf_calls=calls,
            in_budget=calls <= rpi5.avg_sf_calls and full.metrics.p95_python_ms <= rpi5.p95_python_ms,
            misses=[
                {"id": s.case_id, "outcome": s.outcome.value, "detail": s.detail} for s in full.scores if s.points < 0
            ],
        )

    def exam(self, candidate: Candidate) -> Exam:
        """심판을 따로 띄운다. 화면에 찍힌 것은 버리고, 정해 둔 항목만 파일에서 읽는다."""
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "exam.json"
            command = [
                sys.executable, "-m", f"experiments.search_lab.{V2}.run_eval",
                "--strategy", ROOTS[candidate.root], "--split", EXAM,
                "--params-json", json.dumps(candidate.params), "--out", str(out),
            ]  # fmt: skip
            done = subprocess.run(command, cwd=LAB.parents[1], capture_output=True, text=True)
            if done.returncode or not out.exists():
                raise ExamFailed(f"모의고사가 끝나지 않았습니다(종료 코드 {done.returncode}). 열쇠와 심판을 확인하세요")
            report = json.loads(out.read_text(encoding="utf-8"))
        m = report["metrics"]
        return Exam(
            total=m["total_score"],
            normalized=m["normalized_score"],
            passed=m["passed"],
            in_budget=m["passes_rpi5"],
            questions=report["dataset_sha256"],
        )


def code_print() -> str:
    """전략과 자원 코드의 지문."""
    found = hashlib.sha256()
    for path in sorted([*(LAB / "strategies").glob("*.py"), *(LAB / "strategies").glob("*.json"), *(LAB / "resources").glob("*.py")]):
        found.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return found.hexdigest()[:12]


# --- 명령 ---------------------------------------------------------------------------


def _params(args: argparse.Namespace) -> dict[str, Any]:
    if args.tune:
        report = tune(args.root, args.tune, args.seed, V2)
    elif args.tuned:
        path = args.tuned if args.tuned.is_absolute() else LAB / args.tuned
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        given: dict[str, Any] = json.loads(args.params_json)
        return given
    found: dict[str, Any] = report["profiles"]["budget_rpi5"]["params"]
    return found


def status(ledger: Ledger, rules: Rules) -> str:
    lines = [f"시도 {len(ledger.turns)}번, 모의고사 {ledger.exams}/{rules.max_exams}번"]
    if ledger.best:
        exam = ledger.best["exam"]
        lines.append(
            f"1위 {ledger.best['candidate']['root']}: 연습 {sum(ledger.best['practice'].values()):+.1f}, "
            f"모의고사 {exam['total']:+.0f}(만점의 {exam['normalized']:.0%}), {'합격' if exam['passed'] else '불합격'}"
        )
    why = ledger.stopped(rules)
    lines.append(f"멈춤: {why}. 최종 시험은 심판 쪽에서 한 번만 채점합니다." if why else "계속할 수 있음")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="전략을 고치고 채점받는 한 바퀴")
    parser.add_argument("--root", choices=sorted(SPACE))
    parser.add_argument("--tuned", type=Path, help="최적화 결과 파일의 budget_rpi5 수치를 쓴다")
    parser.add_argument("--params-json", default="{}", help="수치를 직접 적는다")
    parser.add_argument("--tune", type=int, metavar="횟수", help="채점하기 전에 연습 문항으로 수치를 다시 찾는다")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--new-round", action="store_true", help="장부를 비우고 새 라운드를 연다")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--remeasure", action="store_true", help="1위의 연습 점수를 지금 문항으로 다시 잰다")
    args = parser.parse_args()
    rules = Rules()
    ledger = Ledger() if args.new_round else Ledger.read(LEDGER)
    if args.status or (args.root is None and not args.remeasure):
        print(status(ledger, rules))
        return 0
    if importlib.util.find_spec(f"experiments.search_lab.{V2}") is None:
        print("새 심판(harness_v2)이 아직 없습니다", file=sys.stderr)
        return 3
    if args.remeasure:
        with RememberingEngine() as engine:
            remeasure(ledger, HarnessJudge(engine), code_print())
        ledger.write(LEDGER)
        print(status(ledger, rules))
        return 0
    candidate = Candidate(args.root, _params(args), code_print())
    with RememberingEngine() as engine:
        judge = HarnessJudge(engine)
        try:
            entry = turn(ledger, judge, candidate, rules)
        except (ExamFailed, RoundChanged) as stop:
            print(stop, file=sys.stderr)
            return 3
        ledger.write(LEDGER)
        print(f"{candidate.root} {candidate.key}: {entry['decision']} ({entry['why']})")
        if "dev_total" in entry:
            print(f"연습 {entry['dev_total']:+.1f}, SF 평균 {entry['avg_sf_calls']:.2f}회")
            for miss in judge.practice(candidate).misses:
                print(f"  {miss['id']} {miss['outcome']} {miss['detail']}")
    print(status(ledger, rules))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
