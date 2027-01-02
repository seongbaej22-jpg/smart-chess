"""복기 설명을 만드는 구조를 스스로 고치는 고리.

python -m experiments.review_loop.loop            # 멈출 때까지 돈다
python -m experiments.review_loop.loop --status
python -m experiments.review_loop.loop --new-round
python -m experiments.review_loop.loop --exam 72.5 합격   # 봉인된 시험의 결과를 적는다

순서
1. 기존 구조(PR 7의 MoveReasoner)를 그대로 채점한다.
2. 놓친 점수를 까닭별로 나눈다(diagnose.py). 수치를 잘못 고른 몫이 가장 크면 수치를 조정하고, 아니면 구조나 문장을 바꾼다.
3. 점수를 가장 많이 잃은 칸부터 다른 부품으로 바꿔 본다. 나아지면 2로 돌아가 새로 넣은 부품을 진단한다.
4. 바꿀 것이 없으면 그 구조의 수치를 모두 함께 한 번 더 조정한다.
5. 연습에서 합격 기준을 넘은 채 더 나아지지 않으면 멈춘다. 봉인된 시험은 채점하는 쪽이 열쇠를 갖고 라운드 끝에 한 번 본다.
6. 합격 기준을 넘지 못했는데 있는 부품으로 더 나아지지 않으면 멈추고, 어느 칸에 어떤 부품이 필요한지 적어 둔다. 새 부품을
   더하고 다시 돌리면 이어 간다.

연습 문항의 셋 중 하나는 남겨 둔다. 수치를 고를 때도, 새 부품을 만들려고 틀린 답을 읽을 때도 쓰지 않고, 후보가 정말 나은지
확인할 때만 점수로 본다. 본 문항에만 맞춘 개선을 거르기 위해서다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import signal
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from statistics import fmean
from typing import Any, Protocol

from evals_cause.review.contract import Mistake, Review
from experiments.review_loop.diagnose import Cause, diagnose, largest, settings
from experiments.review_loop.parts import PARTS, Slot
from experiments.review_loop.structure import EXISTING, Structure

LEDGER = Path(__file__).parent / "reports" / "ledger.json"
CELLS = (Slot.IDEA, Slot.MISTAKE, Slot.ANSWER, Slot.GAIN)


@dataclass(frozen=True)
class Rules:
    confidence: float = 0.9  # 연습 문항을 다시 뽑아 봐도 1위를 앞서는 비율이 이만큼은 되어야 1위를 바꾼다
    max_exams: int = 1  # 한 라운드에서 봉인된 시험을 보는 횟수. 한 벌은 한 번만 쓴다
    trials: int = 60  # 구조 하나의 수치를 찾는 횟수
    probes: int = 12  # 진단할 때 바꿔 보는 수치의 가짓수
    held_back: int = 3  # 이만큼 중 하나는 확인할 때만 쓴다


@dataclass(frozen=True)
class Mark:
    """문항 하나의 채점 결과."""

    total: float
    cells: Mapping[str, float]  # 칸 → 점수
    worth: Mapping[str, float]  # 칸 → 만점
    wrong: bool  # 틀린 말을 했거나 아이디어를 지어냈나
    group: str = ""  # 따로 평균을 내는 문항의 종류
    why: tuple[str, ...] = ()


@dataclass(frozen=True)
class Exam:
    """봉인된 시험. 총점과 합격 여부만 받는다."""

    total: float
    passed: bool


class Judge(Protocol):
    """채점기. 고리는 이것을 부르기만 하고 고치지 않는다."""

    def version(self) -> str: ...

    def practice(self) -> Sequence[Mistake]: ...

    def mark(self, mistake: Mistake, review: Review) -> Mark: ...

    def passes(self, marks: Sequence[Mark]) -> bool:
        """채점기가 정한 합격 기준."""

    def wrong_limit(self) -> float:
        """틀린 말을 한 문항이 이 비율까지는 합격할 수 있다."""


class Author(Protocol):
    """구조로 복기를 쓰는 쪽."""

    def write(self, structure: Structure, mistakes: Sequence[Mistake]) -> Sequence[Review]: ...


class RoundChanged(RuntimeError):
    """채점기나 있던 부품이 바뀌어 장부의 점수와 견줄 수 없다."""


class Decision(StrEnum):
    LEAD = "1위"
    KEPT_OUT = "탈락"
    PASSED = "합격"
    FAILED = "불합격"


class Stop(StrEnum):
    READY = "연습에서 합격 기준을 넘음. 봉인된 시험을 볼 차례"
    PASSED = "봉인된 시험에 합격함"
    NEEDS_PART = "있는 부품으로는 더 나아지지 않음. 새 부품이 필요함"
    SPENT = "봉인된 시험을 정해 둔 횟수만큼 모두 봄"


# --- 장부 ---------------------------------------------------------------------------


@dataclass
class Ledger:
    version: str = ""
    leader: dict[str, Any] | None = None  # {"structure", "fresh", "totals", "groups", "wrong", "ready"}
    tuned: list[str] = field(default_factory=list)  # 수치를 모두 함께 찾아 본 모양
    tried: list[str] = field(default_factory=list)  # 채점해 본 모양
    examined: list[str] = field(default_factory=list)  # 봉인된 시험에 떨어진 구조
    steps: list[dict[str, Any]] = field(default_factory=list)
    diagnoses: list[dict[str, Any]] = field(default_factory=list)  # 구조마다 놓친 점수를 까닭별로 나눈 것
    exams: int = 0
    passed: bool = False
    stop: str | None = None
    wanted: dict[str, Any] | None = None  # 새 부품이 필요할 때, 어느 칸에서 무엇이 모자랐나

    @classmethod
    def read(cls, path: Path) -> Ledger:
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else cls()

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), ensure_ascii=False, indent=1)
        spare = path.with_suffix(".tmp")
        spare.write_text(text + "\n", encoding="utf-8")
        spare.replace(path)  # 쓰다가 끊겨도 앞의 장부가 남는다


def overall(totals: Mapping[str, float], groups: Mapping[str, str]) -> float:
    """종류마다 평균을 내고 가장 낮은 것. 늘 기권하거나 늘 단정하는 구조가 한쪽 점수로 다른 쪽을 가리지 못한다."""
    found: dict[str, list[float]] = {}
    for name, total in totals.items():
        found.setdefault(groups[name], []).append(total)
    return min(map(fmean, found.values()))


def chance_better(
    new: Mapping[str, float], old: Mapping[str, float], groups: Mapping[str, str], rounds: int = 4000
) -> float:
    """종류 안에서 같은 문항끼리 짝지어 다시 뽑았을 때, 새 종합 점수가 더 높은 비율."""
    kinds: dict[str, list[tuple[float, float]]] = {}
    for name in sorted(old):
        kinds.setdefault(groups[name], []).append((new[name], old[name]))
    picker, ahead = random.Random(0), 0
    for _ in range(rounds):
        means = [
            (fmean(x for x, _ in drawn), fmean(y for _, y in drawn))
            for pairs in kinds.values()
            if (drawn := picker.choices(pairs, k=len(pairs)))
        ]
        ahead += min(x for x, _ in means) > min(y for _, y in means) + 1e-9
    return ahead / rounds


# --- 고리 ---------------------------------------------------------------------------


class Loop:
    def __init__(self, ledger: Ledger, judge: Judge, author: Author, rules: Rules, save: Path | None = None, start: Structure = EXISTING) -> None:
        self.ledger, self.rules, self._start = ledger, rules, start
        self._judge, self._author, self._save = judge, author, save
        self._questions = {m.id: m for m in judge.practice()}
        self._known: dict[tuple[str, bool], dict[str, Mark]] = {}

    # 문항 나누기

    def held(self, name: str) -> bool:
        """확인할 때만 쓰는 문항인가. 문항이 늘어도 이미 나눈 것은 바뀌지 않는다."""
        return int(hashlib.sha256(name.encode()).hexdigest(), 16) % self.rules.held_back == 0

    def marks(self, structure: Structure, every: bool = True) -> dict[str, Mark]:
        """연습 문항의 채점 결과. every가 거짓이면 남겨 둔 문항은 빼고 잰다."""
        key = structure.key, every
        if key not in self._known:
            asked = [m for m in self._questions.values() if every or not self.held(m.id)]
            reviews = self._author.write(structure, asked)
            self._known[key] = {m.id: self._judge.mark(m, r) for m, r in zip(asked, reviews, strict=True)}
        return self._known[key]

    # 한 바퀴

    def run(self) -> Stop:
        self._resume()
        while (stop := self.step()) is None:
            self._write()
        self.ledger.stop = stop.value
        self._write()
        return stop

    def step(self) -> Stop | None:
        """할 일 하나를 한다. 더 할 일이 없으면 멈추는 까닭을 돌려준다."""
        ledger = self.ledger
        if ledger.leader is None:
            self._lead(self._start, "기존 구조 그대로", None, list(Slot))
            return None
        leader = Structure(**ledger.leader["structure"])
        if fresh := [Slot(slot) for slot in ledger.leader["fresh"]]:
            last = ledger.leader.pop("last", False)  # 바꿀 부품이 없을 때 마지막으로 해 보는 조정은 진단 없이 한다
            ledger.leader["fresh"] = []
            if not last and self._diagnose(leader, fresh) is not Cause.NUMBERS:
                return None
            if len(fresh) == len(Slot):
                ledger.tuned.append(leader.shape)
            self._consider(self._tune(leader, fresh), "수치 조정")
            return None
        if ledger.passed:
            return Stop.PASSED
        if ledger.exams >= self.rules.max_exams:
            return Stop.SPENT
        ready = ledger.leader["ready"] and leader.key not in ledger.examined
        if self._swap(leader, pairs=not ready):
            return None
        if leader.shape not in ledger.tuned:
            ledger.leader |= {"fresh": list(Slot), "last": True}
            return None
        if ready:
            return Stop.READY
        ledger.wanted = self._request(leader)
        return Stop.NEEDS_PART

    def _resume(self) -> None:
        """다시 시작할 때, 장부의 점수를 지금 코드로도 똑같이 얻는지 본다."""
        ledger, version = self.ledger, self._judge.version()
        if ledger.version and ledger.version != version:
            raise RoundChanged("채점기나 문항이 바뀌었습니다. --new-round로 새 라운드를 여세요")
        ledger.version, ledger.stop, ledger.wanted = version, None, None
        if ledger.leader is not None:
            now = {k: m.total for k, m in self.marks(Structure(**ledger.leader["structure"])).items()}
            if now != ledger.leader["totals"]:
                raise RoundChanged("1위의 점수가 장부와 다릅니다. 있던 부품은 고치지 말고 새 이름으로 더하세요")

    def _write(self) -> None:
        if self._save is not None:
            self.ledger.write(self._save)

    # 후보 견주기

    def _consider(self, candidate: Structure, how: str, fresh: Sequence[Slot] = ()) -> bool:
        """후보가 1위보다 나으면 1위를 바꾼다. fresh는 아직 수치를 찾아 보지 않은 칸이다."""
        assert self.ledger.leader is not None
        old: dict[str, float] = self.ledger.leader["totals"]
        found = self.marks(candidate)
        new = {k: m.total for k, m in found.items()}
        held = {k for k in new if self.held(k)}
        groups = {k: m.group for k, m in found.items()}
        chance = chance_better(new, old, groups)
        rise = fmean(new[k] - old[k] for k in held) if held else 0.0
        wrong = fmean(m.wrong for m in found.values())
        limit = max(self._judge.wrong_limit(), self.ledger.leader["wrong"])
        if chance < self.rules.confidence:
            why = f"1위를 앞선다고 보기 어려움({chance:.0%})"
        elif rise < 0:
            why = f"남겨 둔 문항에서는 문항당 {-rise:.1f}점 내려감"
        elif wrong > limit:
            why = f"틀린 말을 한 문항이 {wrong:.0%}로 늘어남"
        else:
            self._lead(candidate, how, chance, fresh)
            return True
        self._note(candidate, how, Decision.KEPT_OUT, why, chance)
        return False

    def _lead(self, structure: Structure, how: str, chance: float | None, fresh: Sequence[Slot]) -> None:
        found = self.marks(structure)
        self.ledger.leader = {
            "structure": structure.model_dump(mode="json"),
            "fresh": [str(slot) for slot in fresh],
            "totals": {k: m.total for k, m in found.items()},
            "groups": {k: m.group for k, m in found.items()},
            "wrong": fmean(m.wrong for m in found.values()),
            "ready": self._judge.passes(list(found.values())),
        }
        ready = "연습에서 합격 기준을 넘음" if self.ledger.leader["ready"] else "연습에서 아직 합격 기준 아래"
        self._note(structure, how, Decision.LEAD, ready, chance)

    def _note(self, structure: Structure, how: str, decision: Decision, why: str, chance: float | None) -> None:
        found = self.marks(structure)
        if structure.shape not in self.ledger.tried:
            self.ledger.tried.append(structure.shape)
        study = {k: m for k, m in found.items() if not self.held(k)}
        check = {k: m for k, m in found.items() if self.held(k)}
        self.ledger.steps.append(
            {
                "how": how,
                "structure": structure.model_dump(mode="json"),
                "total": round(self.total(found), 1),
                "study": round(self.total(study), 1) if study else None,
                "check": round(self.total(check), 1) if check else None,
                "wrong": round(fmean(m.wrong for m in found.values()), 3),
                "chance_better": None if chance is None else round(chance, 3),
                "decision": decision.value,
                "why": why,
            }
        )

    @staticmethod
    def total(marks: Mapping[str, Mark]) -> float:
        return overall({k: m.total for k, m in marks.items()}, {k: m.group for k, m in marks.items()})

    def _score(self, candidate: Structure) -> float:
        return self.total(self.marks(candidate, every=False))

    # 진단과 수치 조정

    def _diagnose(self, structure: Structure, slots: Sequence[Slot]) -> Cause:
        """본 문항에서 놓친 점수를 까닭별로 나눠 적고, 종합을 정하는 종류의 문항에서 가장 큰 까닭을 돌려준다."""
        others = [self.marks(s, every=False) for s in settings(structure, self._names(structure, slots), self.rules.probes)]
        now = self._weakest(structure)
        found = diagnose(
            {k: m.cells for k, m in now.items()},
            [{k: other[k].cells for k in now} for other in others],
            {k: m.worth for k, m in now.items()},
        )
        cause = largest(found)
        group = next(iter(now.values())).group
        self.ledger.diagnoses.append({"shape": structure.shape, "group": group, "lost": found, "largest": cause.value})
        return cause

    @staticmethod
    def _names(structure: Structure, slots: Sequence[Slot]) -> list[str]:
        families = {PARTS[slot][structure.parts[slot]].family for slot in slots}
        return [n for n in structure.space() if "." not in n or n.split(".")[0] in families]

    def _tune(self, structure: Structure, slots: Sequence[Slot]) -> Structure:
        from experiments.review_loop.tune import tune

        return tune(structure, self._score, self.rules.trials, self._names(structure, slots))

    # 부품 바꾸기

    def losses(self, structure: Structure) -> list[tuple[Slot, float]]:
        """종합 점수를 정하는 종류의 문항에서 칸마다 놓친 점수. 많이 놓친 칸부터."""
        found = self._weakest(structure).values()
        lost = {slot: fmean(m.worth.get(slot, 0.0) - m.cells.get(slot, 0.0) for m in found) for slot in CELLS}
        return sorted(lost.items(), key=lambda item: -item[1])

    def _weakest(self, structure: Structure) -> dict[str, Mark]:
        """본 문항 가운데 평균이 가장 낮은 종류."""
        found = self.marks(structure, every=False)
        kinds = {m.group: {k: n for k, n in found.items() if n.group == m.group} for m in found.values()}
        return min(kinds.values(), key=self.total)

    def _swap(self, leader: Structure, pairs: bool = True) -> bool:
        """한 칸, 그래도 안 되면(pairs) 두 칸의 부품을 바꿔 본다. 아직 안 해 본 모양이 있으면 하나를 골라 견주고 참을 돌려준다."""
        order = [slot for slot, _ in self.losses(leader)] + [Slot.BEST]
        for slot in order:
            if fresh := self._fresh(leader.swapped(slot, name) for name in PARTS[slot]):
                return self._try_best(fresh, f"{slot} 칸의 부품 바꿈", [slot])
        for a, b in [(a, b) for i, a in enumerate(order) for b in order[i + 1 :]] if pairs else []:
            both = (leader.swapped(a, x).swapped(b, y) for x in PARTS[a] for y in PARTS[b])
            if fresh := self._fresh(both):
                return self._try_best(fresh, f"{a}, {b} 칸의 부품을 함께 바꿈", [a, b])
        return False

    def _fresh(self, found: Any) -> list[Structure]:
        return [s for s in found if s.shape not in self.ledger.tried]

    def _try_best(self, candidates: Sequence[Structure], how: str, slots: Sequence[Slot]) -> bool:
        """본 문항으로 하나를 고르고, 그 하나만 남겨 둔 문항까지 써서 1위와 견준다."""
        scored = [(self._score(s), s.key, s) for s in candidates]
        best = max(scored, key=lambda item: item[:2])[2]
        self._consider(best, how, slots)
        self.ledger.tried += [s.shape for s in candidates if s.shape not in self.ledger.tried]
        return True

    # 봉인된 시험

    def record_exam(self, exam: Exam) -> None:
        """채점하는 쪽이 지금 1위로 본 시험의 결과를 적는다."""
        ledger = self.ledger
        if ledger.leader is None or not ledger.leader["ready"]:
            raise RoundChanged("시험을 볼 구조가 없습니다")
        leader = Structure(**ledger.leader["structure"])
        if leader.key in ledger.examined or ledger.passed:
            raise RoundChanged("이 구조의 결과는 이미 적었습니다")
        ledger.exams += 1
        ledger.passed = exam.passed
        if not exam.passed:
            ledger.examined.append(leader.key)
        decision = Decision.PASSED if exam.passed else Decision.FAILED
        self._note(leader, f"봉인된 시험 {ledger.exams}번째", decision, f"종합 {exam.total:g}", None)
        self._write()

    # 새 부품 부탁하기

    def _request(self, leader: Structure) -> dict[str, Any]:
        """본 문항에서만 뽑는다. 남겨 둔 문항의 답을 읽고 부품을 만들면 확인이 되지 않는다."""
        slot, lost = self.losses(leader)[0]
        found = self._weakest(leader)
        missed = sorted(found.items(), key=lambda item: item[1].cells.get(slot, 0.0) - item[1].worth.get(slot, 0.0))
        causes = Counter(line for m in found.values() for line in m.why)
        return {
            "slot": slot.value,
            "group": next(iter(found.values())).group,
            "lost_per_question": round(lost, 1),
            "parts_tried": sorted(PARTS[slot]),
            "common_reasons": causes.most_common(8),
            "examples": [name for name, _ in missed[:12]],
        }


# --- 명령 ---------------------------------------------------------------------------


def report(ledger: Ledger, rules: Rules) -> str:
    lines = [f"해 본 모양 {len(ledger.tried)}개, 봉인된 시험 {ledger.exams}/{rules.max_exams}번"]
    for i, step in enumerate(ledger.steps, start=1):
        chance = "" if step["chance_better"] is None else f", 1위를 앞설 가능성 {step['chance_better']:.0%}"
        lines.append(
            f"{i}. {step['how']}: {step['decision']} ({step['why']}). "
            f"종합 {step['total']}(본 문항 {step['study']}, 남겨 둔 문항 {step['check']}), 틀린 말 {step['wrong']:.0%}{chance}"
        )
    for found in ledger.diagnoses:
        sums = {cause: sum(row[cause] for row in found["lost"].values()) for cause in Cause}
        lost = ", ".join(f"{cause} {points:.1f}점" for cause, points in sums.items())
        lines.append(f"진단({found['shape']}): {found['group'] or '모든 문항'}에서 문항당 {lost}")
    if ledger.stop:
        lines.append(f"멈춤: {ledger.stop}")
    if ledger.wanted:
        lines.append(f"필요한 부품: {ledger.wanted['slot']} 칸({ledger.wanted['group']}에서 문항당 {ledger.wanted['lost_per_question']}점을 놓침)")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="복기 설명 구조를 스스로 고치는 고리")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--new-round", action="store_true", help="장부를 비우고 새 라운드를 연다")
    parser.add_argument("--start", type=Path, help="새 라운드를 시작할 구조의 JSON. 주지 않으면 PR 7의 구조")
    parser.add_argument("--exam", nargs=2, metavar=("종합", "합격|불합격"), help="봉인된 시험의 결과를 적고 이어 간다")
    parser.add_argument("--trials", type=int, default=Rules.trials)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    rules = Rules(trials=args.trials)
    ledger = Ledger() if args.new_round else Ledger.read(args.ledger)
    if not args.status:
        from experiments.review_loop.bench import Writers
        from experiments.review_loop.judge import ReviewJudge

        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # 끊겨도 작업자들을 남기지 않는다
        with Writers() as writers:
            try:
                start = Structure.model_validate_json(args.start.read_text(encoding="utf-8")) if args.start else EXISTING
                loop = Loop(ledger, ReviewJudge(), writers, rules, args.ledger, start)
                if args.exam:
                    loop.record_exam(Exam(float(args.exam[0]), args.exam[1] == "합격"))
                loop.run()
            except RoundChanged as stop:
                print(stop, file=sys.stderr)
                return 3
    print(report(ledger, rules))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
