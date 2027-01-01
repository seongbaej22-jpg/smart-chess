"""복기 설명을 만드는 구조를 스스로 고치는 고리.

python -m experiments.review_loop.loop            # 멈출 때까지 돈다
python -m experiments.review_loop.loop --status
python -m experiments.review_loop.loop --new-round

순서
1. 기존 구조(PR 7의 MoveReasoner)를 그대로 채점한다.
2. 기존 구조의 수치를 연습 문항으로 조정한다.
3. 연습에서 합격 기준을 넘으면 봉인된 모의고사를 본다. 합격하면 끝난다.
4. 넘지 못하면 점수를 가장 많이 잃은 칸부터 다른 부품으로 바꿔 본다. 나아지면 그 구조의 수치를 다시 조정한다(2로).
5. 있는 부품으로 더 나아지지 않으면 멈추고, 어느 칸에 어떤 부품이 필요한지 적어 둔다. 새 부품을 더하고 다시 돌리면 이어 간다.

연습 문항의 셋 중 하나는 남겨 둔다. 수치를 고를 때도, 새 부품을 만들려고 틀린 답을 읽을 때도 쓰지 않고, 후보가 정말 나은지
확인할 때만 점수로 본다. 본 문항에만 맞춘 개선을 거르기 위해서다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from statistics import fmean
from typing import Any, Protocol

from evals_cause.review.contract import Mistake, Review
from experiments.review_loop.parts import PARTS, Slot
from experiments.review_loop.structure import EXISTING, Structure

LEDGER = Path(__file__).parent / "reports" / "ledger.json"
CELLS = (Slot.IDEA, Slot.MISTAKE, Slot.ANSWER, Slot.GAIN)


@dataclass(frozen=True)
class Rules:
    confidence: float = 0.9  # 연습 문항을 다시 뽑아 봐도 1위를 앞서는 비율이 이만큼은 되어야 1위를 바꾼다
    max_exams: int = 8  # 한 라운드에서 모의고사를 보는 횟수
    patience: int = 3  # 모의고사에 이만큼 잇달아 떨어지면 멈춘다
    trials: int = 60  # 구조 하나의 수치를 찾는 횟수
    held_back: int = 3  # 이만큼 중 하나는 확인할 때만 쓴다


@dataclass(frozen=True)
class Mark:
    """문항 하나의 채점 결과."""

    total: float
    cells: Mapping[str, float]  # 칸 → 점수
    worth: Mapping[str, float]  # 칸 → 만점
    wrong: int  # 틀린 말과 지어낸 말의 수
    why: tuple[str, ...] = ()


@dataclass(frozen=True)
class Exam:
    """봉인된 모의고사. 총점과 합격 여부만 받는다."""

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
        """문항마다 틀린 말이 평균 이만큼까지는 합격할 수 있다."""

    def exam(self, structure: Structure) -> Exam: ...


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
    PASSED = "모의고사에 합격함"
    NEEDS_PART = "있는 부품으로는 더 나아지지 않음. 새 부품이 필요함"
    TIRED = "모의고사에 잇달아 떨어짐"
    SPENT = "모의고사를 정해 둔 횟수만큼 모두 봄"


# --- 장부 ---------------------------------------------------------------------------


@dataclass
class Ledger:
    version: str = ""
    leader: dict[str, Any] | None = None  # {"structure", "totals", "wrong", "ready"}
    tuned: list[str] = field(default_factory=list)  # 수치를 찾아 본 모양
    tried: list[str] = field(default_factory=list)  # 채점해 본 모양
    examined: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    exams: int = 0
    stale: int = 0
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


def chance_better(new: Mapping[str, float], old: Mapping[str, float], rounds: int = 4000) -> float:
    """같은 문항끼리 짝지어 다시 뽑았을 때, 새 점수의 합이 더 높은 비율."""
    gaps, picker = [new[k] - old[k] for k in sorted(old)], random.Random(0)
    if not gaps:
        return 0.0
    return sum(sum(picker.choices(gaps, k=len(gaps))) > 0 for _ in range(rounds)) / rounds


# --- 고리 ---------------------------------------------------------------------------


class Loop:
    def __init__(self, ledger: Ledger, judge: Judge, author: Author, rules: Rules, save: Path | None = None) -> None:
        self.ledger, self.rules = ledger, rules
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
            self._lead(EXISTING, "기존 구조 그대로", None)
            return None
        leader = Structure(**ledger.leader["structure"])
        if leader.shape not in ledger.tuned:
            ledger.tuned.append(leader.shape)
            self._consider(self._tune(leader), "수치 조정")
            return None
        if ledger.leader["ready"] and leader.key not in ledger.examined:
            return self._exam(leader)
        if self._swap(leader):
            return None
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

    def _consider(self, candidate: Structure, how: str) -> bool:
        """후보가 1위보다 나으면 1위를 바꾼다."""
        assert self.ledger.leader is not None
        old: dict[str, float] = self.ledger.leader["totals"]
        found = self.marks(candidate)
        new = {k: m.total for k, m in found.items()}
        held = {k for k in new if self.held(k)}
        chance = chance_better(new, old)
        rise = fmean(new[k] - old[k] for k in held) if held else 0.0
        wrong = fmean(m.wrong for m in found.values())
        limit = max(self._judge.wrong_limit(), self.ledger.leader["wrong"])
        if chance < self.rules.confidence:
            why = f"1위를 앞선다고 보기 어려움({chance:.0%})"
        elif rise < 0:
            why = f"남겨 둔 문항에서는 문항당 {-rise:.1f}점 내려감"
        elif wrong > limit:
            why = f"틀린 말이 문항당 {wrong:.2f}개로 늘어남"
        else:
            self._lead(candidate, how, chance)
            return True
        self._note(candidate, how, Decision.KEPT_OUT, why, chance)
        return False

    def _lead(self, structure: Structure, how: str, chance: float | None) -> None:
        found = self.marks(structure)
        self.ledger.leader = {
            "structure": structure.model_dump(mode="json"),
            "totals": {k: m.total for k, m in found.items()},
            "wrong": fmean(m.wrong for m in found.values()),
            "ready": self._judge.passes(list(found.values())),
        }
        ready = "연습에서 합격 기준을 넘음" if self.ledger.leader["ready"] else "연습에서 아직 합격 기준 아래"
        self._note(structure, how, Decision.LEAD, ready, chance)

    def _note(self, structure: Structure, how: str, decision: Decision, why: str, chance: float | None) -> None:
        found = self.marks(structure)
        if structure.shape not in self.ledger.tried:
            self.ledger.tried.append(structure.shape)
        study = [m.total for k, m in found.items() if not self.held(k)]
        check = [m.total for k, m in found.items() if self.held(k)]
        self.ledger.steps.append(
            {
                "how": how,
                "structure": structure.model_dump(mode="json"),
                "study": round(fmean(study), 2) if study else None,
                "check": round(fmean(check), 2) if check else None,
                "wrong": round(fmean(m.wrong for m in found.values()), 3),
                "chance_better": None if chance is None else round(chance, 3),
                "decision": decision.value,
                "why": why,
            }
        )

    # 수치 조정

    def _tune(self, structure: Structure) -> Structure:
        from experiments.review_loop.tune import tune

        def score(candidate: Structure) -> float:
            return fmean(m.total for m in self.marks(candidate, every=False).values())

        return tune(structure, score, self.rules.trials)

    # 부품 바꾸기

    def losses(self, structure: Structure) -> list[tuple[Slot, float]]:
        """칸마다 놓친 점수. 많이 놓친 칸부터."""
        found = self.marks(structure, every=False).values()
        lost = {slot: fmean(m.worth.get(slot, 0.0) - m.cells.get(slot, 0.0) for m in found) for slot in CELLS}
        return sorted(lost.items(), key=lambda item: -item[1])

    def _swap(self, leader: Structure) -> bool:
        """한 칸, 그래도 안 되면 두 칸의 부품을 바꿔 본다. 아직 안 해 본 모양이 있으면 하나를 골라 견주고 참을 돌려준다."""
        order = [slot for slot, _ in self.losses(leader)] + [Slot.BEST]
        for slot in order:
            if fresh := self._fresh(leader.swapped(slot, name) for name in PARTS[slot]):
                return self._try_best(fresh, f"{slot} 칸의 부품 바꿈")
        pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1 :]]
        for a, b in pairs:
            both = (leader.swapped(a, x).swapped(b, y) for x in PARTS[a] for y in PARTS[b])
            if fresh := self._fresh(both):
                return self._try_best(fresh, f"{a}, {b} 칸의 부품을 함께 바꿈")
        return False

    def _fresh(self, found: Any) -> list[Structure]:
        return [s for s in found if s.shape not in self.ledger.tried]

    def _try_best(self, candidates: Sequence[Structure], how: str) -> bool:
        """본 문항으로 하나를 고르고, 그 하나만 남겨 둔 문항까지 써서 1위와 견준다."""
        scored = [(fmean(m.total for m in self.marks(s, every=False).values()), s.key, s) for s in candidates]
        best = max(scored, key=lambda item: item[:2])[2]
        self._consider(best, how)
        self.ledger.tried += [s.shape for s in candidates if s.shape not in self.ledger.tried]
        return True

    # 모의고사

    def _exam(self, leader: Structure) -> Stop | None:
        ledger, rules = self.ledger, self.rules
        if ledger.stale >= rules.patience:
            return Stop.TIRED
        if ledger.exams >= rules.max_exams:
            return Stop.SPENT
        exam = self._judge.exam(leader)  # 끝까지 보지 못하면 여기서 멈추고, 장부에는 아무것도 남지 않는다
        ledger.exams += 1
        ledger.examined.append(leader.key)
        ledger.stale = 0 if exam.passed else ledger.stale + 1
        decision = Decision.PASSED if exam.passed else Decision.FAILED
        self._note(leader, f"모의고사 {ledger.exams}번째", decision, f"총점 {exam.total:g}", None)
        return Stop.PASSED if exam.passed else None

    # 새 부품 부탁하기

    def _request(self, leader: Structure) -> dict[str, Any]:
        """본 문항에서만 뽑는다. 남겨 둔 문항의 답을 읽고 부품을 만들면 확인이 되지 않는다."""
        slot, lost = self.losses(leader)[0]
        found = self.marks(leader, every=False)
        missed = sorted(found.items(), key=lambda item: item[1].cells.get(slot, 0.0) - item[1].worth.get(slot, 0.0))
        causes = Counter(line for m in found.values() for line in m.why)
        return {
            "slot": slot.value,
            "lost_per_question": round(lost, 2),
            "parts_tried": sorted(PARTS[slot]),
            "common_reasons": causes.most_common(8),
            "examples": [name for name, _ in missed[:12]],
        }


# --- 명령 ---------------------------------------------------------------------------


def report(ledger: Ledger, rules: Rules) -> str:
    lines = [f"모의고사 {ledger.exams}/{rules.max_exams}번, 해 본 모양 {len(ledger.tried)}개"]
    for i, step in enumerate(ledger.steps, start=1):
        chance = "" if step["chance_better"] is None else f", 1위를 앞설 가능성 {step['chance_better']:.0%}"
        lines.append(
            f"{i}. {step['how']}: {step['decision']} ({step['why']}). "
            f"본 문항 {step['study']}, 남겨 둔 문항 {step['check']}, 틀린 말 {step['wrong']}{chance}"
        )
    if ledger.stop:
        lines.append(f"멈춤: {ledger.stop}")
    if ledger.wanted:
        lines.append(f"필요한 부품: {ledger.wanted['slot']} 칸(문항당 {ledger.wanted['lost_per_question']}점을 놓침)")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="복기 설명 구조를 스스로 고치는 고리")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--new-round", action="store_true", help="장부를 비우고 새 라운드를 연다")
    parser.add_argument("--dry-run", action="store_true", help="연습만 하고 모의고사는 보지 않는다")
    parser.add_argument("--trials", type=int, default=Rules.trials)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    rules = Rules(trials=args.trials, max_exams=0 if args.dry_run else Rules.max_exams)
    ledger = Ledger() if args.new_round else Ledger.read(args.ledger)
    if not args.status:
        from experiments.review_loop.bench import Writers
        from experiments.review_loop.judge import ReviewJudge

        with Writers() as writers:
            try:
                Loop(ledger, ReviewJudge(writers), writers, rules, args.ledger).run()
            except RoundChanged as stop:
                print(stop, file=sys.stderr)
                return 3
    print(report(ledger, rules))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
