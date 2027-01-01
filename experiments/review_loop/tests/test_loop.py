"""고리가 규칙대로 도는지 가짜 채점기로 본다. 엔진은 쓰지 않는다."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from evals_cause.review.contract import Cell, Mistake, Review
from experiments.review_loop import tune as tuning
from experiments.review_loop.loop import CELLS, Exam, Ledger, Loop, Mark, RoundChanged, Rules, Stop, chance_better
from experiments.review_loop.parts import PARTS, Part, Slot
from experiments.review_loop.structure import EXISTING, Structure

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
QUESTIONS = [Mistake(id=f"q{i}", fen=START, theirs="e2e4", mine="e7e5") for i in range(60)]

Scorer = Callable[[Structure, Mistake], Mark]


def even(value: float, wrong: int = 0) -> Mark:
    return Mark(total=4 * value, cells={s: value for s in CELLS}, worth={s: 25.0 for s in CELLS}, wrong=wrong)


class Fake:
    """쓴 구조를 답에 적어 두었다가, 정해 둔 식으로 점수를 매긴다."""

    def __init__(self, scorer: Scorer, needed: float = 60, exams: Sequence[bool] = (True,)) -> None:
        self._scorer, self._needed, self._exams = scorer, needed, list(exams)
        self.edition = "v1"
        self.examined: list[Structure] = []
        self.asked: list[tuple[str, int]] = []

    def version(self) -> str:
        return self.edition

    def practice(self) -> Sequence[Mistake]:
        return QUESTIONS

    def write(self, structure: Structure, mistakes: Sequence[Mistake]) -> Sequence[Review]:
        self.asked.append((structure.key, len(mistakes)))
        return [Review(idea=Cell(text=structure.model_dump_json())) for _ in mistakes]

    def mark(self, mistake: Mistake, review: Review) -> Mark:
        assert review.idea is not None
        return self._scorer(Structure.model_validate_json(review.idea.text), mistake)

    def passes(self, marks: Sequence[Mark]) -> bool:
        return sum(m.total for m in marks) / len(marks) >= self._needed

    def wrong_limit(self) -> float:
        return 0.1

    def exam(self, structure: Structure) -> Exam:
        self.examined.append(structure)
        return Exam(total=1.0, passed=self._exams.pop(0))


def run(fake: Fake, ledger: Ledger | None = None, **rules: int) -> tuple[Stop, Ledger, Loop]:
    ledger = ledger if ledger is not None else Ledger()
    loop = Loop(ledger, fake, fake, Rules(trials=rules.pop("trials", 12), **rules))
    return loop.run(), ledger, loop


def decisions(ledger: Ledger) -> list[tuple[str, str]]:
    return [(s["how"], s["decision"]) for s in ledger.steps]


def test_tunes_the_existing_structure_first_and_stops_when_it_passes() -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        return even(20 if s.full()["depth"] == 14 else 10)

    fake = Fake(scorer)
    stop, ledger, _ = run(fake, trials=30)
    assert stop is Stop.PASSED
    assert decisions(ledger) == [("기존 구조 그대로", "1위"), ("수치 조정", "1위"), ("모의고사 1번째", "합격")]
    assert [s.parts for s in fake.examined] == [EXISTING.parts]


def test_swaps_the_weakest_slot_when_tuning_is_not_enough() -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        cells: dict[str, float] = {slot: 20.0 for slot in CELLS} | {Slot.MISTAKE: 20.0 if s.parts[Slot.MISTAKE] == "replay" else 0.0}
        return Mark(sum(cells.values()), cells, {slot: 25.0 for slot in CELLS}, 0)

    fake = Fake(scorer, needed=80)
    stop, ledger, _ = run(fake)
    assert stop is Stop.PASSED
    assert ledger.leader is not None and ledger.leader["structure"]["parts"]["mistake"] == "replay"
    assert ("mistake 칸의 부품 바꿈", "1위") in decisions(ledger)
    assert decisions(ledger)[1][0] == "수치 조정"  # 부품을 바꾸기 전에 수치부터 맞춘다


def test_changes_two_slots_together_when_one_is_not_enough() -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        pair = s.parts[Slot.IDEA] == "pass" and s.parts[Slot.ANSWER] == "classify"
        return even(20 if pair else 10)

    stop, ledger, _ = run(Fake(scorer))
    assert stop is Stop.PASSED
    assert ledger.leader is not None
    assert (ledger.leader["structure"]["parts"]["idea"], ledger.leader["structure"]["parts"]["answer"]) == ("pass", "classify")


def test_asks_for_a_new_part_and_goes_on_when_it_arrives(extra_part: Callable[[Slot, str], None]) -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        cells: dict[str, float] = {slot: 20.0 for slot in CELLS} | {Slot.GAIN: 20.0 if s.parts[Slot.GAIN] == "brand_new" else 0.0}
        return Mark(sum(cells.values()), cells, {slot: 25.0 for slot in CELLS}, 0, ("얻는 것이 비었음",))

    fake = Fake(scorer, needed=80)
    stop, ledger, loop = run(fake)
    assert stop is Stop.NEEDS_PART and not fake.examined
    assert ledger.wanted is not None and ledger.wanted["slot"] == "gain"
    assert not any(loop.held(name) for name in ledger.wanted["examples"])  # 남겨 둔 문항은 보여 주지 않는다

    extra_part(Slot.GAIN, "brand_new")
    stop, ledger, _ = run(fake, ledger)
    assert stop is Stop.PASSED and ledger.wanted is None
    assert ledger.leader is not None and ledger.leader["structure"]["parts"]["gain"] == "brand_new"


def test_choosing_never_looks_at_the_held_back_questions() -> None:
    fake = Fake(lambda s, m: even(10))
    _, ledger, loop = run(fake)
    study = sum(not loop.held(q.id) for q in QUESTIONS)
    assert 0 < study < len(QUESTIONS)
    considered = {Structure(**s["structure"]).key for s in ledger.steps}
    assert {key for key, n in fake.asked if n == len(QUESTIONS)} == considered


def test_a_gain_that_only_shows_on_studied_questions_is_rejected() -> None:
    fake = Fake(lambda s, m: even(10))
    loop = Loop(Ledger(), fake, fake, Rules())

    def scorer(s: Structure, m: Mistake) -> Mark:
        if s.parts == EXISTING.parts:
            return even(10)
        return even(9 if loop.held(m.id) else 24)

    stop, ledger, _ = run(Fake(scorer))
    assert stop is Stop.NEEDS_PART
    assert ledger.leader is not None and ledger.leader["structure"]["parts"] == EXISTING.model_dump(mode="json")["parts"]
    assert any("남겨 둔 문항에서는" in s["why"] for s in ledger.steps)


def test_more_points_do_not_excuse_more_wrong_statements() -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        return even(10) if s.parts == EXISTING.parts else even(20, wrong=1)

    stop, ledger, _ = run(Fake(scorer))
    assert stop is Stop.NEEDS_PART
    assert any("틀린 말" in s["why"] for s in ledger.steps)


def test_stops_after_failing_the_exam_in_a_row() -> None:
    order = {name: i for i, name in enumerate(("contrast", "pass", "pass_linked"))}

    def scorer(s: Structure, m: Mistake) -> Mark:
        return even(16 + order.get(s.parts[Slot.IDEA], 0) + 3 * (s.parts[Slot.GAIN] != "contrast"))

    fake = Fake(scorer, exams=[False] * 10)
    stop, ledger, _ = run(fake, patience=2)
    assert stop is Stop.TIRED and ledger.exams == 2
    assert len({s.key for s in fake.examined}) == 2  # 같은 구조로 두 번 보지 않는다


def test_a_dry_run_never_opens_the_exam() -> None:
    fake = Fake(lambda s, m: even(20))
    stop, _, _ = run(fake, max_exams=0)
    assert stop is Stop.SPENT and not fake.examined


def test_resuming_refuses_a_changed_judge_or_a_changed_part() -> None:
    fake = Fake(lambda s, m: even(10))
    _, ledger, _ = run(fake)
    fake.edition = "v2"
    with pytest.raises(RoundChanged, match="채점기"):
        run(fake, ledger)
    with pytest.raises(RoundChanged, match="새 이름"):
        run(Fake(lambda s, m: even(11)), ledger)


def test_an_interrupted_exam_leaves_the_ledger_as_it_was(tmp_path: Path) -> None:
    class Broken(Fake):
        def exam(self, structure: Structure) -> Exam:
            raise RuntimeError("끊김")

    path = tmp_path / "ledger.json"
    fake = Broken(lambda s, m: even(20))
    with pytest.raises(RuntimeError, match="끊김"):
        Loop(Ledger(), fake, fake, Rules(trials=2), path).run()
    saved = Ledger.read(path)
    assert saved.exams == 0 and saved.leader is not None
    stop, ledger, _ = run(Fake(lambda s, m: even(20)), saved)
    assert stop is Stop.PASSED and ledger.exams == 1


def test_chance_better_pairs_the_same_questions() -> None:
    old = {f"q{i}": float(i) for i in range(20)}
    assert chance_better({k: v + 1 for k, v in old.items()}, old) == 1.0
    assert chance_better(old, old) == 0.0


def test_tuning_keeps_the_start_when_nothing_is_better() -> None:
    assert tuning.tune(EXISTING, lambda s: 1.0, 5) == EXISTING


@pytest.fixture
def extra_part() -> Iterator[Callable[[Slot, str], None]]:
    added: list[tuple[Slot, str]] = []

    def add(slot: Slot, name: str) -> None:
        old = next(iter(PARTS[slot].values()))
        PARTS[slot][name] = Part(slot, name, old.work, {}, {}, "시험용")
        added.append((slot, name))

    yield add
    for slot, name in added:
        del PARTS[slot][name]
