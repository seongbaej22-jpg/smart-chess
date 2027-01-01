"""고리가 규칙대로 도는지 가짜 채점기로 본다. 엔진은 쓰지 않는다."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from evals_cause.review.contract import Cell, Mistake, Review
from experiments.review_loop import tune as tuning
from experiments.review_loop.diagnose import Cause, diagnose, settings
from experiments.review_loop.loop import CELLS, Exam, Ledger, Loop, Mark, RoundChanged, Rules, Stop, chance_better
from experiments.review_loop.parts import PARTS, Part, Slot
from experiments.review_loop.structure import EXISTING, Structure

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
QUESTIONS = [Mistake(id=f"q{i}", fen=START, theirs="e2e4", mine="e7e5") for i in range(60)]

Scorer = Callable[[Structure, Mistake], Mark]


def even(value: float, wrong: bool = False) -> Mark:
    return Mark(total=4 * value, cells={s: value for s in CELLS}, worth={s: 25.0 for s in CELLS}, wrong=wrong)


class Fake:
    """쓴 구조를 답에 적어 두었다가, 정해 둔 식으로 점수를 매긴다."""

    def __init__(self, scorer: Scorer, needed: float = 60) -> None:
        self._scorer, self._needed = scorer, needed
        self.edition = "v1"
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
    assert stop is Stop.READY
    assert decisions(ledger)[:2] == [("기존 구조 그대로", "1위"), ("수치 조정", "1위")]
    assert not any("함께 바꿈" in how for how, _ in decisions(ledger))  # 이미 넘었으면 한 칸씩만 더 바꿔 본다
    assert ledger.leader is not None and Structure(**ledger.leader["structure"]).parts == EXISTING.parts


def test_swaps_the_weakest_slot_when_tuning_is_not_enough() -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        cells: dict[str, float] = {slot: 20.0 for slot in CELLS} | {Slot.MISTAKE: 20.0 if s.parts[Slot.MISTAKE] == "replay" else 0.0}
        return Mark(sum(cells.values()), cells, {slot: 25.0 for slot in CELLS}, False)

    fake = Fake(scorer, needed=80)
    stop, ledger, _ = run(fake)
    assert stop is Stop.READY
    assert ledger.leader is not None and ledger.leader["structure"]["parts"]["mistake"] == "replay"
    assert ("mistake 칸의 부품 바꿈", "1위") in decisions(ledger)
    # 어떤 수치로도 그 칸이 나오지 않으므로 수치 조정은 건너뛴다
    assert decisions(ledger)[1][0] == "mistake 칸의 부품 바꿈"
    assert ledger.diagnoses[0]["largest"] == "계산하지 않음" and ledger.diagnoses[0]["lost"]["mistake"]["계산하지 않음"] == 25


def test_changes_two_slots_together_when_one_is_not_enough() -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        pair = s.parts[Slot.IDEA] == "pass" and s.parts[Slot.ANSWER] == "classify"
        return even(20 if pair else 10)

    stop, ledger, _ = run(Fake(scorer))
    assert stop is Stop.READY
    assert ledger.leader is not None
    assert (ledger.leader["structure"]["parts"]["idea"], ledger.leader["structure"]["parts"]["answer"]) == ("pass", "classify")


def test_asks_for_a_new_part_and_goes_on_when_it_arrives(extra_part: Callable[[Slot, str], None]) -> None:
    def scorer(s: Structure, m: Mistake) -> Mark:
        cells: dict[str, float] = {slot: 20.0 for slot in CELLS} | {Slot.GAIN: 20.0 if s.parts[Slot.GAIN] == "brand_new" else 0.0}
        return Mark(sum(cells.values()), cells, {slot: 25.0 for slot in CELLS}, False, "", ("얻는 것이 비었음",))

    fake = Fake(scorer, needed=80)
    stop, ledger, loop = run(fake)
    assert stop is Stop.NEEDS_PART
    assert ledger.wanted is not None and ledger.wanted["slot"] == "gain"
    assert not any(loop.held(name) for name in ledger.wanted["examples"])  # 남겨 둔 문항은 보여 주지 않는다

    extra_part(Slot.GAIN, "brand_new")
    stop, ledger, _ = run(fake, ledger)
    assert stop is Stop.READY and ledger.wanted is None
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
        return even(10) if s.parts == EXISTING.parts else even(20, wrong=True)

    stop, ledger, _ = run(Fake(scorer))
    assert stop is Stop.NEEDS_PART
    assert any("틀린 말" in s["why"] for s in ledger.steps)


def test_it_keeps_improving_after_practice_is_passed() -> None:
    best = list(PARTS[Slot.GAIN])[-1]
    stop, ledger, _ = run(Fake(lambda s, m: even(20 if s.parts[Slot.GAIN] == best else 16)))
    assert stop is Stop.READY  # 기존 구조도 합격선을 넘지만, 한 번뿐인 시험은 더 나아지지 않을 때 본다
    assert ledger.leader is not None and ledger.leader["structure"]["parts"]["gain"] == best


def test_a_failed_exam_goes_on_with_another_structure_and_a_passed_one_ends_it(extra_part: Callable[[Slot, str], None]) -> None:
    order = {name: i for i, name in enumerate(PARTS[Slot.GAIN])}
    fake = Fake(lambda s, m: even(16 + order.get(s.parts[Slot.GAIN], 8)))
    stop, ledger, loop = run(fake, max_exams=2)
    assert stop is Stop.READY and ledger.leader is not None
    first = ledger.leader["structure"]
    loop.record_exam(Exam(65.0, False))
    with pytest.raises(RoundChanged, match="이미"):  # 같은 구조로 두 번 보지 않는다
        loop.record_exam(Exam(90.0, True))
    stop, ledger, loop = run(fake, ledger, max_exams=2)
    assert stop is Stop.NEEDS_PART  # 떨어진 구조로는 다시 보지 않는다
    extra_part(Slot.GAIN, "brand_new")
    stop, ledger, loop = run(fake, ledger, max_exams=2)
    assert stop is Stop.READY and ledger.leader is not None and ledger.leader["structure"] != first
    loop.record_exam(Exam(75.0, True))
    stop, ledger, _ = run(fake, ledger, max_exams=2)
    assert stop is Stop.PASSED and ledger.exams == 2


def test_stops_when_the_sealed_exams_are_used_up() -> None:
    fake = Fake(lambda s, m: even(20))
    _, ledger, loop = run(fake, max_exams=1)
    loop.record_exam(Exam(10.0, False))
    assert run(fake, ledger, max_exams=1)[0] is Stop.SPENT


def test_the_lower_group_decides() -> None:
    """한쪽 문항만 잘하는 구조는 앞서지 못하고, 낮은 쪽에서 잃은 칸부터 고친다."""

    def scorer(s: Structure, m: Mistake) -> Mark:
        quiet = int(m.id[1:]) % 3 == 0
        cells: dict[str, float] = {slot: 20.0 for slot in CELLS}
        if quiet:
            cells[Slot.ANSWER] = 20.0 if s.parts[Slot.ANSWER] == "classify_or_own" else 0.0
        elif s.parts[Slot.IDEA] != "contrast":
            cells[Slot.IDEA] = 25.0
        return Mark(sum(cells.values()), cells, {slot: 25.0 for slot in CELLS}, False, "없음" if quiet else "있음")

    fake = Fake(scorer, needed=99)
    _, ledger, loop = run(fake)
    swaps = [s["how"] for s in ledger.steps if "바꿈" in s["how"]]
    assert swaps[0] == "answer 칸의 부품 바꿈"
    assert loop.losses(EXISTING)[0][0] is Slot.ANSWER


def test_resuming_refuses_a_changed_judge_or_a_changed_part() -> None:
    fake = Fake(lambda s, m: even(10))
    _, ledger, _ = run(fake)
    fake.edition = "v2"
    with pytest.raises(RoundChanged, match="채점기"):
        run(fake, ledger)
    with pytest.raises(RoundChanged, match="새 이름"):
        run(Fake(lambda s, m: even(11)), ledger)


def test_the_ledger_on_disk_is_enough_to_go_on(tmp_path: Path) -> None:
    """사용량이 떨어져 끊겨도 마지막 걸음부터 이어 간다."""
    path, fake = tmp_path / "ledger.json", Fake(lambda s, m: even(10))
    loop = Loop(Ledger(), fake, fake, Rules(trials=2), path)
    loop.step()
    loop.step()
    loop.ledger.write(path)
    done = len(Ledger.read(path).steps)
    stop, ledger, _ = run(fake, Ledger.read(path), trials=2)
    assert stop is Stop.NEEDS_PART
    assert decisions(ledger)[:done] == decisions(loop.ledger)[:done]
    assert sum(how == "수치 조정" for how, _ in decisions(ledger)) == 1


def test_chance_better_pairs_the_same_questions() -> None:
    old, groups = {f"q{i}": float(i) for i in range(20)}, {f"q{i}": "" for i in range(20)}
    assert chance_better({k: v + 1 for k, v in old.items()}, old, groups) == 1.0
    assert chance_better(old, old, groups) == 0.0


def test_the_real_judge_agrees_with_the_graders_own_report() -> None:
    from evals_cause.review import grade as grading
    from evals_cause.review.items import practice
    from experiments.review_loop.judge import ReviewJudge

    judge, text = ReviewJudge(), Cell(text="e4 폰을 잡아요.")
    answers = {m.id: Review(mistake=text) if i % 2 else Review() for i, m in enumerate(judge.practice())}
    marks = [judge.mark(m, answers[m.id]) for m in judge.practice()]
    theirs = grading.score(practice(), answers)
    assert judge.passes(marks) == theirs.passed
    assert round(Loop.total({str(i): m for i, m in enumerate(marks)}), 1) == theirs.total
    assert sum(m.wrong for m in marks) == sum(bool(g.wrong) or g.invented for g in theirs.graded)


def test_tuning_keeps_the_start_when_nothing_is_better() -> None:
    assert tuning.tune(EXISTING, lambda s: 1.0, 5) == EXISTING


@pytest.fixture
def extra_part() -> Iterator[Callable[[Slot, str], None]]:
    added: list[tuple[Slot, str]] = []

    def add(slot: Slot, name: str) -> None:
        old = next(iter(PARTS[slot].values()))
        PARTS[slot][name] = Part(slot, name, old.work, {}, {}, "시험용", slot.value)
        added.append((slot, name))

    yield add
    for slot, name in added:
        del PARTS[slot][name]


def test_the_diagnosis_splits_lost_points_by_what_would_fix_them() -> None:
    worth = {"q": {"idea": 25.0, "mistake": 25.0, "answer": 25.0, "gain": 25.0}}
    now = {"q": {"idea": 0.0, "mistake": 0.0, "answer": 10.0, "gain": 25.0}}
    other = {"q": {"idea": 25.0, "mistake": 0.0, "answer": 10.0, "gain": 0.0}}
    found = diagnose(now, [other], worth)
    assert found["idea"] == {Cause.NUMBERS: 25, Cause.STRUCTURE: 0, Cause.WORDING: 0}  # 다른 수치에서는 맞혔다
    assert found["mistake"] == {Cause.NUMBERS: 0, Cause.STRUCTURE: 25, Cause.WORDING: 0}  # 한 번도 맞히지 못했다
    assert found["answer"] == {Cause.NUMBERS: 0, Cause.STRUCTURE: 0, Cause.WORDING: 15}  # 절반만 인정받았다
    assert sum(found["gain"].values()) == 0


def test_probing_changes_only_the_named_numbers_and_stays_in_range() -> None:
    names = ["contrast.fan_depth", "contrast.min_split"]
    found = settings(EXISTING, names, 20)
    space = EXISTING.space()
    assert len({s.key for s in found}) > 10
    for s in found:
        assert set(s.params) == set(names)
        assert all(space[n][0] <= v <= space[n][1] for n, v in s.params.items())
