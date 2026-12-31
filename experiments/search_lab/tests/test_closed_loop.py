"""루프의 규칙: 누가 모의고사를 볼 수 있고, 언제 1위가 바뀌고, 언제 멈추는가. 가짜 심판으로 확인한다."""

from __future__ import annotations

from pathlib import Path

import pytest

from experiments.search_lab.loop.closed_loop import (
    Candidate,
    Exam,
    ExamFailed,
    Ledger,
    Practice,
    RoundChanged,
    Rules,
    chance_better,
    turn,
)

RULES = Rules(confidence=0.9, max_exams=5, patience=2)


class PaperJudge:
    """수치 level이 연습 점수, exam이 모의고사 점수인 가짜 심판."""

    def __init__(self) -> None:
        self.exams: list[str] = []
        self.edition = "v1"
        self.questions = "q1"
        self.pages = 40
        self.ready = True

    def version(self) -> str:
        return self.edition

    def drill(self) -> str:
        return f"d{self.pages}"

    def practice(self, candidate: Candidate) -> Practice:
        p = candidate.params
        return Practice(
            points={f"X{i:02}": float(p["level"]) for i in range(self.pages)},
            hallucinations=p.get("lies", 0),
            avg_sf_calls=p.get("calls", 1.9),
            in_budget=p.get("calls", 1.9) <= 2.0,
        )

    def exam(self, candidate: Candidate) -> Exam:
        if not self.ready:
            raise ExamFailed("아직")
        self.exams.append(candidate.key)
        total = float(candidate.params["exam"])
        return Exam(total, total / 200, total > 50, True, self.questions)


def make(level: float, exam: float = 0, code: str = "a", **more: float) -> Candidate:
    return Candidate("R6", {"level": level, "exam": exam, **more}, code)


def test_the_first_sound_candidate_becomes_the_standard() -> None:
    ledger, judge = Ledger(), PaperJudge()
    assert turn(ledger, judge, make(1, exam=30), RULES)["decision"] == "promoted"
    assert ledger.best is not None and ledger.best["exam"]["total"] == 30
    assert (ledger.exams, ledger.stale) == (1, 0)


@pytest.mark.parametrize("bad", [make(3, lies=1), make(3, calls=2.1), make(-1)])
def test_a_candidate_that_fails_practice_never_sees_the_exam(bad: Candidate) -> None:
    ledger, judge = Ledger(), PaperJudge()
    assert turn(ledger, judge, bad, RULES)["decision"] == "rejected"
    assert not judge.exams and ledger.exams == 0 and ledger.best is None


def test_only_a_clear_gain_in_practice_earns_an_exam() -> None:
    ledger, judge = Ledger(), PaperJudge()
    turn(ledger, judge, make(1, exam=30), RULES)
    assert turn(ledger, judge, make(1, exam=99, code="b"), RULES)["decision"] == "rejected"
    assert turn(ledger, judge, make(2, exam=40), RULES)["decision"] == "promoted"
    assert len(judge.exams) == 2


def test_practice_gains_that_do_not_carry_over_stop_the_round() -> None:
    """연습 점수만 오르고 모의고사는 그대로면 과적합이다."""
    ledger, judge = Ledger(), PaperJudge()
    turn(ledger, judge, make(1, exam=30), RULES)
    assert [turn(ledger, judge, make(n, exam=20), RULES)["decision"] for n in (2, 3)] == ["failed", "failed"]
    assert turn(ledger, judge, make(4, exam=90), RULES)["decision"] == "stop"
    assert len(judge.exams) == 3
    assert ledger.best is not None and ledger.best["candidate"]["params"]["level"] == 1


def test_exams_run_out() -> None:
    ledger, judge = Ledger(), PaperJudge()
    for n in range(1, 6):
        assert turn(ledger, judge, make(n, exam=10 * n), RULES)["decision"] == "promoted"
    assert turn(ledger, judge, make(9, exam=99), RULES)["decision"] == "stop"
    assert len(judge.exams) == RULES.max_exams


def test_the_same_candidate_is_not_examined_twice_but_new_code_is() -> None:
    ledger, judge = Ledger(), PaperJudge()
    turn(ledger, judge, make(1, exam=30), RULES)
    assert turn(ledger, judge, make(1, exam=30), RULES)["decision"] == "seen"
    assert make(1).key != make(1, code="b").key
    assert len(judge.exams) == 1 and len(ledger.turns) == 1


def test_changed_questions_need_a_new_round() -> None:
    ledger, judge = Ledger(), PaperJudge()
    turn(ledger, judge, make(1, exam=30), RULES)
    judge.questions = "q2"
    with pytest.raises(RoundChanged):
        turn(ledger, judge, make(2, exam=40), RULES)
    judge.edition = "v2"
    with pytest.raises(RoundChanged):
        turn(ledger, judge, make(3, exam=40), RULES)
    with pytest.raises(RoundChanged):
        chance_better({"A": 1.0}, {"B": 1.0})


def test_more_practice_questions_keep_the_round_going() -> None:
    """연습만 늘면 1위를 새 문항으로 다시 재고, 모의고사 기록은 이어진다."""
    ledger, judge = Ledger(), PaperJudge()
    turn(ledger, judge, make(1, exam=30), RULES)
    judge.pages = 60
    assert turn(ledger, judge, make(2, exam=40), RULES)["decision"] == "promoted"
    assert ledger.best is not None and len(ledger.best["practice"]) == 60
    assert ledger.exams == 2 and len(judge.exams) == 2


def test_the_leader_is_only_remeasured_with_its_own_code() -> None:
    ledger, judge = Ledger(), PaperJudge()
    turn(ledger, judge, make(1, exam=30), RULES)
    judge.pages = 60
    with pytest.raises(RoundChanged):
        turn(ledger, judge, make(2, exam=40, code="b"), RULES)
    assert ledger.exams == 1


def test_an_unfinished_exam_leaves_no_trace() -> None:
    ledger, judge = Ledger(), PaperJudge()
    judge.ready = False
    with pytest.raises(ExamFailed):
        turn(ledger, judge, make(1), RULES)
    assert not ledger.turns and ledger.exams == 0


def test_the_ledger_survives_a_restart(tmp_path: Path) -> None:
    ledger, judge, path = Ledger(), PaperJudge(), tmp_path / "ledger.json"
    turn(ledger, judge, make(1, exam=30), RULES)
    ledger.write(path)
    again = Ledger.read(path)
    assert again == ledger
    assert turn(again, judge, make(1, exam=30), RULES)["decision"] == "seen"


def test_chance_better_is_paired() -> None:
    old = {f"X{i}": float(i % 7) for i in range(60)}
    assert chance_better({k: v + 0.1 for k, v in old.items()}, old) == 1.0
    assert chance_better(old, old) == 0.0
