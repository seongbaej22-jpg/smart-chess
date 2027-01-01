"""복기 채점기(evals_cause/review)를 고리의 모양에 맞춘다. 부르기만 하고 고치지 않는다."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from evals_cause.review import grade as grading
from evals_cause.review.contract import Mistake, Review
from evals_cause.review.items import PRACTICE, practice
from experiments.review_loop.loop import CELLS, Mark

WITH_IDEA, WITHOUT = "아이디어가 있던 판", "아이디어가 없던 판"


class ReviewJudge:
    def __init__(self) -> None:
        self._facts = {f.mistake.id: f for f in practice()}
        self._graded: dict[str, grading.Graded] = {}

    def version(self) -> str:
        """채점기 코드와 연습용 문항의 지문."""
        folder = PRACTICE.parent
        found = hashlib.sha256()
        for path in (*sorted(folder.glob("*.py")), folder.parent / "reading.py", folder.parent / "truth.py", PRACTICE):
            if not path.name.startswith("test_"):
                found.update(path.read_bytes().replace(b"\r\n", b"\n"))
        return found.hexdigest()[:12]

    def practice(self) -> Sequence[Mistake]:
        return [f.mistake for f in self._facts.values()]

    def mark(self, mistake: Mistake, review: Review) -> Mark:
        facts = self._facts[mistake.id]
        got = grading.grade(facts, review)
        return Mark(
            total=got.total,
            cells={slot: getattr(got, slot) for slot in CELLS},
            worth={slot: grading.FULL for slot in CELLS},
            wrong=bool(got.wrong) or got.invented,
            group=WITH_IDEA if facts.threat is not None else WITHOUT,
            why=(*got.notes, *got.wrong),
        )

    def passes(self, marks: Sequence[Mark]) -> bool:
        """채점기의 합격 기준(grade.report)과 같다."""
        groups = [[m.total for m in marks if m.group == g] for g in (WITH_IDEA, WITHOUT)]
        total = min(sum(g) / len(g) if g else 0.0 for g in groups)
        return total >= grading.PASS and sum(m.wrong for m in marks) / max(1, len(marks)) <= grading.PASS_WRONG

    def wrong_limit(self) -> float:
        return grading.PASS_WRONG
