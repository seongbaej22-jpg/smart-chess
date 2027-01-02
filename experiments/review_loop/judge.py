"""복기 채점기(evals_cause/review)의 둘째 라운드를 고리의 모양에 맞춘다. 부르기만 하고 고치지 않는다."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from statistics import fmean

from evals_cause.review import round2
from evals_cause.review.contract import Mistake, Review
from evals_cause.review.grade import FULL, PASS, PASS_WRONG
from evals_cause.review.grade_quiet import grade_quiet
from experiments.review_loop.loop import CELLS, Mark

GROUPS = (round2.GAIN, round2.PLACE, round2.NONE)


class ReviewJudge:
    def __init__(self) -> None:
        bank = round2.load_practice()
        self._questions = bank.mistakes
        self._facts = {f.mistake.id: f for f in bank.facts}
        self._quiet = {q.mistake.id: q for q in bank.quiet}

    def version(self) -> str:
        """채점기 코드와 연습용 문항의 지문."""
        folder = round2.PRACTICE.parent
        found = hashlib.sha256()
        for path in (*sorted(folder.glob("*.py")), folder.parent / "reading.py", folder.parent / "truth.py", round2.PRACTICE):
            if not path.name.startswith("test_"):
                found.update(path.read_bytes().replace(b"\r\n", b"\n"))
        return found.hexdigest()[:12]

    def practice(self) -> Sequence[Mistake]:
        return self._questions

    def mark(self, mistake: Mistake, review: Review) -> Mark:
        facts, quiet = self._facts.get(mistake.id), self._quiet.get(mistake.id)
        if facts is not None:
            got, group = round2.grade_facts(facts, review), round2.GAIN if facts.threat else round2.NONE
        else:
            assert quiet is not None
            got, group = grade_quiet(quiet, review), round2.PLACE if quiet.has_idea else round2.NONE
        return Mark(
            total=got.total,
            cells={slot: getattr(got, slot) for slot in CELLS},
            worth={slot: FULL for slot in CELLS},
            wrong=bool(got.wrong) or got.invented,
            group=group,
            why=(*got.notes, *got.wrong),
        )

    def passes(self, marks: Sequence[Mark]) -> bool:
        """채점기의 합격 기준(round2.score)과 같다."""
        groups = [[m.total for m in marks if m.group == g] for g in GROUPS]
        total = min(fmean(g) if g else 0.0 for g in groups)
        return total >= PASS and fmean(m.wrong for m in marks) <= PASS_WRONG

    def wrong_limit(self) -> float:
        return PASS_WRONG
