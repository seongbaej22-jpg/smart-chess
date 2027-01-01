"""복기 채점기(evals_cause/review)를 고리의 모양에 맞춘다. 채점기가 올라오면 채운다."""

from __future__ import annotations

from collections.abc import Sequence

from evals_cause.review.contract import Mistake, Review
from experiments.review_loop.bench import Writers
from experiments.review_loop.loop import Exam, Mark
from experiments.review_loop.structure import Structure


class ReviewJudge:
    def __init__(self, writers: Writers) -> None:
        raise NotImplementedError("복기 채점기가 아직 없습니다")

    def version(self) -> str:
        raise NotImplementedError

    def practice(self) -> Sequence[Mistake]:
        raise NotImplementedError

    def mark(self, mistake: Mistake, review: Review) -> Mark:
        raise NotImplementedError

    def passes(self, marks: Sequence[Mark]) -> bool:
        raise NotImplementedError

    def wrong_limit(self) -> float:
        raise NotImplementedError

    def exam(self, structure: Structure) -> Exam:
        raise NotImplementedError
