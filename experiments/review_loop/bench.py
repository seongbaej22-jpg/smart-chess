"""여러 문항의 복기를 여러 프로세스로 나눠 쓴다. 엔진의 답은 디스크에 남아 다음번에는 다시 계산하지 않는다."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals_cause.review.contract import Mistake, Review
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.structure import Structure, write

STORE = Path(os.environ.get("REVIEW_LOOP_STORE", Path.home() / ".cache/smart-chess/review_loop.sqlite"))


@dataclass(frozen=True)
class Written:
    review: Review
    calls: int  # 엔진을 부른 횟수
    ms: float  # 엔진이 처음 계산할 때 걸린 시간


_engine: RememberingEngine | None = None
_loop: asyncio.AbstractEventLoop | None = None


def _start(store: Path) -> None:
    global _engine, _loop
    _engine, _loop = RememberingEngine(store), asyncio.new_event_loop()


def _one(job: tuple[Structure, Mistake]) -> Written:
    assert _engine is not None and _loop is not None
    calls, ms = _engine.calls, _engine.ms
    review = _loop.run_until_complete(write(*job, _engine))
    return Written(review, _engine.calls - calls, _engine.ms - ms)


def write_one(mistake: Mistake, config: Mapping[str, Any]) -> Review:
    """채점하는 쪽이 봉인된 문항을 하나씩 넘길 때 부른다. config는 구조를 적은 JSON이다.

    python -m evals_cause.review.run --writer experiments.review_loop.bench:write_one --config 구조.json
    봉인된 문항의 국면이 디스크에 남지 않도록 기억은 메모리에만 둔다."""
    if _engine is None:
        _start(Path(":memory:"))
    return _one((Structure.model_validate(config), mistake)).review


class Writers:
    """작업자들을 띄워 두고 구조를 바꿔 가며 쓴다."""

    def __init__(self, store: Path = STORE, workers: int | None = None) -> None:
        self._pool = ProcessPoolExecutor(workers or os.cpu_count() or 1, initializer=_start, initargs=(store,))

    def __enter__(self) -> Writers:
        return self

    def __exit__(self, *_: object) -> None:
        self._pool.shutdown(cancel_futures=True)

    def measure(self, structure: Structure, mistakes: Sequence[Mistake]) -> list[Written]:
        return list(self._pool.map(_one, [(structure, m) for m in mistakes]))

    def write(self, structure: Structure, mistakes: Sequence[Mistake]) -> list[Review]:
        return [found.review for found in self.measure(structure, mistakes)]
