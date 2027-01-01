"""여러 국면을 한꺼번에 재서 한 줄에 하나씩 적는다. 이미 잰 국면은 건너뛰므로 끊겨도 이어서 잴 수 있다.

    python -m evals_cause.survey --fens positions.json --out sf16.jsonl --workers 4
    STOCKFISH_PATH=... python -m evals_cause.survey --again sf16.jsonl --out sf19.jsonl

positions.json은 [{"id": ..., "source": ..., "fen": ...}, ...]이다. --again은 먼저 잰 결과를 다른 엔진으로 되짚는다.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evals_cause.engine import Engine
from evals_cause.measure import Measured, Record, again, measure


class Position(Record):
    id: str
    source: str
    fen: str


class Surveyed(Record):
    id: str
    source: str
    measured: Measured | None


def survey(position: Position) -> Surveyed:
    with Engine() as engine:
        return Surveyed(id=position.id, source=position.source, measured=measure(engine, position.fen))


def survey_again(first: Surveyed) -> Surveyed:
    if first.measured is None:
        return first
    with Engine() as engine:
        return first.model_copy(update={"measured": again(engine, first.measured)})


def load(path: Path) -> list[Surveyed]:
    return [Surveyed.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fens", type=Path)
    source.add_argument("--again", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    done = {s.id for s in load(args.out)} if args.out.exists() else set()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as out:
        if args.again:
            jobs = [pool.submit(survey_again, s) for s in load(args.again) if s.id not in done]
        else:
            positions = [Position.model_validate(p) for p in json.loads(args.fens.read_text(encoding="utf-8"))]
            jobs = [pool.submit(survey, p) for p in positions if p.id not in done]
        for job in as_completed(jobs):
            out.write(job.result().model_dump_json() + "\n")
            out.flush()


if __name__ == "__main__":
    main()
