"""복기 설명을 받아 채점한다.

    python -m evals_cause.review.run                               지금 코치를 연습용으로
    python -m evals_cause.review.run --answers answers.json        이미 받은 답({문항: Review})
    python -m evals_cause.review.run --writer 모듈:함수 --config 설정.json
    python -m evals_cause.review.run --writer 모듈:함수 --config 설정.json --sealed-key 열쇠 --note "왜 지금 쓰는지"

--round 2를 주면 자리의 아이디어까지 묻는 둘째 라운드의 문항(round2.py)을 쓴다. 나머지는 같다.

--writer의 함수는 (Mistake, 설정 dict)를 받아 Review를 돌려준다. 문항을 하나씩 넘긴다. 봉인용은 총점과 합격 여부만
알려 주고 쓴 기록을 sealed_runs.jsonl에 남기며, 한 벌은 한 번만 쓴다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from evals_cause.review import round2
from evals_cause.review.contract import Mistake, Review
from evals_cause.review.grade import Report, score
from evals_cause.review.items import HERE, SEALED, practice, unlock

REVIEWS = TypeAdapter(dict[str, Review])
LEDGER = HERE / "sealed_runs.jsonl"
Writer = Callable[[Mistake, Mapping[str, Any]], Review]


def _call(name: str, config: Mapping[str, Any], mistake: Mistake) -> Review:
    module, _, function = name.partition(":")
    writer: Writer = getattr(import_module(module), function)
    return Review.model_validate(writer(mistake, config))


def ask(name: str, config: Mapping[str, Any], mistakes: Sequence[Mistake], workers: int) -> dict[str, Review]:
    with ProcessPoolExecutor(workers) as pool:
        return dict(zip((m.id for m in mistakes), pool.map(partial(_call, name, config), mistakes), strict=True))


def show(got: Report) -> str:
    cells = ", ".join(f"{name} {value}" for name, value in got.cells.items())
    notes: dict[str, int] = {}
    for graded in got.graded:
        for note in graded.notes:
            notes[note] = notes.get(note, 0) + 1
    return "\n".join(
        [
            f"종합 {got.total} (낮은 쪽), {'합격' if got.passed else '합격 기준에 못 미침'}",
            f"  상대의 아이디어가 있던 판  {got.with_idea} (칸별 25점 만점: {cells})",
            f"  아이디어가 없던 판         {got.without}",
            f"틀린 말을 한 문항 {got.wrong}, 아이디어를 지어낸 문항 {got.invented} / {len(got.graded)}",
            *(f"  {n:3} {note}" for note, n in sorted(notes.items(), key=lambda p: -p[1])),
        ]
    )


def _sealed(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    sha = hashlib.sha256((SEALED if args.round == 1 else round2.SEALED).read_bytes()).hexdigest()
    used = [json.loads(row) for row in LEDGER.read_text(encoding="utf-8").splitlines()] if LEDGER.exists() else []
    if any(run["sha"] == sha for run in used):
        raise SystemExit("이 봉인용은 이미 썼습니다. 새 실수로 다시 만들어 주세요.")
    got: Report | round2.Report
    if args.round == 1:
        items = unlock(args.sealed_key)
        got = score(items, ask(args.writer, config, [f.mistake for f in items], args.workers))
    else:
        bank = round2.unlock(args.sealed_key)
        got = round2.score(bank, ask(args.writer, config, bank.mistakes, args.workers))
    totals = {"total": got.total, "passed": got.passed}
    run = {"sha": sha, "at": datetime.now(UTC).isoformat(timespec="seconds"), "note": args.note, **totals}
    with LEDGER.open("a", encoding="utf-8") as out:
        out.write(json.dumps(run, ensure_ascii=False) + "\n")
    print(json.dumps(totals, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--writer", default="evals_cause.review.coach:write")
    parser.add_argument("--config", type=Path, help="함수에 넘길 설정(JSON)")
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--save", type=Path, help="받은 답을 적어 둘 곳")
    parser.add_argument("--out", type=Path, help="문항별 결과를 적을 곳")
    parser.add_argument("--sealed-key", type=Path)
    parser.add_argument("--note")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if args.sealed_key:
        if not args.note or args.answers or args.save or args.out:
            parser.error("봉인용은 --note를 적고, 답이나 문항별 결과를 남기지 않고 써야 합니다.")
        _sealed(args, config)
        return
    mistakes = [f.mistake for f in practice()] if args.round == 1 else round2.questions()
    if args.answers:
        reviews = REVIEWS.validate_json(args.answers.read_bytes())
    else:
        reviews = ask(args.writer, config, mistakes, args.workers)
    if args.save:
        args.save.write_bytes(REVIEWS.dump_json(reviews, indent=1))
    got = score(practice(), reviews) if args.round == 1 else round2.score(round2.load_practice(), reviews)
    if args.out:
        args.out.write_text(got.model_dump_json(indent=1) + "\n", encoding="utf-8")
    print(show(got) if isinstance(got, Report) else round2.show(got))


if __name__ == "__main__":
    main()
