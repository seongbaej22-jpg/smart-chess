"""대화의 답을 받아 채점한다.

    python -m evals_cause.dialogue.run --answers answers.json        이미 받은 답({대화: [Reply, ...]})
    python -m evals_cause.dialogue.run --writer 모듈:함수 --config 설정.json
    python -m evals_cause.dialogue.run --writer 모듈:함수 --config 설정.json --sealed-key 열쇠 --note "왜 지금 쓰는지"

--writer의 함수는 (Talk, 설정 dict)를 받아 Reply의 목록을 돌려준다. 말을 하나씩 늘려 가며 부르고 마지막 답만 쓰므로, 뒤의 말을
보고 앞의 답을 고칠 수 없다. 봉인용은 총점과 합격 여부만 알려 주고 기록을 남기며, 한 번만 쓴다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from evals_cause.dialogue.bank import HERE, SEALED, Report, load_practice, questions, score, unlock
from evals_cause.dialogue.contract import Reply, Talk
from evals_cause.outlook.run import claim_sealed

REPLIES = TypeAdapter(dict[str, list[Reply]])
LEDGER = HERE / "sealed_runs.jsonl"
Writer = Callable[[Talk, Mapping[str, Any]], Sequence[Reply]]


def one_by_one(writer: Writer, config: Mapping[str, Any], talk: Talk) -> list[Reply]:
    """말을 하나씩 들려주고 그때의 마지막 답을 받는다."""
    got = []
    for n in range(1, len(talk.turns) + 1):
        said = writer(talk.model_copy(update={"turns": talk.turns[:n]}), config)
        if len(said) != n:
            raise ValueError(f"{talk.id}: 말 {n}개에 답이 {len(said)}개입니다.")
        got.append(Reply.model_validate(said[-1]))
    return got


def _call(name: str, config: Mapping[str, Any], talk: Talk) -> list[Reply]:
    module, _, function = name.partition(":")
    return one_by_one(getattr(import_module(module), function), config, talk)


def ask(name: str, config: Mapping[str, Any], talks: Sequence[Talk], workers: int) -> dict[str, list[Reply]]:
    with ProcessPoolExecutor(workers) as pool:
        return dict(zip((t.id for t in talks), pool.map(partial(_call, name, config), talks), strict=True))


def show(got: Report) -> str:
    marks = [m for g in got.graded for m in g.marks]
    notes = Counter(note.split(" (")[0] for m in marks for note in m.notes)
    return "\n".join(
        [
            f"종합 {got.total}, {'합격' if got.passed else '합격 기준에 못 미침'}",
            "  " + ", ".join(f"{name} {value}" for name, value in got.groups.items()),
            f"판정이 맞은 말 {got.verdicts:.0%}, 되묻자 판정을 바꾼 대화 {got.flips} / {len(got.graded)}",
            *(f"  {n:3} {note}" for note, n in notes.most_common()),
        ]
    )


def _sealed(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    sha = claim_sealed(LEDGER, SEALED)
    items = unlock(args.sealed_key)
    got = score(items, ask(args.writer, config, [i.talk for i in items], args.workers))
    totals = {"total": got.total, "passed": got.passed}
    run = {"sha": sha, "at": datetime.now(UTC).isoformat(timespec="seconds"), "note": args.note, **totals}
    with LEDGER.open("a", encoding="utf-8") as out:
        out.write(json.dumps(run, ensure_ascii=False) + "\n")
    print(json.dumps(totals, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer")
    parser.add_argument("--config", type=Path, help="함수에 넘길 설정(JSON)")
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--save", type=Path, help="받은 답을 적어 둘 곳")
    parser.add_argument("--out", type=Path, help="대화별 결과를 적을 곳")
    parser.add_argument("--sealed-key", type=Path)
    parser.add_argument("--note")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if bool(args.writer) == bool(args.answers):
        parser.error("--writer와 --answers 가운데 하나를 주세요.")
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if args.sealed_key:
        if not args.note or args.answers or args.save or args.out:
            parser.error("봉인용은 --note를 적고, 답이나 대화별 결과를 남기지 않고 써야 합니다.")
        _sealed(args, config)
        return
    if args.answers:
        said = REPLIES.validate_json(args.answers.read_bytes())
    else:
        said = ask(args.writer, config, questions(), args.workers)
    if args.save:
        args.save.write_bytes(REPLIES.dump_json(said, indent=1))
    got = score(load_practice(), said)
    if args.out:
        args.out.write_text(got.model_dump_json(indent=1) + "\n", encoding="utf-8")
    print(show(got))


if __name__ == "__main__":
    main()
