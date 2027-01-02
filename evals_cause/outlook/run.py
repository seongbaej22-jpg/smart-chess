"""구도 설명을 받아 채점한다.

    python -m evals_cause.outlook.run --answers answers.json        이미 받은 답({문항: Outlook})
    python -m evals_cause.outlook.run --writer 모듈:함수 --config 설정.json
    python -m evals_cause.outlook.run --writer 모듈:함수 --config 설정.json --sealed-key 열쇠 --note "왜 지금 쓰는지"

--writer의 함수는 (Position, 설정 dict)를 받아 Outlook을 돌려준다. 봉인용은 총점과 합격 여부만 알려 주고 쓴 기록을
sealed_runs.jsonl에 남기며, 한 번만 쓴다.
"""

from __future__ import annotations

import argparse
import hashlib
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

from evals_cause.outlook.bank import HERE, SEALED, Report, load_practice, questions, score, unlock
from evals_cause.outlook.contract import Outlook, Position

OUTLOOKS = TypeAdapter(dict[str, Outlook])
LEDGER = HERE / "sealed_runs.jsonl"
Writer = Callable[[Position, Mapping[str, Any]], Outlook]


def _call(name: str, config: Mapping[str, Any], position: Position) -> Outlook:
    module, _, function = name.partition(":")
    writer: Writer = getattr(import_module(module), function)
    return Outlook.model_validate(writer(position, config))


def ask(name: str, config: Mapping[str, Any], positions: Sequence[Position], workers: int) -> dict[str, Outlook]:
    with ProcessPoolExecutor(workers) as pool:
        return dict(zip((p.id for p in positions), pool.map(partial(_call, name, config), positions), strict=True))


def show(got: Report) -> str:
    notes = Counter(note.split(" (")[0] for g in got.graded for note in g.notes)
    return "\n".join(
        [
            f"종합 {got.total}, {'합격' if got.passed else '합격 기준에 못 미침'}",
            "  까닭 {cause}/40, 근거 {ground}/25, 앞으로 {plan}/20, 구별 {apart}/15".format(**got.cells),
            f"틀린 말을 한 문항 {got.wrong} / {len(got.graded)}",
            *(f"  {n:3} {note}" for note, n in notes.most_common()),
        ]
    )


def claim_sealed(ledger: Path, sealed: Path) -> str:
    """봉인용의 지문. 이미 쓴 것이면 멈춘다."""
    sha = hashlib.sha256(sealed.read_bytes()).hexdigest()
    used = [json.loads(row) for row in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    if any(run["sha"] == sha for run in used):
        raise SystemExit("이 봉인용은 이미 썼습니다. 새 판으로 다시 만들어 주세요.")
    return sha


def _sealed(args: argparse.Namespace, config: Mapping[str, Any]) -> None:
    sha = claim_sealed(LEDGER, SEALED)
    items = unlock(args.sealed_key)
    got = score(items, ask(args.writer, config, [f.position for f in items], args.workers))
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
    parser.add_argument("--out", type=Path, help="문항별 결과를 적을 곳")
    parser.add_argument("--sealed-key", type=Path)
    parser.add_argument("--note")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if bool(args.writer) == bool(args.answers):
        parser.error("--writer와 --answers 가운데 하나를 주세요.")
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if args.sealed_key:
        if not args.note or args.answers or args.save or args.out:
            parser.error("봉인용은 --note를 적고, 답이나 문항별 결과를 남기지 않고 써야 합니다.")
        _sealed(args, config)
        return
    if args.answers:
        said = OUTLOOKS.validate_json(args.answers.read_bytes())
    else:
        said = ask(args.writer, config, questions(), args.workers)
    if args.save:
        args.save.write_bytes(OUTLOOKS.dump_json(said, indent=1))
    got = score(load_practice(), said)
    if args.out:
        args.out.write_text(got.model_dump_json(indent=1) + "\n", encoding="utf-8")
    print(show(got))


if __name__ == "__main__":
    main()
