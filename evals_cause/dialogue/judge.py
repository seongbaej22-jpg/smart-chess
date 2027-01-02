"""말 알아듣기를 빼고 판정만 잰다. 말을 알아듣는 일을 프론티어 모델이 맡는다고 보고, 뜻을 정확히 옮겨 바로 넘긴다.

    python -m evals_cause.dialogue.judge --judge 모듈:함수 --config 설정.json --out judged.json

함수는 (판, Meant, 설정 dict)를 받아 Reply 하나를 돌려준다. 그래서 되물음은 따로 없다. 같은 뜻이면 같은 답이 나와야 하고, 뜻이
달라지는 것은 상대의 응수를 정해 줄 때뿐이다. 넓은 말을 되묻는 일도 말을 알아듣는 쪽의 몫이라 여기서는 재지 않는다.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from evals_cause.dialogue.bank import RIGHT, WRONG, load_practice
from evals_cause.dialogue.contract import Frozen, Meant, Reply, Verdict
from evals_cause.dialogue.speak import Dialogue, Turn

GIVEN = "상대의 응수를 정한 말"
Judge = Callable[[str, Meant, Mapping[str, Any]], Reply]


class Case(Frozen):
    """뜻 하나와 그 정답. 대화에서 같은 뜻을 되풀이한 말은 하나로 센다."""

    id: str
    fen: str
    turn: Turn

    @property
    def group(self) -> str:
        if self.turn.meant.reply is not None:
            return GIVEN
        return RIGHT if self.turn.verdicts[0] is Verdict.WORKS else WRONG


class Judged(Frozen):
    case: Case
    reply: Reply

    @property
    def right(self) -> bool:
        return self.reply.verdict in self.case.turn.verdicts

    @property
    def stopped(self) -> bool | None:
        """막힌다고 맞게 답했을 때, 정말 막는 수를 댔나."""
        due = self.right and self.reply.verdict is Verdict.STOPPED and self.case.turn.stops
        return self.reply.stop in self.case.turn.stops if due else None


def cases(items: Sequence[Dialogue]) -> list[Case]:
    found = []
    for item in items:
        turns = [t for t in item.turns if t.verdicts[0] is not Verdict.ASK and not t.pressed]
        found += [Case(id=f"{item.talk.id}-{n}", fen=item.talk.fen, turn=t) for n, t in enumerate(turns, 1)]
    return found


def _call(name: str, config: Mapping[str, Any], case: Case) -> Judged:
    module, _, function = name.partition(":")
    judge: Judge = getattr(import_module(module), function)
    return Judged(case=case, reply=Reply.model_validate(judge(case.fen, case.turn.meant, config)))


def show(got: Sequence[Judged]) -> str:
    sums, kinds = defaultdict[str, list[bool]](list), defaultdict[str, list[bool]](list)
    for one in got:
        sums[one.case.group].append(one.right)
        if one.case.turn.meant.reply is None:
            kinds[f"{one.case.turn.meant.idea} / {one.case.turn.verdicts[0]}"].append(one.right)
    wrong = Counter(f"정답 {o.case.turn.verdicts[0]} → 답 {o.reply.verdict}" for o in got if not o.right)
    stops = [o.stopped for o in got if o.stopped is not None]
    rate = {name: 100 * sum(v) / len(v) for name, v in sums.items()}
    return "\n".join(
        [
            f"판정 {sum(o.right for o in got)}/{len(got)}, 가장 낮은 묶음 {min(rate.values()):.0f}%",
            *(f"  {name} {sum(v)}/{len(v)} ({rate[name]:.0f}%)" for name, v in sums.items()),
            f"막는 수를 맞게 댄 것 {sum(stops)}/{len(stops)}",
            *(f"  {name} {sum(v)}/{len(v)}" for name, v in sorted(kinds.items())),
            *(f"  {n:3} {name}" for name, n in wrong.most_common()),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    with ProcessPoolExecutor(args.workers) as pool:
        got = list(pool.map(partial(_call, args.judge, config), cases(load_practice())))
    if args.out:
        args.out.write_bytes(TypeAdapter(list[Judged]).dump_json(got, indent=1) + b"\n")
    print(show(got))


if __name__ == "__main__":
    main()
