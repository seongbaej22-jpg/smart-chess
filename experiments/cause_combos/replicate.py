"""한 묶음에서 본 조합이 다른 대국에서도 나타나는지 본다. 판마다 상대의 캐슬링 권리만 바꿔 잰 값을 쓴다.

    python -m experiments.cause_combos.replicate --found a.jsonl --unseen b.jsonl --out combos.json

combos.json은 다른 코드가 읽을 표다. 두 묶음에서 같은 방향으로 뚜렷한 조합만 holds가 true다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median

from experiments.cause_combos.learn import CLIP_CP, by_game, spread
from experiments.cause_combos.values import Value, load

# --found에서 본 것. --unseen을 재기 전에 정해 두었다
FEW = 10
GROUPS = {
    "킹이 그 줄에 있음": {"king_on_file": True},
    "킹이 바로 옆 줄에 있음": {"king_near_file": True},
    "킹이 먼 줄에 있음": {"king_on_file": False, "king_near_file": False},
    "킹이 그 줄, 상대가 줄을 다투지 않음": {"king_on_file": True, "contested": False},
    "킹이 그 줄, 상대가 줄을 다툼": {"king_on_file": True, "contested": True},
    "킹이 그 줄, 줄 가진 쪽에 퀸이 있음": {"king_on_file": True, "queens_on": True},
    "킹이 그 줄, 줄 가진 쪽에 퀸이 없음": {"king_on_file": True, "queens_on": False},
}


def clip(cp: float) -> float:
    return max(-CLIP_CP, min(CLIP_CP, cp))


def measured(rows: Sequence[Value]) -> dict[str, float | int]:
    swaps = [r.swap for r in rows if r.swap is not None]
    gain, low, high = spread(by_game(rows, lambda r: r.swap.gain if r.swap is not None else 0.0))
    return {
        "positions": len(rows),
        "games": len({r.game for r in rows}),
        "worth_if_castling": round(mean(clip(median(s.with_rights)) for s in swaps)),
        "worth_if_stuck": round(mean(clip(median(s.without_rights)) for s in swaps)),
        "added_cp": round(gain),
        "added_low": round(low),
        "added_high": round(high),
        "grew": round(mean(s.gain > 0 for s in swaps), 2),
    }


def select(rows: Sequence[Value], wanted: dict[str, bool]) -> list[Value]:
    return [r for r in rows if r.swap is not None and all(r.conditions[k] is v for k, v in wanted.items())]


def table(rows: Sequence[Value]) -> str:
    lines = [
        "| 조건 | 판 | 캐슬링할 수 있을 때 줄의 값 | 못 할 때 | 커진 값 (95% 범위) | 커진 판 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, wanted in GROUPS.items():
        kept = select(rows, wanted)
        if len(kept) < FEW:
            lines.append(f"| {name} | {len(kept)} | 너무 적음 | | | |")
            continue
        m = measured(kept)
        lines.append(
            f"| {name} | {m['positions']} | {m['worth_if_castling']} | {m['worth_if_stuck']} "
            f"| {m['added_cp']} ({m['added_low']}~{m['added_high']}) | {m['grew']:.0%} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--found", type=Path, required=True)
    parser.add_argument("--unseen", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    found, unseen = load(args.found), load(args.unseen)
    for title, rows in (("조합을 찾은 대국", found), ("처음 보는 대국", unseen)):
        print(f"### {title}\n\n{table(rows)}\n")
    combos = []
    for name, wanted in GROUPS.items():
        sides = [select(rows, wanted) for rows in (found, unseen)]
        if min(map(len, sides)) >= FEW:
            first, second = map(measured, sides)
            holds = first["added_low"] > 0 and second["added_low"] > 0
            combos.append({"name": name, "when": wanted, "holds": holds, "found": first, "unseen": second})
    if args.out:
        # 이름은 app의 FactorKind를 따른다. value는 줄(king_file)의 값이고 condition은 캐슬링 못 함(king_center)이다
        table_ = {"value": "king_file", "condition": "king_center", "unit": "cp", "combos": combos}
        args.out.write_text(json.dumps(table_, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
