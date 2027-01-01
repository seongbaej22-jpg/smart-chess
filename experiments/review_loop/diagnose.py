"""놓친 점수를 까닭별로 나눈다. 무엇을 고칠지는 여기서 정해진다.

- 잘못 고름: 같은 구조가 다른 수치에서는 맞혔다. 수치를 고친다.
- 계산하지 않음: 어떤 수치에서도 맞히지 못했다. 구조를 바꾼다.
- 말을 못 함: 맞는 것을 짚었지만 절반만 인정받았다. 문장을 고친다.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence
from enum import StrEnum
from statistics import fmean

from experiments.review_loop.structure import Structure


class Cause(StrEnum):
    NUMBERS = "잘못 고름"
    STRUCTURE = "계산하지 않음"
    WORDING = "말을 못 함"


Cells = Mapping[str, Mapping[str, float]]  # 문항 → 칸 → 점수


def settings(structure: Structure, names: Collection[str], count: int, seed: int = 0) -> list[Structure]:
    """names의 수치만 고르게 뽑아 바꾼 구조들."""
    picker, space = random.Random(seed), structure.space()
    found = []
    for _ in range(count):
        drawn: dict[str, float] = {}
        for name in sorted(set(names) & set(space)):
            low, high, step = space[name]
            value = low + step * picker.randint(0, round((high - low) / step))
            drawn[name] = value if isinstance(step, int) else round(value, 3)
        found.append(Structure(parts=structure.parts, params={**structure.params, **drawn}))
    return found


def diagnose(now: Cells, others: Sequence[Cells], worth: Cells) -> dict[str, dict[Cause, float]]:
    """칸마다, 문항당 놓친 점수를 까닭별로 나눈 것."""
    lost: dict[str, dict[Cause, list[float]]] = {}
    for name, cells in now.items():
        for slot, full in worth[name].items():
            had = cells.get(slot, 0.0)
            best = max([had, *(other[name].get(slot, 0.0) for other in others)])
            left = Cause.WORDING if best > 0 else Cause.STRUCTURE
            row = {Cause.NUMBERS: best - had, Cause.STRUCTURE: 0.0, Cause.WORDING: 0.0} | {left: full - best}
            for cause, points in row.items():
                lost.setdefault(slot, {c: [] for c in Cause})[cause].append(points)
    return {slot: {cause: round(fmean(points), 2) for cause, points in row.items()} for slot, row in lost.items()}


def largest(found: Mapping[str, Mapping[Cause, float]]) -> Cause:
    """가장 많은 점수를 놓친 까닭."""
    sums = {cause: sum(row[cause] for row in found.values()) for cause in Cause}
    return max(sums, key=lambda cause: sums[cause])
