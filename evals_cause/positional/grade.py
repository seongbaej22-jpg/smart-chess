"""포지셔널한 이점을 정확히 이해했는지만 본다.

정답은 판을 바꿔 다시 재서 얻지 않는다. 전문가의 해설과, 실제 대국에서 그 우세가 생긴 순간에서 얻는다.
그래서 판을 바꿔 재는 방법이 스스로 속은 답(전개로 보였지만 핀)도 걸러진다.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import mean

from pydantic import BaseModel, ConfigDict

from evals_cause.worth.changes import MOST, Reason

FIRST, LATER, TRAPPED, SAME_ANSWER = 100.0, 60.0, 30.0, 0.5
ANY = "any"  # 종류는 묻지 않고 칸만 보는 정답(숨은 전술)


class Item(BaseModel):
    """truth는 받아들이는 까닭, decoy는 그럴듯하지만 틀린 까닭. 칸이 비었으면 종류만 본다.

    twin은 같은 순간에 균형을 지키는 수를 둔 판이다. 여기서도 같은 까닭을 대면 이 판을 읽은 것이 아니다.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    theme: str
    source: str
    fen: str
    twin: str | None = None
    truth: tuple[Reason, ...]
    decoy: tuple[Reason, ...] = ()


class Scored(BaseModel):
    id: str
    theme: str
    source: str
    score: float
    passes: bool
    trapped: bool
    same_on_twin: bool


class Report(BaseModel):
    total: float
    passed: int
    items: int
    themes: dict[str, tuple[float, int, int]]  # 종류마다 (운을 뺀 점수, 통과, 문항 수)
    sources: dict[str, tuple[int, int]]
    trapped: tuple[int, int]  # 틀린 까닭을 댄 문항, 그런 덫이 있는 문항
    same_on_twin: tuple[int, int]
    rows: list[Scored]


def names(told: Reason, wanted: Sequence[Reason]) -> bool:
    return any(
        (w.kind in (ANY, told.kind)) and (not w.squares or bool(set(w.squares) & set(told.squares))) for w in wanted
    )


def raw(item: Item, told: Sequence[Reason]) -> float:
    hits = [i for i, r in enumerate(told[:MOST]) if names(r, item.truth)]
    return 0.0 if not hits else FIRST if hits[0] == 0 else LATER


def score(item: Item, told: Sequence[Reason], on_twin: Sequence[Reason] = ()) -> Scored:
    got = raw(item, told)
    wrong = [i for i, r in enumerate(told[:MOST]) if names(r, item.decoy) and not names(r, item.truth)]
    same = bool(item.twin and on_twin and names(on_twin[0], item.truth))
    if wrong:
        got = 0.0 if wrong[0] == 0 else max(0.0, got - TRAPPED)
    if same:
        got *= SAME_ANSWER
    passes = got == FIRST
    return Scored(id=item.id, theme=item.theme, source=item.source, score=got, passes=passes, trapped=bool(wrong), same_on_twin=same)


def report(items: Sequence[Item], told: Mapping[str, Sequence[Reason]]) -> Report:
    """told는 FEN마다의 까닭. 운은 다른 종류의 판에 한 답을 이 판에 끼웠을 때의 점수로 잰다.

    늘 같은 말을 하면 끼운 답도 제 답과 같아서 0점이 된다.
    """
    rows = [score(i, told[i.fen], told[i.twin] if i.twin else ()) for i in items]
    by: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)
    for item, row in zip(items, rows, strict=True):
        others = [score(item, told[o.fen], told[o.twin] if o.twin else ()).score for o in items if o.theme != item.theme]
        by[item.theme].append((row.score, mean(others) if others else 0.0, row.passes))
    themes = {}
    for theme, found in sorted(by.items()):
        own, luck = mean(f[0] for f in found), mean(f[1] for f in found)
        themes[theme] = (round(max(0.0, 100 * (own - luck) / (100 - luck)) if luck < 100 else 0.0, 1), sum(f[2] for f in found), len(found))
    sources = {s: (sum(r.passes for r in rows if r.source == s), sum(r.source == s for r in rows)) for s in sorted({r.source for r in rows})}
    return Report(
        total=round(mean(t[0] for t in themes.values()), 1),
        passed=sum(r.passes for r in rows),
        items=len(rows),
        themes=themes,
        sources=sources,
        trapped=(sum(r.trapped for r in rows), sum(bool(i.decoy) for i in items)),
        same_on_twin=(sum(r.same_on_twin for r in rows), sum(i.twin is not None for i in items)),
        rows=rows,
    )
