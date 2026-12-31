"""답을 세는 규칙. 엔진도 파일도 쓰지 않는다.

주제와 다른 까닭을 틀린 답이라고 부르지 않는다. 한 수에는 까닭이 여럿일 수 있고, 문제의 주제는 그 가운데 하나이기 때문이다.
그래서 벌점을 주는 대신, 답을 문항끼리 바꾸어 끼웠을 때보다 얼마나 더 맞는지(lift)를 본다. 까닭을 되는대로 늘어놓거나
늘 같은 까닭을 대면 바꾸어 끼워도 똑같이 맞으므로 lift가 0이 된다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import sqrt
from statistics import fmean, median, stdev
from typing import Literal

from experiments.search_lab.external.themes import THEMES
from experiments.search_lab.harness.schema import Contract

Status = Literal["explained", "unclear", "close", "broken"]
TOP = 3


class Claim(Contract):
    form: Literal["feature", "plan"]
    kind: str | None
    side: Literal["white", "black"]
    good: bool
    after: Literal["move", "against"]
    piece: str | None = None
    to: str | None = None
    confirmed: bool | None = None  # None이면 확인할 수 없거나 확인하지 않음


class Row(Contract):
    id: str
    source: str
    theme: str
    mover: Literal["white", "black"]
    status: Status  # broken은 예외가 났거나 약속을 어긴 답
    claims: tuple[Claim, ...] = ()
    seconds: float = 0.0
    detail: str = ""


class Match(Contract):
    """주제를 맞힌 비율. shuffled는 답을 문항끼리 바꾸어 끼웠을 때의 비율이다."""

    rate: float
    shuffled: float
    lift: float
    error: float  # lift의 표준오차


class Metrics(Contract):
    questions: int
    explained: int
    unclear: int
    close: int
    broken: int
    nameable: int  # 지금의 kind로 이름을 말할 수 있는 주제의 문항
    named_first: Match  # 첫째 까닭이 주제의 이름
    named_any: Match  # 앞의 셋 가운데 주제의 이름이 있음
    related_any: Match  # 이름이거나 그 수가 가져오는 결과. 이름 없는 주제도 넣어 센다
    claims: int
    plans: int
    backwards: int  # 둔 쪽에 불리한 것을 이 수의 까닭으로 대는 등 방향이 거꾸로인 까닭
    checked: int
    confirmed_rate: float
    median_seconds: float
    slowest_seconds: float


def sound(claim: Claim, mover: str) -> bool:
    """이 수를 둔 뒤에는 둔 쪽에 이로운 것이, 다른 수를 둔 뒤에는 해로운 것이 나타나야 까닭이 된다."""
    helps_side = claim.good if claim.form == "feature" else True
    return ((claim.side == mover) == helps_side) == (claim.after == "move")


def names(row: Row, theme: str) -> bool:
    return any(c.kind in THEMES[theme].named and sound(c, row.mover) for c in row.claims)


def relates(row: Row, theme: str) -> bool:
    wide = THEMES[theme].named | THEMES[theme].result
    return any(c.kind in wide and sound(c, row.mover) for c in row.claims)


def summarize(rows: Sequence[Row]) -> Metrics:
    nameable = [r for r in rows if THEMES[r.theme].named]
    claims = [(r, c) for r in rows for c in r.claims]
    checked = [c.confirmed for _, c in claims if c.confirmed is not None]
    spent = [r.seconds for r in rows]
    count = {s: sum(r.status == s for r in rows) for s in ("explained", "unclear", "close", "broken")}
    return Metrics(
        questions=len(rows),
        **count,
        nameable=len(nameable),
        named_first=match([_first(r) for r in nameable], names),
        named_any=match(nameable, names),
        related_any=match(rows, relates),
        claims=len(claims),
        plans=sum(c.form == "plan" for _, c in claims),
        backwards=sum(not sound(c, r.mover) for r, c in claims),
        checked=len(checked),
        confirmed_rate=round(fmean(checked), 3) if checked else 0.0,
        median_seconds=round(median(spent), 2) if spent else 0.0,
        slowest_seconds=round(max(spent, default=0.0), 2),
    )


def match(rows: Sequence[Row], fits: Callable[[Row, str], bool]) -> Match:
    if len(rows) < 2:
        return Match(rate=0.0, shuffled=0.0, lift=0.0, error=0.0)
    hits, chances = [], []
    for row in rows:
        hits.append(float(fits(row, row.theme)))
        chances.append(fmean(fits(other, row.theme) for other in rows if other is not row))
    gains = [h - c for h, c in zip(hits, chances, strict=True)]
    return Match(
        rate=round(fmean(hits), 3),
        shuffled=round(fmean(chances), 3),
        lift=round(fmean(gains), 3),
        error=round(stdev(gains) / sqrt(len(gains)), 3),
    )


def _first(row: Row) -> Row:
    return row.model_copy(update={"claims": row.claims[:1]})
