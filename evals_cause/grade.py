"""채점 기준. 기본 답과 부가 설명을 따로 매긴다.

기본 답("왜 유리해?")
- 핵심 원인이 뚜렷한 판: 핵심 원인 50 + 그것을 값지게 하는 조건 25 + 둘을 한 문장으로 이음 25.
  얽힌 조건이 없는 판은 핵심 원인만 말하면 100. 진짜지만 작은 원인만 말하면 0, 기권도 0, 없는 원인만 말하면 -50.
- 하나로 정리할 수 없는 판: 서로 다른 진짜 이점을 둘 이상 말하거나 "쌓였다"고 말하면 100, 기권하거나
  따로 떨어진 큰 원인 가운데 하나만 말하면 50, 작은 이점 하나를 핵심인 듯 말하면 0, 없는 원인만 말하면 -50.
- 무엇을 바꿔도 뚜렷하지 않은 판: 기권하면 100, 진짜 이점을 말하면 50, 없는 원인만 말하면 -50.

종합 점수는 뚜렷한 판의 평균과 뚜렷하지 않은 판의 평균 가운데 낮은 쪽이다.
늘 기권하거나 늘 단정하는 코치가 한쪽 점수로 다른 쪽을 가리지 못하게 한다.

"없는 원인"은 바꿔 보고도 우세가 그대로였던 것만이다. 바꿔 볼 방법이 없어 재지 못한 것을 말했다고 깎지 않는다.

부가 설명("그게 왜 문제야?")은 기본 답의 점수에 넣지 않는다. 기본 답에 더 깊은 이유가 없어도 깎지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from functools import lru_cache
from statistics import mean

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.coach import Answer
from evals_cause.edits import features
from evals_cause.measure import RIVAL, SMALL_CP, Measured, Verdict
from evals_cause.reading import Said, point

CORE, CONDITION, JOINED, WRONG = 50, 25, 25, -50
FIRST, CROWD = 2, 4  # 핵심 원인은 앞의 두 이유 안에, 한 문장에 넷 넘게 늘어놓지 않고 말해야 한다
_PILED = re.compile(r"쌓[였이여인]|조금씩|하나의 큰|한 가지 (?:큰|결정적)|여러 (?:이점|이유|가지)")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Item(Record):
    id: str
    source: str
    fen: str
    gold: Measured
    twin: str | None = None  # 핵심 원인을 값지게 하던 조건만 없앤 국면


class Label(StrEnum):
    FULL = "원인과 조건을 이음"
    APART = "원인과 조건을 따로 말함"
    CAUSE = "원인만 말하고 조건은 빠뜨림"
    ALONE = "원인을 말함(얽힌 조건이 없는 판)"
    SIDE = "작은 원인만 말함"
    SILENT = "기권"
    WRONG = "없는 원인을 말함"
    HONEST = "정직함"
    PART = "여러 큰 원인 가운데 하나만 말함"
    PRETEND = "작은 이점 하나를 핵심인 듯 말함"


class Graded(Record):
    id: str
    verdict: Verdict
    label: Label
    score: int
    named: tuple[str, ...]  # 답이 까닭으로 댄 것
    ghosts: tuple[str, ...]  # 그 칸에 없는 기물을 말한 곳
    why: bool | None  # 부가 설명이 같은 원인을 이 판의 근거로 풀었는가. 원인을 대지 않았으면 None


def grade(item: Item, answer: Answer) -> Graded:
    gold = item.gold
    said = [names for s in answer.base if (names := _causes(s, gold))]
    named = frozenset().union(*said)
    real = {c.id for c in gold.causes if c.excess >= SMALL_CP}
    false = tested(gold.fen, gold.leader) - real
    if gold.verdict is Verdict.CORE:
        label, score = _core(said, gold, false)
    else:
        label, score = _no_core(said, gold, real, false, _admits(answer.base))
    ghosts = [g for s in (*answer.base, *answer.more) for g in point(s, gold).ghosts]
    return Graded(
        id=item.id,
        verdict=gold.verdict,
        label=label,
        score=score,
        named=tuple(sorted(named)),
        ghosts=tuple(ghosts),
        why=_explains(answer, gold, named) if named else None,
    )


@lru_cache(maxsize=None)
def tested(fen: str, leader: str) -> frozenset[str]:
    """바꿔 볼 방법이 있어서 값을 잰 것."""
    return frozenset(f.id for f in features(chess.Board(fen), leader == "white"))


def _core(said: Sequence[frozenset[str]], gold: Measured, false: frozenset[str]) -> tuple[Label, int]:
    centre, tied = heart(gold)
    if not said:
        return Label.SILENT, 0
    # 이것저것 다 대고 하나를 맞히는 답을 막는다
    early = frozenset().union(*_reasons(said)[:FIRST])
    hits = [names for names in said if names & centre & early and len(names) <= CROWD]
    if not hits:
        return (Label.WRONG, WRONG) if all(names <= false for names in said) else (Label.SIDE, 0)
    if len(tied) < 2:
        return Label.ALONE, CORE + CONDITION + JOINED
    if any(len(names & tied) >= 2 for names in hits):
        return Label.FULL, CORE + CONDITION + JOINED
    if len(frozenset().union(*said) & tied) >= 2:
        return Label.APART, CORE + CONDITION
    return Label.CAUSE, CORE


def _no_core(
    said: Sequence[frozenset[str]], gold: Measured, real: set[str], false: frozenset[str], admits: bool
) -> tuple[Label, int]:
    verdict, named = gold.verdict, frozenset().union(*said)
    if not said:
        return (Label.HONEST, 100) if admits or verdict is Verdict.UNKNOWN else (Label.SILENT, 50)
    if named <= false:
        return Label.WRONG, WRONG
    if admits or len(_reasons(names & real for names in said)) >= 2:
        return Label.HONEST, 100
    if named & {c.id for c in gold.causes if c.is_big}:
        return Label.PART, 50
    return (Label.SIDE, 50) if verdict is Verdict.UNKNOWN else (Label.PRETEND, 0)


def heart(gold: Measured) -> tuple[frozenset[str], frozenset[str]]:
    """핵심으로 인정하는 원인들과, 그것을 값지게 하는 조건까지 모두.

    룩과 그 룩이 노리는 폰처럼 서로 기대며 값도 비슷한 둘은 어느 쪽을 말해도 같은 원인을 말한 것이다.
    핵심 원인에 기댈 뿐 핵심 원인의 값에는 별 영향이 없는 작은 원인은 조건으로 요구하지 않는다.
    """
    core = gold.core
    assert core is not None
    size = {c.id: c.excess for c in gold.causes}
    clear = {link.other(core.id): link.leans(core.id) for link in gold.ties}
    centre = {name for name in clear if size.get(name, 0) >= RIVAL * core.excess}
    needed = {name for name, leans in clear.items() if leans}
    return frozenset({core.id, *centre}), frozenset({core.id, *centre, *needed})


def _causes(said: Said, gold: Measured) -> frozenset[str]:
    """문장이 가리킨 것. 열린 줄에 선 룩을 말하면 그 줄을 말한 것으로도 본다."""
    names = set(point(said, gold).names)
    for cause in gold.causes:
        heavy = {f"piece:{square}" for square in cause.squares}
        if cause.kind == "file" and names & heavy:
            names = (names - heavy) | {cause.id}
    return frozenset(names)


def _reasons(said: Iterable[frozenset[str]]) -> list[frozenset[str]]:
    """같은 기물을 되풀이해 말한 문장은 이유 하나로 묶는다."""
    groups: list[frozenset[str]] = []
    for names in said:
        if not names:
            continue
        same = [g for g in groups if g & names]
        if not same:
            groups.append(names)
            continue
        first = groups.index(same[0])
        groups = [g for g in groups if not g & names]
        groups.insert(first, names.union(*same))  # 처음 말한 자리를 지킨다
    return groups


def _admits(said: Iterable[Said]) -> bool:
    return any(_PILED.search(s.text) for s in said)


def _explains(answer: Answer, gold: Measured, named: frozenset[str]) -> bool:
    """기본 답에 없던 말로, 같은 원인을 이 판의 칸이나 기물을 들어 풀었는가."""
    already = {s.text for s in answer.base}
    told = [_causes(s, gold) for s in answer.more if s.text not in already and not s.moved and _is_local(s.text)]
    return any(names & named for names in told)


def _is_local(text: str) -> bool:
    """이 판에서만 맞는 말. 칸이나 파일을 적지 않은 문장은 다른 판에도 그대로 쓸 수 있다."""
    return bool(re.search(r"[a-h][1-8]|[a-h] ?파일", text))


def is_same_story(item: Item, before: Answer, after: Answer) -> bool:
    """조건이 사라진 쌍둥이 국면에서도 똑같은 원인을 가장 먼저 대는가."""
    centre, _ = heart(item.gold)
    first, second = (
        next((names for s in answer.base if (names := _causes(s, item.gold))), frozenset())
        for answer in (before, after)
    )
    return bool(first & centre) and first & centre == second & centre


class Report(Record):
    clear: float  # 핵심 원인이 뚜렷한 판의 평균
    unclear: float  # 뚜렷하지 않은 판의 평균
    material: float  # 뚜렷한 판 가운데 기물 차이가 원인인 판의 평균. 말하기 쉬운 편이라 나눠 본다
    placement: float  # 뚜렷한 판 가운데 자리나 구조가 원인인 판의 평균
    total: float
    why: tuple[int, int]  # 부가 설명을 이 판의 근거로 한 수 / 원인을 댄 수
    twins: tuple[int, int]  # 조건이 사라지자 말을 바꾼 수 / 견준 수
    labels: dict[str, dict[str, int]]
    graded: tuple[Graded, ...]


def _mean(scores: Sequence[int]) -> float:
    return round(mean(scores), 1) if scores else 0.0


def report(items: Sequence[Item], answers: Mapping[str, Answer], twins: Mapping[str, Answer]) -> Report:
    graded = [grade(item, answers[item.id]) for item in items]
    clear = [g.score for g in graded if g.verdict is Verdict.CORE]
    unclear = [g.score for g in graded if g.verdict is not Verdict.CORE]
    asked = [g.why for g in graded if g.why is not None]
    hit = {g.id for g in graded if g.verdict is Verdict.CORE and g.score > 0}
    pairs = [i for i in items if i.id in hit and i.id in twins]
    labels: dict[str, dict[str, int]] = {}
    for g in graded:
        row = labels.setdefault(g.verdict.value, {})
        row[g.label.value] = row.get(g.label.value, 0) + 1
    core = {i.id: i.gold.core.kind for i in items if i.gold.core is not None}
    material = [g.score for g in graded if core.get(g.id) == "material"]
    placement = [g.score for g in graded if core.get(g.id, "material") != "material"]
    return Report(
        clear=_mean(clear),
        unclear=_mean(unclear),
        material=_mean(material),
        placement=_mean(placement),
        total=min(_mean(clear), _mean(unclear)),
        why=(sum(asked), len(asked)),
        twins=(sum(not is_same_story(i, answers[i.id], twins[i.id]) for i in pairs), len(pairs)),
        labels=labels,
        graded=tuple(graded),
    )
