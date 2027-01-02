"""조건을 하나씩 바꿔 다시 재서, 핵심 원인이 정말 있는지와 그 원인을 값지게 하는 조건을 찾는다.

1. 원인 후보마다 바꾼 판을 여러 개 재고, 유리한 쪽의 우세가 얼마나 줄었는지(effect)의 가운데 값을 쓴다.
2. 잘 놓인 기물은 양쪽에 다 있다. 유리한 쪽의 기물과 폰은 그 판의 보통 기물보다 더 해 주는 만큼(excess)만 센다.
3. 원인 X와 Y를 따로, 그리고 함께 바꿔 본다. Y를 바꾼 판에서 X의 값이 크게 줄면, Y는 X를 값지게 하는 조건이다.
4. 우세의 상당한 몫이 여러 방법에서 한결같이 사라지고, 그것을 없앤 뒤에도 남는 다른 원인보다 뚜렷이 크면 핵심 원인이다.

몫(share)은 cp가 아니라 이길 가망으로 잰다. 이미 크게 이긴 판에서 5폰이 4폰이 되는 것은 거의 아무 차이도 아니다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from statistics import median

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import Edit, Feature, features, is_fair
from evals_cause.engine import Engine

SCREEN_NODES, CONFIRM_NODES, LINK_NODES = 60_000, 200_000, 300_000
MIN_LEAD_CP = 70  # 이보다 덜 기운 판은 누가 유리한지부터 애매하다
CORE_SHARE = 0.4  # 우세의 이만큼이 사라져야 핵심 원인이다
STEADY_SHARE = 0.2  # 바꾼 방법의 4분의 3 이상에서 이만큼은 사라져야 한다
CORE_CP = 50
SMALL_CP = 20  # 작은 이점 하나로 치는 크기
LINK_SHARE = 1 / 3  # 한 원인의 값이 이만큼은 다른 원인에 기대야 짝이다
RIVAL = 0.67  # 핵심 원인을 없앤 뒤에도 이보다 큰 원인이 남으면 하나로 정리할 수 없다
CONFIRMED, PARTNERS, CHECKED = 6, 6, 4
AGAIN_NODES = 100_000  # 다른 엔진으로 되짚을 때. 먼저 잰 결과에서 큰 것만 보므로 조금 덜 센다
LIMIT_CP = 1500  # 이보다 크게 이긴 판은 모두 같게 본다. 메이트 점수가 다른 값을 덮지 않게 한다


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Cause(Record):
    id: str
    kind: str
    side: str
    squares: tuple[str, ...]
    file: str | None = None
    effects: tuple[int, ...]  # 바꾼 방법마다 줄어든 우세(cp)
    edits: tuple[str, ...]
    effect: int  # 가운데 값
    excess: int  # effect에서 그 판의 보통 기물이 해 주는 만큼을 뺀 값
    share: float  # 이길 가망으로 본 우세 가운데 excess가 차지하는 몫
    steady: float  # 몫이 STEADY_SHARE를 넘은 방법의 비율

    @property
    def is_big(self) -> bool:
        # 캐슬링 권리만 돌려주는 방법은 다른 것을 건드리지 않으므로 하나로도 믿는다
        tested = len(self.effects) >= 2 or self.kind == "king"
        return tested and self.share >= CORE_SHARE and self.excess >= CORE_CP and self.steady >= 0.75


class Link(Record):
    """두 원인이 서로 얽힌 정도. 둘 가운데 하나만 바꿔도 함께 사라지는 값을 overlap이라 한다."""

    a: str
    b: str
    effect_a: int
    effect_b: int
    overlap: int  # effect_a + effect_b - 둘 다 바꿨을 때 줄어든 우세
    overlaps: tuple[int, ...]  # 방법마다 잰 값
    without_a: str  # a만 바꾼 판. b는 그대로인데 b를 값지게 하던 것이 없다
    without_b: str

    @property
    def tie(self) -> float:
        """더 작은 쪽의 값 가운데 다른 쪽에 기대는 몫."""
        return self.overlap / min(self.effect_a, self.effect_b)

    @property
    def is_clear(self) -> bool:
        floor = LINK_SHARE / 2 * min(self.effect_a, self.effect_b)
        return self.tie >= LINK_SHARE and min(self.overlaps) >= floor

    def other(self, cause: str) -> str:
        return self.b if cause == self.a else self.a

    def leans(self, cause: str) -> bool:
        """cause의 값이 LINK_SHARE 넘게 다른 쪽에 기대는가. 그렇다면 다른 쪽이 cause를 값지게 하는 조건이다."""
        return self.overlap >= LINK_SHARE * (self.effect_a if cause == self.a else self.effect_b)


class Verdict(StrEnum):
    CORE = "core"  # 핵심 원인이 뚜렷하다
    PILE = "pile"  # 작은 이점 여러 개가 쌓였다
    UNKNOWN = "unknown"  # 무엇을 바꿔도 뚜렷하지 않다


class Measured(Record):
    fen: str
    leader: str
    lead_cp: int
    causes: tuple[Cause, ...]  # 효과가 큰 순서
    links: tuple[Link, ...]  # 가장 큰 원인과 다시 재어 본 것. 뚜렷하지 않은 것도 들어 있다
    engine: str

    @property
    def core(self) -> Cause | None:
        """한 문장으로 말할 수 있는 원인. 이것을 없애도 비슷하게 큰 원인이 남으면 하나로 정리할 수 없다."""
        if not self.causes or not self.causes[0].is_big:
            return None
        top = self.causes[0]
        shared = {link.other(top.id): link.overlap for link in self.links}
        left = [c.excess - max(0, shared.get(c.id, 0)) for c in self.causes[1:]]
        return top if all(rest <= RIVAL * top.excess for rest in left) else None

    @property
    def ties(self) -> tuple[Link, ...]:
        """뚜렷이 얽힌 짝. 많이 얽힌 순서."""
        return tuple(sorted((k for k in self.links if k.is_clear), key=lambda k: -k.overlap))

    @property
    def verdict(self) -> Verdict:
        if self.core is not None:
            return Verdict.CORE
        small = [c for c in self.causes if c.excess >= SMALL_CP]
        gone = sum(c.share for c in small)
        return Verdict.PILE if len(small) >= 3 and gone >= CORE_SHARE else Verdict.UNKNOWN


def winning(cp: float) -> float:
    """유리한 쪽이 볼 때의 기대 점수에서 절반을 뺀 값. 0이면 비긴 판, 0.5면 이긴 판이다."""
    return 1 / (1 + math.exp(-0.00368208 * cp)) - 0.5


def share_of(lead: int, effect: float) -> float:
    return (winning(lead) - winning(lead - effect)) / winning(lead)


def measure(engine: Engine, fen: str) -> Measured | None:
    """덜 기운 판이면 None."""
    board = chess.Board(fen)
    base = engine.white_cp(board, CONFIRM_NODES)
    leader = base > 0
    if abs(base) < MIN_LEAD_CP:
        return None
    probe = _Probe(engine, board, leader)
    found = features(board, leader)
    usual = _usual({f.id: probe.effects(f, SCREEN_NODES) for f in found}, found, leader)
    rough = [(probe.cause(f, SCREEN_NODES, usual), f) for f in found]
    rough.sort(key=lambda r: (-r[0].excess, r[0].id))
    sure = [(probe.cause(f, CONFIRM_NODES, usual), f) for _, f in rough[:CONFIRMED]]
    sure.sort(key=lambda r: (-r[0].excess, r[0].id))
    ranked = [*sure, *rough[CONFIRMED:]]
    links = probe.links(*sure[0], ranked[1:]) if sure and sure[0][0].excess >= CORE_CP else []
    return Measured(
        fen=fen,
        leader="white" if leader else "black",
        lead_cp=abs(base),
        causes=tuple(c for c, _ in ranked if c.excess >= SMALL_CP),
        links=tuple(links),
        engine=engine.name,
    )


def again(engine: Engine, first: Measured) -> Measured | None:
    """다른 엔진으로 되짚는다. 먼저 찾은 큰 원인과 그 짝만 다시 재므로 처음부터 재는 것보다 훨씬 빠르다."""
    board, leader = chess.Board(first.fen), first.leader == "white"
    probe = _Probe(engine, board, leader)
    lead = probe.lead(board, AGAIN_NODES)
    if lead < MIN_LEAD_CP:
        return None
    usual = {c.id: c.effect - c.excess for c in first.causes}
    found = {f.id: f for f in features(board, leader) if f.id in usual}
    rows = [(probe.cause(found[c.id], AGAIN_NODES, usual), found[c.id]) for c in first.causes[:CONFIRMED]]
    rows.sort(key=lambda r: (-r[0].excess, r[0].id))
    links = probe.links(*rows[0], rows[1:], nodes=AGAIN_NODES) if rows and rows[0][0].excess >= CORE_CP else []
    return Measured(
        fen=first.fen,
        leader=first.leader,
        lead_cp=lead,
        causes=tuple(c for c, _ in rows if c.excess >= SMALL_CP),
        links=tuple(links),
        engine=engine.name,
    )


def _usual(effects: dict[str, list[int]], found: Sequence[Feature], leader: chess.Color) -> dict[str, int]:
    """기물이나 폰 하나가 지금 자리에서 자기편에 보통 얼마나 보태는지. 양쪽을 함께 센다."""
    typical = {}
    for kind in ("piece", "pawn"):
        worth = [median(effects[f.id]) * (1 if f.side == leader else -1) for f in found if f.kind == kind]
        typical[kind] = max(0, round(median(worth))) if worth else 0
    return {f.id: typical.get(f.kind, 0) if f.side == leader else 0 for f in found}


class _Probe:
    def __init__(self, engine: Engine, board: chess.Board, leader: chess.Color) -> None:
        self._engine, self._board, self._leader = engine, board, leader

    def lead(self, board: chess.Board, nodes: int) -> int:
        cp = max(-LIMIT_CP, min(LIMIT_CP, self._engine.white_cp(board, nodes)))
        return cp if self._leader else -cp

    def effects(self, feature: Feature, nodes: int) -> list[int]:
        lead = self.lead(self._board, nodes)
        return [lead - self.lead(edit.apply(self._board), nodes) for edit in feature.edits]

    def cause(self, feature: Feature, nodes: int, usual: dict[str, int]) -> Cause:
        lead, effects = self.lead(self._board, nodes), self.effects(feature, nodes)
        shares = [share_of(lead, e - usual[feature.id]) for e in effects] if lead > 0 else [0.0]
        return Cause(
            id=feature.id,
            kind=feature.kind,
            side="white" if feature.side else "black",
            squares=tuple(map(chess.square_name, feature.squares)),
            file=chess.FILE_NAMES[feature.file] if feature.file is not None else None,
            effects=tuple(effects),
            edits=tuple(edit.label for edit in feature.edits),
            effect=round(median(effects)),
            excess=round(median(effects)) - usual[feature.id],
            share=round(median(shares), 3),
            steady=sum(s >= STEADY_SHARE for s in shares) / len(shares),
        )

    def links(
        self,
        cause: Cause,
        feature: Feature,
        others: Sequence[tuple[Cause, Feature]],
        nodes: int = LINK_NODES,
    ) -> list[Link]:
        """가장 큰 원인과 다른 원인들이 얽힌 정도. 싸게 훑은 뒤, 얽혔거나 맞수가 될 만큼 큰 것만 다시 잰다."""
        mine, rough = _typical(cause, feature), []
        for other, partner in others[:PARTNERS]:
            link = self._link(cause, mine, other, partner, SCREEN_NODES)
            if link is not None:
                rival = other.excess > RIVAL * cause.excess
                rough.append((not rival, -link.tie, other, partner))
        rough.sort(key=lambda r: (r[0], r[1], r[2].id))
        near = [
            r for i, r in enumerate(rough) if not r[0] or (i < CHECKED and -r[1] >= LINK_SHARE / 2)
        ]
        sure = [self._link(cause, mine, o, p, nodes) for _, _, o, p in near]
        return [link for link in sure if link is not None]

    def _link(
        self, cause: Cause, mine: Sequence[Edit], other: Cause, partner: Feature, nodes: int
    ) -> Link | None:
        """하나씩, 그리고 둘 다 바꾼 판을 견준다. 같은 칸을 건드리는 두 방법은 이어 쓸 수 없다."""
        lead = self.lead(self._board, nodes)
        rows, twins = [], None
        for there in _typical(other, partner):
            without_b = there.apply(self._board)
            effect_b = lead - self.lead(without_b, nodes)
            for here in mine:
                if here.touched & there.touched:
                    continue
                both, without_a = here.apply(without_b), here.apply(self._board)
                if not is_fair(without_b, both, (s for s, piece in here.put if piece)):
                    continue
                effect_a = lead - self.lead(without_a, nodes)
                rows.append((effect_a, effect_b, effect_a + effect_b - (lead - self.lead(both, nodes))))
                twins = twins or (without_a.fen(), without_b.fen())
        if len(rows) < 2 or twins is None:
            return None
        effect_a, effect_b, overlap = (round(median(column)) for column in zip(*rows, strict=True))
        if min(effect_a, effect_b) < CORE_CP / 2:
            return None
        return Link(
            a=cause.id,
            b=other.id,
            effect_a=effect_a,
            effect_b=effect_b,
            overlap=overlap,
            overlaps=tuple(row[2] for row in rows),
            without_a=twins[0],
            without_b=twins[1],
        )


def _typical(cause: Cause, feature: Feature) -> list[Edit]:
    """효과가 가운데 값에 가장 가까운 두 방법."""
    order = sorted(range(len(feature.edits)), key=lambda i: (abs(cause.effects[i] - cause.effect), i))
    return [feature.edits[i] for i in order[:2]]
