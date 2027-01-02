"""외부 기준: 사람에게 댄 까닭이 정말 그 판의 까닭인가.

1. 담은 몫(cover): 댄 까닭을 모두 함께 평범하게 바꾸면 우세의 몇 %가 사라지나
2. 우연의 몫(luck): 같은 수의 아무 까닭이나 바꿨을 때 사라지는 몫. 이보다 커야 설명이다
3. 닿을 수 있는 몫(best): 채점기가 찾은 가장 좋은 셋이 담는 몫. 원래 셋으로 정리할 수 없는 판도 있다
4. 헛까닭(idle): 바꿔도, 다른 까닭과 함께 바꿔도 우세가 거의 그대로인 까닭의 비율
5. 맞히기(guess): 설명을 믿은 독자가 "댄 것과 대지 않은 것 중 무엇을 바꾸면 더 크게 달라지나"를 맞히는 비율. 찍으면 0.5
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from statistics import mean, median

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import Feature
from evals_cause.engine import Engine
from evals_cause.measure import _usual, share_of
from evals_cause.worth.changes import MOST, WHOLE, Reason, changeable, joined

NODES, LIMIT_CP = 60_000, 1500
TEMPO_CP = 130  # 한 수를 더 주면 어느 판에서나 이만큼은 달라진다(뚜렷한 판 59개의 가운데 값). 이보다 큰 만큼만 센다
IDLE = 0.1  # 우세의 이만큼도 못 바꾸면 헛까닭
DRAWS, TURNS = 12, 3
ENOUGH, SURE = 0.7, 0.75


class Outer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cover: float
    luck: float
    best: float
    idle: float
    guess: float
    unknown: int  # 판에 없거나 바꿔 볼 수 없는 까닭. 담은 몫에 보태지 않는다
    alone: dict[str, float]  # 까닭마다 혼자 바꿨을 때 사라지는 몫

    @property
    def score(self) -> float:
        """우연보다 더 담은 몫, 헛까닭이 아닌 비율, 맞히기 가운데 가장 낮은 것. 까닭이 없으면 0."""
        if not self.alone:
            return 0.0
        net = (self.cover - self.luck) / (1 - self.luck) if self.luck < 1 else 0.0
        return round(100 * max(0.0, min(net, 1 - self.idle, 2 * self.guess - 1)), 1)

    @property
    def passes(self) -> bool:
        """맞는 설명으로 칠 수 있는가: 우세의 70% 넘게 담고, 헛까닭이 없고, 댄 것이 대지 않은 것보다 뚜렷이 크다."""
        return bool(self.alone) and self.cover >= ENOUGH and self.idle == 0 and self.guess >= SURE


class Judge:
    """한 판의 모든 것을 한 번씩 바꿔 재 두고, 그 판의 설명을 여럿 채점한다."""

    def __init__(self, engine: Engine, fen: str, nodes: int = NODES) -> None:
        self.board, self._engine, self._nodes = chess.Board(fen), engine, nodes
        first = engine.white_cp(self.board, nodes * 4)
        self.leader = first > 0
        self.lead = self._worth(self.board)
        reply = None if self.board.turn == self.leader else next(iter(engine.best_line(self.board, nodes * 2)), None)
        self.things = changeable(self.board, self.leader, reply)
        self.drops = {k: [self.lead - self._worth(e.apply(self.board)) for e in f.edits] for k, f in self.things.items()}
        plain = {f.id: f for k, f in self.things.items() if k not in WHOLE}
        usual = _usual({i: self.drops[i] for i in plain if i in self.drops}, [f for i, f in plain.items() if i in self.drops], self.leader)
        # 혼자서 바꾼 값보다 많이 빼지 않는다. 그러지 않으면 작은 까닭을 붙였다고 맞는 까닭의 몫까지 깎인다
        self._usual = {
            k: max(0.0, min(TEMPO_CP if k == "time" else usual.get(k, 0), median(d))) for k, d in self.drops.items()
        }
        self.alone = {k: self._share(median(d) - self._usual[k]) for k, d in self.drops.items()}
        self.ranked = sorted(self.alone, key=lambda k: (-self.alone[k], k))
        self._joint: dict[frozenset[str], float] = {}

    def _worth(self, board: chess.Board) -> int:
        cp = max(-LIMIT_CP, min(LIMIT_CP, self._engine.white_cp(board, self._nodes)))
        return cp if self.leader else -cp

    def _share(self, drop: float) -> float:
        return round(max(0.0, min(1.0, share_of(self.lead, drop))), 3) if self.lead > 0 else 0.0

    def gone(self, names: Sequence[str]) -> float:
        """여럿을 함께 바꿨을 때 사라지는 몫. 잘 놓인 기물이 늘 하는 만큼은 뺀다."""
        key = frozenset(names)
        if not key:
            return 0.0
        if len(key) == 1:
            return self.alone[next(iter(key))]
        if key not in self._joint:
            parts: list[Feature] = [self.things[n] for n in sorted(key)]
            views = {v.fen(): v for t in range(TURNS) if (v := joined(self.board, parts, t)) is not None}
            drops = [self.lead - self._worth(v) for v in views.values()]
            usual = sum(self._usual[n] for n in key)
            self._joint[key] = self._share(median(drops) - usual) if drops else max(self.alone[n] for n in key)
        return self._joint[key]

    def best(self) -> tuple[str, ...]:
        """큰 것부터 하나씩 보태며 가장 많이 담는 셋을 찾는다."""
        chosen: tuple[str, ...] = tuple(self.ranked[:1])
        while 0 < len(chosen) < MOST:
            more = [(*chosen, n) for n in self.ranked[:8] if n not in chosen]
            if not more or self.gone(chosen) >= 0.98:
                break
            top = max(more, key=self.gone)
            if self.gone(top) <= self.gone(chosen) + 0.02:
                break
            chosen = top
        return chosen

    def grade(self, reasons: Sequence[Reason]) -> Outer:
        told = list(dict.fromkeys(r.parts for r in reasons[:MOST]))
        known = [k for r in told if (k := tuple(n for n in r if n in self.things))]
        named = list(dict.fromkeys(n for k in known for n in k))
        cover = self.gone(named)
        rest = [n for n in self.things if n not in named]
        rng = random.Random(self.board.fen())
        size = min(max(1, len(named)), len(rest))
        draws = [self.gone(rng.sample(sorted(rest), size)) for _ in range(DRAWS)] if rest else [0.0]
        each = {k: self.gone(k) for k in known}
        helps = [max(each[k], cover - self.gone([n for n in named if n not in k])) for k in known]
        pairs = [
            0.5 if each[a] == self.alone[b] else float(each[a] > self.alone[b]) for a in known for b in rest
        ]
        return Outer(
            cover=cover,
            luck=round(mean(draws), 3),
            best=max(cover, self.gone(self.best())),
            idle=round(mean(h < IDLE for h in helps), 3) if helps else 0.0,
            guess=round(mean(pairs), 3) if pairs else 0.5,
            unknown=len(told) - len(known),
            alone={"+".join(k): v for k, v in each.items()},
        )
