"""열린 줄의 값이 어떤 조건에서 커지는지 배우고, 배울 때 쓰지 않은 대국에서 맞는지 본다.

    python -m experiments.cause_combos.learn --values values.jsonl --out combos.json

세 가지를 견준다. 늘 평균값이라고 답하기, 조건을 하나씩 더하기, 두 조건의 조합까지 더하기.
조합은 대국 단위로 나눈 교차 검증에서 실제로 오차를 줄일 때만 하나씩 받아들인다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean, median

import numpy as np
from numpy.typing import NDArray

from experiments.cause_combos.conditions import FILE
from experiments.cause_combos.values import Value, load

Floats = NDArray[np.float64]
Terms = tuple[tuple[str, ...], ...]  # 조건 하나 또는 두 조건의 조합
RIDGE = 10.0
FOLDS, MAX_PAIRS, MIN_ROWS = 5, 8, 15
CLIP_CP = 300  # 드문 전술이 평균을 끌고 가지 않게 한다
TEST_SHARE = 0.3


class Model:
    """평균에 조건마다의 몫을 더한다. 드문 조건의 몫은 0 쪽으로 당긴다."""

    def __init__(self, terms: Terms) -> None:
        self.terms, self.base = terms, 0.0
        self.weights: Floats = np.zeros(len(terms))
        self._means: Floats = np.zeros(len(terms))

    def fit(self, rows: Sequence[dict[str, bool]], worth: Sequence[float]) -> Model:
        table, target = self._table(rows), np.asarray(worth, dtype=np.float64)
        self._means, self.base = table.mean(axis=0), float(target.mean())
        centred = table - self._means
        gram = centred.T @ centred + RIDGE * np.eye(len(self.terms))
        self.weights = np.linalg.solve(gram, centred.T @ (target - self.base))
        return self

    def predict(self, rows: Sequence[dict[str, bool]]) -> Floats:
        guess: Floats = self.base + (self._table(rows) - self._means) @ self.weights
        return guess

    def _table(self, rows: Sequence[dict[str, bool]]) -> Floats:
        return np.array([[all(row[name] for name in term) for term in self.terms] for row in rows], dtype=np.float64)


def split(rows: Sequence[Value], group: Callable[[Value], str], share: float, seed: int) -> tuple[list[Value], list[Value]]:
    """같은 묶음(대국이나 오프닝)이 양쪽에 나뉘지 않게 둘로 가른다."""
    names = sorted({group(row) for row in rows})
    Random(seed).shuffle(names)
    held = set(names[: round(share * len(names))])
    return [r for r in rows if group(r) not in held], [r for r in rows if group(r) in held]


def clipped(row: Value) -> float:
    return max(-CLIP_CP, min(CLIP_CP, row.value))


def error(model: Model, rows: Sequence[Value]) -> float:
    guess = model.predict([r.conditions for r in rows])
    return float(np.mean([(g - clipped(r)) ** 2 for g, r in zip(guess, rows, strict=True)]))


def fitted(terms: Terms, rows: Sequence[Value]) -> Model:
    return Model(terms).fit([r.conditions for r in rows], [clipped(r) for r in rows])


def cross_error(terms: Terms, rows: Sequence[Value]) -> float:
    names = sorted({r.game for r in rows})
    Random(0).shuffle(names)
    fold = {name: i % FOLDS for i, name in enumerate(names)}
    parts = []
    for k in range(FOLDS):
        model = fitted(terms, [r for r in rows if fold[r.game] != k])
        kept = [r for r in rows if fold[r.game] == k]
        parts.append(error(model, kept) * len(kept))
    return sum(parts) / len(rows)


def singles(rows: Sequence[Value]) -> Terms:
    names = sorted(rows[0].conditions)
    return tuple((n,) for n in names if MIN_ROWS <= sum(r.conditions[n] for r in rows) <= len(rows) - MIN_ROWS)


def grow(rows: Sequence[Value]) -> Terms:
    """교차 검증 오차를 가장 많이 줄이는 조합을 하나씩 더한다. 1%도 못 줄이면 멈춘다."""
    terms = singles(rows)
    pairs = [
        (a, b) for (a,), (b,) in combinations(terms, 2)
        if sum(r.conditions[a] and r.conditions[b] for r in rows) >= MIN_ROWS
    ]  # fmt: skip
    best = cross_error(terms, rows)
    for _ in range(MAX_PAIRS):
        scored = [(cross_error((*terms, pair), rows), pair) for pair in pairs if pair not in terms]
        if not scored or min(scored)[0] > 0.99 * best:
            break
        best, pair = min(scored)
        terms = (*terms, pair)
    return terms


def explained(model: Model, plain: Model, rows: Sequence[Value]) -> float:
    """평균값만 답할 때의 오차 가운데 줄인 비율. 0이면 배운 것이 없고 1이면 완벽하다."""
    return 1 - error(model, rows) / error(plain, rows)


def ceiling(rows: Sequence[Value]) -> float:
    """측정 자체가 얼마나 믿을 만한가. 닫는 방법을 반씩 나눠 따로 잰 두 값의 상관이다."""
    halves = [(median(r.worth[::2]), median(r.worth[1::2])) for r in rows if len(r.worth) >= 2]
    clip = np.clip(np.array(halves), -CLIP_CP, CLIP_CP)
    half = float(np.corrcoef(clip[:, 0], clip[:, 1])[0, 1])
    return 2 * half / (1 + half)


def spread(numbers: dict[str, list[float]], seed: int = 0) -> tuple[float, float, float]:
    """평균과 95% 범위. 같은 대국의 국면은 닮았으므로 대국 단위로 다시 뽑는다."""
    random, games = Random(seed), sorted(numbers)
    flat = [x for game in games for x in numbers[game]]
    draws = sorted(mean([x for g in random.choices(games, k=len(games)) for x in numbers[g]]) for _ in range(1000))
    return mean(flat), draws[25], draws[974]


def by_game(rows: Sequence[Value], number: Callable[[Value], float]) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    for row in rows:
        groups.setdefault(row.game, []).append(max(-CLIP_CP, min(CLIP_CP, number(row))))
    return groups


def castling_check(model: Model, rows: Sequence[Value]) -> dict[str, object]:
    """배운 표가 말하는 '캐슬링을 못 할 때 커지는 값'과, 같은 판에서 권리만 바꿔 실제로 잰 값을 견준다."""
    result: dict[str, object] = {}
    swaps = [r for r in rows if r.swap is not None]
    for name, kept in (
        ("킹이 그 줄에 있음", [r for r in swaps if r.conditions["king_on_file"]]),
        ("킹이 다른 줄에 있음", [r for r in swaps if not r.conditions["king_on_file"]]),
    ):
        if len(kept) < 5:
            continue
        able = [r.conditions | {"king_can_castle": True, "king_stuck_in_centre": False} for r in kept]
        stuck = [r.conditions | {"king_can_castle": False, "king_stuck_in_centre": True} for r in kept]
        guess = model.predict(stuck) - model.predict(able)
        real = [max(-CLIP_CP, min(CLIP_CP, r.swap.gain)) for r in kept if r.swap is not None]
        average, low, high = spread(by_game(kept, lambda r: r.swap.gain if r.swap is not None else 0.0))
        result[name] = {
            "판": len(kept),
            "실제로 잰 값": [round(average), round(low), round(high)],
            "커진 판의 비율": round(mean(x > 0 for x in real), 2),
            "배운 표의 값": round(float(guess.mean())),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = load(args.values)
    result: dict[str, object] = {"국면": len(rows), "대국": len({r.game for r in rows}), "측정의 한계": round(ceiling(rows), 2)}
    for name, group in (("처음 보는 대국", lambda r: r.game), ("처음 보는 오프닝", lambda r: r.game.split("/")[0])):
        gains: dict[str, list[float]] = {"조건 하나씩": [], "조합까지": []}
        for seed in range(5):
            train, test = split(rows, group, TEST_SHARE, seed)
            plain, alone, combos = Model(()).fit([r.conditions for r in train], [clipped(r) for r in train]), singles(train), grow(train)
            gains["조건 하나씩"].append(explained(fitted(alone, train), plain, test))
            gains["조합까지"].append(explained(fitted(combos, train), plain, test))
        result[name] = {k: [round(mean(v), 3), round(min(v), 3), round(max(v), 3)] for k, v in gains.items()}
    train, test = split(rows, lambda r: r.game, TEST_SHARE, 0)
    model = fitted(grow(train), train)
    result["캐슬링 조합"] = castling_check(model, test)
    result["표"] = {
        "factor": FILE,
        "average_cp": round(model.base),
        "terms": [
            {"conditions": list(term), "cp": round(float(weight)), "rows": sum(all(r.conditions[c] for c in term) for r in train)}
            for term, weight in sorted(zip(model.terms, model.weights, strict=True), key=lambda t: -abs(t[1]))
        ],
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
