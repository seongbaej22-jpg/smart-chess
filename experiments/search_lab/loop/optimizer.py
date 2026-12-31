"""상위 뿌리의 수치를 Optuna(TPE)로 찾는다. dev만 쓴다.

python -m experiments.search_lab.loop.optimizer --root R6 --trials 200 --out reports/tuned_R6.json

68문항에서 총점만 좇으면 그 문항에 맞춘 값이 나온다. 가장 높은 값을 그대로 고르는 방식을 교차검증하자
점수가 절반 가까이 떨어졌다. 그래서 네 가지를 한다.
- 목표값은 깊이를 하나씩 얕고 깊게 바꾼 세 번의 평균이다. 엔진이 다른 수순을 내놓아도 버티는 값을 찾는다.
- 가장 높은 점수가 아니라, 수치마다의 영향을 더한 기대 점수가 가장 높은 시도를 고른다(능형 회귀).
- 고른 값에서 꺼도 점수가 떨어지지 않는 부품은 끈다.
- 문항을 넷으로 나눠 셋으로 고르고 나머지로 잰 점수를, 나누는 방법을 바꿔 가며 20번 평균해 함께 남긴다.
  무작위로 뽑은 앞쪽 시도만 쓰므로, 전체 점수를 보고 좁혀 간 뒤쪽 시도가 섞이지 않는다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import numpy.typing as npt
import optuna

from experiments.search_lab.harness.scorer import Metrics
from experiments.search_lab.loop.bench import LAB, V1, V2, RememberingEngine, Run, even_calls, run

Params = dict[str, Any]
FloatArray = npt.NDArray[np.float64]

# 이름 → (아래, 위, 간격). 셋 다 정수면 정수로 찾는다
_WALK: dict[str, tuple[float, float, float]] = {
    "depth": (10, 13, 1),
    "probe_depth": (6, 10, 1),
    "min_eval": (90, 150, 5),
    "max_quiet_ply": (3, 6, 1),
    "max_forced_ply": (6, 12, 1),
    "max_check_ply": (8, 14, 1),
    "quiet_run": (0, 2, 1),
}
_SCAN: dict[str, tuple[float, float, float]] = {
    "dynamic_gap": (40, 300, 10),
    "dirty_radius": (0, 2, 1),
    "min_delta": (0, 100, 5),
}
SPACE: dict[str, dict[str, tuple[float, float, float]]] = {
    "R1": {**_WALK, "min_anchor": (0.0, 1.0, 0.05)},
    "R2": {**_WALK, "top_k": (1, 4, 1), "min_delta": (0, 100, 5)},
    "R3": {**_WALK, **_SCAN, "min_anchor": (0.1, 1.0, 0.05)},
    "R4": {**_WALK, **_SCAN, "top_k": (1, 4, 1), "min_anchor": (0.0, 1.0, 0.05)},
    "R5": {**_WALK, **_SCAN, "min_anchor": (0.0, 1.0, 0.05)},
    "R6": {
        **_WALK,
        "top_k": (3, 8, 1),
        "min_delta": (0, 60, 5),
        "min_anchor": (0.2, 0.6, 0.05),
        "persist_weight": (0.5, 1.0, 0.1),
        "static_cf_weight": (0.0, 0.6, 0.1),
        "confirm_k": (0, 2, 1),
        "agree_step": (0, 2, 1),
        "max_votes": (2, 4, 1),
    },
    "R7": {
        **_WALK,
        "min_trust": (0.5, 0.85, 0.05),
        "persist_weight": (0.5, 1.0, 0.1),
        "max_calm_eval": (300, 600, 25),
        "agree_step": (0, 2, 1),
        "max_votes": (2, 4, 1),
    },
}

PI_SLOWDOWN = 4.0  # 라즈베리 파이 5가 이 컴퓨터보다 느릴 것으로 어림한 배수. 실제 기기에서 재지 않았다
FOLDS = 4


@dataclass(frozen=True)
class Profile:
    name: str
    python_ms: float
    sf_calls: float

    def allows(self, metrics: Metrics) -> bool:
        """호출 수로만 거른다. python 시간은 잴 때마다 달라져, 거르는 데 쓰면 같은 탐색이 다른 답을 낸다."""
        return metrics.avg_sf_calls <= self.sf_calls

    def in_time(self, metrics: Metrics) -> bool:
        return metrics.p95_python_ms <= self.python_ms


# 문항이 바뀌어도 예산을 넘지 않도록 rpi5의 호출 수는 2.0보다 조금 낮게 잡는다
PROFILES = (Profile("budget_rpi5", 25.0 / PI_SLOWDOWN, 1.9), Profile("budget_pc", 100.0, 5.0))
RIDGE = 30.0  # 수치 하나의 영향을 0 쪽으로 당기는 세기
OPTIONAL = ("static_cf_weight", "confirm_k")  # 켜면 비용이 더 드는 부품
# 첫 시도는 기본값에 사용자가 정한 1.2폰 경계를 넣은 것이고, R6는 2단계 진단에서 정한 값을 더한다
DESIGN: dict[str, Params] = {
    "R6": {"min_anchor": 0.35, "static_cf_weight": 0.3, "top_k": 8, "max_forced_ply": 6,
           "agree_step": 1, "max_votes": 3},
    # R6에서 찾은 값을 그대로 물려받는다
    "R7": {"depth": 13, "probe_depth": 10, "min_eval": 110, "max_quiet_ply": 3, "max_forced_ply": 6, "max_check_ply": 14,
           "min_trust": 0.74, "agree_step": 2, "max_votes": 3},
}


class Bench:
    """값 한 벌을 깊이 셋으로 재고, 이미 잰 값은 다시 재지 않는다."""

    def __init__(self, root: str, engine: RememberingEngine, edition: str = V1) -> None:
        self.root, self._engine, self._edition = root, engine, edition
        self._known: dict[str, tuple[Run, list[float]]] = {}

    def measure(self, params: Params) -> tuple[Run, list[float]]:
        """가운데 깊이의 결과와, 문항마다 세 깊이의 평균 점수."""
        key = json.dumps(params, sort_keys=True)
        if key not in self._known:
            depth = params["depth"]
            around = (depth, depth - 1, depth + 1)
            runs = [run(self.root, {**params, "depth": d}, self._engine, self._edition) for d in around]
            points = [fmean(s.points for s in same) for same in zip(*(r.scores for r in runs), strict=True)]
            middle = replace(runs[0].metrics, avg_sf_calls=even_calls(runs[0].scores))
            self._known[key] = (replace(runs[0], metrics=middle), points)
        return self._known[key]


def _start(root: str) -> Params:
    from experiments.search_lab.strategies.common import Knobs

    return {name: getattr(Knobs(), name) for name in SPACE[root]}


def _suggest(trial: optuna.Trial, root: str) -> Params:
    found: Params = {}
    for name, (low, high, step) in SPACE[root].items():
        if isinstance(step, int):
            found[name] = trial.suggest_int(name, int(low), int(high), step=step)
        else:
            found[name] = round(trial.suggest_float(name, low, high, step=step), 3)
    return found


@dataclass(frozen=True)
class Trial:
    params: Params
    points: list[float]  # 문항마다 세 깊이의 평균 점수
    middle: Run
    random: bool  # 앞선 점수를 보지 않고 뽑은 값인가


def search(bench: Bench, profile: Profile, trials: int, seed: int) -> list[Trial]:
    """앞의 6할은 무작위로, 나머지는 TPE로 찾는다. 예산을 넘긴 값은 벌점을 주고 결과에서 뺀다."""
    startup = trials * 6 // 10
    found: list[Trial] = []

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, bench.root)
        middle, points = bench.measure(params)
        if not profile.allows(middle.metrics):
            return sum(points) - 100 * max(1.0, middle.metrics.avg_sf_calls - profile.sf_calls)
        found.append(Trial(params, points, middle, 0 < trial.number < startup))
        return sum(points)

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup, multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({**_start(bench.root), "min_eval": 120, **DESIGN.get(bench.root, {})}, skip_if_exists=True)
    study.optimize(objective, n_trials=trials)
    return found


def expected(root: str, found: Sequence[Trial], totals: FloatArray) -> FloatArray:
    """수치 하나하나가 점수에 주는 영향을 더해 시도마다 기대 점수를 다시 매긴다(능형 회귀).

    우연히 잘 맞은 조합은 기대 점수가 낮고, 좋은 값들이 모인 조합은 높다.
    """
    space = SPACE[root]
    spots = np.array([[(t.params[n] - low) / (high - low) for n, (low, high, _) in space.items()] for t in found])
    parts = np.concatenate([spots, (spots - spots.mean(axis=0)) ** 2, (spots < 0.001).astype(float)], axis=1)
    parts = (parts - parts.mean(axis=0)) / (parts.std(axis=0) + 1e-9)
    pull = RIDGE * np.eye(parts.shape[1])
    effect = np.linalg.solve(parts.T @ parts + pull, parts.T @ (totals - totals.mean()))
    result: FloatArray = totals.mean() + parts @ effect
    return result


def trim(bench: Bench, chosen: Trial) -> Trial:
    """없어도 점수가 떨어지지 않는 부품은 끈다. 점수가 같으면 덜 계산하는 쪽이 낫다."""
    for name in OPTIONAL:
        if chosen.params.get(name):
            params = {**chosen.params, name: 0}
            middle, points = bench.measure(params)
            if sum(points) >= sum(chosen.points):
                chosen = Trial(params, points, middle, chosen.random)
    return chosen


def cross_validate(root: str, found: Sequence[Trial], splits: int = 20) -> tuple[float, float]:
    """문항을 나누는 방법을 바꿔 가며, 고를 때 보지 않은 문항으로 잰 총점의 평균과 표준편차."""
    blind = [t for t in found if t.random]
    points = np.array([t.points for t in blind])
    kinds = np.array([s.category.value for s in blind[0].middle.scores])
    totals = []
    for seed in range(splits):
        picker, fold = np.random.default_rng(seed), np.zeros(len(kinds), int)
        for kind in sorted(set(kinds)):
            at = np.flatnonzero(kinds == kind)
            fold[picker.permutation(at)] = np.arange(len(at)) % FOLDS
        total = 0.0
        for held in range(FOLDS):
            chosen = int(np.argmax(expected(root, blind, points[:, fold != held].sum(axis=1))))
            total += float(points[chosen, fold == held].sum())
        totals.append(total)
    return float(np.mean(totals)), float(np.std(totals))


def tune(root: str, trials: int, seed: int = 0, edition: str = V1) -> dict[str, Any]:
    report: dict[str, Any] = {"root": root, "trials": trials, "seed": seed, "judge": edition, "profiles": {}}
    with RememberingEngine() as engine:
        bench = Bench(root, engine, edition)
        start, start_points = bench.measure(_start(root))
        report["default"] = {"params": start.params, "score_three_depths": round(sum(start_points), 1)}
        # 한 예산에서 찾은 값이 다른 예산에도 맞으면 함께 겨룬다
        pool: dict[str, Trial] = {}
        for profile in PROFILES:
            for one in search(bench, profile, trials, seed):
                pool.setdefault(json.dumps(one.params, sort_keys=True), one)
            engine.save()
        allowed = {p.name: [t for t in pool.values() if p.allows(t.middle.metrics)] for p in PROFILES}
        levels = {name: expected(root, f, np.array([sum(t.points) for t in f])) for name, f in allowed.items()}
        finalists = [trim(bench, allowed[name][int(np.argmax(level))]) for name, level in levels.items()]
        for profile in PROFILES:
            found = allowed[profile.name]
            chosen = max((t for t in finalists if profile.allows(t.middle.metrics)), key=lambda t: sum(t.points))
            blind, spread = cross_validate(root, found)
            report["profiles"][profile.name] = {
                "params": chosen.params,
                "score_three_depths": round(sum(chosen.points), 1),
                "score_cross_validated": round(blind, 1),
                "cross_validated_sd": round(spread, 1),
                "best_trial": round(max(sum(t.points) for t in found), 1),
                "allowed_trials": len(found),
                "random_trials": sum(t.random for t in found),
                "python_in_time": profile.in_time(chosen.middle.metrics),
                "run": chosen.middle.dump(),
            }
        report["pareto"] = _front(
            [(sum(t.points), t.middle.metrics.avg_sf_calls, t.middle.metrics.p95_python_ms) for t in pool.values()]
        )
    return report


def _front(points: Sequence[tuple[float, float, float]]) -> list[dict[str, float]]:
    """점수는 높고 SF 호출은 적은 쪽으로, 다른 값에 밀리지 않는 것만."""
    kept: list[dict[str, float]] = []
    best = float("-inf")
    for total, calls, ms in sorted(set(points), key=lambda p: (p[1], -p[0])):
        if total > best:
            best = total
            kept.append({"score": round(total, 1), "avg_sf_calls": round(calls, 2), "p95_python_ms": round(ms, 1)})
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description="수치 최적화 (dev 전용)")
    parser.add_argument("--root", required=True, choices=sorted(SPACE))
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--judge", choices=(V1, V2), default=V1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    report = tune(args.root, args.trials, args.seed, args.judge)
    out = args.out if args.out.is_absolute() else LAB / args.out
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, found in report["profiles"].items():
        m = found["run"]["metrics"]
        print(
            f"{args.root} {name}: 총점 {m['total_score']}, 세 깊이 평균 {found['score_three_depths']}, "
            f"교차검증 {found['score_cross_validated']}±{found['cross_validated_sd']}, SF {m['avg_sf_calls']}, "
            f"python p95 {m['p95_python_ms']}ms\n  {json.dumps(found['params'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
