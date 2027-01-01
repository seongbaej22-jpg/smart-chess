"""구조 하나의 수치를 Optuna(TPE)로 찾는다. 앞의 절반은 무작위로 뽑는다."""

from __future__ import annotations

from collections.abc import Callable, Collection

import optuna

from experiments.review_loop.structure import Structure


def tune(
    structure: Structure, score: Callable[[Structure], float], trials: int, names: Collection[str] | None = None, seed: int = 0
) -> Structure:
    """score가 가장 높은 수치. names를 주면 그 수치만 바꾼다. 처음 값보다 나은 것이 없으면 처음 값을 그대로 돌려준다."""
    space = {name: span for name, span in structure.space().items() if names is None or name in names}
    best = score(structure), structure

    def objective(trial: optuna.Trial) -> float:
        nonlocal best
        params: dict[str, float] = {}
        for name, (low, high, step) in space.items():
            if all(isinstance(x, int) for x in (low, high, step)):
                params[name] = trial.suggest_int(name, int(low), int(high), step=int(step))
            else:
                params[name] = round(trial.suggest_float(name, low, high, step=step), 3)
        candidate = Structure(parts=structure.parts, params={**structure.params, **params})
        value = score(candidate)
        if value > best[0]:
            best = value, candidate
        return value

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=max(1, trials // 2), multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials)
    return best[1]
