"""기존 DualGantryOptimizer(고속)의 결과를 공통 로그로 바꾼다. 토너먼트의 출발점(A0)이다.

실행(저장소 폴더에서):
    python -m experiments.arch_search.baseline
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from experiments.arch_search.verify_physics import benchmark_position

from app.hardware.motion_optimizer import DualGantryOptimizer
from app.hardware.physics_profile import CoreXYPhysicsConfig, Motion

LOGS = Path(__file__).resolve().parent / "logs"


@cache
def _planner() -> DualGantryOptimizer:
    fast = {"v_carry": 440.0, "a_carry": 2400.0, "t_servo": 0.10}  # benchmark_motion의 고속
    return DualGantryOptimizer(CoreXYPhysicsConfig(**fast))


def segments(motions: Sequence[Motion]) -> list[list[Any]]:
    """가속, 등속, 감속을 각각 한 조각으로 나눈다."""
    out: list[list[Any]] = []
    for motion in motions:
        profile = motion.profile
        if profile is None or profile.distance == 0:
            continue
        (x, y), (ex, ey) = motion.origin, motion.end
        ux, uy = (ex - x) / profile.distance, (ey - y) / profile.distance
        t, travelled = motion.start_s, 0.0
        peak, a = profile.peak_velocity, profile.accel
        for dt, v0, accel in (
            (profile.ramp_time, 0.0, a), (profile.cruise_time, peak, 0.0),
            (profile.ramp_time, peak, -a),
        ):
            if dt <= 0:
                continue
            row = (t, dt, x + ux * travelled, y + uy * travelled, ux, uy, v0, accel)
            out.append(["L", *(round(v, 9) for v in row)])
            t += dt
            travelled += v0 * dt + accel * dt * dt / 2
        assert math.isclose(travelled, profile.distance, abs_tol=1e-6)
    return out


def run(seed: int) -> str:
    _, start = benchmark_position(seed)
    plan = _planner().optimize(start)
    carries = []
    for head, motions in enumerate(plan.timelines):
        lifts = [m for m in motions if m.kind == "lift"]
        lowers = [m for m in motions if m.kind == "lower"]
        for lift, lower in zip(lifts, lowers, strict=True):
            assert lift.transfer is not None
            carries.append({
                "actuator": head, "slot": 0, "piece": lift.transfer.piece,
                "src": lift.transfer.src, "dst": lift.transfer.dst,
                "lift": [round(lift.start_s, 9), round(lift.end_s, 9)],
                "lower": [round(lower.start_s, 9), round(lower.end_s, 9)],
            })
    log = {
        "candidate": "A0", "seed": seed, "initial": start,
        "actuators": [
            {"start": list(at), "segments": segments(motions)}
            for at, motions in zip(plan.starts, plan.timelines, strict=True)
        ],
        "carries": carries, "coils": [],
    }
    return json.dumps(log, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    LOGS.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool, gzip.open(LOGS / "A0.jsonl.gz", "wt") as out:
        for line in pool.map(run, range(args.count), chunksize=4):
            out.write(line + "\n")


if __name__ == "__main__":
    main()
