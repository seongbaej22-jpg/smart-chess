"""후보의 계획을 세워 공통 로그로 저장한다.

실행(저장소 폴더에서):
    python -m experiments.arch_search.run A E1            # 500국면
    python -m experiments.arch_search.run E1 --count 50   # 대표 표본(중반 25 + 종반 25)
    python -m experiments.arch_search.run E1 --count 50 --set iters=0
    python -m experiments.arch_search.run E1 --count 100 --scatter cluster   # scatter.py의 배치

플래너는 C++20이다. g++나 clang++가 없으면 `pip install ziglang`으로 받은 컴파일러를 쓴다.
물리 상수는 specs.py에서 읽어 플래너에 넘기므로 여기서 바꿀 수 없고, 아래 OPTIONS에는 탐색
알고리즘의 설정만 있다.
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.arch_search import scatter, specs
from experiments.arch_search.verify_physics import starting

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
BUILD = HERE / "build"

# 반복 횟수는 후보마다 계산 시간이 국면당 1~2초가 되게 맞췄다.
OPTIONS: dict[str, dict[str, str]] = {
    "A": {"iters": "5000"},
    "B": {"iters": "300", "batch": "4"},
    "C": {"iters": "2500", "t0": "0.5"},
    "D": {"iters": "60"},
    "E1": {"iters": "1000"},
    "E2": {"iters": "200", "batch": "3"},
}
# 칸에서 벗어난 배치(scatter.py)는 경로 탐색이 더 오래 걸린다. 국면당 평균 1~7초가 되게 맞췄다.
SCATTERED: dict[str, dict[str, str]] = {
    "A": {"iters": "800"},
    "B": {"iters": "100"},
    "C": {"iters": "100", "t0": "2"},
    "D": {"iters": "25"},
    "E1": {"iters": "200"},
    "E2": {"iters": "60"},
}
HOMES = {  # 리셋을 시작할 때 구동기가 서 있는 곳
    "A": "0,0;0,385",  # 기존 2헤드와 같은 a1, a8
    "B": "0,0;0,385",
    "D": "-110,55;-110,330;495,55;495,330",  # 대피소 안쪽 열 밑
    "E1": "-165,0;-110,0;495,385;550,385",  # 대피소 밑
    "E2": "-165,0;-110,0;550,275",
}


def physics(spec: specs.Spec) -> dict[str, str]:
    """specs.py의 상수를 플래너의 인자로 옮긴다."""
    if spec.kind == "coil":
        step_rise = specs.COIL_POWER_W * (specs.COIL_MOVE_S + specs.COIL_SETTLE_S)
        step_rise /= specs.COIL_HEAT_J_PER_K
        return {
            "key": spec.key,
            "kind": spec.kind,
            "coils": str(specs.COIL_MAX_ACTIVE),
            "step_move": repr(specs.COIL_MOVE_S),
            "step_settle": repr(specs.COIL_SETTLE_S),
            "coil_uses": str(int(specs.COIL_MAX_RISE_K / step_rise)),
        }
    return {
        "key": spec.key,
        "kind": spec.kind,
        "heads": str(spec.actuators),
        "axis": str(spec.axis),
        "gap": repr(spec.gap),
        "slots": ";".join(f"{x},{y}" for x, y in spec.slots),
        "home": HOMES[spec.key],
        "lift": repr(spec.t_lift),
        "v_carry": repr(specs.V_CARRY),
        "a_carry": repr(specs.A_CARRY),
        "v_free": repr(spec.v_free),
        "a_free": repr(spec.a_free),
        "body_gap": repr(specs.ROBOT_DIAMETER + specs.ROBOT_MARGIN),
        "turn_speed": repr(specs.ROBOT_TURN_SPEED),
        "turn_accel": repr(specs.ROBOT_TURN_ACCEL),
        "turn_settle": repr(specs.ROBOT_TURN_SETTLE),
    }


def build() -> Path:
    BUILD.mkdir(exist_ok=True)
    target = BUILD / ("planner.exe" if os.name == "nt" else "planner")
    sources = list((HERE / "planner").glob("*.?pp"))
    if target.exists() and target.stat().st_mtime > max(s.stat().st_mtime for s in sources):
        return target
    compiler = shutil.which("g++") or shutil.which("clang++")
    command = [compiler] if compiler else [sys.executable, "-m", "ziglang", "c++"]
    subprocess.run(
        [*command, "-std=c++20", "-O2", "-o", str(target), str(HERE / "planner" / "main.cpp")],
        check=True,
    )
    return target


def position_line(seed: int, kind: str = "") -> str:
    _, start, places = starting(seed, kind)
    at = {name: f"{name}@{x},{y}" for name, (x, y) in places.items()}
    return " ".join([str(seed), *(f"{at.get(s, s)}={p}" for s, p in start.items())]) + "\n"


def solve(
    key: str, seeds: Sequence[int], extra: dict[str, str], workers: int, kind: str = ""
) -> tuple[list[str], list[tuple[int, float, float, dict[str, float]]]]:
    """국면마다 로그 한 줄과 (번호, 리셋 초, 계산 ms, 통계)."""
    if key == "C" and kind not in ("", "sparse"):
        raise ValueError("코일 어레이의 기물은 55mm보다 가까이 세울 수 없어 이 배치를 다룰 수 없습니다")
    settings = OPTIONS[key] | (SCATTERED[key] if kind else {}) | extra | physics(specs.SPECS[key])
    command = [str(build()), *(f"{k}={v}" for k, v in settings.items())]
    chunks = [list(seeds[i :: workers * 4]) for i in range(workers * 4)]

    def work(chunk: Sequence[int]) -> tuple[str, str]:
        done = subprocess.run(
            command,
            input="".join(position_line(seed, kind) for seed in chunk),
            capture_output=True,
            text=True,
        )
        if done.returncode:
            raise RuntimeError(done.stderr[-500:])
        return done.stdout, done.stderr

    with ThreadPoolExecutor(workers) as pool:
        outputs = list(pool.map(work, [c for c in chunks if c]))
    rows = []
    for _, err in outputs:
        for line in err.splitlines():
            seed, seconds, ms, *stats = line.split()
            pairs = (s.split("=") for s in stats)
            rows.append((int(seed), float(seconds), float(ms), {k: float(v) for k, v in pairs}))
    lines = [line for out, _ in outputs for line in out.splitlines()]
    return lines, sorted(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="아키텍처 후보 시뮬레이션")
    parser.add_argument("candidates", nargs="+", choices=sorted(OPTIONS))
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--set", nargs="*", default=[], metavar="이름=값")
    parser.add_argument("--scatter", default="", choices=["", *scatter.KINDS],
                        help="칸에서 벗어난 시작 배치의 종류")
    parser.add_argument("--no-log", action="store_true", help="로그를 저장하지 않는다")
    args = parser.parse_args()
    extra = dict(item.split("=", 1) for item in args.set)
    logs = LOGS / args.scatter
    logs.mkdir(parents=True, exist_ok=True)
    for key in args.candidates:
        began = time.perf_counter()
        lines, rows = solve(key, range(args.count), extra, args.workers, args.scatter)
        if not args.no_log:
            with gzip.open(logs / f"{key}.jsonl.gz", "wt", encoding="utf-8") as out:
                out.write("\n".join(lines) + "\n")
        phases = ""
        if args.scatter in ("", "jitter"):  # 짝수 번호가 중반, 홀수 번호가 종반이다
            middle, ending = ([r[1] for r in rows if r[0] % 2 == odd] for odd in (0, 1))
            phases = f"(중반 {statistics.fmean(middle):.2f}, 종반 {statistics.fmean(ending):.2f})"
        stats = " ".join(
            f"{name}={statistics.fmean(r[3][name] for r in rows):.1f}" for name in rows[0][3]
        )
        print(
            f"{key}: {len(rows)}국면 평균 {statistics.fmean(r[1] for r in rows):.2f}초 {phases}, "
            f"계산 {statistics.fmean(r[2] for r in rows):.0f}ms/국면, {stats}, "
            f"실행 {time.perf_counter() - began:.0f}초",
            flush=True,
        )


if __name__ == "__main__":
    main()
