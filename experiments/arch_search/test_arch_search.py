"""감사기가 위반을 실제로 잡는지, 플래너의 로그가 감사를 통과하는지 확인한다.

실행(저장소 폴더에서):
    python -m pytest experiments/arch_search -q
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import shutil
from collections.abc import Callable
from typing import Any

import chess
import pytest

from experiments.arch_search import run, specs
from experiments.arch_search.verify_physics import audit, audit_line, site, summarize

Json = dict[str, Any]
Point = tuple[float, float]

HOME = {chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()}
# e2 폰만 e4에 나와 있는 배치. e4에서 e2로 곧장 내려오면 끝난다.
START = {("e4" if square == "e2" else square): piece for square, piece in HOME.items()}


def line(t: float, a: Point, b: Point, v: float, acc: float) -> tuple[list[list[Any]], float]:
    """a에서 b까지 멈췄다가 멈추는 직선 이동과 끝나는 시각."""
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    peak = min(v, math.sqrt(length * acc))
    ramp = peak / acc
    cruise = (length - peak * ramp) / peak
    out: list[list[Any]] = []
    gone = 0.0
    for dt, v0, a0 in ((ramp, 0.0, acc), (cruise, peak, 0.0), (ramp, peak, -acc)):
        if dt > 1e-9:
            out.append(["L", t, dt, a[0] + ux * gone, a[1] + uy * gone, ux, uy, v0, a0])
        gone += v0 * dt + a0 * dt * dt / 2
        t += dt
    return out, t


def carry(actuator: int, src: str, dst: str, lift: float, up: float, lower: float, down: float) -> Json:
    return {"actuator": actuator, "slot": 0, "piece": "P", "src": src, "dst": dst,
            "lift": [lift, up], "lower": [lower, down]}


def bridge_log(v: float = 440, acc: float = 2400, lift: float = 0.10, dst: str = "e2") -> Json:
    go, t = line(0.0, (0.0, 0.0), site("e4"), 600, 2500)
    move, end = line(t + lift, site("e4"), site(dst), v, acc)
    return {
        "candidate": "A", "seed": 0, "initial": dict(START),
        "actuators": [{"start": [0, 0], "segments": go + move}, {"start": [0, 385], "segments": []}],
        "carries": [carry(0, "e4", dst, t, t + lift, end, end + lift)],
    }


def robot_log(spin: float | None = None) -> Json:
    spin = specs.turn_time(math.pi / 2) if spin is None else spin
    x, y = site("e4")
    move, end = line(0.12 + spin, (x, y), site("e2"), 440, 2400)
    parked = [{"start": p, "heading": 0.0, "segments": []}
              for p in ([-110, 55], [-110, 330], [495, 330])]
    return {
        "candidate": "D", "seed": 0, "initial": dict(START),
        "actuators": [{"start": [x, y], "heading": 0.0,
                       "segments": [["T", 0.12, spin, x, y, 0.0, -math.pi / 2], *move]}, *parked],
        "carries": [carry(0, "e4", "e2", 0.0, 0.12, end, end + 0.12)],
    }


def coil_log(move: float = specs.COIL_MOVE_S) -> Json:
    period, half = specs.COIL_MOVE_S + specs.COIL_SETTLE_S, specs.CELL / 2
    acc, (x, y) = 4 * half / move**2, site("e4")
    segments: list[list[Any]] = []
    coils = []
    for k in range(4):
        t, top = k * period, y - k * half
        segments.append(["L", t, move / 2, x, top, 0.0, -1.0, 0.0, acc])
        segments.append(["L", t + move / 2, move / 2, x, top - half / 2, 0.0, -1.0, acc * move / 2, -acc])
        coils.append([x, top - half, t, t + period])
    return {
        "candidate": "C", "seed": 0, "initial": dict(START),
        "actuators": [{"start": [x, y], "segments": segments}],
        "carries": [carry(0, "e4", "e2", 0.0, 0.0, 4 * period, 4 * period)], "coils": coils,
    }


def problems(log: Json, start: dict[str, str] = START) -> str:
    return " / ".join(audit(log, start).violations)


@pytest.mark.parametrize("make", [bridge_log, robot_log, coil_log])
def test_a_legal_log_passes(make: Callable[[], Json]) -> None:
    assert problems(make()) == ""


def test_recomputes_time_instead_of_trusting_the_log() -> None:
    log = bridge_log()
    log["seconds"] = 0.1
    assert audit(log, START).seconds == log["carries"][0]["lower"][1]


def test_speed_and_acceleration_limits() -> None:
    assert "500mm/s, 2400mm/s2 (운반 중)" in problems(fast_carry(500, 2400))
    assert "2500mm/s2 (운반 중)" in problems(bridge_log(acc=2500))


def fast_carry(v: float, acc: float) -> Json:
    """e2 폰을 멀리 있는 백 대피소에서 나르는 로그. 최고 속도까지 올릴 거리가 나온다."""
    go, t = line(0.0, (0.0, 0.0), site("W03"), 600, 2500)
    mid = (220.0, site("W03")[1])
    side, t1 = line(t + 0.1, site("W03"), mid, v, acc)
    down, t2 = line(t1, mid, site("e2"), 440, 2400)
    start = {("W03" if s == "e2" else s): p for s, p in HOME.items()}
    return {
        "candidate": "A", "seed": 0, "initial": start,
        "actuators": [{"start": [0, 0], "segments": go + side + down}, {"start": [0, 385], "segments": []}],
        "carries": [carry(0, "W03", "e2", t, t + 0.1, t2, t2 + 0.1)],
    }


def test_centripetal_acceleration_counts() -> None:
    log = bridge_log()
    first = log["actuators"][0]["segments"][-3]
    # 300mm/s로 반지름 30mm를 돌면 3000mm/s2다.
    first[:] = ["A", first[1], 0.05, 220, 135, 30, math.pi / 2, 10]
    assert "300mm/s, 3000mm/s2 (운반 중)" in problems(log)


def test_teleport_and_instant_stop() -> None:
    jump = bridge_log()
    jump["actuators"][0]["segments"][0][3] += 5
    assert "순간이동" in problems(jump)
    stop = bridge_log()
    del stop["actuators"][0]["segments"][2]  # 빈손 이동의 감속 조각
    assert "속도가 순간적으로 바뀝니다" in problems(stop) or "갑자기 멈춥니다" in problems(stop)


def test_piece_collision() -> None:
    start = dict(START)
    start["e3"] = start.pop("g1")
    log = bridge_log() | {"initial": start}
    assert "기물 충돌" in problems(log, start)


def test_grazing_piece_collision_between_samples() -> None:
    """25mm보다 1mm만 가까워도 잡는다."""
    log = bridge_log()
    start = dict(START)
    start["d3"] = start.pop("g1")  # 경로에서 55mm. 옆으로 31mm 휘면 24mm까지 가까워진다
    log["initial"] = start
    lift, up = log["carries"][0]["lift"]
    a, mid, b = site("e4"), (site("d3")[0] + 24, site("d3")[1]), site("e2")
    one, t1 = line(up, a, mid, 440, 2400)
    two, t2 = line(t1, mid, b, 440, 2400)
    log["actuators"][0]["segments"][-3:] = one + two
    log["carries"][0]["lower"] = [t2, t2 + 0.1]
    report = audit(log, start)
    assert any("기물 충돌" in v for v in report.violations)
    assert 22 < report.min_piece_mm < 25


def test_wrong_final_position() -> None:
    assert "최종 배치가 초기 배치와 다릅니다: e2, e3" in problems(bridge_log(dst="e3"))


def test_empty_plan_is_not_a_reset() -> None:
    log = bridge_log()
    log["carries"] = []
    assert "최종 배치" in problems(log)


def test_forged_start_and_piece() -> None:
    log = bridge_log()
    log["initial"] = dict(HOME)
    assert "시작 배치가 벤치마크 국면과 다릅니다" in problems(log)
    log = bridge_log()
    log["carries"][0]["piece"] = "Q"
    assert "출발 칸에 그 기물이 없습니다" in problems(log)


def test_magnet_timing() -> None:
    assert "자석 승강 시간" in problems(bridge_log(lift=0.05))
    log = bridge_log()
    log["carries"][0]["lift"][0] -= 0.05  # 아직 도착하지 않았는데 자석을 올린다
    assert "멈춰 있지 않은 채" in problems(log)


def test_bridge_gap_and_count() -> None:
    log = bridge_log()
    log["actuators"][1]["segments"], _ = line(0.0, (0, 385), (0, 220), 600, 2500)
    assert "브릿지 0와 1의 간격" in problems(log)
    log = bridge_log()
    log["actuators"].append(copy.deepcopy(log["actuators"][1]))
    assert "구동기가 3개" in problems(log)


def test_robot_rules() -> None:
    assert "선회가 너무 빠릅니다" in problems(robot_log(spin=0.1))
    sideways = robot_log()
    sideways["actuators"][0]["segments"][0][-1] = -math.pi / 2 + 0.1
    assert "옆으로 달립니다" in problems(sideways)
    close = robot_log()
    close["actuators"][1]["start"] = [180, 110]  # 지나가는 로봇과 40mm
    assert "로봇 0와 1가 40.0mm까지 접근" in problems(close)


def test_coil_rules() -> None:
    assert "스텝이 27.5mm, 0.200초" in problems(coil_log(move=0.2))
    dark = coil_log()
    del dark["coils"][2]
    assert "목표 코일이 꺼짐" in problems(dark)
    hungry = coil_log()
    hungry["coils"] += [[55.0 * k, 385.0, 0.0, 0.31] for k in range(8)]
    assert "코일 9개가 동시에 켜집니다" in problems(hungry)
    hot = coil_log()
    hot["coils"].append([0.0, 385.0, 0.0, 5.0])
    assert "코일 온도가 58K 오릅니다" in problems(hot)
    start = dict(START)
    start["d3"] = start.pop("g1")
    assert problems(coil_log() | {"initial": start}, start).startswith("최종 배치")  # 55mm는 괜찮다
    start["e3"] = start.pop("d3")
    assert "기물 충돌" in problems(coil_log() | {"initial": start}, start)


@pytest.mark.parametrize("spec", specs.SPECS.values(), ids=specs.SPECS)
def test_power_budget(spec: specs.Spec) -> None:
    used, allowed = specs.peak_power(spec)
    assert used <= allowed


def test_cannot_pick_a_piece_that_has_not_landed() -> None:
    """B의 500국면 감사에서 나온 오류. 다른 브릿지가 내려놓기 전에 집으면 실격이다."""
    log = bridge_log(dst="e3")
    end = log["carries"][0]["lower"][1]
    log["carries"].append(carry(1, "e3", "e2", end - 0.05, end + 0.05, end + 1, end + 1.1))
    assert "e3-e2: 출발 칸에 그 기물이 없습니다" in problems(log)


def test_missing_or_broken_positions_disqualify() -> None:
    good = audit(bridge_log(), START)
    assert summarize([good], [0])[1]
    assert not summarize([good], [0, 1])[1]
    assert not summarize([good, good], [0])[1]
    broken = audit_line(json.dumps({"candidate": "A", "seed": 0}))
    assert not broken.passed


@pytest.mark.skipif(
    not (shutil.which("g++") or shutil.which("clang++") or importlib.util.find_spec("ziglang")),
    reason="C++ 컴파일러가 없습니다",
)
@pytest.mark.parametrize("key", sorted(run.OPTIONS))
def test_planner_logs_pass_the_audit(key: str) -> None:
    lines, _ = run.solve(key, range(12), {"iters": "3"}, workers=2)
    audits = [audit_line(text) for text in lines]
    text, ok = summarize(audits, range(12))
    assert ok, text
