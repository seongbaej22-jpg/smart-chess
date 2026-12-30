"""후보 시뮬레이터의 타임라인 로그를 계획기와 무관하게 다시 계산해 감사한다.

실행(저장소 폴더에서):
    python -m experiments.arch_search.verify_physics experiments/arch_search/logs/*.jsonl.gz
    python -m experiments.arch_search.verify_physics --scatter cluster --seeds 100 로그...

로그의 요약값은 하나도 믿지 않는다. 시작 배치는 기존 벤치마크(tests/benchmark_motion.py)로 다시
만들고, 구동기의 동작 조각만 읽어 좌표, 속도, 가속도, 기물 위치, 소요 시간을 직접 구한다.
계획기(planner/)의 코드는 쓰지 않는다. 국면 하나라도 위반이 있으면 그 후보는 실격이다.

로그는 국면마다 JSON 한 줄이다.
    candidate  specs.SPECS의 키
    seed       벤치마크 국면 번호
    initial    시작 배치 {칸: 기물}. 칸에서 벗어난 기물의 자리는 L00, L01, ...(scatter.py)
    actuators  [{"start": [x, y], "heading": 라디안(로봇만), "segments": [동작 조각, ...]}, ...]
    carries    [{"actuator", "slot", "piece", "src", "dst", "lift": [t0, t1], "lower": [t0, t1]}, ...]
    coils      [[x, y, t0, t1], ...]  코일이 켜진 시간(C만)

동작 조각(조각 사이의 빈 시간에는 멈춰 있다):
    ["L", t0, dt, x, y, ux, uy, v0, a]   방향 (ux, uy)로 등가속도 직선
    ["A", t0, dt, cx, cy, r, phi, w]     중심 (cx, cy), 반지름 r, 각속도 w인 등속 원호
    ["T", t0, dt, x, y, h0, h1]          제자리에서 h0에서 h1로 선회(로봇만)

기물끼리와 구동기끼리의 거리는 DT 간격의 표본을 직선으로 이은 상대 운동에서 구한다. 상대
가속도가 A 이하면 실제 궤적은 이 직선에서 A*DT^2/8 이상 벗어나지 못하므로, 그 값을 거리에서
빼면 표본 사이에서 스치는 충돌도 놓치지 않는다.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import Any

import chess
import numpy as np
from numpy.typing import NDArray

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmark_motion import generate_position  # noqa: E402

from app.hardware.motion_optimizer import MotionOptimizer  # noqa: E402
from app.hardware.physics_profile import CoreXYPhysicsConfig  # noqa: E402
from experiments.arch_search import scatter, specs  # noqa: E402

# --- 모든 후보에 똑같이 적용되는 한계. specs.py와 일부러 따로 적는다 ----------
MAX_CARRY_SPEED = 440.0
MAX_CARRY_ACCEL = 2400.0
PIECE_DIAMETER = 22.0
PIECE_MARGIN = 3.0

DT = 0.004
POSITION_TOL = 0.01  # mm. 로그의 반올림 오차
SPEED_TOL = 0.5  # mm/s
ACCEL_TOL = 0.5  # mm/s2
TIME_TOL = 2e-6
GAP_TOL = 0.01  # mm

Floats = NDArray[np.float64]
Json = dict[str, Any]
NO_PLACES: Mapping[str, scatter.Point] = {}


@dataclass
class Audit:
    candidate: str
    seed: int
    phase: str
    seconds: float
    carries: int
    violations: list[str] = field(default_factory=list)
    min_piece_mm: float = math.inf  # 기물 중심 사이 최소 거리(한쪽이라도 운반 중일 때)
    min_actuator_mm: float = math.inf  # 구동기 사이 최소 여유(필요 간격을 뺀 값)
    max_carry_speed: float = 0.0
    max_carry_accel: float = 0.0
    max_coils: int = 0
    max_coil_rise_k: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.violations


# --- 기준 국면 ---------------------------------------------------------------


@cache
def _optimizer() -> MotionOptimizer:
    return MotionOptimizer(CoreXYPhysicsConfig())


@cache
def benchmark_position(seed: int) -> tuple[str, dict[str, str]]:
    """기존 벤치마크의 seed번 국면(구분, 시작 배치)."""
    position = generate_position(seed, _optimizer())
    return position.phase, dict(position.placement)


def starting(seed: int, kind: str = "") -> tuple[str, dict[str, str], dict[str, scatter.Point]]:
    """구분, 시작 배치, 칸에서 벗어난 자리의 좌표. kind가 비어 있으면 기존 벤치마크다."""
    if kind in ("", "jitter"):
        phase, placement = benchmark_position(seed)
        if not kind:
            return phase, placement, {}
    else:
        phase, placement = "무작위", {}
    made = scatter.place(kind, seed, placement)
    return phase, made.start, made.places


def site(location: str, places: Mapping[str, scatter.Point] = NO_PLACES) -> tuple[float, float]:
    """칸의 중심. 기존 CoreXYPhysicsConfig의 좌표를 그대로 쓴다. 벗어난 자리는 places에서 찾는다."""
    if location in places:
        return places[location]
    return _optimizer().config.position(location)


# --- 궤적 복원 ---------------------------------------------------------------


@dataclass
class Track:
    """구동기 하나의 궤적. 조각의 끝점과 속도는 조각의 수치만으로 다시 계산한다."""

    start: tuple[float, float]
    kinds: list[str]
    data: Floats  # 조각마다 t0, dt, p1..p7

    def positions(self, t: Floats) -> Floats:
        """시각 t에서의 좌표. 조각 사이에는 앞 조각의 끝에 멈춰 있다."""
        out = np.empty((len(t), 2))
        out[:] = self.start
        if not self.kinds:
            return out
        index = np.searchsorted(self.data[:, 0], t, side="right") - 1
        for i in np.unique(index[index >= 0]):
            chosen = index == i
            out[chosen] = _evaluate(self.kinds[i], self.data[i], t[chosen])
        return out

    def end(self, i: int) -> Floats:
        point: Floats = _evaluate(self.kinds[i], self.data[i], self.data[i, :1] + self.data[i, 1])[0]
        return point

    def begin(self, i: int) -> Floats:
        point: Floats = _evaluate(self.kinds[i], self.data[i], self.data[i, :1])[0]
        return point


def _evaluate(kind: str, row: Floats, t: Floats) -> Floats:
    s = np.clip(t - row[0], 0.0, row[1])
    if kind == "L":
        x, y, ux, uy, v0, a = row[2:8]
        travelled = v0 * s + a * s * s / 2
        return np.stack([x + ux * travelled, y + uy * travelled], axis=1)
    if kind == "A":
        cx, cy, r, phi, w = row[2:7]
        angle = phi + w * s
        return np.stack([cx + r * np.cos(angle), cy + r * np.sin(angle)], axis=1)
    return np.stack([np.full_like(s, row[2]), np.full_like(s, row[3])], axis=1)


def _velocities(kind: str, row: Floats) -> tuple[Floats, Floats]:
    """조각이 시작할 때와 끝날 때의 속도."""
    if kind == "L":
        direction = row[4:6]
        return direction * row[6], direction * (row[6] + row[7] * row[1])
    if kind == "A":
        _, _, r, phi, w = row[2:7]
        angles = (phi, phi + w * row[1])
        first, last = (r * w * np.array([-math.sin(p), math.cos(p)]) for p in angles)
        return first, last
    return np.zeros(2), np.zeros(2)


def _track(raw: Json, name: str, bad: list[str]) -> Track:
    segments = raw["segments"]
    kinds = [str(s[0]) for s in segments]
    data = np.zeros((len(segments), 9))
    lengths = {"L": 8, "A": 7, "T": 6}
    for i, segment in enumerate(segments):
        if lengths.get(kinds[i]) != len(segment) - 1:
            raise ValueError(f"{name}: 알 수 없는 동작 조각 {segment}")
        data[i, : len(segment) - 1] = segment[1:]
    if not np.isfinite(data).all():
        raise ValueError(f"{name}: 유한하지 않은 값이 있습니다")
    track = Track((float(raw["start"][0]), float(raw["start"][1])), kinds, data)

    clock, place, velocity = 0.0, np.array(track.start), np.zeros(2)
    for i, kind in enumerate(kinds):
        t0, dt = data[i, 0], data[i, 1]
        if dt < 0 or t0 < clock - TIME_TOL:
            bad.append(f"{name}: {t0:.3f}초의 동작이 앞 동작과 겹칩니다")
        if kind == "L" and abs(math.hypot(data[i, 4], data[i, 5]) - 1) > 1e-6:
            bad.append(f"{name}: {t0:.3f}초의 방향이 단위 벡터가 아닙니다")
        if math.dist(track.begin(i), place) > POSITION_TOL:
            bad.append(f"{name}: {t0:.3f}초에 순간이동합니다")
        first, last = _velocities(kind, data[i])
        if t0 > clock + TIME_TOL and np.linalg.norm(velocity) > SPEED_TOL:
            bad.append(f"{name}: {clock:.3f}초에 움직이던 채로 갑자기 멈춥니다")
            velocity = np.zeros(2)
        if np.linalg.norm(first - velocity) > SPEED_TOL:
            bad.append(f"{name}: {t0:.3f}초에 속도가 순간적으로 바뀝니다")
        clock, place, velocity = t0 + dt, track.end(i), last
    if np.linalg.norm(velocity) > SPEED_TOL:
        bad.append(f"{name}: 멈추지 않고 끝납니다")
    return track


def _segment_limits(kind: str, row: Floats) -> tuple[float, float]:
    """조각 안에서의 최고 속도와 최고 가속도(접선과 구심을 합친 크기)."""
    if kind == "L":
        return max(abs(row[6]), abs(row[6] + row[7] * row[1])), abs(row[7])
    if kind == "A":
        return abs(row[4] * row[6]), abs(row[4]) * row[6] ** 2
    return 0.0, 0.0


# --- 거리 --------------------------------------------------------------------


def _closest(relative: Floats) -> Floats:
    """상대 위치 표본(..., T, 2)을 직선으로 이었을 때 원점까지의 최소 거리(...)."""
    start, step = relative[..., :-1, :], np.diff(relative, axis=-2)
    length = (step * step).sum(-1)
    along = -(start * step).sum(-1)
    fraction = np.clip(np.divide(along, length, out=np.zeros_like(along), where=length > 0), 0, 1)
    nearest = start + fraction[..., None] * step
    result: Floats = np.sqrt((nearest * nearest).sum(-1)).min(-1)
    return result


def _sampling_error(accel: float) -> float:
    return accel * DT * DT / 8


# --- 감사 --------------------------------------------------------------------


def audit(
    log: Json,
    start: Mapping[str, str],
    phase: str = "",
    places: Mapping[str, scatter.Point] = NO_PLACES,
) -> Audit:
    """한 국면의 로그를 감사한다. start와 places는 로그가 아니라 starting()이 만든 것이다."""
    spec = specs.SPECS[log["candidate"]]
    bad: list[str] = []
    tracks = [
        _track(raw, f"구동기 {i}", bad) for i, raw in enumerate(log["actuators"])
    ]
    carries = sorted(log["carries"], key=lambda c: float(c["lift"][0]))
    seconds = max((float(c["lower"][1]) for c in carries), default=0.0)
    report = Audit(spec.key, int(log["seed"]), phase, seconds, len(carries), bad)

    if dict(log["initial"]) != dict(start):
        bad.append("시작 배치가 벤치마크 국면과 다릅니다")
    if spec.kind != "coil" and len(tracks) != spec.actuators:
        bad.append(f"구동기가 {len(tracks)}개입니다. {spec.actuators}개여야 합니다")
    if spec.v_free > 740 or specs.V_CARRY > MAX_CARRY_SPEED or specs.A_CARRY > MAX_CARRY_ACCEL:
        bad.append("specs.py의 상수가 공통 한계를 넘습니다")

    _check_grips(carries, tracks, spec, places, bad)
    holders = _follow(carries, start, bad)
    if any(not 0 <= int(c["actuator"]) < len(tracks) for c in carries):
        return report
    _check_kinematics(carries, tracks, spec, report)
    ends = [float(t.data[-1, 0] + t.data[-1, 1]) for t in tracks if t.kinds]
    grid = np.arange(0.0, max([seconds, *ends]) + 2 * DT, DT)
    samples = [track.positions(grid) for track in tracks]
    _check_pieces(carries, samples, grid, holders, spec, start, places, report)
    if spec.kind == "bridge":
        _check_bridges(samples, spec, report)
    elif spec.kind == "robot":
        _check_robots(log["actuators"], tracks, samples, spec, report)
    else:
        _check_coils(log, carries, tracks, places, report)
    return report


def _follow(
    carries: Sequence[Json], start: Mapping[str, str], bad: list[str]
) -> list[str | None]:
    """운반마다 어느 기물(출발 배치에서의 칸 이름)을 나르는지 시간순으로 따라간다."""
    at = {location: location for location in start}  # 지금 그 칸에 있는 기물
    held: list[str | None] = [None] * len(carries)
    events = sorted(
        [(float(c["lift"][0]), 1, k) for k, c in enumerate(carries)]
        + [(float(c["lower"][1]), 0, k) for k, c in enumerate(carries)]
    )
    for when, picks, k in events:
        carry = carries[k]
        name = f"{when:.3f}초 {carry['piece']} {carry['src']}-{carry['dst']}"
        if picks:
            held[k] = at.pop(carry["src"], None)  # 아직 내려앉지 않은 기물은 여기에 없다
            piece = held[k]
            if piece is None or start[piece] != carry["piece"]:
                bad.append(f"{name}: 출발 칸에 그 기물이 없습니다")
        elif carry["dst"] in at:
            bad.append(f"{name}: 도착 칸이 비어 있지 않습니다")
        elif (piece := held[k]) is not None:
            at[carry["dst"]] = piece
    goal = {chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()}
    board = {square: start[piece] for square, piece in at.items() if square[0].islower()}
    if board != goal:
        wrong = sorted(s for s in {*board, *goal} if board.get(s) != goal.get(s))
        bad.append(f"최종 배치가 초기 배치와 다릅니다: {', '.join(wrong)}")
    if len(at) != len(start):
        bad.append(f"기물 {len(start) - len(at)}개가 사라졌습니다")
    return held


def _check_grips(
    carries: Sequence[Json],
    tracks: Sequence[Track],
    spec: specs.Spec,
    places: Mapping[str, scatter.Point],
    bad: list[str],
) -> None:
    """집고 놓는 동안 구동기가 그 칸 밑에 충분히 오래 멈춰 있는지."""
    busy: dict[tuple[int, int], float] = {}
    for carry in carries:
        name = f"{carry['piece']} {carry['src']}-{carry['dst']}"
        slot = int(carry["actuator"]), int(carry["slot"])
        if not (0 <= slot[0] < len(tracks) and 0 <= slot[1] < len(spec.slots)):
            bad.append(f"{name}: 없는 자석을 씁니다")
            continue
        lift, lower = [float(t) for t in carry["lift"]], [float(t) for t in carry["lower"]]
        if not 0 <= lift[0] <= lift[1] <= lower[0] <= lower[1]:
            bad.append(f"{name}: 집고 놓는 시각의 순서가 맞지 않습니다")
        if busy.get(slot, 0.0) > lift[0] + TIME_TOL:
            bad.append(f"{name}: 자석 하나로 두 기물을 나릅니다")
        busy[slot] = lower[1]
        dx, dy = spec.slot_offsets[slot[1]]
        for times, location in ((lift, carry["src"]), (lower, carry["dst"])):
            if times[1] - times[0] < spec.t_lift - TIME_TOL:
                bad.append(f"{name}: 자석 승강 시간이 {times[1] - times[0]:.3f}초뿐입니다")
            x, y = site(location, places)
            there = tracks[slot[0]].positions(np.linspace(times[0], times[1], 9))
            if np.max(np.abs(there - (x - dx, y - dy))) > POSITION_TOL:
                bad.append(f"{name}: {location} 밑에 멈춰 있지 않은 채 자석을 움직입니다")


def _check_kinematics(
    carries: Sequence[Json], tracks: Sequence[Track], spec: specs.Spec, report: Audit
) -> None:
    for i, track in enumerate(tracks):
        loaded = [
            (float(c["lift"][1]), float(c["lower"][0])) for c in carries if c["actuator"] == i
        ]
        for kind, row in zip(track.kinds, track.data):
            speed, accel = _segment_limits(kind, row)
            begin, end = row[0], row[0] + row[1]
            carrying = any(begin < b - TIME_TOL and end > a + TIME_TOL for a, b in loaded)
            if carrying:
                report.max_carry_speed = max(report.max_carry_speed, speed)
                report.max_carry_accel = max(report.max_carry_accel, accel)
            v_max = MAX_CARRY_SPEED if carrying else spec.v_free
            a_max = MAX_CARRY_ACCEL if carrying else spec.a_free
            if speed > v_max + SPEED_TOL or accel > a_max + ACCEL_TOL:
                report.violations.append(
                    f"구동기 {i}: {begin:.3f}초에 {speed:.0f}mm/s, {accel:.0f}mm/s2"
                    f"{' (운반 중)' if carrying else ''}"
                )


def _check_pieces(
    carries: Sequence[Json],
    samples: Sequence[Floats],
    grid: Floats,
    holders: Sequence[str | None],
    spec: specs.Spec,
    start: Mapping[str, str],
    places: Mapping[str, scatter.Point],
    report: Audit,
) -> None:
    """기물마다 전체 궤적을 만들고, 움직이는 기물과 나머지 모든 기물의 거리를 잰다."""
    names = list(start)
    index = {name: i for i, name in enumerate(names)}
    paths = np.empty((len(names), len(grid), 2))
    for i, location in enumerate(names):
        paths[i] = site(location, places)
    moving: list[tuple[int, int, int]] = []
    for carry, held in zip(carries, holders, strict=True):
        if held is None:
            continue  # _follow가 이미 위반으로 적었다
        piece, offset = index[held], np.array(spec.slot_offsets[int(carry["slot"])])
        # 자석이 완전히 올라온 직전 표본부터 내려가기 시작한 직후 표본까지 구동기를 따라간다.
        begin = max(0, int(np.searchsorted(grid, float(carry["lift"][1]))) - 1)
        end = min(len(grid), int(np.searchsorted(grid, float(carry["lower"][0]))) + 2)
        paths[piece, begin:end] = samples[int(carry["actuator"])][begin:end] + offset
        paths[piece, end:] = site(carry["dst"], places)
        moving.append((piece, begin, end))

    limit = PIECE_DIAMETER + PIECE_MARGIN
    if spec.kind == "coil":
        limit = max(limit, specs.COIL_ISOLATION)
    slack = _sampling_error(2 * MAX_CARRY_ACCEL)
    for piece, begin, end in moving:
        window = paths[:, begin:end]
        others = np.arange(len(names)) != piece
        distance = _closest(window[others] - window[piece])
        nearest = float(np.min(distance)) - slack
        report.min_piece_mm = min(report.min_piece_mm, nearest)
        if nearest < limit - GAP_TOL - slack:
            other = names[int(np.flatnonzero(others)[int(np.argmin(distance))])]
            report.violations.append(
                f"기물 충돌: {grid[begin]:.2f}초부터 나른 기물({names[piece]} 출발)이 "
                f"{other} 출발 기물과 {nearest:.1f}mm까지 접근"
            )
        x, y = window[piece, :, 0], window[piece, :, 1]
        if (
            np.min(x) < specs.X_MIN - POSITION_TOL
            or np.max(x) > specs.X_MAX + POSITION_TOL
            or np.min(y) < specs.Y_MIN - POSITION_TOL
            or np.max(y) > specs.Y_MAX + POSITION_TOL
        ):
            report.violations.append(f"{names[piece]} 출발 기물이 판 밖으로 나갑니다")


def _check_bridges(samples: Sequence[Floats], spec: specs.Spec, report: Audit) -> None:
    """레일 위의 순서와 간격, 레일 범위. 자석이 여러 개면 바깥쪽 자석까지가 캐리지의 폭이다."""
    axis = spec.axis
    offsets = [offset[axis] for offset in spec.slot_offsets]
    cross = [offset[1 - axis] for offset in spec.slot_offsets]
    rail = ((specs.X_MIN, specs.X_MAX), (specs.Y_MIN, specs.Y_MAX))
    slack = _sampling_error(2 * max(spec.a_free, MAX_CARRY_ACCEL))
    for i, track in enumerate(samples):
        for values, low, high, limits in (
            (track[:, axis], min(offsets), max(offsets), rail[axis]),
            (track[:, 1 - axis], min(cross), max(cross), rail[1 - axis]),
        ):
            if (
                np.min(values) + low < limits[0] - POSITION_TOL
                or np.max(values) + high > limits[1] + POSITION_TOL
            ):
                report.violations.append(f"브릿지 {i}: 레일 범위를 벗어납니다")
    for i, (lower, upper) in enumerate(zip(samples, samples[1:])):
        gap = (upper[:, axis] + min(offsets)) - (lower[:, axis] + max(offsets))
        spare = float(np.min(gap)) - slack - spec.gap
        report.min_actuator_mm = min(report.min_actuator_mm, spare)
        if spare < -GAP_TOL - slack:
            when = float(np.argmin(gap)) * DT
            report.violations.append(
                f"브릿지 {i}와 {i + 1}의 간격이 {when:.2f}초에 {np.min(gap):.1f}mm"
            )


def _check_robots(
    raws: Sequence[Json],
    tracks: Sequence[Track],
    samples: Sequence[Floats],
    spec: specs.Spec,
    report: Audit,
) -> None:
    """로봇 본체 간 거리, 바라보는 방향으로만 달리는지, 선회와 정착 시간."""
    slack = _sampling_error(2 * max(spec.a_free, MAX_CARRY_ACCEL))
    limit = specs.ROBOT_DIAMETER + specs.ROBOT_MARGIN
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            spare = float(_closest(samples[i] - samples[j])) - slack - limit
            report.min_actuator_mm = min(report.min_actuator_mm, spare)
            if spare < -GAP_TOL - slack:
                report.violations.append(f"로봇 {i}와 {j}가 {spare + limit:.1f}mm까지 접근")
    for i, (raw, track) in enumerate(zip(raws, tracks)):
        x, y = samples[i][:, 0], samples[i][:, 1]
        if (
            np.min(x) < specs.X_MIN - POSITION_TOL
            or np.max(x) > specs.X_MAX + POSITION_TOL
            or np.min(y) < specs.Y_MIN - POSITION_TOL
            or np.max(y) > specs.Y_MAX + POSITION_TOL
        ):
            report.violations.append(f"로봇 {i}: 판 밖으로 나갑니다")
        heading = float(raw["heading"])
        for kind, row in zip(track.kinds, track.data):
            if kind == "A":
                report.violations.append(f"로봇 {i}: 원호 주행은 이 후보의 조건에 없습니다")
            elif kind == "L":
                off = row[4] * math.sin(heading) - row[5] * math.cos(heading)
                if abs(off) > 1e-4:
                    report.violations.append(f"로봇 {i}: {row[0]:.3f}초에 옆으로 달립니다")
            else:
                if abs(math.remainder(row[4] - heading, 2 * math.pi)) > 1e-4:
                    report.violations.append(f"로봇 {i}: {row[0]:.3f}초에 방향이 튑니다")
                if row[1] < specs.turn_time(row[5] - row[4]) - TIME_TOL:
                    report.violations.append(f"로봇 {i}: {row[0]:.3f}초의 선회가 너무 빠릅니다")
                heading = float(row[5])


def _check_coils(
    log: Json,
    carries: Sequence[Json],
    tracks: Sequence[Track],
    places: Mapping[str, scatter.Point],
    report: Audit,
) -> None:
    """반칸 스텝마다 목표 지점의 코일이 켜져 있는지, 스텝 시간, 동시 코일 수, 온도 상승."""
    half = specs.CELL / 2
    coils = [tuple(float(v) for v in coil) for coil in log["coils"]]
    period = specs.COIL_MOVE_S + specs.COIL_SETTLE_S
    switches = sorted(
        [(t0, 1) for _, _, t0, _ in coils] + [(t1 - TIME_TOL, -1) for _, _, _, t1 in coils]
    )
    active = 0
    for _, change in switches:
        active += change
        report.max_coils = max(report.max_coils, active)
    if report.max_coils > specs.COIL_MAX_ACTIVE:
        report.violations.append(f"코일 {report.max_coils}개가 동시에 켜집니다")
    if any(abs(v / half - round(v / half)) > 1e-6 for x, y, _, _ in coils for v in (x, y)):
        report.violations.append("격자에 없는 코일을 켭니다")
    energy: Counter[tuple[int, int]] = Counter()
    for x, y, t0, t1 in coils:
        energy[round(x / half), round(y / half)] += round(1000 * (t1 - t0) * specs.COIL_POWER_W)
    if energy:
        report.max_coil_rise_k = max(energy.values()) / 1000 / specs.COIL_HEAT_J_PER_K
    if report.max_coil_rise_k > specs.COIL_MAX_RISE_K:
        report.violations.append(f"코일 온도가 {report.max_coil_rise_k:.0f}K 오릅니다")

    lit = {(round(x / half), round(y / half), round(t0 / 1e-4)): t1 for x, y, t0, t1 in coils}
    for i, track in enumerate(tracks):
        # 가속과 감속 두 조각이 반칸 한 스텝이다.
        if len(track.kinds) % 2 or set(track.kinds) - {"L"}:
            report.violations.append(f"코일 이동 {i}: 반칸 스텝으로 나뉘지 않습니다")
            continue
        source = next(str(c["src"]) for c in carries if c["actuator"] == i)
        previous = -math.inf
        for k in range(0, len(track.kinds), 2):
            begin, end = float(track.data[k, 0]), track.end(k + 1)
            if begin < previous + period - TIME_TOL:
                report.violations.append(f"코일 이동 {i}: {begin:.3f}초에 정착 전에 움직입니다")
            previous = begin
            length = math.dist(track.begin(k), end)
            move = float(track.data[k + 1, 0] + track.data[k + 1, 1]) - begin
            # 벗어난 자리에서 처음 끌려오는 스텝만 반칸보다 짧아도 된다.
            capture = k == 0 and source in places and length < half
            if (
                not capture and abs(length - half) > POSITION_TOL
            ) or move < specs.COIL_MOVE_S - TIME_TOL:
                report.violations.append(
                    f"코일 이동 {i}: {begin:.3f}초의 스텝이 {length:.1f}mm, {move:.3f}초"
                )
            key = (round(end[0] / half), round(end[1] / half), round(begin / 1e-4))
            if lit.get(key, -math.inf) < begin + period - TIME_TOL:
                report.violations.append(f"코일 이동 {i}: {begin:.3f}초에 목표 코일이 꺼짐")
        lower = next(float(c["lower"][0]) for c in carries if c["actuator"] == i)
        if lower < previous + period - TIME_TOL:
            report.violations.append(f"코일 이동 {i}: 정착하기 전에 끝났다고 기록했습니다")


# --- 실행 --------------------------------------------------------------------


def read_logs(path: Path) -> Iterator[Json]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def audit_line(line: str, kind: str = "") -> Audit:
    log = json.loads(line)
    phase, start, places = starting(int(log["seed"]), kind)
    try:
        return audit(log, start, phase, places)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        return Audit(str(log.get("candidate")), int(log["seed"]), phase, math.nan, 0,
                     [f"로그를 해석할 수 없습니다: {error!r}"])


def audit_file(path: Path, workers: int, kind: str = "") -> list[Audit]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as lines, ProcessPoolExecutor(workers) as pool:
        return list(pool.map(partial(audit_line, kind=kind), lines, chunksize=4))


def summarize(audits: Sequence[Audit], expected: Iterable[int]) -> tuple[str, bool]:
    """후보 하나의 요약과 통과 여부. 빠지거나 겹친 국면도 실격이다."""
    seeds = Counter(a.seed for a in audits)
    missing = [s for s in expected if seeds[s] != 1]
    failed = [a for a in audits if not a.passed]
    ok = not missing and not failed
    good = [a.seconds for a in audits]
    lines = [
        f"{audits[0].candidate}: {'통과' if ok else '실격'}  국면 {len(audits)}개, "
        f"평균 {np.mean(good):.2f}초, p95 {np.percentile(good, 95):.2f}초, 최대 {max(good):.2f}초",
        f"  기물 중심 최소 거리 {min(a.min_piece_mm for a in audits):.2f}mm, "
        f"구동기 최소 여유 {min(a.min_actuator_mm for a in audits):.2f}mm, "
        f"운반 최고 {max(a.max_carry_speed for a in audits):.1f}mm/s, "
        f"{max(a.max_carry_accel for a in audits):.1f}mm/s2",
    ]
    if coils := max(a.max_coils for a in audits):
        rise = max(a.max_coil_rise_k for a in audits)
        lines.append(f"  동시 코일 최대 {coils}개, 코일 온도 상승 최대 {rise:.0f}K")
    if missing:
        lines.append(f"  빠지거나 겹친 국면 {len(missing)}개: {missing[:10]}")
    for a in failed[:5]:
        lines.append(f"  국면 {a.seed}: 위반 {len(a.violations)}건, 첫 위반: {a.violations[0]}")
    if failed:
        lines.append(f"  위반이 있는 국면 {len(failed)}개")
    return "\n".join(lines), ok


def scores(audits: Sequence[Audit], passed: bool) -> Json:
    """리포트의 비교표에 들어가는 값."""
    every = [a.seconds for a in audits]
    phases = {a.phase for a in audits} & {"중반", "종반"}
    return {
        "국면": len(audits),
        "평균": round(float(np.mean(every)), 2),
        **{
            phase: round(float(np.mean([a.seconds for a in audits if a.phase == phase])), 2)
            for phase in ("중반", "종반")
            if phase in phases
        },
        "p95": round(float(np.percentile(every, 95)), 2),
        "최대": round(max(every), 2),
        "20초 이하 비율": round(sum(t <= 20 for t in every) / len(every), 3),
        "감사": "통과" if passed else "실격",
        "위반 국면": sum(not a.passed for a in audits),
        "기물 중심 최소 거리": round(min(a.min_piece_mm for a in audits), 2),
        "운반 최고 속도": round(max(a.max_carry_speed for a in audits), 1),
        "운반 최고 가속도": round(max(a.max_carry_accel for a in audits), 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="아키텍처 토너먼트 독립 물리 감사")
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--seeds", type=int, default=500, help="0번부터 있어야 하는 국면 수")
    parser.add_argument("--scatter", default="", choices=["", *scatter.KINDS],
                        help="칸에서 벗어난 시작 배치의 종류")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--json", type=Path, help="후보별 점수를 저장할 파일")
    args = parser.parse_args(argv)
    everything = True
    table: Json = {}
    for path in args.logs:
        audits = audit_file(path, args.workers, args.scatter)
        text, ok = summarize(audits, range(args.seeds))
        print(text, flush=True)
        everything = everything and ok
        table[audits[0].candidate] = scores(audits, ok)
    if args.json is not None:
        body = json.dumps(table, ensure_ascii=False, indent=2) + "\n"
        args.json.write_text(body, encoding="utf-8", newline="\n")
    return 0 if everything else 1


if __name__ == "__main__":
    sys.exit(main())
