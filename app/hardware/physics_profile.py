"""CoreXY 갠트리의 물리 소요 시간 계산과 충돌 검증.

운동 모델
- 직선 구간마다 정지 상태에서 출발해 정지로 끝나는 사다리꼴(짧으면 삼각형) 속도 프로파일을 쓴다.
- 방향이 바뀌는 지점에서는 완전히 멈춘다. 따라서 코너링 페널티는 감속과 재가속에 드는
  시간(v/a)으로 계산에 들어가고, 정지 후 진동을 기다리는 시간은 t_corner로 더할 수 있다.
- 자석을 올리고 내릴 때마다 t_servo만큼 멈춰 있다.

충돌 검사는 시간을 잘라 표본을 뽑지 않고 선분과 점 사이의 거리를 직접 계산하므로,
주행 중 어느 순간에 가까워져도 놓치지 않는다.

헤드가 둘인 갠트리는 헤드마다 Motion을 시간순으로 늘어놓은 타임라인으로 나타내고,
simulate_dual()이 기물 충돌과 두 X-브릿지 사이의 간격을 함께 검증한다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from app.core.schemas import Location, PieceSymbol, PieceTransfer

Point = tuple[float, float]  # (x, y) mm. 원점은 a1 칸의 중심이다.

_EPS_MM = 1e-6


class TrajectoryError(ValueError):
    """헤드가 순간이동하거나 없는 기물을 집는 등 물리적으로 성립하지 않는 경로."""


class CoreXYPhysicsConfig(BaseModel):
    """실측 후 JSON으로 바꿔 끼울 수 있는 물리 상수. 단위는 mm와 초."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    square_size_mm: float = Field(default=55.0, gt=0)
    piece_diameter_mm: float = Field(default=22.0, gt=0)
    # 반칸 통로에서 옆 기물까지의 중심 거리는 27.5mm이므로 5.5mm까지 허용된다.
    safety_margin_mm: float = Field(default=3.0, ge=0)
    # a(h)파일 중심에서 대피소 첫 열 중심까지의 칸 수. 2면 판과 대피소 사이에 빈 열이 하나 있다.
    # MockHardware의 좌표와 같은 배치다.
    storage_offset_squares: float = Field(default=2.0, ge=1, multiple_of=0.5)

    v_carry: float = Field(default=220.0, gt=0)
    a_carry: float = Field(default=600.0, gt=0)
    v_free: float = Field(default=600.0, gt=0)
    a_free: float = Field(default=2500.0, gt=0)
    t_servo: float = Field(default=0.20, ge=0)
    t_corner: float = Field(default=0.0, ge=0)  # 코너에서 멈춘 뒤 추가로 기다리는 시간

    # 2헤드 전용. 같은 Y 레일을 쓰는 두 X-브릿지의 중심선 사이 최소 간격
    min_bridge_gap_mm: float = Field(default=80.0, gt=0)

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @property
    def min_center_distance_mm(self) -> float:
        """두 기물의 중심이 이보다 가까워지면 충돌이다."""
        return self.piece_diameter_mm + self.safety_margin_mm

    def grid_position(self, location: Location) -> Point:
        """칸 단위 좌표. a1이 (0, 0), h8이 (7, 7)이다."""
        if location[0].islower():
            return float(ord(location[0]) - ord("a")), float(int(location[1]) - 1)
        column, row = divmod(int(location[1:]), 8)
        outward = self.storage_offset_squares + column
        return (-outward if location[0] == "W" else 7 + outward), float(row)

    def position(self, location: Location) -> Point:
        x, y = self.grid_position(location)
        return x * self.square_size_mm, y * self.square_size_mm

    @property
    def rail_range_mm(self) -> tuple[float, float]:
        """Y 레일의 범위. 판을 키우지 않도록 1랭크 중심부터 8랭크 중심까지만 쓴다."""
        return 0.0, 7 * self.square_size_mm

    def carry_profile(self, distance_mm: float) -> VelocityProfile:
        return VelocityProfile(distance_mm, self.v_carry, self.a_carry)

    def free_profile(self, distance_mm: float) -> VelocityProfile:
        return VelocityProfile(distance_mm, self.v_free, self.a_free)


@dataclass(frozen=True)
class VelocityProfile:
    """정지에서 정지까지 거리 distance를 가장 빨리 이동하는 속도 프로파일."""

    distance: float
    v_max: float
    accel: float

    @property
    def is_triangular(self) -> bool:
        """최고 속도에 닿기 전에 감속해야 하는 짧은 구간인가."""
        return self.distance < self.v_max**2 / self.accel

    @property
    def peak_velocity(self) -> float:
        return min(self.v_max, math.sqrt(self.distance * self.accel))

    @property
    def ramp_time(self) -> float:
        return self.peak_velocity / self.accel

    @property
    def cruise_time(self) -> float:
        if self.is_triangular:
            return 0.0
        return self.distance / self.v_max - self.ramp_time

    @property
    def duration(self) -> float:
        return 2 * self.ramp_time + self.cruise_time

    def position_at(self, t: float) -> float:
        """출발 후 t초에 지나온 거리."""
        if t <= 0:
            return 0.0
        if t >= self.duration:
            return self.distance
        if t < self.ramp_time:
            return self.accel * t**2 / 2
        if t <= self.ramp_time + self.cruise_time:
            return self.peak_velocity * (t - self.ramp_time / 2)
        return self.distance - self.accel * (self.duration - t) ** 2 / 2

    def time_at(self, position: float) -> float:
        """position까지 가는 데 걸리는 시간. position_at의 역함수."""
        if position <= 0:
            return 0.0
        if position >= self.distance:
            return self.duration
        ramp = self.peak_velocity**2 / (2 * self.accel)
        if position < ramp:
            return math.sqrt(2 * position / self.accel)
        if position <= self.distance - ramp:
            return self.ramp_time / 2 + position / self.peak_velocity
        return self.duration - math.sqrt(2 * (self.distance - position) / self.accel)


@dataclass(frozen=True)
class Leg:
    """헤드가 멈추지 않고 이어 가는 경로. transfer가 있으면 자석을 켜고 그 기물을 나른다."""

    waypoints: tuple[Point, ...]
    transfer: PieceTransfer | None = None


@dataclass(frozen=True)
class Collision:
    time_s: float  # 프로그램 시작부터 최소 중심 거리를 침범하는 순간까지
    position: Point  # 그 순간 운반 중인 기물의 위치
    carried: PieceTransfer
    obstacle: Location
    closest_mm: float  # 그 직선 구간을 계속 갔을 때의 최소 중심 거리


@dataclass(frozen=True)
class SimulationReport:
    """충돌이 나면 그 순간 멈추고 거기까지의 시간과 거리만 담는다."""

    carry_time_s: float
    free_time_s: float
    servo_time_s: float
    carry_distance_mm: float
    free_distance_mm: float
    corners: int
    min_center_distance_mm: float  # 운반 기물과 정지 기물의 최소 중심 거리
    collision: Collision | None
    placement: dict[Location, PieceSymbol]

    @property
    def total_time_s(self) -> float:
        return self.carry_time_s + self.free_time_s + self.servo_time_s

    @property
    def total_distance_mm(self) -> float:
        return self.carry_distance_mm + self.free_distance_mm


def simulate(
    legs: Sequence[Leg],
    placement: Mapping[Location, PieceSymbol],
    config: CoreXYPhysicsConfig,
) -> SimulationReport:
    """경로를 순서대로 실행해 소요 시간과 거리를 재고, 첫 충돌에서 멈춘다."""
    pieces = dict(placement)
    carry_time = free_time = servo_time = 0.0
    carry_distance = free_distance = 0.0
    corners = 0
    closest = math.inf
    collision: Collision | None = None
    head: Point | None = None

    for leg in legs:
        if not leg.waypoints:
            raise TrajectoryError("경로에 웨이포인트가 없습니다")
        if head is not None and math.dist(head, leg.waypoints[0]) > _EPS_MM:
            raise TrajectoryError(f"헤드가 {head}에서 {leg.waypoints[0]}로 순간이동합니다")
        head = leg.waypoints[-1]
        runs = straight_runs(leg.waypoints)
        corners += max(0, len(runs) - 1)

        if leg.transfer is None:
            for index, (start, end) in enumerate(runs):
                length = math.dist(start, end)
                free_distance += length
                free_time += config.free_profile(length).duration
                free_time += config.t_corner if index else 0.0
            continue

        _check_pickup(leg, leg.transfer, pieces, config)
        del pieces[leg.transfer.src]
        servo_time += config.t_servo
        for index, (start, end) in enumerate(runs):
            carry_time += config.t_corner if index else 0.0
            profile = config.carry_profile(math.dist(start, end))
            hit: tuple[float, Location, float] | None = None
            for location in pieces:
                center = config.position(location)
                distance = segment_distance(center, start, end)
                closest = min(closest, distance)
                if distance < config.min_center_distance_mm - _EPS_MM:
                    travelled = _entry_distance(
                        center, start, end, config.min_center_distance_mm
                    )
                    if hit is None or travelled < hit[0]:
                        hit = (travelled, location, distance)
            if hit is not None:
                travelled, obstacle, distance = hit
                carry_time += profile.time_at(travelled)
                carry_distance += travelled
                collision = Collision(
                    time_s=carry_time + free_time + servo_time,
                    position=_along(start, end, travelled),
                    carried=leg.transfer,
                    obstacle=obstacle,
                    closest_mm=distance,
                )
                break
            carry_time += profile.duration
            carry_distance += profile.distance
        if collision is not None:
            break
        servo_time += config.t_servo
        pieces[leg.transfer.dst] = leg.transfer.piece

    return SimulationReport(
        carry_time_s=carry_time,
        free_time_s=free_time,
        servo_time_s=servo_time,
        carry_distance_mm=carry_distance,
        free_distance_mm=free_distance,
        corners=corners,
        min_center_distance_mm=closest,
        collision=collision,
        placement=pieces,
    )


# --- 헤드별 타임라인과 2헤드 검증 --------------------------------------------

MotionKind = Literal["free", "yield", "lift", "carry", "lower"]


@dataclass(frozen=True)
class Motion:
    """헤드 하나가 직선 하나를 달리거나 멈춰서 서보를 움직이는 시간 구간.

    free는 빈손 이동, yield는 다른 브릿지에 길을 비켜 주는 빈손 이동이다. 타임라인에서
    Motion 사이의 빈 시간에는 헤드가 그 자리에 멈춰 있다.
    """

    kind: MotionKind
    start_s: float
    duration_s: float
    origin: Point
    end: Point
    profile: VelocityProfile | None = None  # None이면 정지
    transfer: PieceTransfer | None = None

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s

    def position_at(self, t: float) -> Point:
        if self.profile is None or self.profile.distance == 0:
            return self.origin
        return _along(self.origin, self.end, self.profile.position_at(t - self.start_s))

    def speed_at(self, t: float) -> float:
        if self.profile is None:
            return 0.0
        elapsed = min(max(t - self.start_s, 0.0), self.duration_s)
        ramp = self.profile.accel * min(elapsed, self.duration_s - elapsed)
        return min(self.profile.peak_velocity, ramp)


def timeline(
    legs: Sequence[Leg], config: CoreXYPhysicsConfig, start_s: float = 0.0
) -> list[Motion]:
    """simulate()와 같은 규칙으로 경로를 시간순 Motion으로 펼친다."""
    motions: list[Motion] = []
    clock = start_s

    def add(
        kind: MotionKind,
        duration: float,
        origin: Point,
        end: Point,
        profile: VelocityProfile | None = None,
        transfer: PieceTransfer | None = None,
    ) -> None:
        nonlocal clock
        motions.append(Motion(kind, clock, duration, origin, end, profile, transfer))
        clock += duration

    for leg in legs:
        first, last, moved = leg.waypoints[0], leg.waypoints[-1], leg.transfer
        kind: MotionKind = "free" if moved is None else "carry"
        if moved is not None:
            add("lift", config.t_servo, first, first, transfer=moved)
        for index, (origin, end) in enumerate(straight_runs(leg.waypoints)):
            if index and config.t_corner:
                add(kind, config.t_corner, origin, origin, transfer=moved)
            length = math.dist(origin, end)
            profile = (
                config.free_profile(length) if moved is None else config.carry_profile(length)
            )
            add(kind, profile.duration, origin, end, profile, moved)
        if moved is not None:
            add("lower", config.t_servo, last, last, transfer=moved)
    return motions


@dataclass(frozen=True)
class YTrack:
    """브릿지의 Y 좌표를 시간의 구간별 이차식으로 나타낸 것. 처음과 끝 밖에서는 정지해 있다.

    arcs의 (시작, 끝, y, v, a)는 그 구간에서 y + v·s + a·s²/2 (s = 시작부터 지난 시간)이다.
    """

    arcs: tuple[tuple[float, float, float, float, float], ...]

    @classmethod
    def of(cls, motions: Sequence[Motion], parked_y: float) -> Self:
        """motions가 비어 있으면 계속 parked_y에 있다."""
        arcs: list[tuple[float, float, float, float, float]] = []
        clock, y = -1e9, motions[0].origin[1] if motions else parked_y
        for motion in motions:
            profile = motion.profile
            if profile is None or motion.origin[1] == motion.end[1]:
                continue
            slope = (motion.end[1] - motion.origin[1]) / profile.distance
            speed, accel = slope * profile.peak_velocity, slope * profile.accel
            if motion.start_s > clock:
                arcs.append((clock, motion.start_s, y, 0.0, 0.0))
            ramp_end = motion.start_s + profile.ramp_time
            slow_down = motion.end_s - profile.ramp_time
            ramp = accel * profile.ramp_time**2 / 2
            arcs.append((motion.start_s, ramp_end, y, 0.0, accel))
            if slow_down > ramp_end:
                arcs.append((ramp_end, slow_down, y + ramp, speed, 0.0))
            clock, y = motion.end_s, motion.end[1]
            arcs.append((max(ramp_end, slow_down), clock, y - ramp, speed, -accel))
        arcs.append((clock, math.inf, y, 0.0, 0.0))
        return cls(tuple(arcs))


def min_bridge_gap(
    lower: YTrack,
    upper: YTrack,
    since: float,
    *,
    lower_delay: float = 0.0,
    upper_delay: float = 0.0,
    stop_below: float = -math.inf,
) -> float:
    """since부터 끝까지 upper와 lower의 Y 차이 중 최솟값.

    delay만큼 해당 트랙 전체를 늦춘다. 최솟값이 stop_below보다 작다고 밝혀지면 그 시점까지의
    값을 바로 돌려준다.
    """
    i = j = 0
    t, closest = since, math.inf
    while True:
        while lower.arcs[i][1] + lower_delay <= t:
            i += 1
        while upper.arcs[j][1] + upper_delay <= t:
            j += 1
        start_a, end_a, y_a, v_a, a_a = lower.arcs[i]
        start_b, end_b, y_b, v_b, a_b = upper.arcs[j]
        s_a, s_b = t - start_a - lower_delay, t - start_b - upper_delay
        gap = (y_b + v_b * s_b + a_b * s_b**2 / 2) - (y_a + v_a * s_a + a_a * s_a**2 / 2)
        closest = min(closest, gap)
        end = min(end_a + lower_delay, end_b + upper_delay)
        if math.isinf(end):
            return closest
        slope, accel, span = (v_b + a_b * s_b) - (v_a + a_a * s_a), a_b - a_a, end - t
        closest = min(closest, gap + slope * span + accel * span**2 / 2)
        if accel > 0 and 0 < -slope / accel < span:
            closest = min(closest, gap - slope**2 / (2 * accel))
        if closest < stop_below:
            return closest
        t = end


@dataclass(frozen=True)
class DualReport:
    total_time_s: float  # 마지막 기물을 내려놓을 때까지
    active_time_s: tuple[float, float]  # 헤드별로 움직이거나 서보를 쓴 시간
    min_center_distance_mm: float  # 운반 기물과 정지 기물의 최소 중심 거리
    min_bridge_gap_mm: float
    collisions: tuple[str, ...]
    placement: dict[Location, PieceSymbol]


def simulate_dual(
    timelines: tuple[Sequence[Motion], Sequence[Motion]],
    starts: tuple[Point, Point],
    placement: Mapping[Location, PieceSymbol],
    config: CoreXYPhysicsConfig,
) -> DualReport:
    """두 헤드의 타임라인을 검증한다. timelines[0]이 1랭크 쪽(H1), [1]이 8랭크 쪽(H2)이다.

    starts는 두 헤드가 처음에 서 있는 위치다. 한 번도 움직이지 않는 헤드도 간격에 영향을 준다.

    계획을 만든 쪽의 계산은 믿지 않고 타임라인만 보고 기물의 위치와 정지 시간을 다시 구한다.
    운반 중인 두 기물끼리는 브릿지 간격이 기물 간격보다 넓으므로 따로 보지 않아도 된다.
    """
    if config.min_bridge_gap_mm < config.min_center_distance_mm:
        raise ValueError("브릿지 최소 간격이 기물 최소 중심 거리보다 좁습니다")
    for motions, start in zip(timelines, starts, strict=True):
        _check_timeline(motions, start, config)

    # 기물이 자리에 멈춰 있는 시간. 내려오기 시작할 때부터 다 들어 올릴 때까지다.
    collisions: list[str] = []
    resting = {location: (piece, -math.inf) for location, piece in placement.items()}
    rests: list[tuple[Location, float, float]] = []
    released: dict[Location, float] = {}
    carries: list[tuple[PieceTransfer, list[Motion]]] = []
    groups = [group for motions in timelines for group in _carry_groups(motions)]
    for group in sorted(groups, key=lambda g: g[0].start_s):
        lift, lower = group[0], group[-1]
        transfer = lift.transfer
        assert transfer is not None
        piece, since = resting.pop(transfer.src, (None, 0.0))
        if piece != transfer.piece:
            raise TrajectoryError(f"{transfer.src}: {transfer.piece} 예상, 실제 {piece}")
        if released.pop(transfer.src, -math.inf) > lift.start_s + 1e-9:
            raise TrajectoryError(f"{transfer.src}: 내려놓기 전에 집으려 합니다")
        rests.append((transfer.src, since, lift.end_s))
        if transfer.dst in resting:
            collisions.append(f"{transfer.dst}가 비기 전에 {transfer.piece}를 가져왔습니다")
        resting[transfer.dst] = (transfer.piece, lower.start_s)
        released[transfer.dst] = lower.end_s
        carries.append((transfer, group[1:-1]))
    rests += [(location, since, math.inf) for location, (_, since) in resting.items()]

    closest = math.inf
    for transfer, motions in carries:
        for motion in motions:
            for location, since, until in rests:
                # 운반 중인 기물 자신이 멈춰 있던 시간은 운반 시간과 겹치지 않는다.
                begin, end = max(since, motion.start_s), min(until, motion.end_s)
                if end - begin <= 1e-9:
                    continue
                distance = segment_distance(
                    config.position(location),
                    motion.position_at(begin),
                    motion.position_at(end),
                )
                closest = min(closest, distance)
                if distance < config.min_center_distance_mm - _EPS_MM:
                    collisions.append(
                        f"{begin:.2f}초: {transfer.piece} {transfer.src}-{transfer.dst}가 "
                        f"{location}의 기물과 {distance:.1f}mm까지 접근"
                    )

    low, high = (
        YTrack.of(motions, start[1])
        for motions, start in zip(timelines, starts, strict=True)
    )
    return DualReport(
        total_time_s=max((g[-1].end_s for g in groups), default=0.0),
        active_time_s=(
            sum(m.duration_s for m in timelines[0]),
            sum(m.duration_s for m in timelines[1]),
        ),
        min_center_distance_mm=closest,
        min_bridge_gap_mm=min_bridge_gap(low, high, 0.0),
        collisions=tuple(collisions),
        placement={location: piece for location, (piece, _) in resting.items()},
    )


def _carry_groups(motions: Sequence[Motion]) -> list[list[Motion]]:
    """lift부터 lower까지를 기물 하나의 운반으로 묶는다."""
    groups: list[list[Motion]] = []
    for motion in motions:
        if motion.kind == "lift":
            groups.append([])
        if motion.transfer is not None:
            groups[-1].append(motion)
    return groups


def _check_timeline(
    motions: Sequence[Motion], start: Point, config: CoreXYPhysicsConfig
) -> None:
    bottom, top = config.rail_range_mm
    if motions and math.dist(motions[0].origin, start) > _EPS_MM:
        raise TrajectoryError(f"헤드가 {start}에서 {motions[0].origin}로 순간이동합니다")
    for before, after in zip(motions, motions[1:]):
        if after.start_s < before.end_s - 1e-9:
            raise TrajectoryError("한 헤드의 동작이 시간상 겹칩니다")
        if math.dist(before.end, after.origin) > _EPS_MM:
            raise TrajectoryError(f"헤드가 {before.end}에서 {after.origin}로 순간이동합니다")
    for motion in motions:
        for _, y in (motion.origin, motion.end):
            if not bottom - _EPS_MM <= y <= top + _EPS_MM:
                raise TrajectoryError(f"Y 레일의 범위를 벗어났습니다: {y:.1f}mm")
        if motion.kind in ("lift", "lower"):
            expected = config.t_servo
        elif motion.origin == motion.end:
            expected = config.t_corner
        else:
            length = math.dist(motion.origin, motion.end)
            carrying = motion.kind == "carry"
            profile = config.carry_profile if carrying else config.free_profile
            expected = profile(length).duration
        if abs(motion.duration_s - expected) > 1e-9:
            raise TrajectoryError(f"{motion.kind} 동작의 시간이 물리 상수와 다릅니다")


# --- 기하 --------------------------------------------------------------------


def straight_runs(waypoints: Sequence[Point]) -> list[tuple[Point, Point]]:
    """같은 방향으로 이어지는 웨이포인트를 합쳐, 멈추지 않고 달리는 직선 구간으로 나눈다."""
    runs: list[tuple[Point, Point]] = []
    for start, end in zip(waypoints, waypoints[1:]):
        if math.dist(start, end) <= _EPS_MM:
            continue
        if runs and _same_direction(runs[-1], (start, end)):
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    return runs


def segment_distance(point: Point, start: Point, end: Point) -> float:
    """점과 선분 사이의 최단 거리."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.dist(point, start)
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_sq
    t = min(1.0, max(0.0, t))
    return math.hypot(point[0] - start[0] - t * dx, point[1] - start[1] - t * dy)


def _check_pickup(
    leg: Leg,
    transfer: PieceTransfer,
    pieces: Mapping[Location, PieceSymbol],
    config: CoreXYPhysicsConfig,
) -> None:
    if pieces.get(transfer.src) != transfer.piece:
        raise TrajectoryError(
            f"{transfer.src}: {transfer.piece} 예상, 실제 {pieces.get(transfer.src)}"
        )
    for location, waypoint in (
        (transfer.src, leg.waypoints[0]),
        (transfer.dst, leg.waypoints[-1]),
    ):
        if math.dist(config.position(location), waypoint) > _EPS_MM:
            raise TrajectoryError(f"경로의 끝점 {waypoint}이 {location}의 중심이 아닙니다")


def _same_direction(first: tuple[Point, Point], second: tuple[Point, Point]) -> bool:
    ax, ay = first[1][0] - first[0][0], first[1][1] - first[0][1]
    bx, by = second[1][0] - second[0][0], second[1][1] - second[0][1]
    scale = math.hypot(ax, ay) * math.hypot(bx, by)
    return abs(ax * by - ay * bx) <= 1e-9 * scale and ax * bx + ay * by > 0


def _entry_distance(center: Point, start: Point, end: Point, radius: float) -> float:
    """start에서 출발해 center를 중심으로 한 원에 처음 들어가는 지점까지의 거리."""
    if math.dist(center, start) <= radius:
        return 0.0
    length = math.dist(start, end)
    ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
    along = (center[0] - start[0]) * ux + (center[1] - start[1]) * uy
    offset_sq = (center[0] - start[0]) ** 2 + (center[1] - start[1]) ** 2 - along**2
    return max(0.0, along - math.sqrt(max(0.0, radius**2 - offset_sq)))


def _along(start: Point, end: Point, distance: float) -> Point:
    ratio = distance / math.dist(start, end)
    return (
        start[0] + (end[0] - start[0]) * ratio,
        start[1] + (end[1] - start[1]) * ratio,
    )
