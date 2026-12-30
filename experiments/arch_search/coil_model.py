"""후보 C의 반칸 스텝 시간을 코일과 자석의 치수에서 구한다.

실행(저장소 폴더에서):
    python -m experiments.arch_search.coil_model

기물 밑의 자석을 자기 쌍극자로, PCB 나선 코일을 동심원 전류 고리의 묶음으로 보고
비오-사바르 법칙으로 가로 힘과 세로 힘을 계산한다. 그 힘으로 27.5mm 떨어진 기물을 끌어오는
운동 방정식을 적분하고, 운반 가속도 한계를 넘지 않도록 전류를 줄이며, 목표점을 지나기 전에
반대쪽 코일로 제동하는 대신 마찰과 전류 차단으로 멈춘다고 가정한다.

specs.py의 COIL_* 상수는 이 계산을 올림한 값이다. 실측값이 아니다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MU0 = 4e-7 * math.pi
GRAVITY = 9.81


@dataclass(frozen=True)
class CoilDesign:
    """8층 PCB, 2oz 동박. 지름 54mm 코일을 27.5mm 간격으로 놓으면 네 개가 겹치므로, 서로
    반칸씩 어긋난 네 묶음이 두 층씩 나눠 쓴다."""

    inner_radius_m: float = 4e-3
    outer_radius_m: float = 27e-3
    trace_width_m: float = 0.5e-3
    trace_gap_m: float = 0.2e-3
    copper_m: float = 70e-6
    layers: int = 2
    gap_m: float = 6.0e-3  # 아크릴 3mm + 펠트 0.5mm + 자석 중심까지 2.5mm
    supply_v: float = 24.0

    @property
    def radii(self) -> np.ndarray:
        pitch = self.trace_width_m + self.trace_gap_m
        return np.arange(self.inner_radius_m, self.outer_radius_m, pitch)

    @property
    def resistance_ohm(self) -> float:
        length = 2 * math.pi * float(self.radii.sum()) * self.layers
        return 1.72e-8 * 1.2 * length / (self.trace_width_m * self.copper_m)  # 60도에서 약 1.2배


@dataclass(frozen=True)
class Piece:
    mass_kg: float = 0.045  # 자석과 무게추를 넣은 50~95mm 기물
    magnet_diameter_m: float = 20e-3
    magnet_height_m: float = 5e-3
    remanence_t: float = 1.18  # N35
    friction_static: float = 0.20  # 펠트-아크릴
    friction_kinetic: float = 0.15

    @property
    def moment(self) -> float:
        volume = math.pi * (self.magnet_diameter_m / 2) ** 2 * self.magnet_height_m
        return self.remanence_t * volume / MU0


def field(design: CoilDesign, x: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """코일 축에서 x만큼 떨어지고 z만큼 위인 점의 1A당 (Bx, Bz)."""
    angle = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    step = 2 * math.pi / len(angle)
    bx = np.zeros_like(x)
    bz = np.zeros_like(x)
    for radius in design.radii:
        px, py = radius * np.cos(angle), radius * np.sin(angle)
        rx, ry = x[:, None] - px, -py
        cube = (rx**2 + ry**2 + z**2) ** 1.5
        tx, ty = -radius * np.sin(angle) * step, radius * np.cos(angle) * step
        bx += (ty * z / cube).sum(axis=1)
        bz += ((tx * ry - ty * rx) / cube).sum(axis=1)
    scale = MU0 / (4 * math.pi) * design.layers
    return bx * scale, bz * scale


@dataclass(frozen=True)
class StepResult:
    current_a: float
    power_w: float
    start_force_n: float
    move_s: float
    peak_accel_mm_s2: float
    peak_speed_mm_s: float


def simulate_step(
    design: CoilDesign, piece: Piece, current_a: float, distance_m: float = 27.5e-3,
    accel_limit: float = 2.4,
) -> StepResult | None:
    """정지한 기물이 distance만큼 떨어진 코일 중심까지 가서 멈추는 시간. 못 움직이면 None."""
    grid = np.linspace(0, distance_m + 5e-3, 200)
    h = 1e-5
    _, high = field(design, grid + h, design.gap_m)
    _, low = field(design, grid - h, design.gap_m)
    pull = -piece.moment * (high - low) / (2 * h)  # 중심 쪽으로 당기는 힘 / A
    _, up = field(design, grid, design.gap_m + h)
    _, down = field(design, grid, design.gap_m - h)
    press = -piece.moment * (up - down) / (2 * h)  # 아래로 누르는 힘 / A
    weight = piece.mass_kg * GRAVITY

    def drag(x: float, current: float, mu: float) -> float:
        return mu * max(0.0, weight + float(np.interp(x, grid, press)) * current)

    start = float(np.interp(distance_m, grid, pull)) * current_a
    if start <= drag(distance_m, current_a, piece.friction_static):
        return None
    dt, t, x, v = 1e-4, 0.0, distance_m, 0.0
    peak_a = peak_v = 0.0
    while x > 0 and t < 2.0:
        coast = piece.friction_kinetic * GRAVITY
        braking = v * v / (2 * coast) >= x  # 전류를 끊으면 마찰만으로 목표점에 선다
        if braking:
            a = -coast
        else:
            force = float(np.interp(x, grid, pull)) * current_a
            a = (force - drag(x, current_a, piece.friction_kinetic)) / piece.mass_kg
            a = min(a, accel_limit)  # 전류 제어로 운반 한계를 지킨다
        v += a * dt
        if v <= 0:
            break
        x -= v * dt
        t += dt
        peak_a, peak_v = max(peak_a, abs(a)), max(peak_v, v)
    return StepResult(
        current_a, current_a**2 * design.resistance_ohm, start, t, peak_a * 1e3, peak_v * 1e3
    )


def neighbour_force_n(piece: Piece, distance_m: float) -> float:
    """나란히 선 두 기물 자석이 서로 미는 힘(쌍극자 근사)."""
    return 3 * MU0 * piece.moment**2 / (4 * math.pi * distance_m**4)


def main() -> None:
    design, piece = CoilDesign(), Piece()
    grip = piece.friction_static * piece.mass_kg * GRAVITY
    print(f"코일 {len(design.radii) * design.layers}턴, {design.resistance_ohm:.1f}옴, "
          f"자석 모멘트 {piece.moment:.2f} A·m2, 정지 마찰 {grip * 1000:.0f}mN")
    for gap in (27.5e-3, 41e-3, 55e-3):
        print(f"  기물끼리 {gap * 1e3:.1f}mm: 반발 {neighbour_force_n(piece, gap) * 1000:.0f}mN")
    for current in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        result = simulate_step(design, piece, current)
        volts = current * design.resistance_ohm
        if result is None:
            print(f"  {current:.1f}A ({volts:.1f}V): 정지 마찰을 이기지 못함")
        else:
            print(f"  {current:.1f}A ({volts:.1f}V, {result.power_w:.0f}W): 출발 힘 "
                  f"{result.start_force_n * 1000:.0f}mN, 이동 {result.move_s:.3f}s, 최고 "
                  f"{result.peak_speed_mm_s:.0f}mm/s, {result.peak_accel_mm_s2:.0f}mm/s2")


if __name__ == "__main__":
    main()
