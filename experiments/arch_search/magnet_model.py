"""브릿지와 로봇 후보(A, B, D, E1, E2)에서 쓸 수 있는 기물 자석의 크기를 구한다.

실행(저장소 폴더에서):
    python -m experiments.arch_search.magnet_model

감사기는 기물끼리 외경 + 3mm, 즉 중심 거리 25mm까지 접근하는 것을 허용한다. 자석이 너무 세면
그 거리에서 멈춰 있는 이웃 기물이 밀려나고, 너무 약하면 나르던 기물을 놓친다. 자석을 모두
쌍극자로 보고 세 가지를 확인한다.
    1. 나르는 기물과 캐리지의 자석이 25mm 옆 기물을 미는 힘 < 정지 마찰
    2. 캐리지가 기물을 옆으로 잡아 두는 힘 > 2,400mm/s2로 밀 때 필요한 힘
    3. 내려 둔 자석 위를 지나가는 기물이 받는 힘 < 정지 마찰 (자석이 여러 개인 B와 E2)

칸에서 벗어난 배치(scatter.py)에서는 이웃이 여럿이므로, 미는 힘을 모두 더해도 가만히 서 있을 수
있는지도 확인한다.

실측값이 아니다. 기물 무게와 마찰은 coil_model.py와 같은 가정이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from experiments.arch_search import scatter, specs
from experiments.arch_search.coil_model import GRAVITY, MU0, Piece

CLOSEST_M = 25e-3  # 감사기가 허용하는 가장 가까운 중심 거리
BOARD_M = 4.5e-3  # 아크릴 3mm + 펠트 0.5mm + 판과 캐리지 자석 사이의 틈 1mm
STROKE_M = 15e-3  # 길이 15mm 서보 혼을 60도 돌렸을 때의 승강 거리


def side_force(moment: float, x: float, z: float) -> float:
    """수직으로 선 같은 방향의 두 쌍극자가 옆으로 x, 위아래로 z 떨어져 있을 때 옆으로 미는 힘."""

    def energy(at: float) -> float:
        r2 = at * at + z * z
        return float(MU0 * moment**2 / (4 * math.pi) * (r2 - 3 * z * z) / r2**2.5)

    h = 1e-6
    return -(energy(x + h) - energy(x - h)) / (2 * h)


@dataclass(frozen=True)
class Check:
    push_n: float  # 이웃 기물을 미는 힘
    hold_n: float  # 옆으로 붙잡는 최대 힘
    parked_n: float  # 내려 둔 자석이 지나가는 기물을 당기는 최대 힘


def check(piece: Piece) -> Check:
    apart = BOARD_M + piece.magnet_height_m
    sweep = np.linspace(1e-4, 40e-3, 400)
    return Check(
        push_n=abs(side_force(piece.moment, CLOSEST_M, 0.0))
        + abs(side_force(piece.moment, CLOSEST_M, apart)),
        hold_n=max(abs(side_force(piece.moment, float(x), apart)) for x in sweep),
        parked_n=max(abs(side_force(piece.moment, float(x), apart + STROKE_M)) for x in sweep),
    )


def crowding(piece: Piece, kind: str, carriage: bool, positions: int = 30) -> list[float]:
    """배치 kind에서 기물마다 받는 힘(N). carriage면 가장 가까운 이웃 밑에 캐리지의 자석이 올라와 있다."""
    apart, forces = BOARD_M + piece.magnet_height_m, []
    for seed in range(positions):
        points = list(scatter.place(kind, seed, {}).places.values())
        for x, y in points:
            near = sorted((math.dist((x, y), other), other) for other in points)[1:]
            fx = fy = 0.0
            for i, (d, other) in enumerate(near):
                force = side_force(piece.moment, d / 1000, 0.0)
                force += side_force(piece.moment, d / 1000, apart) if carriage and i == 0 else 0.0
                fx += force * (x - other[0]) / d
                fy += force * (y - other[1]) / d
            forces.append(math.hypot(fx, fy))
    return forces


def main() -> None:
    base = Piece()
    grip = base.friction_static * base.mass_kg * GRAVITY
    need = base.mass_kg * specs.A_CARRY / 1000 + base.friction_kinetic * base.mass_kg * GRAVITY
    print(f"정지 마찰 {grip * 1000:.0f}mN, 나르는 데 필요한 힘 {need * 1000:.0f}mN")
    for diameter, height in ((20, 5), (12, 3), (10, 5), (10, 3), (10, 2), (8, 3)):
        piece = replace(base, magnet_diameter_m=diameter / 1000, magnet_height_m=height / 1000)
        c = check(piece)
        ok = c.push_n < grip and c.hold_n > 2 * need and c.parked_n < grip
        print(f"  지름 {diameter}x{height}mm: 이웃을 미는 힘 {c.push_n * 1000:.0f}mN, "
              f"붙잡는 힘 {c.hold_n * 1000:.0f}mN, 내려 둔 자석 {c.parked_n * 1000:.0f}mN "
              f"-> {'가능' if ok else '불가'}")
    small = replace(base, magnet_diameter_m=0.010, magnet_height_m=0.003)
    for name, piece, carriage in (
        ("지름 10x3mm(A, B, D, E1, E2)", small, True),
        ("지름 20x5mm(C)", base, False),
    ):
        for kind in ("cluster", "uniform", "sparse"):
            forces = crowding(piece, kind, carriage)
            slid = sum(f > grip for f in forces) / len(forces)
            print(f"  {kind}, {name}: 받는 힘 최대 {max(forces) * 1000:.0f}mN, 밀려나는 기물 {slid:.0%}")


if __name__ == "__main__":
    main()
