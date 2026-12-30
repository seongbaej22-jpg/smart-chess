"""칸의 중심에서 벗어난 시작 배치를 만든다.

기존 벤치마크의 기물은 모두 칸의 정중앙에 있다. 여기서는 사람이 흐트러뜨린 판을 흉내 낸다.
칸에 있지 않은 기물의 자리에는 L00, L01, ... 이름을 붙이고 좌표를 따로 둔다. 좌표는 배치 종류와
번호만으로 정해지므로 감사기가 로그를 믿지 않고 다시 만들 수 있다.

    jitter   기존 벤치마크 국면에서 판 위의 기물을 저마다 최대 12mm 밀어 놓은 것
    cluster  32개가 판 한가운데에 뒤섞여 몰려 있는 것
    uniform  32개가 판 전체에 뒤섞여 흩어져 있는 것
    sparse   uniform과 같지만 기물끼리 한 칸(55mm) 이상 떨어져 있는 것

가정: 모든 기물은 똑바로 서 있고, 기물의 위치와 종류를 정확히 안다. 서로 닿아 있거나 넘어진 기물은
없다. 레일과 로봇이 갈 수 있는 곳이 1랭크 중심부터 8랭크 중심까지라서 시작 위치도 a1~h8 칸 중심을
잇는 사각형 안으로 제한한다. jitter에서 이 밖으로 밀려난 기물은 경계로 옮긴다.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

Point = tuple[float, float]

BOARD_MM = 385.0  # a1 중심에서 h8 중심까지
CENTER = BOARD_MM / 2
JITTER_MM = 12.0  # 이웃한 두 기물이 마주 보고 밀려도 중심 거리가 31mm 남는다
CLUSTER_SIGMA_MM = 60.0
NEAREST_MM = 28.0  # 외경 22mm 기물 사이에 6mm 틈
SPARSE_MM = 55.0
SPARES = {"W00": "Q", "B00": "q"}
ARMY = "RNBQKBNR" + "P" * 8

KINDS = ("jitter", "cluster", "uniform", "sparse")


@dataclass(frozen=True)
class Scatter:
    start: dict[str, str]  # 자리 이름 -> 기물
    places: dict[str, Point]  # L로 시작하는 자리의 좌표


def place(kind: str, seed: int, placement: Mapping[str, str]) -> Scatter:
    """kind 종류의 seed번 배치. placement는 jitter가 밀어 놓을 벤치마크 국면이다."""
    rng = random.Random(f"{kind}:{seed}")
    if kind == "jitter":
        return _jitter(rng, placement)
    if kind not in KINDS:
        raise ValueError(f"모르는 배치 종류: {kind}")
    army = list(ARMY + ARMY.lower())
    rng.shuffle(army)
    points = _spread(rng, len(army), SPARSE_MM if kind == "sparse" else NEAREST_MM,
                     CLUSTER_SIGMA_MM if kind == "cluster" else None)
    names = [f"L{i:02d}" for i in range(len(army))]
    return Scatter(dict(zip(names, army)) | SPARES, dict(zip(names, points)))


def _jitter(rng: random.Random, placement: Mapping[str, str]) -> Scatter:
    start: dict[str, str] = {}
    places: dict[str, Point] = {}
    for location, piece in placement.items():
        if not location[0].islower():
            start[location] = piece  # 대피소의 기물은 기계가 내려놓았으므로 제자리에 있다
            continue
        radius, angle = JITTER_MM * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        x = (ord(location[0]) - ord("a")) * 55.0 + radius * math.cos(angle)
        y = (int(location[1]) - 1) * 55.0 + radius * math.sin(angle)
        name = f"L{len(places):02d}"
        start[name] = piece
        places[name] = _inside(x, y)
    return Scatter(start, places)


def _spread(rng: random.Random, count: int, nearest: float, sigma: float | None) -> list[Point]:
    """서로 nearest 이상 떨어진 점을 하나씩 던져 넣는다. 더 들어갈 자리가 없으면 처음부터 다시 한다."""
    while True:
        points: list[Point] = []
        for _ in range(20000):
            if sigma is None:
                x, y = rng.uniform(0, BOARD_MM), rng.uniform(0, BOARD_MM)
            else:
                x, y = rng.gauss(CENTER, sigma), rng.gauss(CENTER, sigma)
            point = _inside(x, y)
            if math.dist(point, (x, y)) < 0.01 and all(
                math.dist(point, other) >= nearest for other in points
            ):
                points.append(point)
                if len(points) == count:
                    return points


def _inside(x: float, y: float) -> Point:
    return round(min(max(x, 0.0), BOARD_MM), 2), round(min(max(y, 0.0), BOARD_MM), 2)
