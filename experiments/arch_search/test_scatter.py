"""칸에서 벗어난 시작 배치: 생성기, 감사기, 플래너.

실행(저장소 폴더에서):
    python -m pytest experiments/arch_search -q
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import shutil
from collections import Counter
from typing import Any

import chess
import pytest

from experiments.arch_search import run, scatter
from experiments.arch_search.verify_physics import audit, audit_line, benchmark_position, starting

HOME = {chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()}


@pytest.mark.parametrize("kind", scatter.KINDS)
def test_positions_are_reproducible_and_legal(kind: str) -> None:
    for seed in (0, 1, 7):
        _, start, places = starting(seed, kind)
        assert starting(seed, kind)[1:] == (start, places)
        assert Counter(start.values()) == Counter([*HOME.values(), "Q", "q"])
        assert set(places) == {name for name in start if name.startswith("L")}
        nearest = min(math.dist(a, b) for a, b in itertools.combinations(places.values(), 2))
        assert nearest >= {"sparse": 55, "jitter": 31}.get(kind, 28)
        assert all(0 <= v <= 385 for point in places.values() for v in point)


def test_jitter_only_nudges_the_benchmark() -> None:
    _, placement = benchmark_position(3)
    made = scatter.place("jitter", 3, placement)
    squares = [s for s in placement if s[0].islower()]
    assert len(made.places) == len(squares)
    for square, (name, (x, y)) in zip(squares, made.places.items(), strict=True):
        assert made.start[name] == placement[square]
        center = 55 * (ord(square[0]) - ord("a")), 55 * (int(square[1]) - 1)
        assert math.dist((x, y), center) <= scatter.JITTER_MM + 0.01


def move(src: scatter.Point, dst: scatter.Point) -> dict[str, Any]:
    """후보 A의 첫 헤드가 src의 폰을 dst(e2)로 곧장 나르는 로그."""
    segments: list[list[Any]] = []

    def drive(t: float, a: scatter.Point, b: scatter.Point, acc: float) -> float:
        length = math.dist(a, b)
        half = math.sqrt(length / acc)
        ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        middle = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        segments.append(["L", t, half, *a, ux, uy, 0.0, acc])
        segments.append(["L", t + half, half, *middle, ux, uy, acc * half, -acc])
        return t + 2 * half

    up = drive(0.0, (0.0, 0.0), src, 1000)
    down = drive(up + 0.1, src, dst, 1500)
    return {
        "candidate": "A", "seed": 0,
        "actuators": [{"start": [0, 0], "segments": segments},
                      {"start": [0, 385], "segments": []}],
        "carries": [{"actuator": 0, "slot": 0, "piece": "P", "src": "L00", "dst": "e2",
                     "lift": [up, up + 0.1], "lower": [down, down + 0.1]}],
    }


def test_auditor_uses_its_own_coordinates() -> None:
    start = {("L00" if s == "e2" else s): p for s, p in HOME.items()}
    log = move((201.0, 120.0), (220.0, 55.0)) | {"initial": start}
    assert audit(log, start, "", {"L00": (201.0, 120.0)}).passed
    shifted = audit(log, start, "", {"L00": (202.0, 120.0)})
    assert any("밑에 멈춰 있지 않은" in v for v in shifted.violations)


def test_auditor_sees_loose_neighbours() -> None:
    start = {("L00" if s == "e2" else "L01" if s == "d2" else s): p for s, p in HOME.items()}
    log = move((201.0, 120.0), (220.0, 55.0)) | {"initial": start}
    near = audit(log, start, "", {"L00": (201.0, 120.0), "L01": (187.0, 85.0)})
    assert any("기물 충돌" in v and "L01" in v for v in near.violations)
    far = audit(log, start, "", {"L00": (201.0, 120.0), "L01": (180.0, 85.0)})
    assert not any("기물 충돌" in v for v in far.violations)
    assert any("최종 배치" in v for v in far.violations)  # d2 폰은 아직 제자리가 아니다


@pytest.mark.skipif(
    not (shutil.which("g++") or shutil.which("clang++") or importlib.util.find_spec("ziglang")),
    reason="C++20 컴파일러가 없습니다",
)
@pytest.mark.parametrize(
    ("key", "kind"),
    [*itertools.product(("A", "B", "D", "E1", "E2"), scatter.KINDS), ("C", "sparse")],
)
def test_planner_logs_pass_the_audit(key: str, kind: str) -> None:
    lines, _ = run.solve(key, (0, 1), {"iters": "2"}, 1, kind)
    for text in lines:
        report = audit_line(text, kind)
        assert report.passed, report.violations[:3]
        assert not audit_line(text).passed  # 기존 벤치마크의 시작 배치와는 다르다
    assert sorted(json.loads(text)["seed"] for text in lines) == [0, 1]


def test_coils_cannot_run_crowded_boards() -> None:
    with pytest.raises(ValueError, match="코일"):
        run.solve("C", (0,), {}, 1, "cluster")
