"""벤치마크 대표 국면의 이동 궤적을 리플레이 뷰어용 JSON으로 내보낸다.

실행(smart_chess 폴더에서):
    python tests/export_replay.py

500국면 벤치마크를 돌려 평균 시간, 최장 시간, 순환 교착 국면을 하나씩 고르고(기준은 보수
속도의 헤드 1개), 국면마다 속도 조건 세 가지와 헤드 1개, 2개의 실행을 모두 만든 뒤
- replay_data.json에 프레임별 궤적을 저장하고
- 같은 데이터를 web/replay_viewer.html 안에 압축해 넣는다. 브라우저는 file://로 연 페이지가
  옆의 JSON을 읽지 못하게 막으므로, 뷰어를 더블클릭만 해도 열리게 하려면 이 과정이 필요하다.

프레임은 일정 간격(--fps)에 더해 출발, 정지, 꺾임, 서보 동작, 다른 기물에 가장 가까워지는
순간에도 만든다. 따라서 프레임 사이를 직선으로 이어도 코너가 잘리지 않고, 프레임에 기록된
최소 여유폭의 최솟값은 물리 검증기가 계산한 값과 같다.

프레임의 head_positions, planned_path는 헤드 순서대로 하나씩 들어간다. min_clearance_mm은
운반 중인 기물과 다른 기물의 가장자리 사이 거리이며, 나르는 기물이 없으면 null이다.
current_speed_mm_s는 두 헤드 중 빠른 쪽의 속도다.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess

_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":  # 패키지를 설치하지 않고 스크립트로 실행하는 경우
    sys.path.insert(0, str(_ROOT))

from benchmark_motion import Planners, Result, generate_position, make_planners, run

from app.core.schemas import Location, PieceSymbol
from app.hardware.motion_optimizer import DUAL_HOME, HopKind
from app.hardware.physics_profile import (
    CoreXYPhysicsConfig,
    Motion,
    Point,
    simulate,
    simulate_dual,
    timeline,
)

FORMAT_VERSION = 1
_EMBEDDED = re.compile(
    r'(<script id="replay-data" type="application/octet-stream">)[^<]*(</script>)'
)

Json = dict[str, Any]


# --- 시나리오 선택 -----------------------------------------------------------


def pick_scenarios(outcomes: Mapping[int, Result]) -> list[tuple[str, str, int]]:
    """(id, 제목, seed). 같은 국면을 두 번 고르지 않으며, 교착 국면이 없으면 뺀다."""
    mean = statistics.fmean(r.optimized_s for r in outcomes.values())

    def from_mean(seed: int) -> float:
        return abs(outcomes[seed].optimized_s - mean)

    worst = max(outcomes, key=lambda s: outcomes[s].optimized_s)
    chosen = [("worst", "최장 시간 국면", worst)]
    if others := [s for s in outcomes if s != worst]:
        average = min(others, key=from_mean)
        chosen.insert(0, ("average", "평균 시간 국면", average))
        cyclic = [s for s in others if s != average and outcomes[s].evacuations]
        if cyclic:
            deadlock = min(cyclic, key=lambda s: (-outcomes[s].evacuations, from_mean(s)))
            chosen.append(("deadlock", "순환 교착 국면", deadlock))
    return chosen


# --- 궤적 --------------------------------------------------------------------


@dataclass(frozen=True)
class Performance:
    """헤드 하나 이상이 한 국면을 세팅하는 과정. 헤드 수와 관계없이 같은 모양이다."""

    timelines: tuple[Sequence[Motion], ...]
    kinds: tuple[Sequence[HopKind], ...]  # 헤드별 운반의 종류
    total_time_s: float
    min_center_distance_mm: float


def perform(placement: Mapping[Location, PieceSymbol], planners: Planners, heads: int) -> Performance:
    config = planners.single.config
    if heads == 1:
        plan = planners.single.optimize(placement)
        report = simulate(plan.legs, placement, config)
        if report.collision is not None:
            raise RuntimeError(f"충돌하는 계획은 내보낼 수 없습니다: {report.collision}")
        # 나중에 도착지에서 다시 집는다면 그 이동은 임시 대피다.
        sources = [t.src for t in plan.transfers]
        kinds: list[HopKind] = [
            "evacuation" if t.dst in sources[i + 1 :] else "final"
            for i, t in enumerate(plan.transfers)
        ]
        return Performance(
            (timeline(plan.legs, config),),
            (kinds,),
            report.total_time_s,
            report.min_center_distance_mm,
        )
    dual = planners.dual.optimize(placement)
    checked = simulate_dual(dual.timelines, dual.starts, placement, config)
    if checked.collisions or checked.min_bridge_gap_mm < config.min_bridge_gap_mm - 1e-6:
        raise RuntimeError(f"안전하지 않은 계획은 내보낼 수 없습니다: {checked.collisions}")
    return Performance(
        dual.timelines,
        tuple([m.kind for m in dual.moves if m.head == head] for head in (0, 1)),
        checked.total_time_s,
        checked.min_center_distance_mm,
    )


def build_run(
    placement: Mapping[Location, PieceSymbol],
    performance: Performance,
    config: CoreXYPhysicsConfig,
    fps: float,
) -> Json:
    """재생에 필요한 프레임과 이동 목록."""
    pieces = _piece_info(placement)
    moves = _moves(performance, pieces, config)
    clearance = performance.min_center_distance_mm - config.piece_diameter_mm
    return {
        "heads": len(performance.timelines),
        "total_time_s": round(performance.total_time_s, 4),
        "min_clearance_mm": None if math.isinf(clearance) else _mm(clearance),
        "moves": moves,
        "yields": [
            {
                "head": head,
                "t_start": round(motion.start_s, 4),
                "t_end": round(motion.end_s, 4),
                "path": [_xy(motion.origin), _xy(motion.end)],
            }
            for head, motions in enumerate(performance.timelines, 1)
            for motion in motions
            if motion.kind == "yield"
        ],
        "frames": _frames(performance, pieces, moves, config, fps),
    }


def _piece_info(placement: Mapping[Location, PieceSymbol]) -> dict[Location, Json]:
    """시작 위치별 기물 정보. id는 white_pawn_1처럼 종류마다 번호를 붙인다."""
    counts: Counter[PieceSymbol] = Counter()
    pieces: dict[Location, Json] = {}
    for location in sorted(placement):
        symbol = placement[location]
        counts[symbol] += 1
        piece = chess.Piece.from_symbol(symbol)
        color = "white" if piece.color == chess.WHITE else "black"
        kind = chess.piece_name(piece.piece_type)
        pieces[location] = {
            "id": f"{color}_{kind}_{counts[symbol]}",
            "type": kind,
            "color": color,
        }
    return pieces


def _moves(
    performance: Performance, pieces: Mapping[Location, Json], config: CoreXYPhysicsConfig
) -> list[Json]:
    """기물 하나를 옮기는 단위. 뷰어가 경로와 현재 동작을 표시하는 데 쓴다."""
    moves: list[Json] = []
    for head, (motions, kinds) in enumerate(
        zip(performance.timelines, performance.kinds, strict=True), 1
    ):
        approach: list[Motion] = []
        carry: list[Motion] = []
        remaining = iter(kinds)
        for motion in motions:
            if motion.kind == "free":
                approach.append(motion)
            elif motion.transfer is not None:
                carry.append(motion)
            if motion.kind != "lower" or motion.transfer is None:
                continue
            lift, route = carry[0], carry[1:-1]
            moves.append(
                {
                    "head": head,
                    "src": motion.transfer.src,
                    "dst": motion.transfer.dst,
                    "kind": next(remaining),
                    "t_start": round((approach or carry)[0].start_s, 4),
                    "t_lift": round(lift.start_s, 4),
                    "t_carry": round(lift.end_s, 4),
                    "t_lower": round(motion.start_s, 4),
                    "t_end": round(motion.end_s, 4),
                    "free_path": _path(approach or [lift]),
                    "carry_path": _path(route),
                }
            )
            approach, carry = [], []
    moves.sort(key=lambda move: move["t_lift"])
    location_of = {location: info["id"] for location, info in pieces.items()}
    for move in moves:
        move["piece_id"] = location_of[move["dst"]] = location_of.pop(move["src"])
    return moves


def _path(motions: Sequence[Motion]) -> list[list[float]]:
    return [_xy(motions[0].origin), *(_xy(motion.end) for motion in motions)]


def _frames(
    performance: Performance,
    pieces: Mapping[Location, Json],
    moves: Sequence[Json],
    config: CoreXYPhysicsConfig,
    fps: float,
) -> list[Json]:
    positions = {info["id"]: config.position(at) for at, info in pieces.items()}
    carried = [
        [move["piece_id"] for move in moves if move["head"] == head]
        for head in range(1, len(performance.timelines) + 1)
    ]
    end = performance.total_time_s
    times = {step / fps for step in range(math.ceil(end * fps))} | {0.0, end}
    # 멈추거나 꺾거나 속도가 바뀌는 순간을 넣어야 프레임 사이를 직선으로 이을 수 있다.
    for motions in performance.timelines:
        for motion in motions:
            ramp = motion.profile.ramp_time if motion.profile else 0.0
            times |= {motion.start_s, motion.start_s + ramp, motion.end_s - ramp, motion.end_s}
    times |= set(_closest_moments(performance, positions.values(), config))

    done = [0] * len(performance.timelines)  # 헤드별로 끝난 Motion의 수
    dropped = [0] * len(performance.timelines)  # 헤드별로 내려놓은 기물의 수
    frames: list[Json] = []
    for t in sorted(t for t in times if t <= end):
        heads: list[Json] = []
        held: set[str] = set()
        for index, motions in enumerate(performance.timelines):
            while done[index] < len(motions) and motions[done[index]].end_s <= t + 1e-9:
                if motions[done[index]].kind == "lower":
                    positions[carried[index][dropped[index]]] = motions[done[index]].end
                    dropped[index] += 1
                done[index] += 1
            following = motions[done[index]] if done[index] < len(motions) else None
            # 다음 동작이 아직 시작되지 않았으면 그 출발점에 멈춰 있다.
            active = following if following and following.start_s <= t + 1e-9 else None
            if active is not None:
                at = active.position_at(t)
            elif following is not None:
                at = following.origin
            else:
                at = motions[-1].end if motions else config.position(DUAL_HOME[index])
            magnet_on = active is not None and active.kind in ("carry", "lower")
            if magnet_on:
                piece = carried[index][dropped[index]]
                positions[piece] = at
                held.add(piece)
            heads.append(
                {
                    "id": index + 1,
                    "x": _mm(at[0]),
                    "y": _mm(at[1]),
                    "magnet_on": magnet_on,
                    "speed_mm_s": round(active.speed_at(t), 1) if active else 0,
                }
            )
        gaps = [
            math.dist(positions[piece], position)
            for piece in held
            for other, position in positions.items()
            if other != piece
        ]
        frame = {
            "t": round(t, 4),
            "head_positions": heads,
            "piece_positions": [
                {**info, "x": _mm(positions[info["id"]][0]), "y": _mm(positions[info["id"]][1])}
                for info in pieces.values()
            ],
            "planned_path": [
                next(
                    (
                        move["carry_path"]
                        for move in moves
                        if move["head"] == head["id"] and move["t_start"] <= t < move["t_end"]
                    ),
                    [],
                )
                for head in heads
            ],
            "min_clearance_mm": _mm(min(gaps) - config.piece_diameter_mm) if gaps else None,
            "current_speed_mm_s": max(head["speed_mm_s"] for head in heads),
        }
        if frames and frames[-1]["t"] == frame["t"]:
            frames.pop()
        frames.append(frame)
    return frames


def _closest_moments(
    performance: Performance, starts: Iterable[Point], config: CoreXYPhysicsConfig
) -> Iterator[float]:
    """운반 중인 기물의 최소 중심 거리가 나올 수 있는 시각."""
    sites = set(starts) | {
        config.position(motion.transfer.dst)
        for motions in performance.timelines
        for motion in motions
        if motion.transfer is not None
    }
    near = performance.min_center_distance_mm + 0.01  # 더 멀리 지나가는 자리는 볼 필요가 없다
    for motions in performance.timelines:
        for motion in motions:
            if motion.kind != "carry" or motion.profile is None or not motion.profile.distance:
                continue
            length = motion.profile.distance
            ux = (motion.end[0] - motion.origin[0]) / length
            uy = (motion.end[1] - motion.origin[1]) / length
            for x, y in sites:
                dx, dy = x - motion.origin[0], y - motion.origin[1]
                along = dx * ux + dy * uy
                if 0 < along < length and abs(dx * uy - dy * ux) < near:
                    yield motion.start_s + motion.profile.time_at(along)


def _mm(value: float) -> float:
    rounded = round(value, 2)
    return int(rounded) if rounded == int(rounded) else rounded


def _xy(point: Point) -> list[float]:
    return [_mm(point[0]), _mm(point[1])]


# --- 파일 --------------------------------------------------------------------


def build_replay(
    scenarios: Sequence[tuple[str, str, int]], config: CoreXYPhysicsConfig, fps: float
) -> Json:
    planners = make_planners(config)
    slots = [f"{prefix}{i:02d}" for prefix in "WB" for i in range(16)]
    built: list[Json] = []
    for identifier, title, seed in scenarios:
        position = generate_position(seed, planners["보수"].single)
        runs = []
        for speed, pair in planners.items():
            changed = pair.single.config
            for heads in (1, 2):
                performance = perform(position.placement, pair, heads)
                run_data = build_run(position.placement, performance, changed, fps)
                limits = {k: getattr(changed, k) for k in ("v_carry", "a_carry", "t_servo")}
                runs.append({"speed": speed, "limits": limits, **run_data})
        built.append(
            {
                "id": identifier,
                "title": title,
                "phase": position.phase,
                "seed": seed,
                "fen": position.fen,
                "runs": runs,
            }
        )
    return {
        "version": FORMAT_VERSION,
        "config": config.model_dump(),
        "sites": {s: _xy(config.position(s)) for s in (*chess.SQUARE_NAMES, *slots)},
        "scenarios": built,
    }


def embed(html: str, payload: str) -> str:
    """뷰어 HTML의 데이터 자리에 JSON을 gzip+base64로 넣는다."""
    packed = base64.b64encode(gzip.compress(payload.encode(), mtime=0)).decode()
    result, count = _EMBEDDED.subn(lambda m: m[1] + packed + m[2], html)
    if count != 1:
        raise ValueError('뷰어에 <script id="replay-data"> 자리가 하나 있어야 합니다')
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="리플레이 뷰어용 데이터 내보내기")
    parser.add_argument("--count", type=int, default=500, help="벤치마크 국면 수")
    parser.add_argument("--seed", type=int, default=0, help="첫 국면의 시드")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--fps", type=float, default=10.0, help="초당 기본 프레임 수")
    parser.add_argument("--config", type=Path, help="CoreXYPhysicsConfig JSON 파일")
    parser.add_argument("--out", type=Path, default=_ROOT / "replay_data.json")
    parser.add_argument("--viewer", type=Path, default=_ROOT / "web" / "replay_viewer.html")
    args = parser.parse_args(argv)
    config = (
        CoreXYPhysicsConfig.from_json(args.config)
        if args.config is not None
        else CoreXYPhysicsConfig()
    )

    results = run(args.count, args.seed, args.workers, config)
    outcomes = {args.seed + i: r for i, r in enumerate(results) if r is not None}
    replay = build_replay(pick_scenarios(outcomes), config, args.fps)
    payload = json.dumps(replay, ensure_ascii=False, separators=(",", ":"))
    args.out.write_text(payload, encoding="utf-8", newline="\n")
    html = embed(args.viewer.read_text(encoding="utf-8"), payload)
    args.viewer.write_text(html, encoding="utf-8", newline="\n")

    for scenario in replay["scenarios"]:
        expected = outcomes[scenario["seed"]].variants
        print(f"{scenario['title']} (seed {scenario['seed']}, {scenario['phase']})")
        for each in scenario["runs"]:
            variant = expected[each["speed"], each["heads"]]
            if variant is None or abs(variant.seconds - each["total_time_s"]) > 1e-3:
                raise RuntimeError("리플레이와 벤치마크의 시간이 다릅니다")
            print(
                f"  {each['speed']} 헤드 {each['heads']}개: {each['total_time_s']:.1f}초, "
                f"운반 {len(each['moves'])}회, 최소 간격 {each['min_clearance_mm']}mm, "
                f"프레임 {len(each['frames'])}개"
            )
    if len(replay["scenarios"]) < 3:
        print("순환 교착 국면이 없어 뺐습니다. --count를 늘려 보세요.")
    print(f"{args.out} ({len(payload.encode()) / 1e6:.1f}MB), {args.viewer} 저장")
    return 0


if __name__ == "__main__":
    sys.exit(main())
