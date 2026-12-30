"""감사를 통과한 로그를 리플레이 뷰어의 JSON으로 바꾼다.

실행(저장소 폴더에서):
    python -m experiments.arch_search.replay C B
    python -m experiments.arch_search.replay C B --also E2 E1 D A A0 --scattered

후보마다 timelines/<키>_endgame.json을 저장한다. 형식은 tests/export_replay.py가 만드는
replay_data.json과 같아서 web/replay_viewer.html의 'JSON 열기'로 바로 볼 수 있다. 그 뷰어는
Y 레일 갠트리만 그리므로, 구동 방식에 맞는 그림으로 바꾼 사본을 viewer.html로 함께 만들고
데이터를 넣어 둔다. 더블클릭하면 열린다.

대표 국면은 비교할 후보 모두에서 종반 평균에 가장 가까운 종반 국면이다. --scattered를 주면
칸에서 벗어난 배치(scatter.py)도 종류마다 평균에 가장 가까운 국면 하나씩을 viewer.html에 넣는다.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np

from app.hardware.physics_profile import CoreXYPhysicsConfig
from experiments.arch_search import scatter, specs
from experiments.arch_search.verify_physics import (
    PIECE_DIAMETER,
    PIECE_MARGIN,
    Floats,
    Track,
    _track,
    _velocities,
    audit,
    benchmark_position,
    read_logs,
    site,
    starting,
)
from export_replay import FORMAT_VERSION, embed

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
OUT = HERE / "timelines"
WEB = HERE.parents[1] / "web" / "replay_viewer.html"
SCATTERED = {
    "cluster": "한가운데에 몰린 배치",
    "jitter": "칸 안에서 어긋난 대국",
    "uniform": "판 전체에 흩어진 배치",
    "sparse": "서로 55mm 이상 떨어져 흩어진 배치",
}
SLOTS = [f"{prefix}{i:02d}" for prefix in "WB" for i in range(16)]

Json = dict[str, Any]


def by_seed(path: Path) -> dict[int, Json]:
    return {int(log["seed"]): log for log in read_logs(path)}


def endgames(key: str) -> dict[int, Json]:
    logs = by_seed(LOGS / f"{key}.jsonl.gz")
    return {seed: log for seed, log in logs.items() if benchmark_position(seed)[0] == "종반"}


def seconds(log: Json) -> float:
    return max(float(c["lower"][1]) for c in log["carries"])


def representative(logs: Sequence[Mapping[int, Json]]) -> int:
    """모든 후보에서 자기 평균과의 차이가 가장 작은 국면."""
    means = [statistics.fmean(map(seconds, each.values())) for each in logs]
    return min(
        set.intersection(*(set(each) for each in logs)),
        key=lambda s: max(abs(seconds(each[s]) / m - 1) for each, m in zip(logs, means)),
    )


# --- 화면용 구동기 -----------------------------------------------------------


class Head:
    """뷰어에 점 하나로 그리는 자석. 자석이 여러 개인 캐리지는 자석마다 하나씩이다."""

    def __init__(self, track: Track, offset: tuple[float, float], carries: list[Json]) -> None:
        self.track, self.offset, self.carries = track, np.array(offset), carries

    def at(self, t: Floats) -> Floats:
        moved: Floats = self.track.positions(t) + self.offset
        return moved

    def speed(self, t: Floats) -> Floats:
        out = np.zeros(len(t))
        for kind, row in zip(self.track.kinds, self.track.data):
            inside = (t >= row[0]) & (t < row[0] + row[1])
            if kind == "L":
                out[inside] = np.abs(row[6] + row[7] * (t[inside] - row[0]))
            elif inside.any():
                out[inside] = float(np.hypot(*_velocities(kind, row)[0]))
        return out

    def loaded(self, t: Floats) -> Floats:
        on = np.zeros(len(t))
        for c in self.carries:
            on[(t >= c["lift"][1] - 1e-9) & (t < c["lower"][1] - 1e-9)] = 1
        return on


def heads_of(log: Json, spec: specs.Spec) -> list[Head]:
    tracks = [_track(raw, "", []) for raw in log["actuators"]]
    carries = sorted(log["carries"], key=lambda c: float(c["lift"][0]))
    if spec.kind != "coil":
        return [
            Head(track, offset, [c for c in carries if (c["actuator"], c["slot"]) == (i, slot)])
            for i, track in enumerate(tracks)
            for slot, offset in enumerate(spec.slot_offsets)
        ]
    # 코일 어레이에는 헤드가 없다. 시간이 겹치지 않는 이동을 한 줄로 묶어 점 하나로 보여 준다.
    lanes: list[list[Json]] = []
    for carry in carries:
        free = [lane for lane in lanes if lane[-1]["lower"][1] < carry["lift"][0] - 0.01]
        if free:
            free[0].append(carry)
        else:
            lanes.append([carry])
    heads = []
    for lane in lanes:
        parts = [tracks[c["actuator"]] for c in lane]
        kinds = [kind for part in parts for kind in part.kinds]
        joined = Track(parts[0].start, kinds, np.concatenate([part.data for part in parts]))
        heads.append(Head(joined, (0.0, 0.0), lane))
    return heads


# --- 뷰어 형식 ---------------------------------------------------------------


def mm(value: float) -> float:
    rounded = round(float(value), 2)
    return int(rounded) if rounded == int(rounded) else rounded


def path(head: Head, start: float, end: float) -> list[list[float]]:
    """start부터 end까지 지나는 꼭짓점. 원호는 네 조각으로 나눈다."""
    times = [start, end]
    for kind, row in zip(head.track.kinds, head.track.data):
        times += [row[0] + row[1] * k / 4 for k in (range(5) if kind == "A" else (0, 4))]
    chosen = np.array(sorted(t for t in times if start <= t <= end))
    points: list[list[float]] = []
    for x, y in head.at(chosen):
        point = [mm(x), mm(y)]
        if not points or point != points[-1]:
            points.append(point)
    return points


def moves_of(heads: Sequence[Head], ids: dict[str, str]) -> tuple[list[Json], list[Json]]:
    """기물을 옮기는 단위와, 다른 구동기에 길을 비켜 준 빈손 이동."""
    moves: list[Json] = []
    yields: list[Json] = []
    for number, head in enumerate(heads, 1):
        clock = 0.0
        for carry in head.carries:
            lift, up = map(float, carry["lift"])
            trips: list[list[float]] = []  # 앞일을 마친 뒤 이번에 집기 전까지의 이동
            for row in head.track.data:
                if row[0] >= clock - 1e-6 and row[0] + row[1] <= lift + 1e-6:
                    if trips and row[0] <= trips[-1][1] + 1e-3:
                        trips[-1][1] = row[0] + row[1]
                    else:
                        trips.append([row[0], row[0] + row[1]])
            approach = trips.pop() if trips and trips[-1][1] > lift - 0.5 else [lift, lift]
            for a, b in trips:
                yields.append({"head": number, "t_start": round(a, 4), "t_end": round(b, 4),
                               "path": path(head, a, b)})
            lower, clock = map(float, carry["lower"])
            moves.append({
                "head": number, "src": carry["src"], "dst": carry["dst"], "kind": "final",
                "t_start": round(approach[0], 4), "t_lift": round(lift, 4), "t_carry": round(up, 4),
                "t_lower": round(lower, 4), "t_end": round(clock, 4),
                "free_path": path(head, *approach), "carry_path": path(head, up, lower),
            })
    moves.sort(key=lambda m: m["t_lift"])
    where = dict(ids)
    last: dict[str, Json] = {}
    for move in moves:
        piece = where.pop(move["src"])
        move["piece_id"] = where[move["dst"]] = piece
        if (before := last.get(piece)) is not None:
            before["kind"] = "evacuation" if before["head"] == move["head"] else "handoff"
        last[piece] = move
    return moves, yields


def build_run(log: Json, fps: float, kind: str = "") -> Json:
    spec = specs.SPECS[log["candidate"]]
    phase, start, loose = starting(int(log["seed"]), kind)
    report = audit(log, start, phase, loose)
    if not report.passed:
        raise RuntimeError(f"감사를 통과하지 못한 로그입니다: {report.violations[0]}")
    pieces: list[Json] = []
    ids: dict[str, str] = {}
    for location in sorted(start):
        piece = chess.Piece.from_symbol(start[location])
        color, name = ("white" if piece.color else "black"), chess.piece_name(piece.piece_type)
        number = 1 + sum(p["type"] == name and p["color"] == color for p in pieces)
        ids[location] = f"{color}_{name}_{number}"
        pieces.append({"id": ids[location], "type": name, "color": color})
    heads = heads_of(log, spec)
    moves, yields = moves_of(heads, ids)

    end = report.seconds
    fine = np.arange(0.0, end, 0.004)
    order = {info["id"]: i for i, info in enumerate(pieces)}
    located = [site(location, loose) for location in sorted(start)]

    def places(t: Floats) -> tuple[Floats, Floats]:
        """기물마다의 좌표(기물, 시각, 2)와, 운반 중인 기물에서 가장 가까운 기물까지의 거리."""
        spots = np.repeat(np.array(located)[:, None, :], len(t), axis=1)
        carried = np.zeros((len(pieces), len(t)), dtype=bool)
        for move in moves:
            i, held = order[move["piece_id"]], (t >= move["t_carry"]) & (t < move["t_lower"])
            spots[i, held] = heads[move["head"] - 1].at(t[held])
            spots[i, t >= move["t_lower"]] = site(move["dst"])
            carried[i] |= held
        nearest = np.full(len(t), math.inf)
        for i in range(len(pieces)):
            if carried[i].any():
                gap = np.hypot(*np.moveaxis(spots - spots[i], -1, 0))
                gap[i] = math.inf
                nearest[carried[i]] = np.minimum(nearest, np.min(gap, axis=0))[carried[i]]
        return spots, nearest

    # 일정 간격에 더해 동작이 바뀌는 순간과 기물이 가장 가까워지는 순간에 프레임을 둔다.
    times = {0.0, end, *(k / fps for k in range(math.ceil(end * fps)))}
    for head in heads:
        for kind, row in zip(head.track.kinds, head.track.data):
            times |= {float(row[0] + row[1] * k) for k in ((0, 0.5, 1) if kind == "A" else (0, 1))}
    for move in moves:
        times |= {move["t_lift"], move["t_carry"], move["t_lower"], move["t_end"]}
    close = places(fine)[1]
    dips = [k for k in range(1, len(fine) - 1) if close[k] <= min(close[k - 1], close[k + 1])]
    times |= {float(fine[k]) for k in dips if close[k] < 40}
    grid = np.array(sorted({round(t, 4) for t in times if 0 <= t <= end} | {round(end, 4)}))

    spots, nearest = places(grid)
    at = [head.at(grid) for head in heads]
    speed = [head.speed(grid) for head in heads]
    loaded = [head.loaded(grid) for head in heads]
    frames = []
    for k, t in enumerate(grid):
        gap = nearest[k]
        active: list[list[list[float]]] = [
            next((m["carry_path"] for m in moves if m["head"] == n and m["t_start"] <= t < m["t_end"]), [])
            for n in range(1, len(heads) + 1)
        ]
        frames.append({
            "t": round(float(t), 4),
            "head_positions": [
                {"id": n + 1, "x": mm(at[n][k][0]), "y": mm(at[n][k][1]),
                 "magnet_on": bool(loaded[n][k]), "speed_mm_s": round(float(speed[n][k]), 1)}
                for n in range(len(heads))
            ],
            "piece_positions": [
                {**info, "x": mm(spots[i, k, 0]), "y": mm(spots[i, k, 1])}
                for i, info in enumerate(pieces)
            ],
            "planned_path": active,
            "min_clearance_mm": None if math.isinf(gap) else mm(gap - PIECE_DIAMETER),
            "current_speed_mm_s": round(max(float(s[k]) for s in speed), 1),
        })
    return {
        "speed": spec.key,  # 기존 뷰어는 '헤드 N개 · C'처럼 보여 준다
        "limits": {"v_carry": specs.V_CARRY, "a_carry": specs.A_CARRY, "t_servo": spec.t_lift},
        "drive": {"kind": spec.kind, "axis": spec.axis, "gap": spec.gap, "slots": len(spec.slots), "key": spec.key,
                  "title": f"{spec.key}. {spec.title}"},
        "heads": len(heads),
        "total_time_s": round(end, 4),
        "min_clearance_mm": mm(report.min_piece_mm - PIECE_DIAMETER),
        "moves": moves,
        "yields": yields,
        "frames": frames,
        "coils": [[mm(x), mm(y), round(a, 3), round(b, 3)] for x, y, a, b in log.get("coils", [])],
    }


def scenario(name: str, title: str, phase: str | None, seed: int, runs: list[Json]) -> Json:
    return {"id": name, "title": title, "phase": phase, "seed": seed, "fen": None,
            "runs": runs}


def replay(scenarios: list[Json]) -> Json:
    config = CoreXYPhysicsConfig(safety_margin_mm=PIECE_MARGIN)
    return {
        "version": FORMAT_VERSION,
        "config": config.model_dump(),
        "sites": {s: [mm(v) for v in site(s)] for s in (*chess.SQUARE_NAMES, *SLOTS)},
        "scenarios": scenarios,
    }


# --- 구동 방식에 맞춘 뷰어 ----------------------------------------------------

# web/replay_viewer.html은 고치지 않고, 읽어 온 사본의 해당 줄만 바꾼다.
PATCHES = {
    "<title>CoreXY 리플레이 뷰어</title>": "<title>구동 구조 비교 뷰어</title>",
    "<h1>CoreXY 리플레이</h1>": "<h1>구동 구조 비교</h1>",
    "const label = (run) => `헤드 ${run.heads}개${run.speed ? \" · \" + run.speed : \"\"}`;":
        "const label = (run) => run.drive.title;",
    'querySelector(".heads dd").textContent = label(run);':
        'querySelector(".heads dd").textContent = run.drive.key;\n'
        '  if (run.heads > 4) element.querySelector(".action dd").style.columns = 2;',
    'now.speeds.map((v) => Math.round(v)).join(" · ")': "Math.max(...now.speeds).toFixed(0)",
    'classList.toggle("unused", run.heads < 2);': 'classList.toggle("unused", run.drive.kind !== "bridge");',
    "panel.fields.bridgeLimit.textContent = state.data.config.min_bridge_gap_mm;":
        "panel.fields.bridgeLimit.textContent = run.drive.gap;",
    "  if (run.heads > 1) {\n    const limit = state.data.config.min_bridge_gap_mm;\n"
    "    const bridge = now.heads[1].y - now.heads[0].y;":
        "  if (run.drive.kind === \"bridge\") {\n    const limit = run.drive.gap;\n"
        "    const bridge = bridgeGap(run, now.heads);",
    "drawGantry(view, now.heads);": "drawDrive(view, now.heads, run, time);",
    "function drawGantry(": """// 이웃 브릿지의 마주 보는 자석 사이의 최소 거리
function bridgeGap(run, heads) {
  const { axis, slots } = run.drive, at = heads.map((h) => axis ? h.y : h.x);
  let low = Infinity;
  for (let i = slots; i < at.length; i += slots)
    low = Math.min(low, Math.min(...at.slice(i, i + slots)) - Math.max(...at.slice(i - slots, i)));
  return low;
}

function drawDrive(view, heads, run, time) {
  const { ctx, scale, square, box, rim, x, y } = view, { kind, axis, slots } = run.drive;
  if (kind === "coil") {
    const size = square * 0.49 * scale;
    for (const [cx, cy, t0, t1] of run.coils) if (t0 <= time && time < t1) {
      ctx.strokeStyle = COLORS.magnetOn;
      ctx.lineWidth = 2;
      for (const k of [1, 0.7, 0.4]) { ctx.beginPath(); ctx.arc(x(cx), y(cy), size * k, 0, 2 * Math.PI); ctx.stroke(); }
    }
  } else if (kind === "robot") {
    for (const head of heads) {
      ctx.fillStyle = COLORS.bridge;
      ctx.beginPath(); ctx.arc(x(head.x), y(head.y), 20 * scale, 0, 2 * Math.PI); ctx.fill();
    }
  } else if (axis) {
    drawGantry(view, heads.filter((_, i) => i % slots === 0));
  } else {
    const bar = (color, left, top, width, height) => {
      ctx.fillStyle = color; ctx.beginPath(); ctx.roundRect(left, top, width, height, 3); ctx.fill();
    };
    const rail = square * 0.14 * scale, ends = [box.bottom - rim * 0.6, box.top + rim * 0.6];
    for (const at of ends) bar(COLORS.rail, x(box.left - rim * 0.8), y(at) - rail / 2, (box.right - box.left + 1.6 * rim) * scale, rail);
    for (const head of heads.filter((_, i) => i % slots === 0)) {
      const bridge = square * 0.16 * scale, end = square * 0.36 * scale;
      bar(COLORS.bridge, x(head.x) - bridge / 2, y(ends[1]), bridge, y(ends[0]) - y(ends[1]));
      for (const at of ends) bar(COLORS.carriage, x(head.x) - end / 2, y(at) - rail, end, rail * 2);
    }
  }
}

function drawGantry(""",
}


def viewer(payload: str) -> str:
    html = WEB.read_text(encoding="utf-8")
    for old, new in PATCHES.items():
        if html.count(old) != 1:
            raise ValueError(f"뷰어에서 바꿀 자리를 찾지 못했습니다: {old[:60]}")
        html = html.replace(old, new)
    return embed(html, payload)


def dump(data: Json) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description="대표 종반 리셋을 뷰어용 JSON으로 저장")
    parser.add_argument("winners", nargs="+", help="JSON을 따로 저장할 후보")
    parser.add_argument("--also", nargs="*", default=[], help="viewer.html에만 더 넣을 후보")
    parser.add_argument("--scattered", action="store_true", help="칸에서 벗어난 배치도 넣는다")
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    keys = [*args.winners, *args.also]
    logs = {key: endgames(key) for key in keys}
    seed = representative(list(logs.values()))
    runs = {key: build_run(logs[key][seed], args.fps) for key in keys}
    OUT.mkdir(exist_ok=True)
    title = f"대표 종반 국면 {seed}번"
    for key in args.winners:
        target = OUT / f"{key}_endgame.json"
        target.write_text(dump(replay([scenario("endgame", title, "종반", seed, [runs[key]])])), encoding="utf-8", newline="\n")
        print(f"{target} ({target.stat().st_size / 1e6:.1f}MB)")
    scenarios = [scenario("endgame", title, "종반", seed, list(runs.values()))]
    for kind, name in SCATTERED.items() if args.scattered else ():
        paths = {key: LOGS / kind / f"{key}.jsonl.gz" for key in keys}
        found = {key: by_seed(path) for key, path in paths.items() if path.exists()}
        chosen = representative(list(found.values()))
        shown = [build_run(each[chosen], args.fps, kind) for each in found.values()]
        scenarios.append(scenario(kind, name, None, chosen, shown))
        print(f"{name}: {chosen}번, {', '.join(found)}")
    page = viewer(dump(replay(scenarios)))
    (HERE / "viewer.html").write_text(page, encoding="utf-8", newline="\n")
    for key, each in runs.items():
        print(f"{key}: 국면 {seed}, {each['total_time_s']:.2f}초, 프레임 {len(each['frames'])}개")


if __name__ == "__main__":
    main()
