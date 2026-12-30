"""무작위 실전 국면을 초기 배치로 되돌리는 물리 시간을 재는 벤치마크.

실행(smart_chess 폴더에서):
    python tests/benchmark_motion.py
    python tests/benchmark_motion.py --count 100 --config my_physics.json

국면은 기물 교환과 전개를 선호하는 간단한 정책으로 자가 대국을 두어 만든다. 대국 중 잡힌
말은 최적화기의 동적 슬롯 배정으로 대피소에 놓는다. 같은 --seed면 항상 같은 국면이 나온다.

비교 기준인 '단순 직렬 이동'은 목표 칸을 a1부터 h8까지 순서대로 처리한다. 자리를 막은
기물은 첫 번째 빈 슬롯으로 치우고, 필요한 기물은 이름순으로 처음 발견한 것을 가져오며,
기물 사이 통로를 가로세로로만 지난다. 물리 상수와 시뮬레이터는 최적화 쪽과 같다.

마지막 표는 헤드 1개와 2개(듀얼 갠트리)를 속도 조건 세 가지에서 비교한다. 헤드 수의 효과만
보이도록 단축률은 같은 속도 조건의 헤드 1개를 기준으로 계산한다.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import chess

if __name__ == "__main__":  # 패키지를 설치하지 않고 스크립트로 실행하는 경우
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.schemas import (
    Location,
    MotionCommand,
    MoveAction,
    PieceSymbol,
    PieceTransfer,
)
from app.hardware.motion_optimizer import (
    HOME,
    DualGantryOptimizer,
    MotionOptimizer,
    hungarian,
)
from app.hardware.motion_planner import MotionPlanningError, PhysicalBoard
from app.hardware.physics_profile import (
    CoreXYPhysicsConfig,
    Leg,
    Point,
    simulate,
    simulate_dual,
)

TARGET_MEAN_S = 35.0

# 기준 설정에서 바꿀 값. 보수는 기준 그대로이고, 빈손 이동의 속도는 모두 같다.
# 고속은 헤드가 낼 수 있다고 본 상한이며 중속은 그 사이 값이다. 실측값이 아니다.
SPEED_PROFILES: dict[str, dict[str, float]] = {
    "보수": {},
    "중속": {"v_carry": 330.0, "a_carry": 1200.0, "t_servo": 0.15},
    "고속": {"v_carry": 440.0, "a_carry": 2400.0, "t_servo": 0.10},
}
_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.2,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

Placement = dict[Location, PieceSymbol]


@dataclass(frozen=True)
class Position:
    phase: str  # 중반 | 종반
    fen: str
    placement: Placement


@dataclass(frozen=True)
class Variant:
    """한 국면을 특정 속도 조건과 헤드 수로 리셋한 결과."""

    seconds: float
    handoffs: int
    evacuations: int
    yields: int
    unsafe: bool  # 기물 충돌 또는 브릿지 간격 침범
    mismatched: bool


@dataclass(frozen=True)
class Planners:
    """한 속도 조건의 헤드 1개, 2개 계획기."""

    single: MotionOptimizer
    dual: DualGantryOptimizer


@dataclass(frozen=True)
class Result:
    phase: str
    optimized_s: float
    serial_s: float
    serial_astar_s: float
    lower_bound_s: float
    carry_s: float
    free_s: float
    servo_s: float
    transfers: int
    evacuations: int
    min_center_mm: float
    collided: bool
    mismatched: bool
    planning_s: float
    variants: Mapping[tuple[str, int], Variant | None]  # (속도 조건, 헤드 수). None은 데드락


# --- 국면 생성 ---------------------------------------------------------------


def generate_position(seed: int, optimizer: MotionOptimizer) -> Position:
    """짝수 seed는 중반(12~30수째, 기물 18개 이상), 홀수는 종반(기물 14개 이하)."""
    phase = "종반" if seed % 2 else "중반"
    rng = random.Random(seed)
    while True:
        board = PhysicalBoard()
        stop_ply = rng.randint(24, 60)
        for ply in range(1, 241):
            if not _play_one_move(board, rng, optimizer):
                break
            pieces = len(board.occupancy())
            if phase == "종반" and pieces <= 14 and rng.random() < 0.15:
                return Position(phase, board.fen, board.placement())
            if phase == "중반" and ply == stop_ply:
                if pieces >= 18:
                    return Position(phase, board.fen, board.placement())
                break


def _play_one_move(
    board: PhysicalBoard, rng: random.Random, optimizer: MotionOptimizer
) -> bool:
    logical = board.board()
    if logical.is_game_over():
        return False
    moves = list(logical.legal_moves)
    weights = [math.exp(_move_score(logical, move) / 0.5) for move in moves]
    for _ in range(10):
        move = rng.choices(moves, weights)[0]
        try:
            plan, _ = optimizer.plan_move(board, MoveAction(uci=move.uci()))
        except MotionPlanningError:
            continue  # 예비 기물이 없는 승격
        board.commit(plan)
        return True
    return False


def _move_score(board: chess.Board, move: chess.Move) -> float:
    """폰 단위의 어림 점수. 잡는 이득, 잡힐 위험, 중앙 진출, 캐슬링, 승격만 본다."""
    piece = board.piece_type_at(move.from_square)
    assert piece is not None
    enemy = not board.turn
    score = 0.0
    if board.is_capture(move):
        victim = board.piece_type_at(move.to_square)
        score += _VALUES[victim] if victim is not None else 1.0  # 앙파상
    if board.is_attacked_by(enemy, move.to_square):
        score -= _VALUES[piece] * (0.5 if piece == chess.PAWN else 0.9)
    if board.is_attacked_by(enemy, move.from_square):
        score += _VALUES[piece] * 0.4
    if move.promotion is not None:
        score += _VALUES[move.promotion]
    if board.is_castling(move):
        score += 1.5
    if piece == chess.KING:
        return score - (0.5 if len(board.piece_map()) > 14 else 0.0)
    return score + 0.15 * (_centrality(move.to_square) - _centrality(move.from_square))


def _centrality(square: chess.Square) -> float:
    return 7 - abs(chess.square_file(square) - 3.5) - abs(chess.square_rank(square) - 3.5)


# --- 비교 기준 ---------------------------------------------------------------


def serial_transfers(start: Placement) -> list[PieceTransfer]:
    """매칭과 순서를 최적화하지 않는 직렬 리셋."""
    target = {
        chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()
    }
    pieces = dict(start)
    transfers: list[PieceTransfer] = []

    def move(src: Location, dst: Location) -> None:
        transfers.append(PieceTransfer(piece=pieces[src], src=src, dst=dst))
        pieces[dst] = pieces.pop(src)

    def store(src: Location) -> None:
        prefix = "W" if pieces[src].isupper() else "B"
        slots = [f"{prefix}{i:02d}" for i in range(16)]
        # 한 색 17개 중 16개가 이미 대피소에 있으면 목표가 아닌 가운데 칸에 둔다.
        middle = [s for s in chess.SQUARE_NAMES if s not in target]
        move(src, next(s for s in slots + middle if s not in pieces))

    for square in chess.SQUARE_NAMES:
        wanted = target.get(square)
        if pieces.get(square) == wanted:
            continue
        if square in pieces:
            store(square)
        if wanted is not None:
            move(
                next(
                    s
                    for s in sorted(pieces)
                    if pieces[s] == wanted and target.get(s) != wanted
                ),
                square,
            )
    return transfers


def lane_route(
    transfer: PieceTransfer, config: CoreXYPhysicsConfig
) -> tuple[Point, ...]:
    """기물 사이 통로만 따라가는 가로세로 경로. 다른 기물의 위치와 무관하게 안전하다."""
    size = config.square_size_mm
    (x1, y1), (x2, y2) = map(config.grid_position, (transfer.src, transfer.dst))
    lane_y = y1 + (0.5 if y2 > y1 or y1 == 0 else -0.5)
    lane_x = x2 + (0.5 if x1 > x2 else -0.5)
    return tuple(
        (x * size, y * size)
        for x, y in ((x1, y1), (x1, lane_y), (lane_x, lane_y), (lane_x, y2), (x2, y2))
    )


def lower_bound(start: Placement, optimizer: MotionOptimizer) -> float:
    """어떤 알고리즘도 이보다 빠를 수 없는 시간.

    장애물과 빈손 이동을 모두 무시하고, 기물마다 목적지까지 한 번에 직선으로 나르는
    시간과 서보 시간만 더해 최소 비용으로 매칭한다.
    """
    config = optimizer.config
    target = {
        chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()
    }
    total = 0.0
    for prefix, white in (("W", True), ("B", False)):
        sources = [s for s, p in start.items() if p.isupper() == white]
        goals = [s for s, p in target.items() if p.isupper() == white]
        goals += [f"{prefix}{i:02d}" for i in range(16)]

        def cost(src: Location, dst: Location) -> float:
            wanted = target.get(dst)
            if wanted is not None and wanted != start[src]:
                return 1e9
            seconds = 0.0
            if src != dst:
                distance = math.dist(config.position(src), config.position(dst))
                seconds = config.carry_profile(distance).duration + 2 * config.t_servo
            return seconds - 1e6 if wanted is not None else seconds

        matrix = [[cost(s, g) for g in goals] for s in sources]
        total += sum(
            matrix[row][column] + (1e6 if goals[column] in target else 0.0)
            for row, column in enumerate(hungarian(matrix))
        )
    return total


# --- 측정 --------------------------------------------------------------------


def _lane_legs(
    transfers: Sequence[PieceTransfer], config: CoreXYPhysicsConfig
) -> list[Leg]:
    legs: list[Leg] = []
    head = config.position(HOME)
    for transfer in transfers:
        route = lane_route(transfer, config)
        legs += [Leg((head, route[0])), Leg(route, transfer)]
        head = route[-1]
    return legs


def make_planners(config: CoreXYPhysicsConfig) -> dict[str, Planners]:
    planners = {}
    for name, changes in SPEED_PROFILES.items():
        changed = config.model_copy(update=changes)
        planners[name] = Planners(MotionOptimizer(changed), DualGantryOptimizer(changed))
    return planners


def measure_variant(start: Placement, planners: Planners, heads: int) -> Variant | None:
    config = planners.single.config
    goal = _on_board(PhysicalBoard().placement())
    try:
        if heads == 1:
            plan = planners.single.optimize(start)
            report = simulate(plan.legs, start, config)
            return Variant(
                seconds=report.total_time_s,
                handoffs=0,
                evacuations=plan.evacuations,
                yields=0,
                unsafe=report.collision is not None,
                mismatched=_on_board(report.placement) != goal,
            )
        dual = planners.dual.optimize(start)
    except MotionPlanningError:
        return None
    checked = simulate_dual(dual.timelines, dual.starts, start, config)
    return Variant(
        seconds=checked.total_time_s,
        handoffs=dual.handoffs,
        evacuations=dual.evacuations,
        yields=dual.yields,
        unsafe=bool(checked.collisions)
        or checked.min_bridge_gap_mm < config.min_bridge_gap_mm - 1e-6,
        mismatched=_on_board(checked.placement) != goal,
    )


def measure(seed: int, planners: Mapping[str, Planners]) -> Result | None:
    """국면 하나를 만들어 리셋을 잰다. 계획이 끝나지 못하면(데드락) None."""
    optimizer = planners["보수"].single
    config = optimizer.config
    position = generate_position(seed, optimizer)
    start = position.placement
    goal = PhysicalBoard().placement()

    began = time.perf_counter()
    try:
        plan = optimizer.optimize(start)
    except MotionPlanningError:
        return None
    planning_s = time.perf_counter() - began
    report = simulate(plan.legs, start, config)

    transfers = tuple(serial_transfers(start))
    serial = simulate(_lane_legs(transfers, config), start, config)
    if serial.collision is not None:
        raise RuntimeError(f"비교 기준 경로가 충돌했습니다: {serial.collision}")
    routed = optimizer.route_command(MotionCommand(transfers=transfers), start)

    return Result(
        phase=position.phase,
        optimized_s=report.total_time_s,
        serial_s=serial.total_time_s,
        serial_astar_s=simulate(routed.legs, start, config).total_time_s,
        lower_bound_s=lower_bound(start, optimizer),
        carry_s=report.carry_time_s,
        free_s=report.free_time_s,
        servo_s=report.servo_time_s,
        transfers=len(plan.transfers),
        evacuations=plan.evacuations,
        min_center_mm=report.min_center_distance_mm,
        collided=report.collision is not None,
        mismatched=_on_board(report.placement) != _on_board(goal),
        planning_s=planning_s,
        variants={
            (name, heads): measure_variant(start, pair, heads)
            for name, pair in planners.items()
            for heads in (1, 2)
        },
    )


def _on_board(placement: Placement) -> Placement:
    return {s: p for s, p in placement.items() if s[0].islower()}


_planners: dict[str, Planners] = {}


def _init_worker(config: CoreXYPhysicsConfig) -> None:
    _planners.update(make_planners(config))


def _measure_in_worker(seed: int) -> Result | None:
    return measure(seed, _planners)


def run(
    count: int, seed: int, workers: int, config: CoreXYPhysicsConfig
) -> list[Result | None]:
    seeds = range(seed, seed + count)
    with ProcessPoolExecutor(workers, initializer=partial(_init_worker, config)) as pool:
        return list(pool.map(_measure_in_worker, seeds, chunksize=5))


# --- 출력 --------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def format_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def width(text: str) -> int:
        return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)

    table = [header, *rows]
    widths = [max(width(row[i]) for row in table) for i in range(len(header))]

    def line(row: Sequence[str]) -> str:
        cells = [
            " " * (widths[i] - width(cell)) + cell if i else
            cell + " " * (widths[i] - width(cell))
            for i, cell in enumerate(row)
        ]
        return "| " + " | ".join(cells) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(header), rule, *map(line, rows)])


def compare_heads(results: Sequence[Result]) -> str:
    """헤드 1개와 2개를 속도 조건별로 비교한 표와 안전 검증 결과."""
    rows = []
    for name in SPEED_PROFILES:
        singles = [v.seconds for r in results if (v := r.variants[name, 1]) is not None]
        for heads in (1, 2):
            group = [(r.phase, v) for r in results if (v := r.variants[name, heads])]
            seconds = [v.seconds for _, v in group]
            phases = [
                statistics.fmean(chosen) if chosen else math.nan
                for phase in ("중반", "종반")
                for chosen in [[v.seconds for p, v in group if p == phase]]
            ]
            average = statistics.fmean(seconds)
            rows.append(
                [
                    f"{name} 헤드 {heads}개",
                    f"{average:.1f}",
                    f"{phases[0]:.1f}",
                    f"{phases[1]:.1f}",
                    f"{percentile(seconds, 0.95):.1f}",
                    f"{max(seconds):.1f}",
                    f"{100 * sum(s <= TARGET_MEAN_S for s in seconds) / len(seconds):.0f}%",
                    "" if heads == 1 else f"{100 * (1 - average / statistics.fmean(singles)):.1f}%",
                    "" if heads == 1 else f"{statistics.fmean(v.handoffs for _, v in group):.1f}",
                    "" if heads == 1 else f"{statistics.fmean(v.yields for _, v in group):.1f}",
                ]
            )
    header = [
        "구성(초)", "평균", "중반", "종반", "p95", "최대",
        f"{TARGET_MEAN_S:g}초 이내", "1헤드 대비", "핸드오프", "비켜주기",
    ]
    everything = [v for r in results for v in r.variants.values()]
    return "\n".join(
        [
            format_table(header, rows),
            "",
            f"위 {len(everything)}회 리셋의 충돌·브릿지 간격 침범 "
            f"{sum(v.unsafe for v in everything if v)}건, "
            f"데드락 {sum(v is None for v in everything)}건, "
            f"최종 배치 불일치 {sum(v.mismatched for v in everything if v)}건",
        ]
    )


def summarize(results: Sequence[Result], deadlocks: int, elapsed_s: float) -> str:
    groups = [
        (name, group)
        for name in ("전체", "중반", "종반")
        if (group := [r for r in results if name in ("전체", r.phase)])
    ]

    def mean(group: Sequence[Result], value: Callable[[Result], float]) -> float:
        return statistics.fmean(value(r) for r in group)

    def saving(group: Sequence[Result], value: Callable[[Result], float]) -> str:
        return f"{100 * (1 - mean(group, lambda r: r.optimized_s) / mean(group, value)):.1f}%"

    times = format_table(
        ["리셋 시간(초)", "국면", "평균", "p95", "최대", "직렬 평균", "단축률", "이론 하한 평균"],
        [
            [
                name,
                str(len(group)),
                f"{mean(group, lambda r: r.optimized_s):.1f}",
                f"{percentile([r.optimized_s for r in group], 0.95):.1f}",
                f"{max(r.optimized_s for r in group):.1f}",
                f"{mean(group, lambda r: r.serial_s):.1f}",
                saving(group, lambda r: r.serial_s),
                f"{mean(group, lambda r: r.lower_bound_s):.1f}",
            ]
            for name, group in groups
        ],
    )
    breakdown = format_table(
        ["평균 구성(초)", "운반", "빈손", "서보", "운반 횟수", "임시 대피", "직렬+A* 평균", "단축률"],
        [
            [
                name,
                f"{mean(group, lambda r: r.carry_s):.1f}",
                f"{mean(group, lambda r: r.free_s):.1f}",
                f"{mean(group, lambda r: r.servo_s):.1f}",
                f"{mean(group, lambda r: r.transfers):.1f}",
                f"{mean(group, lambda r: r.evacuations):.2f}",
                f"{mean(group, lambda r: r.serial_astar_s):.1f}",
                saving(group, lambda r: r.serial_astar_s),
            ]
            for name, group in groups
        ],
    )
    average = mean(results, lambda r: r.optimized_s)
    within = sum(r.optimized_s <= TARGET_MEAN_S for r in results)
    bounded = sum(r.lower_bound_s > TARGET_MEAN_S for r in results)
    return "\n".join(
        [
            times,
            "",
            breakdown,
            "",
            f"충돌 {sum(r.collided for r in results)}건, "
            f"데드락 {deadlocks}건, "
            f"최종 배치 불일치 {sum(r.mismatched for r in results)}건, "
            f"운반 중 최소 중심 거리 {min(r.min_center_mm for r in results):.1f}mm",
            f"목표 평균 {TARGET_MEAN_S:g}초: {'달성' if average <= TARGET_MEAN_S else '미달'} "
            f"(평균 {average:.1f}초). {TARGET_MEAN_S:g}초 이내 국면 {within}/{len(results)}, "
            f"이론 하한부터 {TARGET_MEAN_S:g}초를 넘는 국면 {bounded}/{len(results)}",
            f"계획 계산 시간 평균 {1000 * mean(results, lambda r: r.planning_s):.0f}ms, "
            f"최대 {1000 * max(r.planning_s for r in results):.0f}ms. 전체 실행 {elapsed_s:.0f}초",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="초기 배치 풀 리셋 벤치마크")
    parser.add_argument("--count", type=int, default=500, help="국면 수")
    parser.add_argument("--seed", type=int, default=0, help="첫 국면의 시드")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--config", type=Path, help="CoreXYPhysicsConfig JSON 파일")
    args = parser.parse_args(argv)
    config = (
        CoreXYPhysicsConfig.from_json(args.config)
        if args.config is not None
        else CoreXYPhysicsConfig()
    )
    began = time.perf_counter()
    outcomes = run(args.count, args.seed, args.workers, config)
    results = [r for r in outcomes if r is not None]
    deadlocks = len(outcomes) - len(results)
    print(summarize(results, deadlocks, time.perf_counter() - began))
    print()
    print(compare_heads(results))
    variants = [v for r in results for v in r.variants.values()]
    failed = any(v is None or v.unsafe or v.mismatched for v in variants)
    return 1 if deadlocks or failed or any(r.collided or r.mismatched for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
