from __future__ import annotations

import base64
import gzip
import itertools
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import benchmark_motion
import chess
import export_replay
import pytest
from pydantic import ValidationError

from app.core.schemas import (
    AckStatus,
    BoardAction,
    Location,
    MoveAction,
    PieceSymbol,
    PieceTransfer,
    UndoAction,
)
from app.hardware.mock_hw import MockHardware
from app.hardware.motion_optimizer import (
    DualGantryOptimizer,
    DualPlan,
    HalfGridRouter,
    MotionOptimizer,
    OptimizedPlan,
    hungarian,
)
from app.hardware.motion_planner import MotionPlanningError, PhysicalBoard
from app.hardware.physics_profile import (
    CoreXYPhysicsConfig,
    DualReport,
    Leg,
    Motion,
    Point,
    SimulationReport,
    TrajectoryError,
    VelocityProfile,
    YTrack,
    min_bridge_gap,
    segment_distance,
    simulate,
    simulate_dual,
    straight_runs,
    timeline,
)

Placement = dict[Location, PieceSymbol]

CONFIG = CoreXYPhysicsConfig()
START: Placement = {
    chess.square_name(s): p.symbol() for s, p in chess.Board().piece_map().items()
}
PUZZLES = [
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/8/8/3k4/8/3K4/3P4/8 w - - 0 1",
    "r2q1rk1/pp2ppbp/2np1np1/8/3NP1b1/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 9",
    "4k3/8/8/8/8/8/8/QQ2K3 w - - 0 1",  # 예비 퀸까지 사용
]


@pytest.fixture(scope="module")
def optimizer() -> MotionOptimizer:
    return MotionOptimizer(CONFIG)


def _on_board(placement: Placement) -> Placement:
    return {s: p for s, p in placement.items() if s[0].islower()}


def _fen_placement(fen: str) -> Placement:
    pieces = chess.BaseBoard(fen.split()[0]).piece_map()
    return {chess.square_name(s): p.symbol() for s, p in pieces.items()}


def _assert_reaches(plan: OptimizedPlan, start: Placement, goal: Placement) -> SimulationReport:
    """충돌 없이 끝까지 실행되고 최종 판이 목표와 100% 같은지 물리 시뮬레이터로 확인한다."""
    report = simulate(plan.legs, start, CONFIG)
    assert report.collision is None
    assert report.min_center_distance_mm >= CONFIG.min_center_distance_mm - 1e-6
    assert report.placement == plan.final_placement
    assert _on_board(report.placement) == goal
    assert sorted(report.placement.values()) == sorted(start.values())
    # 남는 기물은 반드시 자기 색 대피소에 있다.
    assert all(s[0].islower() or (s[0] == "W") == p.isupper() for s, p in report.placement.items())
    return report


# --- 물리 프로파일 -----------------------------------------------------------


def test_velocity_profiles_match_hand_calculation() -> None:
    long = CONFIG.carry_profile(220)
    assert not long.is_triangular
    assert long.duration == pytest.approx(220 / 220 + 220 / 600)
    short = CONFIG.carry_profile(55)
    assert short.is_triangular
    assert short.duration == pytest.approx(2 * math.sqrt(55 / 600))
    assert CONFIG.carry_profile(0).duration == 0


@pytest.mark.parametrize("distance", [10.0, 80.0, 81.0, 500.0])
def test_profile_position_is_consistent_with_speed_and_acceleration(distance: float) -> None:
    profile = VelocityProfile(distance, 220, 600)
    steps = 2000
    dt = profile.duration / steps
    xs = [profile.position_at(i * dt) for i in range(steps + 1)]
    speeds = [(b - a) / dt for a, b in zip(xs, xs[1:])]
    assert (xs[0], xs[-1]) == (0, distance)
    assert -1e-6 <= min(speeds) and max(speeds) <= 220 + 1e-6
    assert max(abs(b - a) / dt for a, b in zip(speeds, speeds[1:])) <= 600 * (1 + 1e-6)
    for i in range(0, steps, 97):
        assert profile.time_at(xs[i]) == pytest.approx(i * dt, abs=1e-6)


def test_program_time_includes_servo_corner_and_free_travel() -> None:
    config = CoreXYPhysicsConfig(t_corner=0.05)
    route = ((0.0, 0.0), (0.0, 110.0), (0.0, 220.0), (220.0, 220.0))  # a1-a5-e5
    legs = [
        Leg(((0.0, 550.0), (0.0, 0.0))),
        Leg(route, PieceTransfer(piece="R", src="a1", dst="e5")),
    ]
    report = simulate(legs, {"a1": "R"}, config)
    assert report.free_time_s == pytest.approx(550 / 600 + 600 / 2500)
    assert report.servo_time_s == pytest.approx(0.4)
    # 220mm 직선 두 번. 같은 방향으로 이어지는 중간점에서는 멈추지 않는다.
    assert report.carry_time_s == pytest.approx(2 * (1 + 220 / 600) + 0.05)
    assert report.corners == 1
    assert report.total_distance_mm == pytest.approx(990)
    assert report.placement == {"e5": "R"}


def test_collision_is_detected_at_the_exact_moment() -> None:
    start, end = CONFIG.position("a1"), CONFIG.position("a8")
    leg = Leg((start, end), PieceTransfer(piece="R", src="a1", dst="a8"))
    report = simulate([leg], {"a1": "R", "a5": "p", "a7": "p"}, CONFIG)
    assert report.collision is not None
    assert report.collision.obstacle == "a5"
    # a5 중심(220mm)에서 최소 중심 거리 25mm 앞에 닿는 순간
    assert report.collision.position == pytest.approx((0, 195))
    expected = CONFIG.t_servo + CONFIG.carry_profile(385).time_at(195)
    assert report.collision.time_s == pytest.approx(expected)
    assert report.placement == {"a5": "p", "a7": "p"}


@pytest.mark.parametrize(("margin", "collides"), [(5.5, False), (5.6, True)])
def test_half_lane_clearance_boundary(margin: float, collides: bool) -> None:
    config = CoreXYPhysicsConfig(safety_margin_mm=margin)
    route = tuple((x * 55.0, y * 55.0) for x, y in ((0, 0), (0.5, 0.5), (3.5, 0.5), (4, 1)))
    leg = Leg(route, PieceTransfer(piece="R", src="a1", dst="e2"))
    report = simulate([leg], {"a1": "R", "c1": "P", "c2": "P"}, config)
    assert (report.collision is not None) is collides


def test_segment_distance_matches_dense_sampling() -> None:
    rng = random.Random(0)
    for _ in range(200):
        a, b, c = ((rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(3))
        sampled = min(
            math.dist(c, (a[0] + (b[0] - a[0]) * i / 1000, a[1] + (b[1] - a[1]) * i / 1000))
            for i in range(1001)
        )
        assert segment_distance(c, a, b) == pytest.approx(sampled, abs=0.15)
        assert segment_distance(c, a, b) <= sampled + 1e-9


def test_impossible_trajectories_are_rejected() -> None:
    a1, a2, h8 = (CONFIG.position(s) for s in ("a1", "a2", "h8"))
    transfer = PieceTransfer(piece="R", src="a1", dst="a2")
    for legs in (
        [Leg((a1, a2)), Leg((h8, a1))],  # 순간이동
        [Leg((a1, h8), transfer)],  # 끝점이 도착 칸이 아님
    ):
        with pytest.raises(TrajectoryError):
            simulate(legs, {"a1": "R"}, CONFIG)
    with pytest.raises(TrajectoryError):
        simulate([Leg((a1, a2), transfer)], {}, CONFIG)  # 없는 기물


def test_config_round_trips_through_json(tmp_path: Path) -> None:
    path = tmp_path / "physics.json"
    config = CoreXYPhysicsConfig(v_carry=180, t_servo=0.25)
    config.to_json(path)
    assert CoreXYPhysicsConfig.from_json(path) == config
    path.write_text('{"v_cary": 180}', encoding="utf-8")
    with pytest.raises(ValidationError):
        CoreXYPhysicsConfig.from_json(path)


# --- 경로 탐색 ---------------------------------------------------------------


def _corners(route: tuple[Point, ...]) -> int:
    return len(straight_runs(route)) - 1


def test_turn_penalty_prefers_long_straight_runs() -> None:
    router = HalfGridRouter(CONFIG, allow_diagonal=False, allow_direct=False)
    assert _corners(router.route("a1", "a8", [])) == 0
    assert _corners(router.route("a1", "h5", [])) == 1
    # 막힌 직선은 1랭크와 2랭크 사이 반칸 통로로 비켜 간다. 꺾임은 2번이 최소다.
    blocked = router.route("a1", "h1", [s for s in START if s != "h1"])
    assert _corners(blocked) == 2
    assert all(x % 27.5 == 0 and y % 27.5 == 0 for x, y in blocked)


def test_free_angles_never_lose_to_right_angles() -> None:
    right_angles = HalfGridRouter(CONFIG, allow_diagonal=False, allow_direct=False)
    any_angle = HalfGridRouter(CONFIG)
    rng = random.Random(1)
    for _ in range(30):
        occupied = rng.sample(chess.SQUARE_NAMES, 32)
        src = occupied[0]
        dst = rng.choice([s for s in chess.SQUARE_NAMES if s not in occupied])
        pieces: Placement = {s: "P" for s in occupied}
        transfer = PieceTransfer(piece="P", src=src, dst=dst)
        times = []
        for router in (right_angles, any_angle):
            report = simulate([Leg(router.route(src, dst, occupied), transfer)], pieces, CONFIG)
            assert report.collision is None
            times.append(report.carry_time_s)
        assert times[1] <= times[0] + 1e-9


def test_impassable_lanes_are_reported() -> None:
    router = HalfGridRouter(CoreXYPhysicsConfig(safety_margin_mm=10))
    with pytest.raises(MotionPlanningError):
        router.route("b1", "b4", START)
    with pytest.raises(MotionPlanningError):
        HalfGridRouter(CONFIG).route("b1", "d2", START)  # 도착 칸에 기물이 있음


# --- 매칭 --------------------------------------------------------------------


def test_hungarian_matches_brute_force() -> None:
    rng = random.Random(2)
    for rows, columns in [(1, 1), (3, 3), (4, 6), (5, 5), (2, 7)] * 10:
        cost = [[rng.uniform(-5, 10) for _ in range(columns)] for _ in range(rows)]
        result = hungarian(cost)
        assert len(set(result)) == rows
        best = min(
            sum(cost[r][c] for r, c in enumerate(chosen))
            for chosen in itertools.permutations(range(columns), rows)
        )
        assert sum(cost[r][c] for r, c in enumerate(result)) == pytest.approx(best)
    assert hungarian([]) == []
    with pytest.raises(ValueError):
        hungarian([[1.0], [2.0]])


def test_matching_minimizes_distance_and_leaves_placed_pieces(
    optimizer: MotionOptimizer,
) -> None:
    start: Placement = {"a3": "P", "b2": "P", "h2": "P", "e1": "K", "e8": "k", "d5": "Q"}
    assignment = optimizer.assign(start, "4k3/8/8/8/8/8/PP5P/4K3 w - - 0 1")
    # b2를 a2로 밀고 a3을 b2로 보내는 것보다 a3을 a2로 보내는 쪽이 짧다.
    assert assignment["a3"] == "a2"
    assert all(assignment[s] == s for s in ("b2", "h2", "e1", "e8"))
    assert assignment["d5"][0] == "W"  # 남는 퀸은 대피소로


def test_missing_pieces_are_rejected(optimizer: MotionOptimizer) -> None:
    with pytest.raises(MotionPlanningError):
        optimizer.optimize({"e1": "K", "e8": "k"}, "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")


# --- ① 풀 리셋 ---------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_full_reset_from_32_scattered_pieces(optimizer: MotionOptimizer, seed: int) -> None:
    squares = random.Random(seed).sample(chess.SQUARE_NAMES, 32)
    start = dict(zip(squares, START.values(), strict=True))
    _assert_reaches(optimizer.optimize(start), start, START)


@pytest.mark.parametrize("seed", range(10))
def test_full_reset_when_every_home_square_is_scrambled(
    optimizer: MotionOptimizer, seed: int
) -> None:
    """32개가 시작 칸 32곳을 뒤섞어 채워, 빈 도착 칸이 하나도 없는 최악의 교착."""
    symbols = list(START.values())
    random.Random(seed).shuffle(symbols)
    start = dict(zip(START, symbols, strict=True))
    plan = optimizer.optimize(start)
    assert plan.evacuations >= 1
    _assert_reaches(plan, start, START)


def test_full_reset_from_storage_and_tightest_margin() -> None:
    config = CoreXYPhysicsConfig(safety_margin_mm=5.5)
    optimizer = MotionOptimizer(config)
    board = PhysicalBoard("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    start = board.placement()
    plan = optimizer.optimize(start)
    report = simulate(plan.legs, start, config)
    assert report.collision is None
    assert _on_board(report.placement) == START


def test_already_reset_board_needs_no_motion(optimizer: MotionOptimizer) -> None:
    plan = optimizer.optimize(START)
    assert (plan.command, plan.legs, plan.evacuations) == (None, (), 0)
    assert optimizer.plan_setup(PhysicalBoard()) is None


# --- ② 순환 교착 -------------------------------------------------------------


@pytest.mark.parametrize(
    ("cycles", "transfers"),
    [
        ([("d1", "e1")], 3),  # 킹과 퀸이 서로의 자리에
        ([("a1", "b1", "c1")], 4),  # 룩, 나이트, 비숍이 한 칸씩 밀림
        ([("a1", "e8")], 3),  # 색이 다르고 멀리 떨어진 맞교환
        ([("d1", "e1"), ("a8", "b8", "c8")], 7),  # 독립된 순환 두 개
    ],
)
def test_cyclic_deadlocks_are_broken_with_one_evacuation_each(
    optimizer: MotionOptimizer, cycles: list[tuple[Location, ...]], transfers: int
) -> None:
    start = dict(START)
    for cycle in cycles:
        for square, following in zip(cycle, (*cycle[1:], cycle[0]), strict=True):
            start[following] = START[square]
    plan = optimizer.optimize(start)
    assert (plan.evacuations, len(plan.transfers)) == (len(cycles), transfers)
    _assert_reaches(plan, start, START)


# --- ③ 임의 국면 세팅 --------------------------------------------------------


@pytest.mark.parametrize("fen", PUZZLES)
def test_puzzle_setup_from_start_and_back(optimizer: MotionOptimizer, fen: str) -> None:
    start = PhysicalBoard().placement()
    there = optimizer.optimize(start, fen, head="h8")
    _assert_reaches(there, start, _fen_placement(fen))
    back = optimizer.optimize(there.final_placement)
    _assert_reaches(back, there.final_placement, START)


@pytest.mark.parametrize("seed", range(10))
def test_random_position_to_random_position(optimizer: MotionOptimizer, seed: int) -> None:
    rng = random.Random(seed)
    boards = []
    for _ in range(2):
        board = chess.Board()
        for _ in range(rng.randint(20, 120)):
            moves = [m for m in board.legal_moves if m.promotion is None]
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board.fen())
    start = PhysicalBoard(boards[0]).placement()
    _assert_reaches(optimizer.optimize(start, boards[1]), start, _fen_placement(boards[1]))


# --- 대피소와 motion_planner 연결 --------------------------------------------


def test_nearest_free_slot(optimizer: MotionOptimizer) -> None:
    assert optimizer.nearest_free_slot("d5", white=False, occupied=()) == "B04"
    assert optimizer.nearest_free_slot("d5", white=False, occupied=("B04",)) == "B03"
    assert optimizer.nearest_free_slot("a1", white=True, occupied=("W00",)) == "W01"
    with pytest.raises(MotionPlanningError):
        full = [f"W{i:02d}" for i in range(16)]
        optimizer.nearest_free_slot("a1", white=True, occupied=full)


async def test_capture_uses_nearest_slot_and_undo_returns_from_it(
    optimizer: MotionOptimizer, board: PhysicalBoard, hardware: MockHardware
) -> None:
    start = board.placement()
    actions: tuple[BoardAction, ...] = (
        MoveAction(uci="e2e4"), MoveAction(uci="d7d5"), MoveAction(uci="e4d5"), UndoAction(count=3)
    )
    for action in actions:
        plan, optimized = optimizer.plan_move(board, action)
        assert simulate(optimized.legs, board.placement(), CONFIG).collision is None
        assert (await hardware.execute(plan.command)).status is AckStatus.OK
        board.commit(plan)
        assert hardware.placement == board.placement()
        if action == actions[2]:
            assert board.placement()["B04"] == "p"
    assert board.placement() == start


@pytest.mark.parametrize("seed", range(4))
async def test_random_game_then_reset_keeps_hardware_in_sync(
    optimizer: MotionOptimizer, seed: int
) -> None:
    """대국, 승격, 리셋, 새 대국을 이어서 해도 논리 보드와 가상 판이 어긋나지 않는다."""
    rng = random.Random(seed)
    board = PhysicalBoard()
    hw = MockHardware(board.placement(), time_scale=0)
    await hw.connect()

    async def play(count: int) -> None:
        for _ in range(count):
            moves = [m.uci() for m in board.board().legal_moves]
            rng.shuffle(moves)
            for uci in moves:
                try:
                    plan, _ = optimizer.plan_move(board, MoveAction(uci=uci))
                except MotionPlanningError:
                    continue  # 예비 기물이 없는 승격
                assert (await hw.execute(plan.command)).status is AckStatus.OK
                board.commit(plan)
                assert hw.placement == board.placement()
                break
            else:
                return

    await play(120)
    setup = optimizer.plan_setup(board)
    assert setup is not None
    plan, optimized = setup
    _assert_reaches(optimized, board.placement(), START)
    assert (await hw.execute(plan.command)).status is AckStatus.OK
    board.commit(plan)
    assert (board.fen, board.ply) == (chess.STARTING_FEN, 0)
    assert hw.placement == board.placement()

    start = board.placement()
    await play(30)
    plan, _ = optimizer.plan_move(board, UndoAction(count=board.ply))
    assert (await hw.execute(plan.command)).status is AckStatus.OK
    board.commit(plan)
    assert hw.placement == board.placement() == start


# --- 2헤드 듀얼 갠트리 -------------------------------------------------------


@pytest.fixture(scope="module")
def dual() -> DualGantryOptimizer:
    return DualGantryOptimizer(CONFIG)


def _head_at(plan: DualPlan, head: int, t: float) -> tuple[Point, Motion | None]:
    """검증기를 거치지 않고 타임라인에서 바로 읽은 헤드 위치와 그때의 동작."""
    position = plan.starts[head]
    for motion in plan.timelines[head]:
        if t < motion.start_s:
            break
        if t <= motion.end_s:
            return motion.position_at(t), motion
        position = motion.end
    return position, None


def _assert_dual_reaches(plan: DualPlan, start: Placement, goal: Placement) -> DualReport:
    report = simulate_dual(plan.timelines, plan.starts, start, CONFIG)
    assert report.collisions == ()
    assert report.min_bridge_gap_mm >= CONFIG.min_bridge_gap_mm - 1e-6
    assert report.min_center_distance_mm >= CONFIG.min_center_distance_mm - 1e-6
    assert report.total_time_s == pytest.approx(plan.total_time_s)
    assert report.placement == plan.final_placement
    assert _on_board(report.placement) == goal
    assert sorted(report.placement.values()) == sorted(start.values())
    # 브릿지 간격 때문에 H1은 305mm 위로, H2는 80mm 아래로 갈 수 없다.
    for motions, (low, high) in zip(plan.timelines, ((0, 305), (80, 385)), strict=True):
        assert all(low - 1e-6 <= y <= high + 1e-6 for m in motions for _, y in (m.origin, m.end))
    return report


@pytest.mark.parametrize("seed", range(6))
def test_dual_full_reset(dual: DualGantryOptimizer, seed: int) -> None:
    rng = random.Random(seed)
    scattered = dict(zip(rng.sample(chess.SQUARE_NAMES, 32), START.values(), strict=True))
    _assert_dual_reaches(dual.optimize(scattered), scattered, START)
    symbols = list(START.values())
    rng.shuffle(symbols)
    scrambled = dict(zip(START, symbols, strict=True))
    _assert_dual_reaches(dual.optimize(scrambled), scrambled, START)


def test_dual_full_reset_when_every_handoff_square_is_taken(dual: DualGantryOptimizer) -> None:
    middle = [s for s in chess.SQUARE_NAMES if s[1] in "3456"]
    start = dict(zip(middle, START.values(), strict=True))
    _assert_dual_reaches(dual.optimize(start), start, START)


@pytest.mark.parametrize("fen", PUZZLES)
def test_dual_puzzle_setup_and_back(dual: DualGantryOptimizer, fen: str) -> None:
    start = PhysicalBoard().placement()
    there = dual.optimize(start, fen)
    _assert_dual_reaches(there, start, _fen_placement(fen))
    back = dual.optimize(there.final_placement)
    _assert_dual_reaches(back, there.final_placement, START)


@pytest.mark.parametrize(("src", "dst"), [("a8", "a1"), ("W07", "a1"), ("d1", "d8"), ("h2", "h7")])
def test_out_of_reach_moves_are_handed_off(
    dual: DualGantryOptimizer, src: Location, dst: Location
) -> None:
    start: Placement = {src: "R", "e4": "K", "e5": "k"}
    plan = dual.optimize(start, _single_rook_fen(dst))
    _assert_dual_reaches(plan, start, {dst: "R", "e4": "K", "e5": "k"})
    first, second = plan.moves
    giver = 1 if src in ("a8", "W07") else 0
    assert (first.head, second.head) == (giver, 1 - giver)
    assert (first.kind, second.kind) == ("handoff", "final")
    assert first.transfer.dst == second.transfer.src
    assert first.transfer.dst[1] in "3456"


def _single_rook_fen(square: Location) -> str:
    board = chess.Board(None)
    for name, symbol in ((square, "R"), ("e4", "K"), ("e5", "k")):
        board.set_piece_at(chess.parse_square(name), chess.Piece.from_symbol(symbol))
    return board.fen()


def test_dual_breaks_cycles_and_skips_finished_boards(dual: DualGantryOptimizer) -> None:
    start = {**START, "d1": "K", "e1": "Q"}
    plan = dual.optimize(start)
    assert (plan.evacuations, len(plan.moves)) == (1, 3)
    _assert_dual_reaches(plan, start, START)
    idle = dual.optimize(START)
    assert (idle.moves, idle.total_time_s) == ((), 0)
    _assert_dual_reaches(idle, START, START)


def test_dual_safety_holds_under_independent_sampling(dual: DualGantryOptimizer) -> None:
    """검증기의 해석적 계산과 별개로 5ms마다 헤드와 기물의 거리를 직접 잰다."""
    rng = random.Random(3)
    start = dict(zip(rng.sample(chess.SQUARE_NAMES, 32), START.values(), strict=True))
    plan = dual.optimize(start)
    report = _assert_dual_reaches(plan, start, START)
    centers = {site: CONFIG.position(site) for site in start}
    held: dict[int, tuple[PieceTransfer, Point]] = {}
    closest = gap = math.inf
    for step in range(int(plan.total_time_s / 0.005) + 2):
        heads = [_head_at(plan, head, step * 0.005) for head in (0, 1)]
        gap = min(gap, heads[1][0][1] - heads[0][0][1])
        for head, (position, motion) in enumerate(heads):
            moving = motion.transfer if motion and motion.kind == "carry" else None
            if head in held and held[head][0] is not moving:
                done = held.pop(head)[0]
                centers[done.dst] = CONFIG.position(done.dst)
            if moving is not None:
                centers.pop(moving.src, None)
                held[head] = (moving, position)
        points = [position for _, position in held.values()]
        for index, point in enumerate(points):
            others = [*centers.values(), *points[index + 1 :]]
            closest = min(closest, *(math.dist(point, other) for other in others))
    assert gap == pytest.approx(report.min_bridge_gap_mm, abs=1.0)
    assert gap >= CONFIG.min_bridge_gap_mm - 1e-6
    assert closest == pytest.approx(report.min_center_distance_mm, abs=0.5)
    assert closest >= CONFIG.min_center_distance_mm - 1e-6


def test_min_bridge_gap_matches_sampling() -> None:
    rng = random.Random(4)
    for _ in range(50):
        tracks = []
        for low, high in ((0, 200), (150, 385)):
            points = [(rng.uniform(0, 300), rng.uniform(low, high)) for _ in range(5)]
            tracks.append(timeline([Leg(tuple(points))], CONFIG, rng.uniform(0, 1)))
        a, b = (YTrack.of(motions, 0.0) for motions in tracks)

        def y(motions: list[Motion], t: float) -> float:
            if t <= motions[0].start_s:
                return motions[0].origin[1]
            active = next((m for m in motions if t <= m.end_s), None)
            return active.position_at(t)[1] if active else motions[-1].end[1]

        end = max(motions[-1].end_s for motions in tracks)
        sampled = min(
            y(tracks[1], t) - y(tracks[0], t) for t in (end * i / 4000 for i in range(4001))
        )
        assert min_bridge_gap(a, b, 0.0) == pytest.approx(sampled, abs=0.5)
        assert min_bridge_gap(a, b, 0.0) <= sampled + 1e-6


def test_dual_validator_catches_unsafe_timelines() -> None:
    def carry(src: Location, dst: Location, at: float, piece: PieceSymbol = "R") -> list[Motion]:
        route = (CONFIG.position(src), CONFIG.position(dst))
        transfer = PieceTransfer(piece=piece, src=src, dst=dst)
        return timeline([Leg(route, transfer)], CONFIG, at)

    # H1이 a5로 올라가는 동안 H2가 a6에 서 있으면 브릿지가 80mm보다 가까워진다.
    starts = CONFIG.position("a1"), CONFIG.position("a6")
    close = simulate_dual((carry("a1", "a5", 0), ()), starts, {"a1": "R"}, CONFIG)
    assert close.min_bridge_gap_mm == pytest.approx(55)

    # H2가 c3에 먼저 내려놓은 기물을 H1이 지나가다 친다. 순서가 반대면 안전하다.
    placement: Placement = {"a3": "R", "c5": "R"}
    starts = CONFIG.position("a3"), CONFIG.position("c5")
    first = carry("c5", "c3", 0)
    late, early = carry("a3", "e3", 10), carry("a3", "e3", 0)
    assert simulate_dual((late, first), starts, placement, CONFIG).collisions
    after = carry("c5", "c3", 10)
    assert not simulate_dual((early, after), starts, placement, CONFIG).collisions

    with pytest.raises(TrajectoryError):  # 레일 밖
        out = timeline([Leg(((0.0, 0.0), (0.0, -10.0)))], CONFIG)
        simulate_dual((out, ()), ((0.0, 0.0), (0.0, 385.0)), {}, CONFIG)
    with pytest.raises(ValueError):
        DualGantryOptimizer(CoreXYPhysicsConfig(min_bridge_gap_mm=20))
    with pytest.raises(ValueError):
        DualGantryOptimizer(CoreXYPhysicsConfig(min_bridge_gap_mm=250))


# --- 리플레이 내보내기 -------------------------------------------------------


def test_replay_frames_match_the_simulation() -> None:
    replay = export_replay.build_replay([("deadlock", "교착", 152)], CONFIG, fps=10)
    (scenario,) = replay["scenarios"]
    assert [(r["speed"], r["heads"]) for r in scenario["runs"]] == [
        (speed, heads) for speed in ("보수", "중속", "고속") for heads in (1, 2)
    ]
    assert any(move["kind"] == "evacuation" for move in scenario["runs"][0]["moves"])
    for run in scenario["runs"]:
        frames = run["frames"]
        times = [frame["t"] for frame in frames]
        assert times[0] == 0 and times[-1] == run["total_time_s"]
        assert all(0 < b - a <= 0.1 + 1e-3 for a, b in zip(times, times[1:]))
        assert all(len(frame["head_positions"]) == run["heads"] for frame in frames)
        assert all(len(frame["planned_path"]) == run["heads"] for frame in frames)
        clearances = [f["min_clearance_mm"] for f in frames if f["min_clearance_mm"] is not None]
        assert min(clearances) == pytest.approx(run["min_clearance_mm"], abs=0.011)
        assert max(f["current_speed_mm_s"] for f in frames) <= CONFIG.v_free
        squares = {tuple(replay["sites"][s]): s for s in replay["sites"]}
        final = {
            squares[p["x"], p["y"]]: (p["type"], p["color"]) for p in frames[-1]["piece_positions"]
        }
        for square, symbol in START.items():
            piece = chess.Piece.from_symbol(symbol)
            color = "white" if piece.color else "black"
            assert final[square] == (chess.piece_name(piece.piece_type), color)


def test_scenarios_are_distinct_and_cover_a_deadlock() -> None:
    planners = {"보수": benchmark_motion.make_planners(CONFIG)["보수"]}
    base = benchmark_motion.measure(0, planners)
    assert base is not None
    times = {0: (10.0, 0), 1: (52.0, 0), 2: (90.0, 1), 3: (60.0, 1), 4: (48.0, 0)}  # 평균 52
    outcomes = {
        seed: replace(base, optimized_s=seconds, evacuations=evacuations)
        for seed, (seconds, evacuations) in times.items()
    }
    picked = [(name, seed) for name, _, seed in export_replay.pick_scenarios(outcomes)]
    assert picked == [("average", 1), ("worst", 2), ("deadlock", 3)]


def test_viewer_embeds_data_and_needs_no_network() -> None:
    viewer = Path(__file__).resolve().parents[1] / "web" / "replay_viewer.html"
    html = viewer.read_text(encoding="utf-8")
    payload = json.dumps({"한글": [1, 2]}, ensure_ascii=False)
    embedded = export_replay.embed(export_replay.embed(html, "{}"), payload)
    packed = embedded.split('type="application/octet-stream">')[1].split("</script>")[0]
    assert gzip.decompress(base64.b64decode(packed)).decode() == payload
    assert "http://" not in html and "https://" not in html
    with pytest.raises(ValueError):
        export_replay.embed("<html></html>", payload)
