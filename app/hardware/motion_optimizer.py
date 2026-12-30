"""목표 국면까지의 기물 이동을 가장 짧은 시간에 끝내도록 계획한다.

1. 헝가리안 매칭: 같은 종류의 기물 중 무엇을 어느 칸에 놓을지 총 이동 거리가 최소가 되게 정한다.
2. 순서 결정: 도착 칸이 빈 이동 중 헤드에서 가장 가까운 것부터 옮긴다. 서로 자리를 막은
   순환만 남으면 기물 하나를 가까운 빈칸으로 대피시켜 푼다.
3. 경로 탐색: 방향 전환 페널티가 있는 반칸 A*로 기물 사이의 틈을 지나는 경로를 찾는다.

결과의 transfers는 motion_planner와 같은 MotionCommand이므로 HardwareInterface.execute()에
그대로 넘길 수 있다. plan_setup()과 plan_move()는 PhysicalBoard에 commit()할 수 있는
MotionPlan을 돌려준다.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import chess

from app.core.schemas import (
    BoardAction,
    Location,
    MotionCommand,
    MoveAction,
    PieceSymbol,
    PieceTransfer,
)
from app.hardware.motion_planner import (
    SLOTS_PER_COLOR,
    MotionPlan,
    MotionPlanningError,
    PhysicalBoard,
)
from app.hardware.physics_profile import (
    CoreXYPhysicsConfig,
    Leg,
    Motion,
    Point,
    YTrack,
    min_bridge_gap,
    segment_distance,
    timeline,
)

HOME: Location = "a1"

_Node = tuple[int, int]  # 반칸 단위 격자점. a1의 중심이 (0, 0), b1의 중심이 (2, 0)이다.
_Move = tuple[PieceSymbol, Location, Location]

_STRAIGHT = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_SQUARES: tuple[Location, ...] = tuple(chess.SQUARE_NAMES)
_SLOTS: dict[bool, tuple[Location, ...]] = {
    white: tuple(f"{'W' if white else 'B'}{i:02d}" for i in range(SLOTS_PER_COLOR))
    for white in (True, False)
}

# 매칭 비용에 쓰는 가중치(mm). 실제 거리보다 충분히 크거나 작기만 하면 된다.
_MUST_FILL = 1e6  # 목표 칸은 반드시 채운다
_FORBIDDEN = 1e9  # 종류가 다른 기물은 놓을 수 없다
_MOVE_TIE_BREAK = 1e-3  # 거리가 같으면 옮기는 기물 수가 적은 쪽을 고른다


@dataclass(frozen=True)
class OptimizedPlan:
    """command.transfers[i]의 운반 경로가 routes[i]다. 옮길 것이 없으면 command는 None."""

    command: MotionCommand | None
    routes: tuple[tuple[Point, ...], ...]
    evacuations: int  # 순환 교착을 풀기 위해 추가한 임시 대피 횟수
    head_start: Point
    final_placement: dict[Location, PieceSymbol]

    @property
    def transfers(self) -> tuple[PieceTransfer, ...]:
        return self.command.transfers if self.command is not None else ()

    @property
    def legs(self) -> tuple[Leg, ...]:
        """빈손 이동까지 포함해 simulate()에 넣을 수 있는 전체 경로."""
        legs: list[Leg] = []
        head = self.head_start
        for transfer, route in zip(self.transfers, self.routes, strict=True):
            legs.append(Leg((head, route[0])))
            legs.append(Leg(route, transfer))
            head = route[-1]
        return tuple(legs)


class HalfGridRouter:
    """반칸 격자에서 이동 시간이 최소인 운반 경로를 찾는 A*.

    간선 하나가 '멈추지 않고 달리는 직선 구간' 전체이고, 비용은 그 구간의 속도 프로파일
    시간이다. 꺾을 때마다 감속과 재가속 시간이 비용에 더해지므로 이것이 곧 방향 전환
    페널티이며, 찾은 경로의 비용은 simulate()가 계산하는 시간과 정확히 같다.

    격자 방향(상하좌우와 대각선)으로 달리되, 첫 구간과 마지막 구간은 막는 기물이 없으면
    임의 각도로 곧장 갈 수 있다. allow_diagonal과 allow_direct를 모두 끄면 90°로만 꺾는다.
    """

    def __init__(
        self,
        config: CoreXYPhysicsConfig,
        *,
        allow_diagonal: bool = True,
        allow_direct: bool = True,
        y_limits_mm: tuple[float, float] = (-math.inf, math.inf),
    ) -> None:
        """y_limits_mm은 브릿지가 갈 수 있는 Y 범위. 경로는 이 안에서만 찾는다."""
        self._config = config
        self._directions = _STRAIGHT + (_DIAGONAL if allow_diagonal else ())
        self._allow_direct = allow_direct
        self._half = config.square_size_mm / 2
        sites = (*_SQUARES, *_SLOTS[True], *_SLOTS[False])
        self._node: dict[Location, _Node] = {}
        for site in sites:
            x, y = config.grid_position(site)
            self._node[site] = (round(2 * x), round(2 * y))
        self._bit = {site: 1 << index for index, site in enumerate(sites)}
        # 기물이 판 가장자리 밖으로 걸치지 않도록 바깥쪽 칸의 중심까지만 쓴다.
        self._x_range = _span(node[0] for node in self._node.values())
        self._y_range = _span(
            y
            for y in range(max(node[1] for node in self._node.values()) + 1)
            if y_limits_mm[0] - 1e-6 <= y * self._half <= y_limits_mm[1] + 1e-6
        )
        self._masks: dict[tuple[_Node, _Node], int] = {}
        self._times: dict[int, float] = {}

    def route(
        self, src: Location, dst: Location, occupied: Iterable[Location]
    ) -> tuple[Point, ...]:
        """src의 기물을 dst로 옮기는 경로. occupied에 src가 들어 있어도 된다."""
        blocked = 0
        for location in occupied:
            if location == dst:
                raise MotionPlanningError(f"{dst}가 비어 있지 않습니다")
            if location != src:
                blocked |= self._bit[location]
        start, goal = self._node[src], self._node[dst]
        cost = {start: 0.0}
        parent: dict[_Node, _Node] = {}
        queue = [(self._time(start, goal), 0.0, start)]
        while queue:
            _, spent, node = heapq.heappop(queue)
            if node == goal:
                return self._trace(parent, goal)
            if spent > cost[node]:
                continue
            settle = self._config.t_corner if node != start else 0.0
            for neighbor in self._neighbors(node, start, goal, blocked):
                total = spent + settle + self._time(node, neighbor)
                if total < cost.get(neighbor, math.inf):
                    cost[neighbor] = total
                    parent[neighbor] = node
                    # 남은 거리를 직선으로 달리는 시간은 실제보다 길 수 없다.
                    estimate = total + self._time(neighbor, goal)
                    heapq.heappush(queue, (estimate, total, neighbor))
        raise MotionPlanningError(
            f"{src}에서 {dst}로 가는 길이 없습니다. 반칸 통로의 중심 거리는 "
            f"{self._half:g}mm인데 {self._config.min_center_distance_mm:g}mm가 필요합니다"
        )

    def swept(self, route: Sequence[Point]) -> frozenset[Location]:
        """이 경로로 기물을 나르는 동안 비어 있어야 하는 칸."""
        nodes = [(round(x / self._half), round(y / self._half)) for x, y in route]
        mask = 0
        for start, end in zip(nodes, nodes[1:]):
            mask |= self._mask(start, end)
        return frozenset(site for site, bit in self._bit.items() if bit & mask)

    def _neighbors(
        self, node: _Node, start: _Node, goal: _Node, blocked: int
    ) -> Iterable[_Node]:
        """node에서 한 번도 멈추지 않고 갈 수 있는 격자점."""
        if self._allow_direct:
            if not self._mask(node, goal) & blocked:
                yield goal
            elif node == start:
                for x in self._x_range:
                    for y in self._y_range:
                        if (x, y) != node and not self._mask(node, (x, y)) & blocked:
                            yield x, y
        for dx, dy in self._directions:
            current = node
            while True:
                following = (current[0] + dx, current[1] + dy)
                if (
                    following[0] not in self._x_range
                    or following[1] not in self._y_range
                    or self._mask(current, following) & blocked
                ):
                    break
                yield following
                current = following

    def _mask(self, start: _Node, end: _Node) -> int:
        """이 직선을 지날 때 비어 있어야 하는 칸들의 비트마스크."""
        key = (start, end)
        if (mask := self._masks.get(key)) is None:
            limit = self._config.min_center_distance_mm - 1e-6
            a, b = self._point(start), self._point(end)
            mask = 0
            for site, node in self._node.items():
                if segment_distance(self._point(node), a, b) < limit:
                    mask |= self._bit[site]
            self._masks[key] = mask
        return mask

    def _time(self, start: _Node, end: _Node) -> float:
        key = (end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2
        if (time := self._times.get(key)) is None:
            time = self._config.carry_profile(math.sqrt(key) * self._half).duration
            self._times[key] = time
        return time

    def _point(self, node: _Node) -> Point:
        return node[0] * self._half, node[1] * self._half

    def _trace(self, parent: Mapping[_Node, _Node], goal: _Node) -> tuple[Point, ...]:
        path = [goal]
        while path[-1] in parent:
            path.append(parent[path[-1]])
        return tuple(self._point(node) for node in reversed(path))


class MotionOptimizer:
    def __init__(
        self,
        config: CoreXYPhysicsConfig | None = None,
        *,
        router: HalfGridRouter | None = None,
    ) -> None:
        self.config = config if config is not None else CoreXYPhysicsConfig()
        self.router = router if router is not None else HalfGridRouter(self.config)

    # --- 국면 세팅과 리셋 ---

    def optimize(
        self,
        placement: Mapping[Location, PieceSymbol],
        target_fen: str = chess.STARTING_FEN,
        *,
        head: Location = HOME,
    ) -> OptimizedPlan:
        """현재 판과 대피소의 기물로 target_fen의 배치를 만든다. 남는 기물은 대피소로 간다."""
        assignment = self.assign(placement, target_fen)
        moves = [(placement[s], s, d) for s, d in assignment.items() if s != d]
        order, evacuations = self._sequence(moves, set(placement), head)
        return self._route_all(order, placement, head, evacuations)

    def assign(
        self, placement: Mapping[Location, PieceSymbol], target_fen: str
    ) -> dict[Location, Location]:
        """모든 기물의 목적지. 직선 거리의 합이 최소이고, 그중 옮기는 기물 수도 최소다."""
        target = {
            chess.square_name(square): piece.symbol()
            for square, piece in chess.BaseBoard(target_fen.split()[0]).piece_map().items()
        }
        if missing := Counter(target.values()) - Counter(placement.values()):
            raise MotionPlanningError(f"목표 국면에 필요한 기물이 없습니다: {dict(missing)}")

        assignment: dict[Location, Location] = {}
        for white in (True, False):
            sources = sorted(s for s, p in placement.items() if p.isupper() == white)
            squares = sorted(s for s, p in target.items() if p.isupper() == white)
            destinations = (*squares, *_SLOTS[white])
            if len(sources) > len(destinations):
                raise MotionPlanningError("남는 기물을 넣을 보관 슬롯이 부족합니다")
            cost = [
                [
                    self._match_cost(source, destination, placement[source], target)
                    for destination in destinations
                ]
                for source in sources
            ]
            for source, column in zip(sources, hungarian(cost), strict=True):
                assignment[source] = destinations[column]
        return assignment

    def _match_cost(
        self,
        source: Location,
        destination: Location,
        piece: PieceSymbol,
        target: Mapping[Location, PieceSymbol],
    ) -> float:
        wanted = target.get(destination)
        if wanted is not None and wanted != piece:
            return _FORBIDDEN
        cost = self._distance(source, destination)
        if source != destination:
            cost += _MOVE_TIE_BREAK
        return cost - _MUST_FILL if wanted is not None else cost

    # --- 순서 결정 ---

    def _sequence(
        self, moves: Iterable[_Move], occupied: set[Location], head: Location
    ) -> tuple[list[_Move], int]:
        """Greedy Nearest-Next. 옮길 수 있는 것이 없으면 하나를 임시로 대피시킨다."""
        pending = {src: (piece, dst) for piece, src, dst in moves}
        order: list[_Move] = []
        evacuations = 0
        while pending:
            ready = [src for src, (_, dst) in pending.items() if dst not in occupied]
            if ready:
                src = min(ready, key=lambda s: (self._distance(head, s), s))
                piece, dst = pending.pop(src)
            else:
                src, dst = self._pick_evacuation(pending, occupied, head)
                piece, final = pending.pop(src)
                pending[dst] = (piece, final)
                evacuations += 1
            occupied.remove(src)
            occupied.add(dst)
            order.append((piece, src, dst))
            head = dst
        return order, evacuations

    def _pick_evacuation(
        self,
        pending: Mapping[Location, tuple[PieceSymbol, Location]],
        occupied: set[Location],
        head: Location,
    ) -> tuple[Location, Location]:
        """순환을 푸는 비용이 가장 작은 기물과, 그 기물에서 가장 가까운 빈칸을 고른다."""
        # 다른 기물이 갈 칸으로 대피하면 새 교착이 생길 수 있다.
        reserved = occupied | {dst for _, dst in pending.values()}
        best: tuple[float, Location, Location] | None = None
        for src, (piece, dst) in pending.items():
            free = [s for s in (*_SQUARES, *_SLOTS[piece.isupper()]) if s not in reserved]
            if not free:
                continue
            temporary = min(free, key=lambda s: (self._distance(src, s), s))
            detour = (
                self._free_time(head, src)
                + self._carry_time(src, temporary)
                + self._carry_time(temporary, dst)
                - self._carry_time(src, dst)
            )
            best = min(best or (math.inf, "", ""), (detour, src, temporary))
        if best is None:
            raise MotionPlanningError("임시로 대피시킬 빈칸이 없습니다")
        return best[1], best[2]

    def _route_all(
        self,
        order: Sequence[_Move],
        placement: Mapping[Location, PieceSymbol],
        head: Location,
        evacuations: int = 0,
    ) -> OptimizedPlan:
        pieces = dict(placement)
        transfers: list[PieceTransfer] = []
        routes: list[tuple[Point, ...]] = []
        for piece, src, dst in order:
            routes.append(self.router.route(src, dst, pieces))
            transfers.append(PieceTransfer(piece=piece, src=src, dst=dst))
            pieces[dst] = pieces.pop(src)
        return OptimizedPlan(
            command=MotionCommand(transfers=tuple(transfers)) if transfers else None,
            routes=tuple(routes),
            evacuations=evacuations,
            head_start=self.config.position(head),
            final_placement=pieces,
        )

    # --- 대피소 ---

    def nearest_free_slot(
        self, location: Location, *, white: bool, occupied: Iterable[Location]
    ) -> Location:
        """잡힌 말을 넣을, 현재 위치에서 가장 가까운 자기 색 빈 슬롯."""
        taken = set(occupied)
        free = [slot for slot in _SLOTS[white] if slot not in taken]
        if not free:
            raise MotionPlanningError("빈 보관 슬롯이 없습니다")
        return min(free, key=lambda s: (self._distance(location, s), s))

    # --- motion_planner 연결 ---

    def route_command(
        self,
        command: MotionCommand,
        placement: Mapping[Location, PieceSymbol],
        *,
        head: Location = HOME,
    ) -> OptimizedPlan:
        """이미 정해진 이동의 순서와 목적지는 그대로 두고 경로만 구한다."""
        order = [(t.piece, t.src, t.dst) for t in command.transfers]
        plan = self._route_all(order, placement, head)
        return OptimizedPlan(
            command, plan.routes, 0, plan.head_start, plan.final_placement
        )

    def plan_setup(
        self,
        board: PhysicalBoard,
        target_fen: str = chess.STARTING_FEN,
        *,
        head: Location = HOME,
    ) -> tuple[MotionPlan, OptimizedPlan] | None:
        """board를 target_fen으로 바꾸는 계획. 이미 그 배치면 None.

        ACK를 받은 뒤 board.commit()하면 target_fen에서 새로 시작하며 이전 수순은 사라진다.
        """
        optimized = self.optimize(board.placement(), target_fen, head=head)
        if optimized.command is None:
            return None
        result = PhysicalBoard(target_fen)
        _set_slots(result, optimized.final_placement)
        return MotionPlan(optimized.command, result, board._version), optimized

    def plan_move(
        self, board: PhysicalBoard, action: BoardAction, *, head: Location = HOME
    ) -> tuple[MotionPlan, OptimizedPlan]:
        """board.plan()과 같지만 대피소 슬롯을 번호순이 아니라 가까운 순으로 고른다."""
        plan = board.plan(action)
        placement = board.placement()
        if isinstance(action, MoveAction):
            pieces = dict(placement)
            transfers: list[PieceTransfer] = []
            for transfer in plan.command.transfers:
                src, dst = transfer.src, transfer.dst
                if _is_slot(src):
                    spares = [
                        s for s, p in pieces.items() if _is_slot(s) and p == transfer.piece
                    ]
                    src = min(spares, key=lambda s: (self._distance(s, dst), s))
                if _is_slot(dst):
                    white = transfer.piece.isupper()
                    dst = self.nearest_free_slot(src, white=white, occupied=pieces)
                pieces[dst] = pieces.pop(src)
                transfers.append(PieceTransfer(piece=transfer.piece, src=src, dst=dst))
            command = MotionCommand(transfers=tuple(transfers))
            _set_slots(plan.result, pieces)
            plan.result._history[-1] = command.transfers  # 되돌리기도 같은 슬롯을 쓴다
            plan = MotionPlan(command, plan.result, plan.base_version)
        return plan, self.route_command(plan.command, placement, head=head)

    # --- 거리와 시간 ---

    def _distance(self, a: Location, b: Location) -> float:
        return math.dist(self.config.position(a), self.config.position(b))

    def _free_time(self, a: Location, b: Location) -> float:
        return self.config.free_profile(self._distance(a, b)).duration

    def _carry_time(self, a: Location, b: Location) -> float:
        return self.config.carry_profile(self._distance(a, b)).duration


# --- 2헤드 듀얼 갠트리 -------------------------------------------------------

DUAL_HOME: tuple[Location, Location] = ("a1", "a8")
_DELAY_STEP_S = 0.05  # 상대 브릿지가 지나가기를 기다리는 시간을 찾는 간격


HopKind = Literal["final", "handoff", "evacuation"]


@dataclass(frozen=True)
class DualMove:
    head: int  # 0이면 H1, 1이면 H2
    transfer: PieceTransfer
    kind: HopKind


@dataclass(frozen=True)
class DualPlan:
    """timelines[0]이 1랭크 쪽 헤드(H1), [1]이 8랭크 쪽 헤드(H2)의 동작이다.

    두 헤드가 동시에 움직이므로 순서대로 실행하는 MotionCommand로는 나타낼 수 없다.
    """

    starts: tuple[Point, Point]
    timelines: tuple[tuple[Motion, ...], tuple[Motion, ...]]
    moves: tuple[DualMove, ...]  # 맡긴 순서. 헤드별로 보면 타임라인의 운반 순서와 같다
    total_time_s: float
    final_placement: dict[Location, PieceSymbol]

    @property
    def handoffs(self) -> int:
        """한 헤드가 끝까지 나를 수 없어 중첩 구간에 내려놓은 횟수."""
        return sum(move.kind == "handoff" for move in self.moves)

    @property
    def evacuations(self) -> int:
        return sum(move.kind == "evacuation" for move in self.moves)

    @property
    def yields(self) -> int:
        """다른 브릿지에 길을 비켜 준 횟수."""
        return sum(m.kind == "yield" for motions in self.timelines for m in motions)


@dataclass(frozen=True)
class _Job:
    """헤드에 마지막으로 맡긴 운반. 상대 헤드의 계획이 피해야 할 정보를 담는다."""

    src: Location
    dst: Location
    swept: frozenset[Location]
    carry_start_s: float
    end_s: float


@dataclass
class _Head:
    router: HalfGridRouter
    reach: frozenset[Location]
    position: Point
    motions: list[Motion]
    idle_at: float = 0.0
    job: _Job | None = None


@dataclass(frozen=True)
class _Hop:
    src: Location
    dst: Location
    kind: HopKind


class DualGantryOptimizer:
    """같은 Y 레일을 쓰는 X-브릿지 두 개로 국면을 세팅하는 계획을 세운다.

    두 브릿지는 서로 넘어갈 수 없고 min_bridge_gap_mm 이상 떨어져 있어야 하므로, 레일 끝까지
    가는 것은 자기 쪽 헤드뿐이다. 기본값에서 H1은 1~6랭크, H2는 3~8랭크에 닿는다. 한 헤드로
    끝낼 수 없는 이동은 둘 다 닿는 빈칸에 내려놓아 상대가 이어받게 한다(핸드오프).

    먼저 한가해지는 헤드부터, 가장 빨리 집을 수 있는 기물을 맡긴다. 이미 정해진 상대의 동작과
    부딪히면 출발을 늦추고, 상대가 멈춰 선 자리 때문에 갈 수 없으면 상대를 비켜 세운다.
    어느 시점에든 '두 헤드가 정해진 동작만 마치고 멈춰도 안전하다'는 조건이 유지되므로
    한쪽을 기다리느라 양쪽이 멈추는 일은 생기지 않는다.
    """

    def __init__(self, config: CoreXYPhysicsConfig | None = None) -> None:
        self.config = config if config is not None else CoreXYPhysicsConfig()
        self._single = MotionOptimizer(self.config)
        bottom, top = self.config.rail_range_mm
        gap = self.config.min_bridge_gap_mm
        if gap < self.config.min_center_distance_mm:
            raise ValueError("브릿지 최소 간격이 기물 최소 중심 거리보다 좁습니다")
        limits = ((bottom, top - gap), (bottom + gap, top))
        self._routers = tuple(
            HalfGridRouter(self.config, y_limits_mm=limit) for limit in limits
        )
        self._reach = tuple(
            frozenset(
                site
                for site in (*_SQUARES, *_SLOTS[True], *_SLOTS[False])
                if low - 1e-6 <= self.config.position(site)[1] <= high + 1e-6
            )
            for low, high in limits
        )
        self._shared = [s for s in _SQUARES if s in self._reach[0] & self._reach[1]]
        if not self._shared:
            raise ValueError("두 헤드가 모두 닿는 칸이 없어 기물을 주고받을 수 없습니다")

    def optimize(
        self,
        placement: Mapping[Location, PieceSymbol],
        target_fen: str = chess.STARTING_FEN,
        *,
        heads: tuple[Location, Location] = DUAL_HOME,
    ) -> DualPlan:
        """현재 판과 대피소의 기물로 target_fen의 배치를 만든다. heads는 두 헤드의 시작 위치."""
        assignment = self._single.assign(placement, target_fen)
        pending = {s: (placement[s], d) for s, d in assignment.items() if s != d}
        pieces = dict(placement)  # 지금까지 맡긴 운반이 모두 끝났을 때의 배치
        crew = [
            _Head(router, reach, self.config.position(start), [])
            for router, reach, start in zip(self._routers, self._reach, heads, strict=True)
        ]
        moves: list[DualMove] = []
        finished = 0.0
        while pending:
            index = 0 if crew[0].idle_at <= crew[1].idle_at else 1
            head, other = crew[index], crew[1 - index]
            hops = self._hops(head, other, pending, pieces)
            if not hops:
                events = [other.idle_at]
                if other.job is not None:
                    events += [other.job.carry_start_s, other.job.end_s]
                later = [t for t in events if t > head.idle_at + 1e-9]
                if later:
                    head.idle_at = min(later)
                    continue
                # 둘 다 할 일이 없는 시각이면 상대에게 넘긴다. 상대도 없으면 교착이다.
                index = 1 - index
                head, other = other, head
                hops = self._hops(head, other, pending, pieces)
                if not hops:
                    raise MotionPlanningError("두 헤드 모두 옮길 수 있는 기물이 없습니다")
            hop, transfer = self._commit_best(index, crew, hops, pieces)
            piece, final = pending.pop(hop.src)
            if hop.dst != final:
                pending[hop.dst] = (piece, final)
            pieces[hop.dst] = pieces.pop(hop.src)
            moves.append(DualMove(index, transfer, hop.kind))
            finished = max(finished, head.idle_at)
        return DualPlan(
            starts=(self.config.position(heads[0]), self.config.position(heads[1])),
            timelines=(tuple(crew[0].motions), tuple(crew[1].motions)),
            moves=tuple(moves),
            total_time_s=finished,
            final_placement=pieces,
        )

    # --- 후보 ---

    def _hops(
        self,
        head: _Head,
        other: _Head,
        pending: Mapping[Location, tuple[PieceSymbol, Location]],
        pieces: Mapping[Location, PieceSymbol],
    ) -> list[_Hop]:
        """head가 지금 시작할 수 있는 운반."""
        now = head.idle_at
        job = other.job if other.job is not None and other.job.end_s > now + 1e-9 else None
        closed = set(pieces)
        if job is not None:
            closed |= job.swept  # 상대가 지나가는 길에는 내려놓지 않는다
            if job.carry_start_s > now + 1e-9:
                closed.add(job.src)
        available = {
            src: move
            for src, move in pending.items()
            if src in head.reach and (job is None or src != job.dst)
        }
        reserved = closed | {final for _, final in pending.values()}
        hops: list[_Hop] = []
        for src, (piece, final) in available.items():
            if final in head.reach:
                if final not in closed:
                    hops.append(_Hop(src, final, "final"))
            elif src not in other.reach:
                shared = [s for s in self._shared if s not in reserved] or [
                    s
                    for s in _SLOTS[piece.isupper()]
                    if s in head.reach and s in other.reach and s not in reserved
                ]
                if shared:
                    hops.append(_Hop(src, self._nearest_between(src, final, shared), "handoff"))
        if hops:
            return hops
        for src in available:
            if not _in_cycle(src, pending):
                continue
            piece, final = pending[src]
            free = [
                s
                for s in (*_SQUARES, *_SLOTS[piece.isupper()])
                if s in head.reach and s not in reserved
            ]
            if free:
                temporary = min(free, key=lambda s: (self._single._distance(src, s), s))
                hops.append(_Hop(src, temporary, "evacuation"))
        return hops

    def _nearest_between(
        self, src: Location, final: Location, free: Sequence[Location]
    ) -> Location:
        distance = self._single._distance
        return min(free, key=lambda s: (distance(src, s) + distance(s, final), s))

    # --- 시간표 ---

    def _commit_best(
        self,
        index: int,
        crew: Sequence[_Head],
        hops: Sequence[_Hop],
        pieces: Mapping[Location, PieceSymbol],
    ) -> tuple[_Hop, PieceTransfer]:
        """가장 빨리 집을 수 있는 후보를 골라 두 헤드의 시간표에 반영한다."""
        head, other = crew[index], crew[1 - index]
        now = head.idle_at
        obstacles = set(pieces)
        if other.job is not None and other.job.carry_start_s > now + 1e-9:
            obstacles.add(other.job.src)

        best: tuple[float, _Hop, tuple[Point, ...], float, Motion | None] | None = None
        for hop in sorted(hops, key=lambda h: (self._head_time(head, h.src), h.src)):
            earliest = self._head_time(head, hop.src)
            if best is not None and earliest >= best[0]:
                break  # 기다림이 없어도 이미 찾은 것보다 늦다
            route = head.router.route(hop.src, hop.dst, obstacles)
            transfer = PieceTransfer(piece=pieces[hop.src], src=hop.src, dst=hop.dst)
            legs = (Leg((head.position, route[0])), Leg(route, transfer))
            delay, step_aside = self._fit(index, head, other, timeline(legs, self.config))
            if best is None or earliest + delay < best[0]:
                best = earliest + delay, hop, route, delay, step_aside
        assert best is not None
        _, hop, route, delay, step_aside = best

        if step_aside is not None:
            other.motions.append(step_aside)
            other.position, other.idle_at = step_aside.end, step_aside.end_s
        transfer = PieceTransfer(piece=pieces[hop.src], src=hop.src, dst=hop.dst)
        legs = (Leg((head.position, route[0])), Leg(route, transfer))
        motions = timeline(legs, self.config, now + delay)
        head.motions += motions
        head.position, head.idle_at = route[-1], motions[-1].end_s
        lift = next(m for m in motions if m.kind == "lift")
        head.job = _Job(
            hop.src, hop.dst, head.router.swept(route), lift.end_s, motions[-1].end_s
        )
        return hop, transfer

    def _head_time(self, head: _Head, src: Location) -> float:
        distance = math.dist(head.position, self.config.position(src))
        return self.config.free_profile(distance).duration

    def _fit(
        self, index: int, head: _Head, other: _Head, motions: Sequence[Motion]
    ) -> tuple[float, Motion | None]:
        """motions를 시작하려면 얼마나 기다려야 하는지와, 필요하면 상대가 비켜설 동작."""
        gap = self.config.min_bridge_gap_mm
        now = head.idle_at
        ys = [y for m in motions for _, y in (m.origin, m.end)]
        # 상대는 이 선을 넘어 들어와 있으면 안 된다.
        line = max(ys) + gap if index == 0 else min(ys) - gap
        blocked = other.position[1] < line if index == 0 else other.position[1] > line
        step_aside = None
        others = [m for m in other.motions if m.end_s > now]
        if blocked:
            end = (other.position[0], line)
            profile = self.config.free_profile(abs(line - other.position[1]))
            step_aside = Motion(
                "yield", max(now, other.idle_at), profile.duration, other.position, end, profile
            )
            others.append(step_aside)
        mine = YTrack.of(motions, head.position[1])
        theirs = YTrack.of(others, other.position[1])
        latest = max(0.0, (others[-1].end_s if others else now) - now)
        delay = 0.0
        while delay < latest and self._gap(index, mine, theirs, now, delay) < gap - 1e-9:
            delay += _DELAY_STEP_S
        return min(delay, latest), step_aside

    def _gap(
        self, index: int, mine: YTrack, theirs: YTrack, now: float, delay: float
    ) -> float:
        limit = self.config.min_bridge_gap_mm - 1e-9
        if index == 0:
            return min_bridge_gap(
                mine, theirs, now, lower_delay=now + delay, stop_below=limit
            )
        return min_bridge_gap(theirs, mine, now, upper_delay=now + delay, stop_below=limit)


def _in_cycle(
    src: Location, pending: Mapping[Location, tuple[PieceSymbol, Location]]
) -> bool:
    """src의 도착 칸을 막은 기물을 따라가면 src로 돌아오는가."""
    current = pending[src][1]
    while current in pending and current != src:
        current = pending[current][1]
    return current == src


def hungarian(cost: Sequence[Sequence[float]]) -> list[int]:
    """행마다 서로 다른 열을 배정해 비용 합을 최소로 만든다(Kuhn-Munkres, O(행² x 열)).

    열이 행보다 적으면 안 된다. 반환값의 i번째가 i번 행에 배정된 열이다.
    """
    rows = len(cost)
    columns = len(cost[0]) if rows else 0
    if rows > columns:
        raise ValueError(f"열이 행보다 적습니다: {rows}행 {columns}열")
    # 0번 행과 열은 증가 경로의 시작점으로 쓰는 가상 노드다.
    row_potential = [0.0] * (rows + 1)
    column_potential = [0.0] * (columns + 1)
    matched_row = [0] * (columns + 1)
    for row in range(1, rows + 1):
        matched_row[0] = row
        slack = [math.inf] * (columns + 1)
        previous = [0] * (columns + 1)
        visited = [False] * (columns + 1)
        column = 0
        while matched_row[column]:
            visited[column] = True
            current = matched_row[column]
            delta, following = math.inf, 0
            for j in range(1, columns + 1):
                if visited[j]:
                    continue
                reduced = (
                    cost[current - 1][j - 1] - row_potential[current] - column_potential[j]
                )
                if reduced < slack[j]:
                    slack[j], previous[j] = reduced, column
                if slack[j] < delta:
                    delta, following = slack[j], j
            for j in range(columns + 1):
                if visited[j]:
                    row_potential[matched_row[j]] += delta
                    column_potential[j] -= delta
                else:
                    slack[j] -= delta
            column = following
        while column:
            matched_row[column] = matched_row[previous[column]]
            column = previous[column]
    result = [0] * rows
    for column in range(1, columns + 1):
        if matched_row[column]:
            result[matched_row[column] - 1] = column - 1
    return result


def _set_slots(board: PhysicalBoard, placement: Mapping[Location, PieceSymbol]) -> None:
    # PhysicalBoard에는 슬롯을 지정하는 공개 API가 없다. 이 모듈에서 내부 상태를 만지는
    # 곳은 여기와 plan_setup(), plan_move()뿐이다.
    board._slots = {s: p for s, p in placement.items() if _is_slot(s)}


def _is_slot(location: Location) -> bool:
    return location[0] in "WB"


def _span(values: Iterable[int]) -> range:
    ordered = sorted(values)
    return range(ordered[0], ordered[-1] + 1)
