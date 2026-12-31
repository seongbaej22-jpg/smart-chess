"""R3: 엔진을 더 부르지 않고, 신경망 표로 수순 위의 정적 점수를 훑어 급변한 시점과 기물을 찾는다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import nnue_lut, symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Scene, Walk, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import mate_claim, material_claim
from experiments.search_lab.strategies.translate import Candidate, candidates


class R3StaticDeltaRadar:
    name = "R3_StaticDeltaRadar"

    def __init__(self) -> None:
        nnue_lut.load()  # 표는 서비스가 켜질 때 한 번만 올린다

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        if not scene.ask(scene.knobs.depth) or scene.edge < scene.knobs.min_eval:
            return scene.abstain()
        walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
        radar = scan(scene, walk)
        claim = radar_claim(scene, walk, radar)
        return build(scene, claim) if claim else scene.abstain()


@dataclass(frozen=True)
class Radar:
    ply: int  # 정적 점수가 가장 크게 뛴 시점. 0이면 뛴 곳이 없다
    jump: float  # 그때까지 유리한 쪽이 얻은 정적 점수
    movers: dict[chess.Square, float]  # 처음 판의 칸 → 그 기물의 몫이 자란 정도
    dirty: int  # 그 사이에 바뀐 구역


def scan(scene: Scene, walk: Walk) -> Radar:
    """수순의 판마다 정적 점수를 재고, 가장 크게 뛴 시점의 기물별 몫을 처음과 견준다."""
    sign = 1 if scene.leader else -1
    start = scene.static(scene.board)
    values = [sign * (scene.static(s.after) - start) for s in walk.steps]
    ply = max(range(len(values)), key=lambda i: values[i]) + 1 if values else 0
    jump = values[ply - 1] if ply else 0.0
    if not ply or jump <= 0:
        return Radar(0, 0.0, _excess(scene), phys.zone_mask(_king(scene), not scene.leader))
    after = walk.steps[ply - 1].after
    places = {s: s for s in chess.scan_forward(scene.board.occupied_co[scene.leader] & ~scene.board.kings)}
    for step in walk.steps[:ply]:
        if step.mover == scene.leader and step.origin in places:
            places[step.origin] = step.move.to_square
    alive = {o: s for o, s in places.items() if after.color_at(s) == scene.leader}
    before, now = scene.shares(scene.board, alive), scene.shares(after, alive.values())
    movers = {o: now[s] - before[o] for o, s in alive.items() if s in now and o in before}
    return Radar(ply, jump, movers, phys.dirty_squares(scene.board, after, scene.knobs.dirty_radius))


def _king(scene: Scene) -> chess.Square:
    king = scene.board.king(not scene.leader)
    assert king is not None
    return king


def _excess(scene: Scene) -> dict[chess.Square, float]:
    """기물마다, 같은 종류의 상대 기물이 보태는 몫의 평균보다 얼마나 더 보태는가."""
    board = scene.board
    shares = scene.shares(board, chess.scan_forward(board.occupied & ~board.kings))
    norm: dict[int, list[float]] = {}
    for s, value in shares.items():
        norm.setdefault(board.piece_type_at(s) or 0, []).append(value)
    return {
        s: value - sum(peers) / len(peers)
        for s, value in shares.items()
        if board.color_at(s) == scene.leader and (peers := norm[board.piece_type_at(s) or 0])
    }


def radar_claim(scene: Scene, walk: Walk, radar: Radar) -> Claim | None:
    if scene.lines[0].mate_in is not None:
        return mate_claim(scene, walk)
    if radar.jump >= scene.knobs.dynamic_gap and walk.gain >= scene.knobs.min_payoff:
        return material_claim(scene, walk)
    best = max(
        ((_radar_score(scene, c, radar), c) for c in candidates(scene.board, scene.leader)),
        key=lambda f: f[0],
        default=None,
    )
    if best is None or best[0] < scene.knobs.min_anchor * 4:
        return None
    return best[1].claim(min(1.0, best[0] / 4))


def _radar_score(scene: Scene, found: Candidate, radar: Radar) -> float:
    """범인의 몫이 자랐고 타깃이 바뀐 구역 안에 있을수록 높다."""
    growth = max((radar.movers.get(s, 0.0) for s in found.culprits), default=0.0)
    inside = any(radar.dirty & chess.BB_SQUARES[t] for t in found.targets)
    heard = 1.0 if growth >= scene.knobs.min_delta else 0.5 if growth > 0 else 0.0
    return found.strength * (0.5 + 0.3 * heard + 0.2 * inside)
