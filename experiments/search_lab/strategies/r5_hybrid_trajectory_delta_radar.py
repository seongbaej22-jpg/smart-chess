"""R5: 정적 레이더(R3)로 시점과 범인을 먼저 좁히고, 급변한 구간만 수순 추적과 반증(R1)으로 확인한다."""

from __future__ import annotations

from typing import Any

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import nnue_lut
from experiments.search_lab.strategies.common import Claim, Scene, Walk, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import payoff_claim, rank_by_anchor
from experiments.search_lab.strategies.r3_static_delta_radar import Radar, scan


class R5HybridTrajectoryDeltaRadar:
    name = "R5_Hybrid_Trajectory_DeltaRadar"

    def __init__(self) -> None:
        nnue_lut.load()  # 표는 서비스가 켜질 때 한 번만 올린다

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        if not scene.ask(scene.knobs.depth) or scene.edge < scene.knobs.min_eval:
            return scene.abstain()
        walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
        radar = scan(scene, walk)
        claim = None
        if radar.jump >= scene.knobs.dynamic_gap or scene.lines[0].mate_in is not None:
            claim = payoff_claim(scene, walk)
        claim = claim or _agreed_claim(scene, walk, radar)
        return build(scene, claim) if claim else scene.abstain()


def _agreed_claim(scene: Scene, walk: Walk, radar: Radar) -> Claim | None:
    """수순이 다투고, 레이더도 범인의 몫이 자랐다고 보는 후보를 먼저 고른다."""
    best: tuple[float, Claim] | None = None
    for found, anchor in rank_by_anchor(scene, walk):
        heard = max((radar.movers.get(s, 0.0) for s in found.culprits), default=0.0) > 0
        if anchor < scene.knobs.min_anchor and not heard:
            continue
        score = found.strength * (0.5 + anchor) * (1.2 if heard else 1.0)
        if best is None or score > best[0]:
            best = (score, found.claim(anchor))
    return best[1] if best else None
