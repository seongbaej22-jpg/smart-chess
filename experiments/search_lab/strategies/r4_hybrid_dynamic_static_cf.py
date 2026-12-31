"""R4: 탐색 점수와 정적 점수가 크게 다르면 수순에(R1), 비슷하면 지금 판에(R2) 원인이 있다고 본다."""

from __future__ import annotations

from typing import Any

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import nnue_lut
from experiments.search_lab.strategies.common import Scene, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import anchored_claim, payoff_claim
from experiments.search_lab.strategies.r2_local_counterfactual import counterfactual_claim


class R4HybridDynamicStaticCF:
    name = "R4_Hybrid_DynamicStatic_CF"

    def __init__(self) -> None:
        nnue_lut.load()  # 표는 서비스가 켜질 때 한 번만 올린다

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        if not scene.ask(scene.knobs.depth) or scene.edge < scene.knobs.min_eval:
            return scene.abstain()
        dynamic = abs(scene.cp - scene.static(scene.board)) > scene.knobs.dynamic_gap
        if dynamic:
            walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
            claim = payoff_claim(scene, walk) or anchored_claim(scene, walk)
        else:
            claim = counterfactual_claim(scene)
        return build(scene, claim) if claim else scene.abstain()
