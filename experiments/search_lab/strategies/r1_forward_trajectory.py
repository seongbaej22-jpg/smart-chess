"""R1: 수순을 정지점까지 따라가 결과를 먼저 찾고, 그 결과를 만든 기물을 되짚는다.

수순이 메이트나 기물 이득으로 끝나면 그것이 원인이다. 첫 수가 희생이면 받을 때와 거절할 때를 모두 확인한다.
수순이 조용하면 지금 판의 압박 가운데 수순이 실제로 다투는 것을 고른다.
"""

from __future__ import annotations

from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Scene, Step, Walk, build, follow
from experiments.search_lab.strategies.translate import Candidate, anchor_of, candidates


class R1ForwardTrajectory:
    name = "R1_ForwardTrajectory"

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        if not scene.ask(scene.knobs.depth) or scene.edge < scene.knobs.min_eval:
            return scene.abstain()
        walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
        claim = payoff_claim(scene, walk) or anchored_claim(scene, walk)
        return build(scene, claim) if claim else scene.abstain()


# --- 수순 끝의 결과 -----------------------------------------------------------------


def payoff_claim(scene: Scene, walk: Walk) -> Claim | None:
    """메이트나 2점 이상의 이득. 희생으로 시작하면 거절당한 갈래에서도 이득이 남아야 한다."""
    if scene.lines[0].mate_in is not None:
        return mate_claim(scene, walk)
    if walk.gain < scene.knobs.min_payoff or not _holds_when_declined(scene, walk):
        return None
    return material_claim(scene, walk)


def mate_claim(scene: Scene, walk: Walk) -> Claim | None:
    king = scene.board.king(not scene.leader)
    assert king is not None
    movers = dict.fromkeys(s.origin for s in walk.steps if s.mover == scene.leader)
    mated = bool(walk.steps) and walk.steps[-1].after.is_checkmate()
    line = tuple(s.move.uci() for s in walk.steps) if mated else ()
    return Claim("mate", (king,), tuple(movers), ("mate_net",), ply=len(line), line=line)


def material_claim(scene: Scene, walk: Walk) -> Claim | None:
    """번 기물이 지금 선 칸과, 그것을 잡는 기물. 승격이면 폰과 승격 칸이다. 맞바꾼 기물은 까닭에서 뺀다."""
    wins: list[tuple[int, chess.Square, Step]] = []
    for i, step in enumerate(walk.steps[: walk.settled]):
        if step.mover != scene.leader:
            continue
        reply = walk.steps[i + 1] if i + 1 < len(walk.steps) else None
        lost = reply.captured if reply and reply.move.to_square == step.move.to_square else 0
        if step.promotes:
            wins.append((8 - lost, step.move.to_square, step))
        elif step.victim is not None and step.captured:
            wins.append((step.captured - lost, step.victim, step))
    clean = [w for w in wins if w[0] >= 2]
    if not clean:  # 폰을 하나씩 모은 이득은 어느 기물 하나의 탓으로 돌릴 수 없다
        return None
    line = tuple(s.move.uci() for s in walk.steps[: clean[0][2].ply - 1])
    return Claim(
        "material",
        tuple(dict.fromkeys(spot for _, spot, _ in clean)),
        tuple(dict.fromkeys(step.origin for _, _, step in clean)),
        ("material_or_promotion",),
        ply=len(line),
        line=line,
    )


def _holds_when_declined(scene: Scene, walk: Walk) -> bool:
    """첫 수가 희생이면, 받을 때와 거절할 때 모두 유리함이 남는지 한 번 더 묻는다."""
    first = walk.steps[0]
    offered = phys.exchange_gain(first.after, first.move.to_square, not first.mover) - first.captured
    if first.mover != scene.leader or offered < 1:
        return True
    sign = 1 if scene.leader else -1
    replies = scene.sf.lines(first.after, scene.knobs.probe_depth, 2)
    floor = min(scene.edge / 2, 100.0 * scene.knobs.min_payoff)
    return all(sign * line.cp >= floor for line in replies)


# --- 조용한 수순 --------------------------------------------------------------------


def anchored_claim(scene: Scene, walk: Walk) -> Claim | None:
    """지금 판의 압박 가운데 수순이 가장 뚜렷이 다투는 것."""
    ranked = rank_by_anchor(scene, walk)
    if not ranked or ranked[0][1] < scene.knobs.min_anchor:
        return None
    best, anchor = ranked[0]
    return best.claim(anchor)


def rank_by_anchor(scene: Scene, walk: Walk) -> list[tuple[Candidate, float]]:
    found = [(c, anchor_of(c, walk, scene.leader)) for c in candidates(scene.board, scene.leader)]
    return sorted(found, key=lambda f: -(f[0].strength * (0.5 + f[1])))
