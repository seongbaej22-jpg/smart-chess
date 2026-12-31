"""R6: R1~R5의 실패에서 배운 구조. Stockfish는 한 번만 부르고 나머지는 표와 판으로 확인한다.

1. 수순이 메이트나 순이득으로 끝나면 그것이 원인이다. 맞바꾼 기물은 빼고, 거저 얻은 기물만 센다.
2. 조용한 형세에서는 수순이 타깃을 다투지 않는 것이 보통이다. 그래서 수순에 나오는지를 묻는 대신,
   상대가 가장 잘 받은 뒤의 판에도 그 압박이 남는지를 묻는다(지속성).
3. 범인은 R2처럼 물려 보고 확인하되, Stockfish 대신 신경망 표로 잰다. 한 번에 0.2ms라 후보마다 할 수 있다.
"""

from __future__ import annotations

from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Scene, Walk, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import payoff_claim
from experiments.search_lab.strategies.r2_local_counterfactual import retreat
from experiments.search_lab.strategies.translate import Candidate, candidates


class R6Evolved:
    name = "R6_Evolved"

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        if not scene.ask(scene.knobs.depth) or scene.edge < scene.knobs.min_eval:
            return scene.abstain()
        walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
        claim = payoff_claim(scene, walk) or lasting_claim(scene, walk)
        return build(scene, claim) if claim else scene.abstain()


def lasting_claim(scene: Scene, walk: Walk) -> Claim | None:
    """상대가 받은 뒤에도 남고, 범인을 물리면 정적 점수가 무너지는 압박."""
    knobs = scene.knobs
    found = candidates(scene.board, scene.leader)
    best: tuple[float, Candidate] | None = None
    losses: dict[chess.Square, float] = {}
    for one in found[: knobs.top_k]:
        score = one.strength
        if knobs.persist_weight:
            score *= 1 - knobs.persist_weight * (1 - persistence(one, scene, walk))
        if knobs.static_cf_weight:
            loss = max(static_loss(scene, s, losses) for s in one.culprits)
            if loss < knobs.min_delta:
                score *= 1 - knobs.static_cf_weight / 2
        if best is None or score > best[0]:
            best = (score, one)
    if best is None or best[0] < knobs.min_anchor * 4:
        return None
    return best[1].claim(min(1.0, best[0] / 8))


def persistence(found: Candidate, scene: Scene, walk: Walk) -> float:
    """상대가 응수한 판들 가운데, 같은 타깃이 여전히 눌리는 판의 비율."""
    boards = [s.after for s in walk.steps if s.mover != scene.leader]
    if not boards:
        return 1.0
    return sum(_still_pressed(found, scene.board, b, scene.leader) for b in boards) / len(boards)


def _still_pressed(found: Candidate, start: chess.Board, now: chess.Board, leader: chess.Color) -> bool:
    for t in found.targets:
        before = start.piece_at(t)
        if before is not None and before.color != leader and now.color_at(t) != (not leader):
            continue  # 타깃에 선 기물이 피했거나 이미 바뀌었다
        if before is not None and before.color == leader:
            if now.piece_at(t) == before:
                return True
            continue
        if now.attackers_mask(leader, t) or phys.xray_attackers(now, t, leader)[0]:
            return True
    return False


def static_loss(scene: Scene, square: chess.Square, known: dict[chess.Square, float]) -> float:
    """범인을 물렸을 때 유리한 쪽이 잃는 정적 점수."""
    if square not in known:
        view, removed = retreat(scene.board, square)
        if view is None:
            known[square] = 0.0
        else:
            sign = 1 if scene.leader else -1
            known[square] = sign * (scene.static(scene.board) - scene.static(view)) - 100 * removed
    return known[square]
