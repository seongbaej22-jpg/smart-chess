"""R6: R1~R5의 실패에서 배운 구조. Stockfish는 한두 번만 부르고 나머지는 표와 판으로 확인한다.

1. 수순이 메이트나 순이득으로 끝나면 그것이 원인이다. 맞바꾼 기물은 빼고, 거저 얻은 기물만 센다.
2. 조용한 형세에서는 수순이 타깃을 다투지 않는 것이 보통이다. 그래서 수순에 나오는지를 묻는 대신,
   상대가 가장 잘 받은 뒤의 판에도 그 압박이 남는지를 묻는다(지속성).
3. 범인은 R2처럼 물려 보고 확인하되, Stockfish 대신 신경망 표로 잰다. 한 번에 1ms가 안 되어 후보마다 할 수 있다.
   예산이 넉넉하면(confirm_k) 고른 후보만 Stockfish로 한 번 더 확인한다.
4. 깊이가 조금만 달라도 다른 수순이 나오는 국면이 있다. 말할 것이 생겼을 때만 깊이를 바꿔 한 번 더 묻고,
   두 수순이 함께 가리키는 원인만 남긴다(agree_step).
"""

from __future__ import annotations

from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import nnue_lut, symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Scene, Walk, build, follow, shared
from experiments.search_lab.strategies.r1_forward_trajectory import payoff_claim
from experiments.search_lab.strategies.r2_local_counterfactual import engine_loss, retreat, suspect_of
from experiments.search_lab.strategies.translate import Candidate, candidates


class R6Evolved:
    name = "R6_Evolved"

    def __init__(self) -> None:
        nnue_lut.load()  # 표는 서비스가 켜질 때 한 번만 올린다

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        knobs = scene.knobs
        claim = _claim_at(scene, knobs.depth)
        if knobs.agree_step and scene.edge >= knobs.min_eval:
            claim = _agreed(scene, claim)
        return build(scene, claim) if claim else scene.abstain()


def _agreed(scene: Scene, first: Claim | None) -> Claim | None:
    """깊이를 바꿔 가며 묻다가, 두 깊이가 같은 원인을 대는 순간 멈춘다."""
    knobs, leader, heard = scene.knobs, scene.leader, [first]
    for turn in range(1, knobs.max_votes):
        found = _claim_at(scene, knobs.depth + turn * knobs.agree_step)
        if scene.leader != leader:
            return None
        for earlier in heard:
            if earlier and found and (both := shared(earlier, found)):
                return both
        heard.append(found)
        # 남은 물음으로 둘이 모일 수 없으면 더 묻지 않는다
        if not any(heard) and turn + 2 > knobs.max_votes - 1:
            break
    return None


def _claim_at(scene: Scene, depth: int) -> Claim | None:
    if not scene.ask(depth) or scene.edge < scene.knobs.min_eval:
        return None
    walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
    return payoff_claim(scene, walk) or lasting_claim(scene, walk)


def lasting_claim(scene: Scene, walk: Walk) -> Claim | None:
    """상대가 받은 뒤에도 남고, 범인을 물리면 정적 점수가 무너지는 압박."""
    knobs = scene.knobs
    losses: dict[chess.Square, float] = {}
    ranked: list[tuple[float, Candidate]] = []
    for one in candidates(scene.board, scene.leader)[: knobs.top_k]:
        score = one.strength * (1 - knobs.persist_weight * (1 - persistence(one, scene, walk)))
        if knobs.static_cf_weight and max(static_loss(scene, s, losses) for s in one.culprits) < knobs.min_delta:
            score *= 1 - knobs.static_cf_weight
        if score >= 4 * knobs.min_anchor:
            ranked.append((score, one))
    ranked.sort(key=lambda r: -r[0])
    if knobs.confirm_k:
        ranked = [
            r for r in ranked[: knobs.confirm_k] if engine_loss(scene, suspect_of(scene.board, r[1])) >= knobs.min_delta
        ]
    if not ranked:
        return None
    score, best = ranked[0]
    return best.claim(min(1.0, score / 4))


def persistence(found: Candidate, scene: Scene, walk: Walk) -> float:
    """상대가 응수한 판들 가운데, 같은 타깃이 여전히 눌리는 판의 비율.

    유리한 쪽이 타깃을 잡으면 압박이 실현된 것이고, 폰은 되돌아올 수 없으므로 폰이 밀려난 것도 양보로 친다.
    기물이 값을 치르지 않고 비켜서면 그 압박은 지나가는 위협이었다.
    """
    held: list[bool] = []
    pushed: set[chess.Square] = set()
    for step in walk.steps:
        if step.mover == scene.leader:
            if step.captured and step.move.to_square in found.targets:
                return 1.0
            continue
        if step.origin in found.targets and scene.board.piece_type_at(step.origin) == chess.PAWN:
            pushed.add(step.origin)
        held.append(bool(pushed) or _still_pressed(found, scene.board, step.after, scene.leader))
    return sum(held) / len(held) if held else 1.0


def _still_pressed(found: Candidate, start: chess.Board, now: chess.Board, leader: chess.Color) -> bool:
    for t in found.targets:
        before = start.piece_at(t)
        if before is not None and now.piece_at(t) != before:
            continue  # 타깃에 선 기물이 비켜섰다
        if before is not None and before.color == leader:
            return True  # 약한 칸에 자리 잡은 유리한 쪽 기물이 그대로 있다
        if now.attackers_mask(leader, t):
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
