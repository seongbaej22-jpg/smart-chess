"""R7: R6가 새 문항에서 틀린 까닭을 고친 구조. Stockfish를 부르는 방법과 깊이 합의는 R6와 같다.

1. 고립된 폰이나 빈칸처럼 움직이지 않는 약점은 조용한 판에서만 원인으로 댄다. 기물 점수가 다르거나 수순이 기물을 벌면,
   그런 약점은 옆에 있을 뿐 까닭이 아니다. 이때 전술을 설명하지 못하면 기권한다.
2. 나쁜 비숍은 가운데 폰이 같은 색 칸에 둘 이상 막혀 있을 때만 말하고, 상대 비숍도 그러면 말하지 않는다.
3. 혼자서 노리는 공짜 기물을 유리한 쪽이 차례가 와도 잡지 않으면, 그 위협은 진짜가 아니다.
4. 한 타깃을 두 원인이 함께 가리키면 하나로 묶는다. 겹친 화력이 고립된 폰을 누른다면 둘 다 사실이고, 결과도 둘이다.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Scene, Walk, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import payoff_claim
from experiments.search_lab.strategies.r6_evolved import agreed, persistence
from experiments.search_lab.strategies.translate import Candidate, candidates

FIRE = ("pile_up", "castling_denied", "overload")  # 지금 판의 화력에서 나온 원인. 나머지는 움직이지 않는 약점이다
CENTRE = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
BAD_BISHOP = 3.0  # 세기. 화력 둘이 겹친 압박과 비슷하게 본다


class R7Evolved:
    name = "R7_Evolved"

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        claim = agreed(scene, claim_at)
        return build(scene, claim) if claim else scene.abstain()


def claim_at(scene: Scene, depth: int) -> Claim | None:
    if not scene.ask(depth) or scene.edge < scene.knobs.min_eval:
        return None
    walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
    return payoff_claim(scene, walk) or lasting_claim(scene, walk)


def lasting_claim(scene: Scene, walk: Walk) -> Claim | None:
    """상대가 받은 뒤에도 남는 원인 가운데 가장 센 것."""
    knobs = scene.knobs
    calm = is_calm(scene)
    ranked: list[tuple[float, Candidate]] = []
    for one in causes(scene.board, scene.leader, calm):
        if one.concept == "bad_bishop":
            stays = bishop_stays(one, scene, walk)
        else:
            stays = 0.0 if bluffed(one, scene, walk) else persistence(one, scene, walk)
        score = one.strength * (1 - knobs.persist_weight * (1 - stays))
        if score >= 4 * knobs.min_anchor:
            ranked.append((score, one))
    if not ranked:
        return None
    score, best = max(ranked, key=lambda r: r[0])
    return merged(best, [c for _, c in ranked]).claim(min(1.0, score / 4))


def is_calm(scene: Scene) -> bool:
    """기물 점수가 같고, 수순이 여덟 수를 가도 기물을 벌거나 잃지 않는 판."""
    if scene.edge > scene.knobs.max_calm_eval or phys.lead(scene.board, scene.leader):
        return False
    swing = 0
    for move, after in phys.line_boards(scene.board, scene.lines[0].pv[:8]):
        if phys.exchange_gain(after, move.to_square, after.turn) <= 0:  # 바로 되잡히는 판에서는 세지 않는다
            swing = phys.lead(after, scene.leader)
    return abs(swing) <= 2


def bluffed(found: Candidate, scene: Scene, walk: Walk) -> bool:
    """혼자서 노리는 공짜 기물인데, 유리한 쪽이 차례가 와도 잡지 않는다. 잡으면 안 되는 까닭이 있다는 뜻이다."""
    if found.concept != "pile_up" or len(found.culprits) > 1:
        return False
    moves = [step for step in walk.steps if step.mover == scene.leader]
    return bool(moves) and all(step.move.to_square not in found.targets for step in moves)


def causes(board: chess.Board, leader: chess.Color, calm: bool) -> Iterator[Candidate]:
    for one in candidates(board, leader):
        if one.concept in FIRE or (calm and one.concept != "bad_bishop"):
            yield one
    if calm and not any(hemmed(board, leader)):
        for square in hemmed(board, not leader):
            yield Candidate("bad_bishop", (square,), (square,), ("positional_bind",), BAD_BISHOP)


def hemmed(board: chess.Board, side: chess.Color) -> Iterator[chess.Square]:
    """자기 폰에 갇힌 비숍. 같은 색 칸의 폰이 셋 이상이고, 그 가운데 둘은 중앙에서 막혀 있다."""
    own = board.pawns & board.occupied_co[side]
    ahead = 8 if side else -8
    for square in chess.scan_forward(board.bishops & board.occupied_co[side]):
        light = chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[square]
        same = own & (chess.BB_LIGHT_SQUARES if light else chess.BB_DARK_SQUARES)
        fixed = sum(bool(board.occupied & chess.BB_SQUARES[p + ahead]) for p in chess.scan_forward(same & CENTRE))
        reach = chess.popcount(board.attacks_mask(square) & ~board.occupied_co[side])
        if fixed >= 2 and chess.popcount(same) >= 3 and reach <= 6:
            yield square


def bishop_stays(found: Candidate, scene: Scene, walk: Walk) -> float:
    """상대가 응수한 판들 가운데, 그 색의 비숍이 여전히 갇혀 있는 판의 비율."""
    side = not scene.leader
    light = bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[found.targets[0]])
    held = [
        any(bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[s]) == light for s in hemmed(step.after, side))
        for step in walk.steps
        if step.mover == side
    ]
    return sum(held) / len(held) if held else 1.0


def merged(best: Candidate, others: list[Candidate]) -> Candidate:
    """같은 타깃을 가리키는 다른 원인의 결과를 함께 댄다. 범인은 둘 다 그 타깃을 누르는 기물이다."""
    for other in others:
        if other is not best and other.targets == best.targets:
            best = replace(
                best,
                culprits=tuple(dict.fromkeys((*best.culprits, *other.culprits))),
                kinds=tuple(dict.fromkeys((*best.kinds, *other.kinds))),
            )
    return best

