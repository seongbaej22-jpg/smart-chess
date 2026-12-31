"""R2: 후보 기물을 물려 보고, 형세가 가장 크게 무너지는 기물을 범인으로 확정한다.

기물을 없애면 기물값이 섞이므로, 자기 진영의 조용한 칸으로 물린 판과 견준다.
"""

from __future__ import annotations

from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, Resources
from experiments.search_lab.resources import symbolic_physics as phys
from experiments.search_lab.strategies.common import MATE_CP, Claim, Scene, build
from experiments.search_lab.strategies.translate import Candidate, candidates


class R2LocalCounterfactual:
    name = "R2_LocalCounterfactual"

    def analyze(self, fen: str, resources: Resources, params: dict[str, Any] | None = None) -> AnalysisResult:
        scene = Scene(fen, resources, params)
        if not scene.ask(scene.knobs.depth) or scene.edge < scene.knobs.min_eval:
            return scene.abstain()
        claim = counterfactual_claim(scene)
        return build(scene, claim) if claim else scene.abstain()


def counterfactual_claim(scene: Scene) -> Claim | None:
    """센 후보부터 top_k개의 앞선 범인을 하나씩 물려 본다."""
    if scene.lines[0].mate_in is not None:
        return _mate_by_removal(scene)
    best: tuple[float, Candidate] | None = None
    tried: dict[chess.Square, float] = {}
    for found in candidates(scene.board, scene.leader):
        suspect = suspect_of(scene.board, found)
        if suspect not in tried:
            if len(tried) >= scene.knobs.top_k:
                continue
            tried[suspect] = engine_loss(scene, suspect)
        # 같은 기물이 여러 후보의 범인이면 먼저 나온, 더 센 후보를 남긴다
        if best is None or tried[suspect] > best[0]:
            best = (tried[suspect], found)
    if best is None or best[0] < scene.knobs.min_delta:
        return None
    return best[1].claim(min(1.0, best[0] / max(1, scene.edge)))


def _mate_by_removal(scene: Scene) -> Claim | None:
    """물리면 메이트가 사라지는 기물이 메이트의 범인이다."""
    king = scene.board.king(not scene.leader)
    assert king is not None
    zone = phys.zone_mask(king, not scene.leader)
    own = scene.board.occupied_co[scene.leader] & ~scene.board.kings & ~scene.board.pawns
    near = sorted(
        chess.scan_forward(own),
        key=lambda s: (-chess.popcount(scene.board.attacks_mask(s) & zone), chess.square_distance(s, king)),
    )
    guilty = [s for s in near[: scene.knobs.top_k] if engine_loss(scene, s) >= MATE_CP / 2]
    return Claim("mate", (king,), tuple(guilty), ("mate_net",)) if guilty else None


def suspect_of(board: chess.Board, found: Candidate) -> chess.Square:
    """폰이 아닌 범인 가운데 가장 비싸지 않은 기물. 배터리에서는 앞선 기물이 된다."""
    pieces = [s for s in found.culprits if board.piece_type_at(s) not in (chess.PAWN, chess.KING)]
    return min(pieces or found.culprits, key=lambda s: (phys.VALUE[board.piece_type_at(s) or 0], s))


def engine_loss(scene: Scene, square: chess.Square) -> float:
    """이 기물을 물렸을 때 유리한 쪽이 잃는 점수."""
    view, removed = retreat(scene.board, square)
    if view is None:
        return 0.0
    found = scene.sf.lines(view, scene.knobs.probe_depth)
    if not found:
        return 0.0
    after = found[0].cp if scene.leader else -found[0].cp
    return scene.edge - after - 100 * removed


def retreat(board: chess.Board, square: chess.Square) -> tuple[chess.Board | None, int]:
    """기물을 자기 진영에서 가장 하는 일이 없는 안전한 칸으로 물린 판. 자리가 없으면 없애고 기물값을 알린다."""
    piece = board.piece_at(square)
    if piece is None:
        return None, 0
    bare = board.copy(stack=False)
    bare.remove_piece_at(square)
    home = chess.BB_RANK_1 | chess.BB_RANK_2 if piece.color else chess.BB_RANK_8 | chess.BB_RANK_7
    spots = home & ~board.occupied & ~chess.BB_SQUARES[square]
    if piece.piece_type == chess.PAWN:
        spots = 0
    best: tuple[int, chess.Board] | None = None
    for s in chess.scan_forward(spots):
        if bare.attackers_mask(not piece.color, s):
            continue
        view = bare.copy(stack=False)
        view.set_piece_at(s, piece)
        reach = chess.popcount(view.attacks_mask(s) & ~home)
        if (best is None or reach < best[0]) and view.is_valid():
            best = (reach, view)
    if best is not None:
        return best[1], 0
    return (bare, phys.VALUE[piece.piece_type]) if bare.is_valid() else (None, 0)
