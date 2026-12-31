"""판 하나를 사람이 말할 수 있는 원인 후보로 옮긴다.

모든 전략이 같은 번역을 쓴다. 전략마다 다른 것은 어느 판을 볼지, 어느 후보를 진짜 원인으로 고를지다.
후보의 strength는 판에서 센 것만으로 매긴 세기이고, 엔진이나 신경망의 의견은 전략이 따로 더한다.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import chess

from experiments.search_lab.harness.schema import ConsequenceKind
from experiments.search_lab.resources import symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Walk


@dataclass(frozen=True)
class Candidate:
    concept: str
    targets: tuple[chess.Square, ...]
    culprits: tuple[chess.Square, ...]
    kinds: tuple[ConsequenceKind, ...]
    strength: float
    joiners: tuple[chess.Move, ...] = ()  # 한 수로 화력을 더하는 수


    def claim(self, anchor: float) -> Claim:
        return Claim(self.concept, self.targets, self.culprits, self.kinds, anchor=anchor)


def anchor_of(found: Candidate, walk: Walk, leader: chess.Color) -> float:
    """수순이 이 후보를 실제로 다투는 정도(0~1). 먼 수일수록 덜 친다."""
    targets = set(found.targets)
    culprits = set(found.culprits)
    total = 0.0
    for step in walk.steps:
        weight = 0.85 ** (step.ply - 1)
        new = 0
        for t in targets:
            now = step.after.attackers_mask(step.mover, t)
            new |= now & chess.BB_SQUARES[step.move.to_square]
        if step.move.to_square in targets or (step.mover != leader and step.origin in targets):
            total += 1.0 * weight  # 타깃을 잡거나, 타깃에 선 기물이 피한다
        elif new:
            total += 0.7 * weight  # 타깃을 노리거나 지키러 온다
        elif step.mover == leader and step.origin in culprits:
            total += 0.4 * weight
    return min(1.0, total)


def candidates(board: chess.Board, leader: chess.Color) -> list[Candidate]:
    """유리한 쪽이 누리는 원인 후보를 센 것부터."""
    found = [
        *_castling_denied(board, leader),
        *_pile_up(board, leader),
        *_overload(board, leader),
        *_standing(board, leader),
    ]
    return sorted(found, key=lambda c: (-c.strength, c.concept, c.targets))


def _castling_denied(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    """아직 캐슬링하지 않은 킹이 지나갈 칸을 유리한 쪽이 겨누는 경우."""
    loser = not leader
    king = board.king(loser)
    rights = board.castling_rights & (chess.BB_RANK_1 if loser else chess.BB_RANK_8)
    if king is None or not rights:
        return
    bare = board.occupied ^ chess.BB_SQUARES[king]
    wings = 0
    denied: list[tuple[chess.Square, int]] = []
    for rook in chess.scan_forward(rights):
        wings += 1
        step = 1 if chess.square_file(rook) > chess.square_file(king) else -1
        hits = [
            (s, mask)
            for s in (king + step, king + 2 * step)
            if (mask := board.attackers_mask(leader, s, bare))
        ]
        if hits:
            denied.append(max(hits, key=lambda h: chess.popcount(h[1])))
    if not denied:
        return
    square, hunters = max(denied, key=lambda h: chess.popcount(h[1]))
    share = len(denied) / wings
    yield Candidate(
        "castling_denied", (square,), phys.squares(hunters), ("escape_denied",), 2.0 + 2.0 * share
    )


def _pile_up(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    """상대 기물이나 킹 둘레의 칸에 화력이 겹친 경우."""
    loser = not leader
    king = board.king(loser)
    assert king is not None
    zone = phys.zone_mask(king, loser)
    enemy = board.occupied_co[loser] & ~board.kings
    for s in chess.scan_forward(enemy | zone & ~board.occupied & chess.BB_KING_ATTACKS[king]):
        now = phys.target_pressure(board, s, leader)
        if not now.attackers:
            continue
        near_king = bool(zone & chess.BB_SQUARES[s])
        value = phys.VALUE[board.piece_type_at(s) or 0]
        heavy = [a for a in (*now.attackers, *now.battery) if not board.pawns & chess.BB_SQUARES[a]]
        piled = now.fire >= 2 and now.margin >= 0 and heavy
        if not piled and now.gain < 2:
            continue
        joiners = tuple(m for _, m in phys.potential_attackers(board, s, leader))
        strength = (
            now.fire
            + now.margin
            + now.gain
            + 0.5 * len(joiners)
            + 0.5 * len(now.battery)
            + (0.5 if near_king else 0.0)
            + 0.1 * value
        )
        if not value:
            strength -= 1.0
        # 둘 차례에 바로 2점을 벌면 이미 뚫린 것이고, 아니면 뚫릴 자리다
        kind: ConsequenceKind = (
            "material_or_promotion" if now.gain >= 2 and board.turn == leader else "breach_forecast"
        )
        yield Candidate("pile_up", (s,), (*now.attackers, *now.battery), (kind,), strength, joiners)


def _overload(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    for found in phys.overloaded(board, leader):
        hunters = 0
        for duty in found.duties:
            hunters |= board.attackers_mask(leader, duty)
        # 둘 중 하나는 버려야 하므로, 덜 비싼 쪽이 실제로 잃는 값이다
        worth = sorted((phys.VALUE[board.piece_type_at(d) or 0], d) for d in found.duties)[-2:]
        yield Candidate(
            "overload",
            tuple(d for _, d in worth),
            phys.squares(hunters),
            ("breach_forecast",),
            1.0 + 1.5 * worth[0][0],
        )


_FIXED = {
    "hole": 2.5,
    "post": 1.5,
    "king_hole": 1.0,
    "isolated": 1.5,
    "backward": 1.5,
    "seventh": 1.5,
    "open_file": 1.0,
    "passed": 1.0,
    "bad_bishop": 1.0,
    "doubled": 0.5,
}


def _standing(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    """몇 수 안에 바뀌지 않는 약점을 실제로 쓰고 있는 경우."""
    loser = not leader
    for weak in phys.weaknesses(board, loser):
        targets: tuple[chess.Square, ...] = (weak.square,)
        users = weak.pressers
        strength = _FIXED[weak.kind] + 0.5 * min(len(users), 3)
        if weak.kind == "bad_bishop":
            users = (weak.square,)
        elif weak.kind in ("open_file", "seventh"):
            # 룩이 선 칸이 아니라 그 줄로 들어갈 칸이 약점이다
            targets = _entries(board, weak.square, leader)
        elif weak.kind == "passed":
            targets = (weak.square + (8 if leader else -8),)
        elif weak.kind not in ("hole", "post", "king_hole"):
            strength -= 0.25 * chess.popcount(board.attackers_mask(loser, weak.square))
        if targets and users:
            yield Candidate(weak.kind, targets, users, ("positional_bind",), strength)


def _entries(board: chess.Board, rook: chess.Square, leader: chess.Color) -> tuple[chess.Square, ...]:
    """룩이 상대 진영 안에서 손해 없이 들어설 수 있는 칸. 깊은 곳부터 둘까지."""
    reach = board.attacks_mask(rook) & ~board.occupied_co[leader]
    deep = [s for s in chess.scan_forward(reach) if phys.forward_rank(s, leader) >= 5]
    safe = [s for s in deep if phys.lands_safely(board, rook, s)]
    return tuple(sorted(safe, key=lambda s: -phys.forward_rank(s, leader))[:2])
