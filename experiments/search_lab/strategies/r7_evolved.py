"""R7: R6가 새 문항에서 틀린 까닭을 고친 구조. Stockfish를 부르는 방법과 깊이 합의는 R6와 같다.

1. 센 원인보다 믿을 만한 원인을 먼저 고른다. 원인의 종류마다 연습 문항에서 실제로 까닭이었던 횟수를 trust.json에 적어 두고,
   그 비율이 min_trust에 못 미치면 말하지 않는다. 연습 문항이 늘면 loop/calibrate.py로 다시 센다.
2. 같은 원인도 조용한 판과 기물이 오가는 판을 나누어 센다. 기물이 오갈 때 고립된 폰은 옆에 있을 뿐 까닭이 아닌 일이 많다.
3. 진짜가 아닌 원인은 버린다. 혼자서 노리는 공짜 기물을 유리한 쪽이 차례가 와도 잡지 않거나, 막힌 줄 알았던 캐슬링을 끝내
   하거나, 통과한 폰이 수순에서 잡히면 까닭이 아니다. 눌리던 기물이 비켜서는 것은 압박에 값을 치른 것이므로 버리지 않는다.
4. 압박의 결과는 수순이 말해 준다. 수순 끝에 기물을 벌었으면 기물 이득이고, 아니면 벗어나지 못하는 약점이다.
5. 한 타깃을 두 원인이 함께 가리키면 하나로 묶는다.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import chess

from experiments.search_lab.harness.schema import AnalysisResult, ConsequenceKind, Resources
from experiments.search_lab.resources import symbolic_physics as phys
from experiments.search_lab.strategies.common import Claim, Scene, Walk, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import payoff_claim
from experiments.search_lab.strategies.r6_evolved import agreed
from experiments.search_lab.strategies.translate import Candidate, candidates

CENTRE = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
TRUST = Path(__file__).with_name("trust.json")
# 원인의 종류와 판의 성격마다 [맞은 횟수, 나온 횟수]
COUNTS: dict[str, list[int]] = json.loads(TRUST.read_text(encoding="utf-8")) if TRUST.exists() else {}
PRIOR_HITS, PRIOR = 1.5, 3  # 한 번도 못 본 종류는 반반으로 보고, 본 만큼 실제 비율에 다가간다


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
    """상대가 받은 뒤에도 남는 원인 가운데 가장 믿을 만한 것."""
    knobs = scene.knobs
    ranked = [
        (sure, one.strength, one)
        for one, kind, stays in standing_causes(scene, walk)
        if (sure := trust(kind) * (1 - knobs.persist_weight * (1 - stays))) >= knobs.min_trust
    ]
    if not ranked:
        return None
    ranked.sort(key=lambda r: (-r[0], -r[1]))
    sure, _, best = ranked[0]
    return merged(best, [c for _, _, c in ranked]).claim(sure)


def standing_causes(scene: Scene, walk: Walk) -> Iterator[tuple[Candidate, str, float]]:
    """지금 판의 모든 원인 후보와, trust.json에서 찾을 이름, 상대가 받은 뒤에도 남는 정도."""
    calm = is_calm(scene)
    for one in causes(scene.board, scene.leader):
        if one.concept == "bad_bishop":
            stays = bishop_stays(one, scene, walk)
        elif one.concept == "passed":
            stays = passer_stays(one, scene)
        elif one.concept in ("castling_denied", "king_in_centre"):
            stays = 0.0 if castles(scene) else 1.0
        else:
            stays = 0.0 if bluffed(one, scene, walk) else 1.0
        if one.concept == "pile_up":
            one = replace(one, kinds=pile_kinds(scene, calm))
        yield one, f"{variant(scene.board, one)}/{'조용' if calm else '교환'}", stays


def variant(board: chess.Board, found: Candidate) -> str:
    """같은 원인이라도 믿을 만한 정도가 뚜렷이 다른 것은 나누어 센다."""
    if found.concept == "pile_up":
        if not board.occupied & chess.BB_SQUARES[found.targets[0]]:
            return "pile_up:빈칸"
        if any(board.pawns & chess.BB_SQUARES[c] for c in found.culprits):
            return "pile_up:폰이 낌"
    if found.concept == "isolated" and len(found.culprits) >= 2:
        return "isolated:둘 이상이 누름"
    if found.concept == "supported_hole":
        rank = chess.square_rank(found.targets[0])
        return f"supported_hole:{'가운데' if rank in (3, 4) else '깊은'} 줄"
    return found.concept


def trust(kind: str) -> float:
    """이 종류의 원인이 실제로 까닭이었던 비율. 본 적이 적으면 반반에 가깝게 낮춰 본다."""
    hits, seen = COUNTS.get(kind, (0, 0))
    return (hits + PRIOR_HITS) / (seen + PRIOR)


def pile_kinds(scene: Scene, calm: bool) -> tuple[ConsequenceKind, ...]:
    """겹친 화력은 뚫릴 자리를 만든다. 수순 끝에 기물을 벌면 그 값이고, 아니면 벗어나지 못하는 약점이다."""
    if not calm and line_gain(scene) >= 1:
        return ("breach_forecast", "material_or_promotion")
    return ("breach_forecast", "positional_bind")


def line_gain(scene: Scene) -> int:
    """수순 끝에서 유리한 쪽이 번 기물 점수. 바로 되잡히는 판에서는 세지 않는다."""
    gain = 0
    for move, after in phys.line_boards(scene.board, scene.lines[0].pv):
        if phys.exchange_gain(after, move.to_square, after.turn) <= 0:
            gain = phys.lead(after, scene.leader) - phys.lead(scene.board, scene.leader)
    return gain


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


def passer_stays(found: Candidate, scene: Scene) -> float:
    """통과한 폰이 수순 끝까지 살아 있는가. 앞으로 나아가면 칸은 바뀌어도 같은 폰이다."""
    spot = found.culprits[0]
    for move, after in phys.line_boards(scene.board, scene.lines[0].pv):
        if move.from_square == spot:
            if move.promotion:
                return 1.0
            spot = move.to_square
        elif not after.pawns & after.occupied_co[scene.leader] & chess.BB_SQUARES[spot]:
            return 0.0
    return 1.0


def castles(scene: Scene) -> bool:
    """불리한 쪽이 수순에서 끝내 캐슬링하는가. 킹이 걸어 나가 권리를 잃었다면 캐슬링이 막힌 값을 치른 것이다."""
    before = scene.board
    for move, after in phys.line_boards(scene.board, scene.lines[0].pv):
        if before.turn != scene.leader and before.is_castling(move):
            return True
        before = after
    return False


def causes(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    for one in candidates(board, leader):
        if one.concept not in ("bad_bishop", "open_file"):  # 이 둘은 아래에서 더 엄격하게 본다
            yield one
    yield from open_files(board, leader)
    yield from supported_holes(board, leader)
    yield from king_in_centre(board, leader)
    if not any(hemmed(board, leader)):
        for square in hemmed(board, not leader):
            yield Candidate("bad_bishop", (square,), (square,), ("positional_bind",), 3.0)


def open_files(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    """폰이 없는 줄을 룩이나 퀸이 혼자 차지했다. 약점은 그 줄로 들어갈 깊은 칸이다."""
    heavy = board.rooks | board.queens
    for square in chess.scan_forward(heavy & board.occupied_co[leader]):
        lane = chess.BB_FILES[chess.square_file(square)]
        if lane & (board.pawns | heavy & board.occupied_co[not leader]):
            continue
        ways = board.attacks_mask(square) & lane & ~board.occupied_co[leader]
        deep = [s for s in chess.scan_forward(ways) if phys.forward_rank(s, leader) >= 5]
        if deep:
            deep.sort(key=lambda s: -phys.forward_rank(s, leader))
            yield Candidate("open_file", tuple(deep[:2]), (square,), ("positional_bind",), 2.0)


def supported_holes(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    """상대 폰이 다시는 지킬 수 없는 중앙의 빈칸을, 폰이 받치고 기물이 노린다."""
    theirs = board.pawns & board.occupied_co[not leader]
    for square in chess.scan_forward(CENTRE & ~board.occupied):
        if phys.forward_rank(square, leader) not in (4, 5) or not phys.is_hole(square, not leader, theirs):
            continue
        hunters = board.attackers_mask(leader, square)
        if hunters & board.pawns and hunters & ~board.pawns & ~board.kings:
            yield Candidate("supported_hole", (square,), phys.squares(hunters), ("positional_bind",), 2.0)


def king_in_centre(board: chess.Board, leader: chess.Color) -> Iterator[Candidate]:
    """아직 캐슬링하지 못한 킹이 도망갈 칸을 유리한 쪽이 이미 막고 있다."""
    loser = not leader
    king = board.king(loser)
    if king is None or not board.castling_rights & (chess.BB_RANK_1 if loser else chess.BB_RANK_8):
        return
    bare = board.occupied ^ chess.BB_SQUARES[king]
    hunters = 0
    for square in chess.scan_forward(chess.BB_KING_ATTACKS[king] & ~board.occupied_co[loser]):
        hunters |= board.attackers_mask(leader, square, bare)
    if hunters:
        yield Candidate("king_in_centre", (king,), phys.squares(hunters), ("escape_denied",), 2.0)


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

