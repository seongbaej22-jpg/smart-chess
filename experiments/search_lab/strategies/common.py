"""전략들이 함께 쓰는 뼈대: 한 국면의 재료, 수순 추적, 근거를 답으로 옮기는 일.

답은 모두 build를 거친다. build는 근거를 판에서 다시 세어 적고, 하나라도 어긋나면 설명을 포기한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

import chess

from experiments.search_lab.harness.schema import (
    AnalysisResult,
    ConsequenceKind,
    ConsequenceSummary,
    EngineLine,
    EvidenceItem,
    Resources,
)
from experiments.search_lab.resources import classical_hce, symbolic_physics as phys
from experiments.search_lab.resources.budget import ResourceBudgetTracker
from experiments.search_lab.resources.sf_nnue import SfNnue

if TYPE_CHECKING:
    from experiments.search_lab.resources.nnue_lut import NnueLut

MATE_CP = 9_000


@dataclass(frozen=True)
class Knobs:
    """탐색하는 수치. 모든 전략이 같은 이름을 쓰고, 쓰지 않는 값은 무시한다."""

    depth: int = 12  # 첫 Stockfish 호출의 깊이
    probe_depth: int = 8  # 섭동과 반증에 쓰는 깊이
    max_quiet_ply: int = 4  # 강제가 아닌 수가 이어질 때 따라가는 한도
    max_forced_ply: int = 8  # 잡기·위협이 섞인 수순의 한도
    max_check_ply: int = 12  # 체크가 이어지는 수순의 한도
    quiet_run: int = 1  # 정지점으로 보기까지 허용하는 연속 조용한 수
    dynamic_gap: float = 120.0  # 동적 점수와 정적 점수가 이보다 다르면 수순으로 푼다
    dirty_radius: int = 1  # 바뀐 구역을 넓혀 보는 반경
    top_k: int = 3  # 섭동할 후보 수
    min_eval: float = 70.0  # 이보다 덜 기운 형세는 설명하지 않는다
    max_calm_eval: float = 450.0  # 이보다 크게 기운 판에서는 움직이지 않는 약점을 원인으로 대지 않는다
    min_delta: float = 40.0  # 원인으로 인정할 가장 작은 점수 변화
    min_anchor: float = 0.5  # 근거와 수순이 맞물리는 정도의 하한(0~1)
    min_trust: float = 0.74  # 그 종류의 원인이 맞을 비율이 이보다 낮으면 말하지 않는다
    min_payoff: int = 2  # 수순 끝에서 벌어야 하는 기물 점수
    persist_weight: float = 1.0  # 상대가 가장 잘 받은 뒤에도 남는 원인을 얼마나 앞세우는가(0~1)
    static_cf_weight: float = 0.5  # 범인을 물려도 정적 점수가 그대로인 원인을 얼마나 깎는가(0~1)
    confirm_k: int = 0  # 고른 원인을 Stockfish 섭동으로 확인할 횟수. 0이면 표로만 본다
    agree_step: int = 0  # 이만큼 다른 깊이의 수순에서도 같은 원인이 나와야 말한다. 0이면 묻지 않는다
    max_votes: int = 2  # 두 깊이의 답이 갈릴 때 몇 번째 깊이까지 더 묻는가

    @classmethod
    def of(cls, params: dict[str, Any] | None) -> Knobs:
        known = {f.name for f in fields(cls)}
        if unknown := set(params or {}) - known:
            raise ValueError(f"모르는 파라미터: {', '.join(sorted(unknown))}")
        return cls(**(params or {}))


class Scene:
    """한 국면과, 비용을 재며 꺼내 쓰는 네 자원."""

    def __init__(self, fen: str, resources: Resources, params: dict[str, Any] | None) -> None:
        self.tracker = ResourceBudgetTracker(resources)
        self.knobs = Knobs.of(params)
        self.board = chess.Board(fen)
        self.sf = SfNnue(self.tracker)
        self._lut: NnueLut | None = None
        self.lines: list[EngineLine] = []

    def ask(self, depth: int, multipv: int = 1) -> list[EngineLine]:
        """지금 판을 엔진에 묻는다. 답은 lines에도 남는다."""
        self.lines = self.sf.lines(self.board, depth, multipv)
        return self.lines

    @property
    def cp(self) -> int:
        return self.lines[0].cp if self.lines else 0

    @property
    def leader(self) -> chess.Color:
        return self.cp > 0

    @property
    def edge(self) -> int:
        """유리한 쪽이 앞선 정도."""
        return abs(self.cp)

    @property
    def gap(self) -> int:
        """둘 차례인 쪽의 첫째 수가 둘째 수보다 나은 정도."""
        if len(self.lines) < 2:
            return MATE_CP
        return abs(self.lines[0].cp - self.lines[1].cp)

    @property
    def lut(self) -> NnueLut:
        if self._lut is None:
            from experiments.search_lab.resources.nnue_lut import NnueLut  # 표를 쓰는 전략만 numpy가 필요하다

            self._lut = NnueLut()
        return self._lut

    def static(self, board: chess.Board) -> float:
        """신경망이 탐색 없이 본 점수. 백이 볼 때의 센티폰이다."""
        self.tracker.count_lut()
        return self.lut.evaluate(board).total

    def shares(self, board: chess.Board, among: Iterable[chess.Square]) -> dict[chess.Square, float]:
        """기물마다 자기 쪽에 보태는 점수."""
        spots = list(among)
        self.tracker.count_lut(len(spots) + 1)
        found = self.lut.shares(board, spots)
        return {s: v if board.color_at(s) else -v for s, v in found.items()}

    def hce(self, board: chess.Board) -> classical_hce.HceEval:
        self.tracker.count_lut()
        return classical_hce.evaluate(board)

    def abstain(self, anchor: float = 0.0) -> AnalysisResult:
        return AnalysisResult(
            explanation_mode="dynamic_line_only",
            pv_anchor_score=anchor,
            budget_used=self.tracker.usage(),
        )


# --- 수순 추적 ----------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    ply: int
    move: chess.Move
    mover: chess.Color
    origin: chess.Square  # 이 기물이 처음 판에서 서 있던 칸
    captured: int  # 잡은 기물의 점수
    victim: chess.Square | None  # 잡힌 기물이 처음 판에서 서 있던 칸
    check: bool
    threat: bool  # 더 비싸거나 지켜지지 않은 기물을 노린다
    promotes: bool
    after: chess.Board

    @property
    def forcing(self) -> bool:
        return self.check or self.captured > 0 or self.promotes or self.threat


@dataclass(frozen=True)
class Walk:
    """수순을 정지점까지 따라간 기록."""

    steps: tuple[Step, ...]
    settled: int  # 교환이 가라앉은 시점(반수)
    gain: int  # 그때까지 유리한 쪽이 번 기물 점수

    def board(self, start: chess.Board) -> chess.Board:
        return self.steps[self.settled - 1].after if self.settled else start

    def moves(self) -> list[str]:
        return [s.move.uci() for s in self.steps[: self.settled]]


def follow(board: chess.Board, pv: Sequence[str], leader: chess.Color, knobs: Knobs) -> Walk:
    """강제성이 이어지는 동안 수순을 따라가고, 조용해지면 멈춘다."""
    origin = {s: s for s in chess.scan_forward(board.occupied)}
    steps: list[Step] = []
    base = phys.lead(board, leader)
    quiet = checks = forced = 0
    before = board
    for move, after in phys.line_boards(board, pv):
        taken = before.piece_type_at(move.to_square)
        victim = origin.get(move.to_square) if taken else None
        if before.is_en_passant(move):
            passed = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            taken, victim = chess.PAWN, origin.get(passed)
        step = Step(
            ply=len(steps) + 1,
            move=move,
            mover=before.turn,
            origin=origin.get(move.from_square, move.from_square),
            captured=phys.VALUE[taken or 0],
            victim=victim,
            check=after.is_check(),
            threat=_threatens(after, move.to_square, before.turn),
            promotes=move.promotion is not None,
            after=after,
        )
        steps.append(step)
        origin[move.to_square] = origin.pop(move.from_square, move.from_square)
        before = after
        quiet = 0 if step.forcing else quiet + 1
        checks += step.check
        forced += step.forcing
        limit = knobs.max_check_ply if checks >= 2 else knobs.max_forced_ply if forced >= 2 else knobs.max_quiet_ply
        if quiet > knobs.quiet_run or step.ply >= limit:
            break
    calm: list[tuple[int, int]] = [(0, 0)]
    for step in steps:
        # 바로 되잡히는 판에서는 손익을 세지 않는다
        if phys.exchange_gain(step.after, step.move.to_square, not step.mover) > 0:
            continue
        calm.append((step.ply, phys.lead(step.after, leader) - base))
    settled, gain = calm[-1]
    # 이득이 끝까지 지켜진다면, 그 이득이 처음 확정된 때가 원인의 시점이다. 그 뒤의 손익은 다른 이야기다
    for ply, now in reversed(calm):
        if now < knobs.min_payoff:
            break
        settled, gain = ply, now
    return Walk(tuple(steps), settled, gain)


def _threatens(board: chess.Board, square: chess.Square, mover: chess.Color) -> bool:
    kind = board.piece_type_at(square)
    if kind is None:
        return False
    prey = board.attacks_mask(square) & board.occupied_co[not mover] & ~board.pawns & ~board.kings
    return any(
        phys.VALUE[board.piece_type_at(s) or 0] > phys.VALUE[kind] or not board.attackers_mask(not mover, s)
        for s in chess.scan_forward(prey)
    )


# --- 답 만들기 ----------------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    """설명 하나. 칸 번호로 적고, build가 답으로 옮긴다."""

    concept: str
    targets: tuple[chess.Square, ...]
    culprits: tuple[chess.Square, ...]
    kinds: tuple[ConsequenceKind, ...]
    involved: tuple[chess.Square, ...] = ()
    ply: int = 0
    line: tuple[str, ...] = ()
    anchor: float = 1.0


def shared(one: Claim, other: Claim) -> Claim | None:
    """두 설명이 함께 대는 타깃, 범인, 결과만 남긴다. 하나라도 겹치지 않으면 None."""
    targets = tuple(t for t in one.targets if t in other.targets)
    culprits = tuple(c for c in one.culprits if c in other.culprits)
    kinds = tuple(k for k in one.kinds if k in other.kinds)
    if not (targets and culprits and kinds):
        return None
    return replace(one, targets=targets, culprits=culprits, kinds=kinds)


def build(scene: Scene, claim: Claim) -> AnalysisResult:
    """근거를 그 시점의 판에서 세어 적는다. 범인이 그 자리에 없거나 빈 항목이 있으면 기권한다."""
    board = scene.board
    culprits = [s for s in dict.fromkeys(claim.culprits) if board.occupied & chess.BB_SQUARES[s]]
    if not (claim.targets and culprits and claim.kinds):
        return scene.abstain(claim.anchor)
    then = board
    for _, then in phys.line_boards(board, claim.line):
        pass
    evidence = [_evidence(then, s, scene.leader, claim.concept) for s in dict.fromkeys(claim.targets)]
    involved = phys.names(dict.fromkeys((*claim.targets, *claim.involved)))
    return AnalysisResult(
        explanation_mode="causal_explained",
        primary_targets=phys.names(dict.fromkeys(claim.targets)),
        culprit_pieces=phys.names(culprits),
        evidence_items=evidence,
        consequence_summary=[
            ConsequenceSummary(kind=kind, involved_squares=involved, detail=claim.concept) for kind in claim.kinds
        ],
        explained_ply=claim.ply,
        explained_line=list(claim.line),
        pv_anchor_score=round(claim.anchor, 3),
        budget_used=scene.tracker.usage(),
    )


def _evidence(board: chess.Board, square: chess.Square, leader: chess.Color, concept: str) -> EvidenceItem:
    """타깃에 선 기물의 상대편이 공격하는 쪽이다. 빈칸이면 유리한 쪽이 공격하는 것으로 본다."""
    owner = board.color_at(square)
    by = leader if owner is None else not owner
    now = phys.target_pressure(board, square, by)
    if owner is None and not now.attackers:
        return EvidenceItem(concept_id=concept, target_square=chess.square_name(square))
    return EvidenceItem(
        concept_id=concept,
        target_square=chess.square_name(square),
        attackers=phys.names(now.attackers),
        defenders=phys.names(now.defenders),
        xray_attackers=phys.names(now.xray) if now.attackers or now.defenders else [],
        potential_attackers=phys.names(s for s, _ in phys.potential_attackers(board, square, by)),
        note=f"공격 {now.fire}, 수비 {now.guard}",
    )
