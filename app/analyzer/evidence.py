"""형세 근거를 3레이어(측정 → 가치 → 결과) 설명에 바로 쓸 수 있는 데이터로 만든다.

- 레이어 1: 판에서 셀 수 있는 수치(metrics)와 LED로 켤 칸 묶음(led_groups)
- 레이어 3: 그 근거와 이어지는 Stockfish 수순(demo_moves_uci)과, 정말 이어지는지 확인한 결과
레이어 2(왜 중요한지)는 국면과 무관해서 app/coach/concept_cards.py에 써 둔다.

근거를 억지로 만들지 않는다(Fail-Closed). 근거 하나하나가 아래 관문 가운데 하나를 통과해야 형세의
까닭으로 인정하고(CAUSAL_EXPLAINED), 하나도 통과하지 못하면 수순만 넘긴다(DYNAMIC_LINE_ONLY).
- 트랙 A(ANCHORED): 엔진의 수순이 그 타깃을 실제로 노리고(anchor_score), 그래서 무엇을 못 하고 잃는지가
  계산된다(ConsequenceSummary).
- 트랙 B(STRUCTURE): 수순에 바로 나타나지 않아도 분명한 구조다. 큰 기물 차이, 막을 수 없는 통과 폰, 방패가
  무너진 킹에 모인 화력만 인정한다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

import chess

from app.analyzer.activity import activity_of, escape_squares, forward_squares, piece_moves
from app.analyzer.consequence import (
    ConsequenceSummary,
    EscapeDenied,
    MaterialPath,
    PathKind,
    breach_forecast,
    development_gap,
    entry_denied,
    material_path,
    power_gap,
    unstoppable,
)
from app.analyzer.eval_reasons import (
    EvaluationReasoner,
    EvaluationReasons,
    PieceWorth,
    king_in_danger,
)
from app.analyzer.fact_extractor import PIECE_VALUES, describe_position
from app.analyzer.position_factors import (
    MINORS,
    WIDE_CENTER,
    Factor,
    FactorKind,
    center_control,
    is_passed,
    is_undeveloped,
    king_escapes,
    own_view,
    piece_note,
    piece_ref,
    position_factors,
    shield_gaps,
    with_turn,
)
from app.analyzer.pressure import (
    CastlingSide,
    EscapeRoute,
    PressureMove,
    TargetPressure,
    attackers_of,
    escape_route,
    fire_on,
    king_zone,
    winnable,
)
from app.analyzer.proof import LedGroup, entry_squares, leds, promotion_path, prove, sleeping_pieces
from app.analyzer.severity import Severity, severity_of, symbol_of
from app.analyzer.stockfish_engine import StockfishEngine
from app.analyzer.tactic_motifs import line_gain_cp, line_steps
from app.core.schemas import (
    AnalysisFactBundle,
    EngineLine,
    PieceKind,
    PieceRef,
    Schema,
    Side,
    Square,
    UciMove,
)

MAX_EVIDENCE = 4
DIVERGENCE_CP = 50  # 형세가 기물 차이보다 이만큼 크면 기물 말고 다른 까닭이 있다고 본다
MIN_DEMO_PLIES, MAX_DEMO_PLIES = 2, 4
PLAN_CANDIDATES = 4
MAX_ANCHOR_PLIES = 6  # 근거와 대조하는 수순의 길이. 시연은 앞의 2~4수만 한다
ANCHOR_THRESHOLD = 40  # 근거가 수순과 맞물린다고 인정하는 최소 점수(0~100)
SMALL_ANCHOR_THRESHOLD = 60  # 어림한 크기가 형세에 견줘 작은 근거에 요구하는 점수
PLAN_TOLERANCE_CP = 50  # 최선과 이만큼까지 차이 나는 수순은 시연에 써도 되는 좋은 계획으로 본다

# 형세를 설명한다고 말하려면 근거가 이만큼은 커야 한다. 크게 기운 국면을 작은 약점 탓으로
# 돌리지 않기 위한 기준이다.
_ENOUGH_CP = {Severity.SLIGHT: 20, Severity.CLEAR: 30, Severity.WINNING: 75}
_WORTH_TELLING = 20  # 크게 기운 국면에서 이보다 작은 근거는 말하지 않는다
_MATE_TIER, _TACTIC_TIER, _MATERIAL_TIER, _KING_TIER = 10_000, 2_000, 1_000, 600
_TOP_POSITIONAL = 500
_MISSED_CAP = 60  # 수순이 건드리지 않는 근거의 최고 점수. 맞물리는 근거는 언제나 이보다 높다


class ConceptId(StrEnum):
    """설명 카드가 있는 개념. 카드 내용은 app/coach/concept_cards.py에 있다."""

    # 전술
    PIN = "pin"
    FORK = "fork"
    SKEWER = "skewer"
    DISCOVERED_ATTACK = "discovered_attack"
    HANGING_PIECE = "hanging_piece"
    TRAPPED_PIECE = "trapped_piece"
    BACK_RANK = "back_rank"
    CHECKMATE = "checkmate"
    # 포지션
    OPEN_FILE = "open_file"  # 킹 쪽 파일로 상대 룩이나 퀸의 길이 열렸다
    ROOK_OPEN_FILE = "rook_open_file"  # 룩이나 퀸이 열린 파일을 차지했다
    BLOCKED_OPEN_FILE = "blocked_open_file"
    KING_SAFETY = "king_safety"
    UNCASTLED_KING = "uncastled_king"
    ISOLATED_PAWN = "isolated_pawn"
    DOUBLED_PAWN = "doubled_pawn"
    BACKWARD_PAWN = "backward_pawn"
    PASSED_PAWN = "passed_pawn"
    OUTPOST = "outpost"
    BAD_BISHOP = "bad_bishop"
    BISHOP_PAIR = "bishop_pair"
    CENTRAL_SPACE = "central_space"
    DEVELOPMENT = "development"
    PIECE_ACTIVITY = "piece_activity"
    SEVENTH_RANK = "seventh_rank"
    MATERIAL = "material"
    CROSS_FIRE = "cross_fire"
    PRESSURE_POINT = "pressure_point"


class EvaluationAxis(StrEnum):
    """형세를 판단하는 축. 적힌 순서가 치명적인 순서다."""

    KING_SAFETY = "king_safety"
    MATERIAL = "material"
    PIECE_ACTIVITY = "piece_activity"
    PAWN_STRUCTURE = "pawn_structure"
    SPACE_CENTER = "space_center"
    DEVELOPMENT_INITIATIVE = "development_initiative"  # 앞의 다섯을 돕는 동적인 축


class PlanAnchor(StrEnum):
    """근거가 엔진의 수순과 얼마나 맞물리는지."""

    BEST = "best"  # 최선 수순이 이 근거의 타깃을 실제로 노린다
    GOOD = "good"  # 최선과 점수가 비슷한 다른 수순이 노린다
    MISSED = "missed"  # 좋은 수순 가운데 이 타깃을 건드리는 것이 없다
    UNKNOWN = "unknown"  # 엔진 없이 판의 모양만 보고 찾은 근거


class ExplanationMode(StrEnum):
    """코치가 이 국면을 어떻게 설명해도 되는지."""

    CAUSAL_EXPLAINED = "causal_explained"  # 원인이 확인됐다. 원인, 제약, 손익을 말한다
    DYNAMIC_LINE_ONLY = "dynamic_line_only"  # 확인된 원인이 없다. 포지셔널 해설을 하지 않는다
    BALANCED = "balanced"  # 설명할 차이가 없다


class GateTrack(StrEnum):
    """근거가 형세의 까닭으로 인정받은 길."""

    ANCHORED = "anchored"  # 트랙 A: 엔진의 수순이 타깃을 노리고, 손익이나 제약이 계산됐다
    STRUCTURE = "structure"  # 트랙 B: 수순과 상관없이 분명한 구조다


class ConceptCategory(StrEnum):
    TACTICAL = "tactical"
    POSITIONAL = "positional"


TACTICAL_CONCEPTS = frozenset(
    {
        ConceptId.PIN,
        ConceptId.FORK,
        ConceptId.SKEWER,
        ConceptId.DISCOVERED_ATTACK,
        ConceptId.HANGING_PIECE,
        ConceptId.TRAPPED_PIECE,
        ConceptId.BACK_RANK,
        ConceptId.CHECKMATE,
    }
)

_CONCEPT_OF: dict[FactorKind, ConceptId] = {
    FactorKind.MATERIAL: ConceptId.MATERIAL,
    FactorKind.KING_ATTACK: ConceptId.KING_SAFETY,
    FactorKind.KING_CENTER: ConceptId.UNCASTLED_KING,
    FactorKind.PAWN_SHIELD: ConceptId.KING_SAFETY,
    FactorKind.PASSED_PAWN: ConceptId.PASSED_PAWN,
    FactorKind.ISOLATED_PAWN: ConceptId.ISOLATED_PAWN,
    FactorKind.DOUBLED_PAWN: ConceptId.DOUBLED_PAWN,
    FactorKind.BACKWARD_PAWN: ConceptId.BACKWARD_PAWN,
    FactorKind.OUTPOST: ConceptId.OUTPOST,
    FactorKind.BAD_BISHOP: ConceptId.BAD_BISHOP,
    FactorKind.PASSIVE_PIECE: ConceptId.PIECE_ACTIVITY,
    FactorKind.BISHOP_PAIR: ConceptId.BISHOP_PAIR,
    FactorKind.ROOK_FILE: ConceptId.ROOK_OPEN_FILE,
    FactorKind.ROOK_SEVENTH: ConceptId.SEVENTH_RANK,
    FactorKind.PIN: ConceptId.PIN,
    FactorKind.DEVELOPMENT: ConceptId.DEVELOPMENT,
    FactorKind.CENTER_SPACE: ConceptId.CENTRAL_SPACE,
    FactorKind.MOBILITY: ConceptId.PIECE_ACTIVITY,
    FactorKind.TRAPPED_PIECE: ConceptId.TRAPPED_PIECE,
    FactorKind.BACK_RANK: ConceptId.BACK_RANK,
    FactorKind.CHECKMATE: ConceptId.CHECKMATE,
    FactorKind.FORK: ConceptId.FORK,
    FactorKind.SKEWER: ConceptId.SKEWER,
    FactorKind.DISCOVERED_ATTACK: ConceptId.DISCOVERED_ATTACK,
    FactorKind.HANGING_PIECE: ConceptId.HANGING_PIECE,
    FactorKind.STRONG_PIECE: ConceptId.PIECE_ACTIVITY,
    FactorKind.WEAK_PIECE: ConceptId.PIECE_ACTIVITY,
    FactorKind.WEAK_SQUARE: ConceptId.OUTPOST,
    FactorKind.CROSS_FIRE: ConceptId.CROSS_FIRE,
    FactorKind.PRESSURE_POINT: ConceptId.PRESSURE_POINT,
}

_AXIS_OF: dict[EvaluationAxis, tuple[FactorKind, ...]] = {
    EvaluationAxis.KING_SAFETY: (
        FactorKind.KING_FILE,
        FactorKind.KING_ATTACK,
        FactorKind.KING_CENTER,
        FactorKind.PAWN_SHIELD,
        FactorKind.BACK_RANK,
        FactorKind.CHECKMATE,
    ),
    EvaluationAxis.MATERIAL: (
        FactorKind.MATERIAL,
        FactorKind.HANGING_PIECE,
        FactorKind.FORK,
        FactorKind.SKEWER,
        FactorKind.DISCOVERED_ATTACK,
        FactorKind.TACTIC,
    ),
    EvaluationAxis.PIECE_ACTIVITY: (
        FactorKind.ROOK_FILE,
        FactorKind.ROOK_SEVENTH,
        FactorKind.CROSS_FIRE,
        FactorKind.PRESSURE_POINT,
        FactorKind.OUTPOST,
        FactorKind.BAD_BISHOP,
        FactorKind.BISHOP_PAIR,
        FactorKind.PASSIVE_PIECE,
        FactorKind.TRAPPED_PIECE,
        FactorKind.STRONG_PIECE,
        FactorKind.WEAK_PIECE,
        FactorKind.MOBILITY,
    ),
    EvaluationAxis.PAWN_STRUCTURE: (
        FactorKind.PASSED_PAWN,
        FactorKind.WEAK_SQUARE,
        FactorKind.ISOLATED_PAWN,
        FactorKind.DOUBLED_PAWN,
        FactorKind.BACKWARD_PAWN,
    ),
    EvaluationAxis.SPACE_CENTER: (FactorKind.CENTER_SPACE,),
    EvaluationAxis.DEVELOPMENT_INITIATIVE: (FactorKind.DEVELOPMENT, FactorKind.PIN),
}
AXIS_OF = {kind: axis for axis, kinds in _AXIS_OF.items() for kind in kinds}
# 크기가 비슷한 근거끼리는 더 치명적인 축을 먼저 말한다
_AXIS_EDGE = dict(zip(EvaluationAxis, (30, 25, 20, 12, 6, 0), strict=True))


_ANCHOR_BONUS = {
    PlanAnchor.BEST: 120,
    PlanAnchor.GOOD: 60,
    PlanAnchor.MISSED: 0,
    PlanAnchor.UNKNOWN: 0,
}


def concept_of(factor: Factor) -> ConceptId | None:
    """이름 붙일 수 없는 전술(TACTIC)은 개념이 없다."""
    if factor.kind is FactorKind.KING_FILE:
        return ConceptId.BLOCKED_OPEN_FILE if factor.blockers else ConceptId.OPEN_FILE
    return _CONCEPT_OF.get(factor.kind)


# --- 데이터 형식 ----------------------------------------------------------------


class Layer1Evidence(Schema):
    """판에서 바로 세어 확인할 수 있는 사실. 한 칸은 묶음 하나에만 들어간다."""

    metrics: dict[str, int]
    led_groups: tuple[LedGroup, ...] = ()

    @property
    def squares(self) -> tuple[Square, ...]:
        return tuple(s for group in self.led_groups for s in group.squares)


class DemoMode(StrEnum):
    PV = "pv"  # 현재 국면의 엔진 수순
    NULL_MOVE_THREAT = "null_move_threat"  # 상대가 한 수 쉬면 벌어질 일
    BLOCKER_REMOVAL = "blocker_removal"  # 막고 있는 기물을 없애거나 쫓는 수순


class Layer3Plan(Schema):
    demo: DemoMode
    side: Side  # 계획의 주인. 근거로 이득을 보는 쪽이다
    start_fen: str  # demo_moves_uci의 첫 수를 두는 국면
    assumes_pass: bool  # 둘 차례인 쪽이 한 수 쉰 것으로 가정했으면 True
    demo_moves_uci: tuple[UciMove, ...]  # 2~4수. 한 수 만에 메이트면 1수
    plan_aligned: bool  # 수순이 근거의 칸, 파일, 기물을 실제로 건드리는지 확인한 결과
    gain_cp: int  # 이 수순으로 side가 얻는 기물 가치
    mates: bool

    @property
    def needs_setup(self) -> bool:
        """계획의 주인이 먼저 두지 않거나 상대가 쉰다고 가정해, 시연 전에 상황을 말해 줘야 하는가."""
        return self.assumes_pass or chess.Board(self.start_fen).turn != (self.side is Side.WHITE)


class EvidenceItem(Schema):
    concept_id: ConceptId
    category: ConceptCategory
    axis: EvaluationAxis
    priority_score: int
    side: Side  # 이 특징을 가진 쪽. 약점이면 약점을 가진 쪽이다
    favors: Side  # 이 특징으로 이득을 보는 쪽
    target_pressure: TargetPressure  # 어느 타깃에 누구의 화력이 겹치고 누가 묶였는지
    layer1_evidence: Layer1Evidence
    layer3_plan: Layer3Plan | None
    anchor: PlanAnchor = PlanAnchor.UNKNOWN
    anchor_score: int = 0  # 엔진의 수순과 맞물리는 정도(0~100)
    anchor_move: UciMove | None = None  # 수순에서 이 타깃을 처음 노리는 수
    consequence: ConsequenceSummary = ConsequenceSummary()  # 그래서 무엇을 못 하고 잃는지
    track: GateTrack | None = None  # 형세의 까닭으로 인정받은 길. None이면 관찰일 뿐이다
    factor: Factor  # 기물, 막는 기물, 파일 등 문장에 쓰는 세부 내용

    @property
    def is_aimed(self) -> bool:
        """타깃과 그것을 겨누는 기물이 모두 판에서 확인된 근거."""
        proof = self.target_pressure
        return bool(proof.target_squares and proof.attackers)

    @property
    def is_anchored(self) -> bool:
        """엔진의 좋은 수순이 이 근거를 실제로 이용한다."""
        return self.anchor in (PlanAnchor.BEST, PlanAnchor.GOOD)


class DiagnosisKind(StrEnum):
    EQUAL = "equal"
    EVIDENCE = "evidence"
    DYNAMIC_LINE_ONLY = "dynamic_line_only"


class PositionDiagnosis(Schema):
    """레이어 0의 답이자, 이어지는 '왜?'가 참고할 자료 전체."""

    type: Literal["position_diagnosis"] = "position_diagnosis"
    fen: str
    turn: Side
    white_cp: int
    white_mate_in: int | None
    severity: Severity
    symbol: str
    leader: Side | None
    kind: DiagnosisKind
    explanation_mode: ExplanationMode
    # 유리한 쪽에서 본 형세 점수 - 기물 차이. 비슷한 형세거나 수순이 승부를 정하면 None
    material_eval_divergence: int | None
    evidence: tuple[EvidenceItem, ...]  # 유리한 쪽의, 관문을 통과한 근거. 중요한 순서다
    counters: tuple[EvidenceItem, ...]  # 불리한 쪽에도 있는 좋은 점
    # 근거로 쓰지 않았지만 판에 있는 특징. 사용자가 콕 집어 물을 때만 쓴다
    observations: tuple[EvidenceItem, ...]
    line: Layer3Plan | None  # 유리한 쪽의 최선 계획 또는 위협. 비슷한 형세면 둘 차례인 쪽의 계획
    other_line: Layer3Plan | None  # 그 반대쪽의 계획
    worth: tuple[PieceWorth, ...]

    def find(self, concept: ConceptId) -> EvidenceItem | None:
        items = (*self.evidence, *self.counters, *self.observations)
        return next((item for item in items if item.concept_id is concept), None)


# --- 추출 ----------------------------------------------------------------------


class EvidenceExtractor:
    def __init__(
        self,
        engine: StockfishEngine,
        *,
        depth: int | None = None,
        reasoner: EvaluationReasoner | None = None,
    ) -> None:
        self._engine = engine
        self._depth = depth
        self._reasoner = reasoner if reasoner is not None else EvaluationReasoner(engine)

    async def diagnose(self, facts: AnalysisFactBundle) -> PositionDiagnosis:
        """facts는 이 국면에서 엔진의 최선수를 분석한 것이어야 한다."""
        reasons = await self._reasoner.explain(facts)
        board = chess.Board(facts.fen_before)
        plans = {
            side: await self._plans(board, side, reasons, facts)
            if side is reasons.leader
            else _known_plans(board, side, facts)
            for side in Side
        }
        severity = severity_of(reasons.white_cp, reasons.white_mate_in)
        divergence = _divergence(board, reasons)
        beyond = _beyond_material(board, reasons.leader, divergence)
        leader = reasons.leader
        denied = await self._escape_denied(board, leader, reasons) if leader is not None else None

        def items(factors: Iterable[Factor]) -> list[EvidenceItem]:
            found = (
                _item(board, f, severity, plans[f.favors], beyond, denied if f.favors is leader else None)
                for f in factors
            )
            return _by_priority(item for item in found if item is not None)

        def weigh(factors: Iterable[Factor]) -> tuple[list[EvidenceItem], DiagnosisKind]:
            """관문을 통과한 근거만 남긴다. 기물 차이는 다른 근거가 통과했을 때 함께 말할 수 있다."""
            causes = [
                _judged(board, item, severity, beyond, unnamed)
                for item in _distinct(_named_first(items(factors)))
            ]
            if beyond:
                causes = _bind_material(causes)
            if severity is Severity.EQUAL:
                return causes, DiagnosisKind.EQUAL
            if not any(item.track is not None for item in causes):
                return [], DiagnosisKind.DYNAMIC_LINE_ONLY
            told = [i for i in causes if i.track is not None or i.concept_id is ConceptId.MATERIAL]
            told.sort(key=lambda i: i.track is None)
            return (_bind_material(told) if beyond else told), DiagnosisKind.EVIDENCE

        ours = _one_sided(reasons.favoring(leader), reasons.favoring(_other(leader))) if leader else []
        unnamed = [f for f in ours if concept_of(f) is None]
        causes, kind = weigh(ours)
        if kind is DiagnosisKind.DYNAMIC_LINE_ONLY and leader is not None:
            # 상위 수순이 우연히 비껴갔을 수 있다. 타깃을 바로 노리는 수도 좋은 수인지 한 번 더 묻는다.
            plans[leader] = await self._pursue(board, plans[leader], ours)
            causes, kind = weigh(ours)
        if kind is not DiagnosisKind.EVIDENCE:
            causes = []
        elif severity is Severity.WINNING:
            causes = [i for i in causes if i.priority_score >= _WORTH_TELLING]
        counters = items(reasons.favoring(_other(leader))) if causes and leader else []
        told = {(i.concept_id, i.side) for i in (*causes, *counters)}
        seen = items((*reasons.for_white, *reasons.for_black, *position_factors(board)))
        planner = leader if leader is not None else facts.side
        return PositionDiagnosis(
            fen=reasons.fen,
            turn=reasons.turn,
            white_cp=reasons.white_cp,
            white_mate_in=reasons.white_mate_in,
            severity=severity,
            symbol=symbol_of(reasons.white_cp, reasons.white_mate_in),
            leader=leader,
            kind=kind,
            explanation_mode=_MODE_OF[kind],
            material_eval_divergence=divergence,
            evidence=tuple(causes[:MAX_EVIDENCE]),
            counters=tuple(counters[:MAX_EVIDENCE]),
            observations=tuple(i for i in seen if (i.concept_id, i.side) not in told),
            line=plans[planner].best,
            other_line=plans[_other(planner)].best,
            worth=reasons.worth,
        )

    async def _escape_denied(
        self, board: chess.Board, leader: Side, reasons: EvaluationReasons
    ) -> EscapeDenied | None:
        """캐슬링해도 방패가 뚫린다는 계산을, 캐슬링한 판을 엔진으로 다시 재어 확인한다.

        캐슬링한 뒤 유리한 쪽의 점수가 지금보다 폰 반 개 이상 커져야 '캐슬링으로도 못 피한다'고 말한다.
        """
        route = escape_route(board, leader is Side.BLACK)
        if route is None or reasons.white_mate_in is not None or board.is_check():
            return None
        view = with_turn(board, leader is Side.BLACK)
        wing = route.wing is CastlingSide.SHORT
        view.push(next(m for m in view.generate_castling_moves() if (m.to_square > m.from_square) is wing))
        found = (await self._engine.analyze_position(view.fen(), 1, depth=self._depth)).lines[0]
        now = reasons.white_cp if leader is Side.WHITE else -reasons.white_cp
        cost = found.score_cp - now
        return EscapeDenied(route=route, cost_cp=cost) if cost >= PLAN_TOLERANCE_CP else None

    async def _plans(
        self,
        board: chess.Board,
        side: Side,
        reasons: EvaluationReasons,
        facts: AnalysisFactBundle,
    ) -> _Plans:
        """유리한 쪽이 쓸 수 있는 좋은 수순들. 최선과 점수가 비슷한 것만 남긴다."""
        color = side is Side.WHITE
        start, demo = board, DemoMode.PV
        if board.turn != color:
            forced = any(_is_forced(f) for f in reasons.favoring(side))
            if forced or board.is_check():
                # 상대가 최선으로 막아도 이득이 나는 수순이라, 쉰다고 가정할 필요가 없다.
                line = (facts.move, *facts.refutation_pv)
                return _Plans(board, color, DemoMode.PV, (line,))
            start, demo = board.copy(stack=False), DemoMode.NULL_MOVE_THREAT
            start.push(chess.Move.null())
        # 상대가 최선으로 막는 실제 수순에서도 같은 타깃을 노리는지 따로 대조한다
        real = None
        if demo is DemoMode.NULL_MOVE_THREAT:
            real = _Plans(board, color, DemoMode.PV, ((facts.move, *facts.refutation_pv),))
        if not any(start.legal_moves):
            return _Plans(start, color, demo, (), real=real)
        found = await self._engine.analyze_position(
            start.fen(), PLAN_CANDIDATES, depth=self._depth
        )
        good = [
            line
            for line in found.lines
            if found.lines[0].score_cp - line.score_cp <= PLAN_TOLERANCE_CP
        ]
        lines = tuple([await self._extend(start, li) for li in good])
        return _Plans(start, color, demo, lines, found.lines[0].score_cp, real)

    async def _pursue(
        self, board: chess.Board, plans: _Plans, factors: Sequence[Factor]
    ) -> _Plans:
        """근거의 타깃을 바로 노리는 첫 수만 따로 견줘, 최선과 점수가 비슷한 것을 수순에 더한다."""
        if plans.best_cp is None:
            return plans
        aims = [
            (f, proof)
            for f in factors
            if f.kind is not FactorKind.MATERIAL
            and concept_of(f) is not None
            and (proof := prove(board, f)).target_squares
        ]
        known = {line[0] for line in plans.lines}
        moves = [
            move.uci()
            for move in plans.start.legal_moves
            if move.uci() not in known
            and any(_touches(plans.start, (move.uci(),), plans.color, f, proof) for f, proof in aims)
        ]
        if not moves:
            return plans
        found = await self._engine.analyze_position(
            plans.start.fen(), PLAN_CANDIDATES, depth=self._depth, only=moves
        )
        good = [li for li in found.lines if plans.best_cp - li.score_cp <= PLAN_TOLERANCE_CP]
        more = [await self._extend(plans.start, line) for line in good]
        return replace(plans, lines=(*plans.lines, *more))

    async def _extend(self, board: chess.Board, line: EngineLine) -> tuple[UciMove, ...]:
        """수순이 시연하기에 너무 짧으면 이어서 분석한다."""
        moves, view = list(line.pv), board.copy(stack=False)
        for uci in moves:
            view.push(chess.Move.from_uci(uci))
        while len(moves) < MAX_DEMO_PLIES and not view.is_game_over():
            more = (await self._engine.analyze_position(view.fen(), 1, depth=self._depth)).lines
            for uci in more[0].pv:
                moves.append(uci)
                view.push(chess.Move.from_uci(uci))
        return tuple(moves)


_MODE_OF = {
    DiagnosisKind.EQUAL: ExplanationMode.BALANCED,
    DiagnosisKind.EVIDENCE: ExplanationMode.CAUSAL_EXPLAINED,
    DiagnosisKind.DYNAMIC_LINE_ONLY: ExplanationMode.DYNAMIC_LINE_ONLY,
}


def _divergence(board: chess.Board, reasons: EvaluationReasons) -> int | None:
    """형세 점수가 기물 차이보다 얼마나 더 큰지. 전술로 기물이 곧 바뀌면 견줄 수 없다."""
    if reasons.leader is None or reasons.white_mate_in is not None:
        return None
    if any(_is_forced(f) for f in (*reasons.for_white, *reasons.for_black)):
        return None
    return abs(reasons.white_cp) - material_lead(board, reasons.leader)


def _beyond_material(board: chess.Board, leader: Side | None, divergence: int | None) -> bool:
    """기물 차이만으로는 형세가 설명되지 않으면 True. 그 나머지를 타깃 근거로 설명해야 한다.

    기물을 많이 앞선 쪽의 점수는 본래 기물 차이보다 크게 나오므로 셋 이상 앞서면 따지지 않는다.
    """
    if leader is None or divergence is None:
        return False
    lead = material_lead(board, leader)
    return lead < 300 and divergence >= max(DIVERGENCE_CP, lead // 2)


def material_lead(board: chess.Board, side: Side) -> int:
    """side가 상대보다 더 가진 기물 가치(cp). 적게 가졌으면 음수다."""
    white = sum(
        PIECE_VALUES[kind] * (len(board.pieces(kind, True)) - len(board.pieces(kind, False)))
        for kind in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    return white if side is Side.WHITE else -white


def _one_sided(ours: Iterable[Factor], theirs: Iterable[Factor]) -> list[Factor]:
    """양쪽이 거울처럼 똑같이 가진 근거는 형세의 차이를 설명하지 못하므로 뺀다."""

    def shape(factor: Factor, flip: bool) -> tuple[FactorKind, frozenset[int], frozenset[int]]:
        def squares(refs: Iterable[PieceRef]) -> frozenset[int]:
            return frozenset(chess.square_mirror(s) if flip else s for s in _at(refs))

        return factor.kind, squares(factor.pieces), squares(factor.others)

    mirrored = {shape(f, True) for f in theirs}
    return [f for f in ours if _is_forced(f) or not f.pieces or shape(f, False) not in mirrored]


def _named_first(causes: list[EvidenceItem]) -> list[EvidenceItem]:
    """급소가 이름 있는 근거의 타깃과 같으면, 급소의 무게를 그 근거에 얹고 하나로 말한다.

    'd4가 급소'보다 'd4는 고립 폰이고 곧 무너진다'가 왜 약한지까지 알려 준다. 약점 자체의 이름이
    겨누는 기물의 이름보다 먼저이므로, 약한 폰에 겹친 화력도 그 폰의 이야기로 합친다.
    """
    named = [i for i in causes if i.factor.kind in _NAMES_THE_TARGET]
    kept = {id(i): i for i in causes}
    for point in causes:
        stacked = point.factor.kind is FactorKind.CROSS_FIRE
        if not (stacked or point.factor.kind is FactorKind.PRESSURE_POINT) or not point.is_anchored:
            continue
        target = point.target_pressure.target_squares[0]
        same = [
            i
            for i in named
            if i.favors is point.favors
            and target in i.target_pressure.target_squares[: 1 if stacked else 2]
            and not (stacked and i.factor.kind not in PAWN_WEAKNESSES)
        ]
        if not same:
            continue
        host = min(same, key=lambda i: i.factor.kind not in PAWN_WEAKNESSES)
        now = kept[id(host)]
        size = max(now.factor.size_cp, point.factor.size_cp)
        kept[id(host)] = now.model_copy(
            update={
                "factor": now.factor.model_copy(update={"weight_cp": size}),
                "priority_score": max(now.priority_score, point.priority_score),
                "anchor": min(now.anchor, point.anchor, key=list(PlanAnchor).index),
                "layer3_plan": now.layer3_plan if now.is_anchored else point.layer3_plan,
                "anchor_score": max(now.anchor_score, point.anchor_score),
                "anchor_move": now.anchor_move if now.is_anchored else point.anchor_move,
                "consequence": _joined(now.consequence, point.consequence),
            }
        )
        del kept[id(point)]
    return _by_priority(kept.values())


def _joined(first: ConsequenceSummary, later: ConsequenceSummary) -> ConsequenceSummary:
    """같은 타깃을 말하는 두 근거의 손익. 앞의 것에 없는 항목만 뒤의 것에서 가져온다."""
    missing = {
        name: value
        for name in ConsequenceSummary.model_fields
        if getattr(first, name) is None and (value := getattr(later, name)) is not None
    }
    return first.model_copy(update=missing)


def _distinct(causes: list[EvidenceItem]) -> list[EvidenceItem]:
    """앞선 근거와 같은 기물이 같은 곳을 겨누는 이야기는 뺀다. 물어보면 답하도록 관찰에는 남는다."""
    kept: list[EvidenceItem] = []
    for item in causes:
        if item.factor.kind is FactorKind.PRESSURE_POINT and not item.is_anchored:
            continue  # 엔진이 두지 않는 한 수로 무너진다는 말은 형세의 까닭이 아니다
        if not any(_retells(first, item) for first in kept):
            kept.append(item)
    return kept


def _retells(first: EvidenceItem, later: EvidenceItem) -> bool:
    if later.factor.kind is FactorKind.PRESSURE_POINT and first.factor.kind is FactorKind.HANGING_PIECE:
        return first.target_pressure.target_squares[:1] == later.target_pressure.target_squares[:1]
    if _is_forced(first.factor) or _is_forced(later.factor):
        return False  # 기물을 얻는 전술은 겹쳐 보여도 따로 말할 값이 있다
    if king_in_danger(first.factor) and king_in_danger(later.factor):
        return True  # 킹이 위험하다는 이야기는 하나로 충분하다
    told, proof = first.target_pressure, later.target_pressure
    direct = [a.square for a in proof.attackers if not a.xray]
    if not told.attackers or direct != [told.attackers[0].square]:
        return False
    return bool(set(told.target_squares) & {*proof.target_squares, *(b.square for b in proof.blockers)})


def _bind_material(causes: list[EvidenceItem]) -> list[EvidenceItem]:
    """기물 차이를 혼자 앞세우지 않고, 가장 큰 타깃 근거 바로 뒤에 붙인다."""
    material = [i for i in causes if i.concept_id is ConceptId.MATERIAL]
    aimed = [
        i
        for i in causes
        if i.is_aimed
        and i.anchor is not PlanAnchor.MISSED
        and i.category is ConceptCategory.POSITIONAL
        and i not in material
    ]
    if not material or not aimed:
        return causes
    bound = material[0].model_copy(update={"priority_score": aimed[0].priority_score})
    rest = [i for i in causes if i is not aimed[0] and i not in material]
    return [aimed[0], bound, *rest]


def _known_plans(board: chess.Board, side: Side, facts: AnalysisFactBundle) -> _Plans:
    """팩트에 이미 있는 수순만 쓴다. 불리한 쪽의 계획까지 따로 분석하면 답이 늦어진다."""
    color = side is Side.WHITE
    if side is facts.side:
        return _Plans(board, color, DemoMode.PV, ((facts.move, *facts.refutation_pv),))
    start = board.copy(stack=False)
    threat = facts.null_move_threat
    if threat is None:
        return _Plans(start, color, DemoMode.NULL_MOVE_THREAT, ())
    start.push(chess.Move.null())
    return _Plans(start, color, DemoMode.NULL_MOVE_THREAT, (threat.pv,))


def static_evidence(board: chess.Board, concept: ConceptId) -> EvidenceItem | None:
    """엔진 없이 판의 모양만으로 찾은 근거. 개념을 묻는 말에 바로 답할 때 쓴다."""
    found = (f for f in position_factors(board) if concept_of(f) is concept)
    return next((_item(board, f, Severity.EQUAL, None, False, None) for f in found), None)


def piece_evidence(board: chess.Board, square: chess.Square, good: bool | None) -> EvidenceItem | None:
    """기물 하나를 콕 집어 물었을 때의 측정값. good은 엔진이 본 활약 여부다.

    None이면 유효 활동성이 같은 종류의 평균보다 높은지로 정한다.
    """
    piece = board.piece_at(square)
    if piece is None or piece.piece_type in (chess.PAWN, chess.KING):
        return None
    strong = activity_of(board, square).excess > 0 if good is None else good
    factor = Factor(
        kind=FactorKind.STRONG_PIECE if strong else FactorKind.WEAK_PIECE,
        side=Side.WHITE if piece.color else Side.BLACK,
        good=strong,
        pieces=(piece_ref(board, square),),
        note=piece_note(board, square, strong),
        weight_cp=0,
    )
    return _item(board, factor, Severity.EQUAL, None, False, None)


def _judged(
    board: chess.Board,
    item: EvidenceItem,
    severity: Severity,
    beyond: bool,
    unnamed: Sequence[Factor],
) -> EvidenceItem:
    """관문. 형세의 까닭으로 인정할 수 있으면 어느 트랙으로 통과했는지 적는다.

    하나도 통과하지 못하면 억지로 붙이지 않고 수순을 보여 준다.
    """
    if severity is Severity.EQUAL:
        return item
    # 이름 붙일 수 없는 수순으로 기물을 얻는 국면이면, 그 이득에 견줄 만한 근거만 까닭이 된다.
    enough = max(_ENOUGH_CP[severity], *(f.size_cp // 3 for f in unnamed), 0)
    track = None
    if _is_structural(board, item, beyond) and item.factor.size_cp >= enough:
        track = GateTrack.STRUCTURE
    elif _is_verified(item, enough, severity, bool(unnamed)):
        track = GateTrack.ANCHORED
    return item.model_copy(update={"track": track})


def _is_structural(board: chess.Board, item: EvidenceItem, beyond: bool) -> bool:
    """트랙 B. 수순에 바로 나타나지 않아도 형세를 설명하는 분명한 구조인가."""
    factor, by = item.factor, item.favors is Side.WHITE
    if factor.kind is FactorKind.MATERIAL:
        # 폰 하나 차이는 형세가 그 차이만큼만 기울었을 때만 까닭이 된다
        return factor.amount >= 200 or (factor.amount >= 100 and not beyond)
    if factor.kind is FactorKind.PASSED_PAWN:
        return unstoppable(board, chess.parse_square(factor.pieces[0].square))
    if factor.kind in _HUNTS_ZONE:
        zone = king_zone(board, not by)
        return bool(zone and len(zone.attackers) >= 2 and zone.overlaps and shield_gaps(board, not by))
    return False


def _is_verified(item: EvidenceItem, enough: int, severity: Severity, tactical: bool) -> bool:
    """트랙 A. 수순이 타깃을 노리고, 그래서 무엇을 못 하고 잃는지가 계산됐는가.

    손익은 형세가 뚜렷이 기울었을 때(1.2폰 이상)만 요구한다. 조금 편한 형세의 까닭은 대개 당장의 손익이
    아니라 공간이나 전개이고, 그때는 수순이 그 타깃을 노린다는 확인이면 된다.
    """
    kind, size = item.factor.kind, item.factor.size_cp
    if _is_forced(item.factor):
        return size >= enough
    if kind is FactorKind.MATERIAL or item.anchor_score < ANCHOR_THRESHOLD:
        return False
    if severity is not Severity.SLIGHT and not item.consequence.is_concrete:
        return False
    if size >= enough:
        return True
    # 어림한 크기가 작으면 수순이 더 확실히 맞물려야 한다. 폰 하나의 약점은 한 수 위협까지 있어야 한다.
    direct = item.anchor_score >= SMALL_ANCHOR_THRESHOLD and (
        kind not in PAWN_WEAKNESSES or bool(item.target_pressure.one_ply)
    )
    return direct and size >= _WORTH_TELLING and (not tactical or _cashes_in(item))


def _cashes_in(item: EvidenceItem) -> bool:
    """수순이 타깃을 실제로 잡거나, 통과 폰을 승격시키는가."""
    plan = item.layer3_plan
    if plan is None:
        return False
    runner = item.factor.kind is FactorKind.PASSED_PAWN
    first = int(chess.Board(plan.start_fen).turn != (plan.side is Side.WHITE))
    return any(
        len(uci) == 5 if runner else uci[2:4] in item.target_pressure.target_squares
        for uci in plan.demo_moves_uci[first::2]
    )


_TACTIC_KINDS = (
    FactorKind.CHECKMATE,
    FactorKind.BACK_RANK,
    FactorKind.FORK,
    FactorKind.SKEWER,
    FactorKind.DISCOVERED_ATTACK,
    FactorKind.HANGING_PIECE,
    FactorKind.TRAPPED_PIECE,
    FactorKind.PIN,
    FactorKind.TACTIC,
)
PAWN_WEAKNESSES = (
    FactorKind.ISOLATED_PAWN,
    FactorKind.DOUBLED_PAWN,
    FactorKind.BACKWARD_PAWN,
)
# 타깃이 왜 약한지, 무엇이 겨누는지를 이름으로 말해 주는 근거
_NAMES_THE_TARGET = (
    *PAWN_WEAKNESSES,
    FactorKind.CROSS_FIRE,
    FactorKind.ROOK_FILE,
    FactorKind.ROOK_SEVENTH,
)
_KING_KINDS = (FactorKind.KING_FILE, FactorKind.KING_ATTACK, FactorKind.PAWN_SHIELD)


def _is_forced(factor: Factor) -> bool:
    """엔진 수순에서 기물 이득이나 메이트가 확인된 전술이면 True."""
    if factor.kind not in _TACTIC_KINDS or factor.engine_cp is None:
        return False
    return factor.engine_cp >= _MATE_TIER or factor.amount >= 100


def _item(
    board: chess.Board,
    factor: Factor,
    severity: Severity,
    plans: _Plans | None,
    beyond_material: bool,
    denied: EscapeDenied | None,
) -> EvidenceItem | None:
    """타깃을 증명하고, 엔진 수순이 그 타깃을 노리는지 본 다음에야 순위를 매긴다."""
    concept = concept_of(factor)
    if concept is None:
        return None
    proof = prove(board, factor)
    match = plans.matching(factor, proof) if plans is not None else _Match()
    plan, anchor = match.plan, match.anchor
    if plan is not None and plan.plan_aligned:
        proof = _mark_played(proof, plan.demo_moves_uci)
    tactical = concept in TACTICAL_CONCEPTS
    return EvidenceItem(
        concept_id=concept,
        category=ConceptCategory.TACTICAL if tactical else ConceptCategory.POSITIONAL,
        axis=AXIS_OF[factor.kind],
        priority_score=_priority(factor, severity, proof, beyond_material, anchor),
        side=factor.side,
        favors=factor.favors,
        target_pressure=proof,
        layer1_evidence=measure(board, factor, proof),
        layer3_plan=plan,
        anchor=anchor,
        anchor_score=match.score,
        anchor_move=match.move,
        consequence=summarize(board, factor, proof, plan, denied),
        factor=factor,
    )


def summarize(
    board: chess.Board,
    factor: Factor,
    proof: TargetPressure,
    plan: Layer3Plan | None = None,
    denied: EscapeDenied | None = None,
) -> ConsequenceSummary:
    """근거 하나가 상대에게 주는 제약과 손익. 이 근거의 타깃과 상관없는 것은 적지 않는다."""
    by = factor.favors is Side.WHITE
    rooks = any(a.piece is PieceKind.ROOK for a in proof.attackers)
    # 킹 곁이나 킹이 선 줄을 룩이 겨눌 때만, 이어지지 못한 룩이 이 근거의 결과다
    beside = _beside_king(board, proof, not by)
    breach = breach_forecast(board, proof, by)
    if denied is not None:
        # 킹이 피해야 할 만한 근거이거나, 캐슬링할 자리의 방패와 그 수비를 바로 겨누는 근거여야 한다
        route = {denied.route.shield, denied.route.guard} & set(proof.target_squares)
        flees = factor.kind in _HUNTS_KING or (breach is not None and beside)
        denied = denied if route or flees else None
    gap = power_gap(board, by) if rooks and beside else None
    if factor.kind is FactorKind.DEVELOPMENT:
        gap = development_gap(board, by)
    stuck = factor.kind is FactorKind.KING_CENTER and not board.has_castling_rights(not by)
    return ConsequenceSummary(
        active_power_gap=gap,
        breach_forecast=breach,
        escape_denied=denied,
        material_or_promotion_path=_path_of(board, factor, proof, plan),
        entry_denied=entry_denied(board, proof.target_squares, by),
        castling_lost=factor.side if stuck else None,
    )


def _beside_king(board: chess.Board, proof: TargetPressure, color: chess.Color) -> bool:
    king = board.king(color)
    goals = [chess.parse_square(s) for s in proof.target_squares[:1]]
    return king is not None and any(
        chess.square_distance(king, s) <= 2 or chess.square_file(king) == chess.square_file(s)
        for s in goals
    )


def _path_of(
    board: chess.Board, factor: Factor, proof: TargetPressure, plan: Layer3Plan | None
) -> MaterialPath | None:
    by = factor.favors is Side.WHITE
    runner = _at(factor.pieces)[0] if factor.kind is FactorKind.PASSED_PAWN else None
    if _is_forced(factor):
        if factor.kind in (FactorKind.CHECKMATE, FactorKind.BACK_RANK) and factor.size_cp >= _MATE_TIER:
            return MaterialPath(kind=PathKind.MATE)
        return MaterialPath(kind=PathKind.WINS, gain_cp=factor.amount)
    aligned = plan if plan is not None and plan.plan_aligned else None
    promotes = False
    if aligned is not None and runner is not None:
        promotes = any(len(uci) == 5 for uci in aligned.demo_moves_uci)
    prize = next((chess.parse_square(s) for s in proof.target_squares[:1]), None)
    if prize is not None and (
        board.color_at(prize) != (not by)
        or board.piece_type_at(prize) == chess.KING
        or not winnable(board, prize, by)
    ):
        prize = None
    return material_path(
        board,
        by,
        lead_cp=factor.amount if factor.kind is FactorKind.MATERIAL else 0,
        runner=runner,
        line_gain_cp=aligned.gain_cp if aligned is not None and not promotes else 0,
        promotes=promotes,
        mates=aligned is not None and aligned.mates,
        prize=prize,
    )


def _mark_played(proof: TargetPressure, line: Sequence[UciMove]) -> TargetPressure:
    """한 수 증원과 수비 제거 가운데 엔진의 수순이 실제로 두는 수에 표시한다."""

    def marked(moves: Sequence[PressureMove]) -> tuple[PressureMove, ...]:
        return tuple(m.model_copy(update={"played": m.move in line}) for m in moves)

    return proof.model_copy(
        update={
            "reinforcer_moves": marked(proof.reinforcer_moves),
            "remover_moves": marked(proof.remover_moves),
        }
    )


def _priority(
    factor: Factor,
    severity: Severity,
    proof: TargetPressure,
    beyond_material: bool,
    anchor: PlanAnchor,
) -> int:
    """메이트 > 기물을 얻는 전술 > 이미 벌어진 기물 차이 > 킹 존에 겹친 화력 > 나머지 순서다.

    나머지는 크기에 축의 치명도를 더하고, 엔진의 수순이 실제로 그 타깃을 노리면 크게 올린다.
    엔진이 건드리지 않는 근거는 킹 존의 화력이라도 맨 뒤로 보낸다. 겨누는 타깃이 없는 모양만의
    근거는 반으로 줄인다. 크게 기운 까닭이 이미 기물 차이에 있으면, 최선 수순이
    바로 노리는 타깃이 아닌 한 겹폰 같은 작은 약점은 10분의 1로 줄인다.
    """
    size, missed = factor.size_cp, anchor is PlanAnchor.MISSED
    if factor.kind in (FactorKind.CHECKMATE, FactorKind.BACK_RANK) and size >= _MATE_TIER:
        return 2 * _MATE_TIER - factor.amount
    if _is_forced(factor):
        return _TACTIC_TIER + size
    if factor.kind is FactorKind.MATERIAL and size >= 100:
        return _MATERIAL_TIER + size
    aimed, bonus = bool(proof.target_squares and proof.attackers), _ANCHOR_BONUS[anchor]
    score = min(size, _TOP_POSITIONAL)
    if factor.kind is FactorKind.KING_ATTACK and not missed:
        # 엔진이 퀸을 빼 보고 잰 위험이 기물 하나만큼 크면 기물 차이와 나란히 견준다.
        grave = factor.engine_cp is not None and factor.engine_cp >= 100
        return (_MATERIAL_TIER if grave else _KING_TIER) + score + bonus
    direct = anchor is PlanAnchor.BEST and factor.kind not in PAWN_WEAKNESSES
    small = severity is Severity.WINNING and factor.kind not in _KING_KINDS and size < 75
    small = small and not direct
    if small and not (beyond_material and aimed):
        return (score + bonus) // 10
    score = score + _AXIS_EDGE[AXIS_OF[factor.kind]] if aimed else score // 2
    return min(score // 2, _MISSED_CAP) if missed else score + bonus


_PER_PIECE = (ConceptId.PIECE_ACTIVITY, ConceptId.PIN, ConceptId.CROSS_FIRE)


def _by_priority(items: Iterable[EvidenceItem]) -> list[EvidenceItem]:
    """중요한 순서로, 같은 쪽의 같은 개념은 하나만 남긴다. 기물별 활동성은 기물마다 남긴다."""
    kept: dict[tuple[ConceptId, Side, str], EvidenceItem] = {}
    for item in sorted(items, key=lambda i: (-i.priority_score, i.concept_id, _place(i))):
        piece = item.factor.pieces[0].square if item.factor.pieces else ""
        apart = item.concept_id in _PER_PIECE
        kept.setdefault((item.concept_id, item.side, piece if apart else ""), item)
    return list(kept.values())


def _place(item: EvidenceItem) -> tuple[int, int]:
    if not item.factor.pieces:
        return (0, 0)
    first = item.factor.pieces[0]
    return own_view(chess.parse_square(first.square), first.side is Side.WHITE)


# --- 레이어 1: 수치와 LED ----------------------------------------------------------


def _pair(name: str, count: Callable[[chess.Color], int]) -> dict[str, int]:
    return {f"white_{name}": count(chess.WHITE), f"black_{name}": count(chess.BLACK)}


def compare(board: chess.Board, concept: ConceptId) -> dict[str, int]:
    """양쪽을 같은 기준으로 센 수치. 비교할 수 없는 개념이면 비어 있다."""
    facts = describe_position(board)
    sides = {chess.WHITE: facts.white, chess.BLACK: facts.black}
    match concept:
        case ConceptId.CENTRAL_SPACE:
            return _pair("center_ctrl", lambda c: len(center_control(board, c))) | _pair(
                "entry_squares", lambda c: len(entry_squares(board, c))
            )
        case ConceptId.PIECE_ACTIVITY:
            return _pair("forward_squares", lambda c: len(forward_squares(board, c)))
        case ConceptId.ISOLATED_PAWN:
            return _pair("isolated_pawns", lambda c: sides[c].isolated_pawn_count)
        case ConceptId.DOUBLED_PAWN:
            return _pair("doubled_pawns", lambda c: sides[c].doubled_pawn_count)
        case ConceptId.PASSED_PAWN:
            return _pair(
                "passed_pawns",
                lambda c: sum(is_passed(board, s, c) for s in board.pieces(chess.PAWN, c)),
            )
        case ConceptId.BISHOP_PAIR:
            return _pair("bishops", lambda c: len(board.pieces(chess.BISHOP, c)))
        case ConceptId.DEVELOPMENT:
            return _pair("undeveloped", lambda c: _undeveloped(board, c))
        case ConceptId.MATERIAL:
            return _pair("material", lambda c: _points(board, c)) | _pair(
                "sleeping_pieces", lambda c: len(sleeping_pieces(board, c))
            )
        case ConceptId.KING_SAFETY:
            return _pair("king_attackers", lambda c: _king_attackers(board, c))
        case ConceptId.BAD_BISHOP:
            return _piece_pair(chess.BISHOP, None, board, _room)
        case _:
            return {}


def measure(
    board: chess.Board, factor: Factor, proof: TargetPressure | None = None
) -> Layer1Evidence:
    """요소 하나를 수치와 LED 묶음으로 바꾼다. 모두 판에서 다시 세어 확인할 수 있다."""
    concept = concept_of(factor)
    proof = proof if proof is not None else prove(board, factor)
    metrics = compare(board, concept) if concept is not None else {}
    metrics |= proof.metrics
    pieces, others = _at(factor.pieces), _at(factor.others)
    white = factor.side is Side.WHITE
    match factor.kind:
        case FactorKind.KING_FILE:
            assert factor.file is not None
            lane = chess.BB_FILES[chess.FILE_NAMES.index(factor.file)]
            metrics |= {
                "pawns_on_file": chess.popcount(board.pawns & lane),  # 반열린 파일이면 상대 폰만 있다
                "blockers": len(factor.blockers),
            }
            if factor.blockers:
                metrics |= _duel(board, _at(factor.blockers)[0], "blocker")
        case FactorKind.ROOK_FILE:
            heavy = (board.rooks | board.queens) & chess.BB_FILES[chess.square_file(pieces[0])]
            metrics |= {"pawns_on_file": 0} | _pair(
                "heavy_on_file", lambda c: chess.popcount(heavy & board.occupied_co[c])
            )
        case FactorKind.KING_ATTACK:
            zone = chess.SquareSet(chess.BB_KING_ATTACKS[pieces[0]])
            hit = [s for s in zone if board.is_attacked_by(not white, s)]
            metrics["attacked_squares_near_king"] = len(hit)
        case FactorKind.KING_CENTER:
            metrics |= {
                "castling_rights": int(board.has_castling_rights(white)),
                "open_center_files": sum(not board.pawns & chess.BB_FILES[f] for f in (3, 4)),
            }
        case FactorKind.CHECKMATE:
            metrics["mate_in"] = factor.amount
        case FactorKind.BACK_RANK:
            metrics["king_escape_squares"] = len(king_escapes(board, white))
            if factor.amount:
                metrics["mate_in"] = factor.amount
        case FactorKind.PASSED_PAWN:
            metrics["squares_to_promotion"] = len(promotion_path(board, pieces[0]))
        case FactorKind.BACKWARD_PAWN:
            stop = pieces[0] + (8 if white else -8)
            enemy = board.pieces(chess.PAWN, not white)
            metrics |= {
                "pawn_defenders": len(
                    board.attackers(white, pieces[0]) & board.pieces(chess.PAWN, white)
                ),
                "front_square_guards": len(board.attackers(not white, stop) & enemy),
            }
        case FactorKind.OUTPOST:
            supports = board.attackers(white, pieces[0]) & board.pieces(chess.PAWN, white)
            metrics |= {"pawn_supporters": len(supports), "pawn_chasers": 0}
        case FactorKind.BAD_BISHOP:
            metrics |= _piece_pair(chess.BISHOP, pieces[0], board, _room)
            metrics["same_color_pawns"] = factor.amount
        case FactorKind.PASSIVE_PIECE | FactorKind.WEAK_PIECE | FactorKind.STRONG_PIECE:
            kind = board.piece_type_at(pieces[0])
            assert kind is not None
            # 기물 하나를 말할 때는 양쪽 전체가 아니라 같은 종류의 상대 기물과 견준다.
            metrics = proof.metrics | _piece_pair(kind, pieces[0], board, _pressing)
        case FactorKind.TRAPPED_PIECE:
            metrics |= {"escape_squares": len(escape_squares(board, pieces[0]))}
            metrics |= _duel(board, pieces[0], "piece")
        case FactorKind.ISOLATED_PAWN:
            metrics |= _duel(board, pieces[0], "pawn")
        case FactorKind.ROOK_SEVENTH:
            rank = chess.SquareSet(chess.BB_RANKS[chess.square_rank(pieces[0])])
            metrics["rank_from_own_side"] = factor.amount
            metrics["pawns_on_rank"] = len(rank & board.pieces(chess.PAWN, not white))
        case FactorKind.PIN:
            metrics |= {
                "pinned_piece_moves": len(piece_moves(board, others[0])),
                "absolute_pin": factor.amount if factor.amount in (0, 1) else int(
                    board.is_pinned(not white, others[0])
                ),
            }
        case FactorKind.HANGING_PIECE | FactorKind.CROSS_FIRE:
            metrics |= _duel(board, pieces[0], "piece")
        case FactorKind.PRESSURE_POINT:
            metrics |= _duel(board, pieces[0], "piece")
            metrics |= {
                "reinforcer_moves": len(proof.reinforcer_moves),
                "remover_moves": len(proof.remover_moves),
            }
        case FactorKind.FORK | FactorKind.SKEWER | FactorKind.DISCOVERED_ATTACK:
            metrics["targets"] = len(factor.others)
    return Layer1Evidence(metrics=metrics, led_groups=leds(board, factor, proof))


def _room(board: chess.Board, square: chess.Square) -> int:
    return len(piece_moves(board, square))


def _pressing(board: chess.Board, square: chess.Square) -> int:
    return len(activity_of(board, square).forward)


def _piece_pair(
    kind: chess.PieceType,
    subject: chess.Square | None,
    board: chess.Board,
    count: Callable[[chess.Board, chess.Square], int],
) -> dict[str, int]:
    """같은 종류의 기물을 count로 센 값. subject가 아닌 쪽은 가장 활발한 기물로 센다."""
    counts: dict[str, int] = {}
    unit = "moves" if count is _room else "forward_squares"
    for color, side in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        squares = list(board.pieces(kind, color))
        if subject is not None and board.color_at(subject) == color:
            squares = [subject]
        if squares:
            counts[f"{side}_{chess.piece_name(kind)}_{unit}"] = max(count(board, s) for s in squares)
    return counts


def _duel(board: chess.Board, square: chess.Square, name: str) -> dict[str, int]:
    """square의 기물을 노리는 화력과 지키는 화력의 수. 핀에 묶인 기물은 빼고 겹쳐 선 기물은 넣는다."""
    color = board.color_at(square)
    assert color is not None
    return {
        f"{name}_attackers": len(fire_on(board, square, not color)),
        f"{name}_defenders": len(fire_on(board, square, color)),
    }


def _king_attackers(board: chess.Board, color: chess.Color) -> int:
    """color의 킹과 옆 8칸을 겨누는 상대 기물(폰과 킹 제외)의 수."""
    zone = king_zone(board, color)
    return len(zone.attackers) if zone is not None else 0


def _undeveloped(board: chess.Board, color: chess.Color) -> int:
    return sum(is_undeveloped(board, s) for kind in MINORS for s in board.pieces(kind, color))


def _points(board: chess.Board, color: chess.Color) -> int:
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(value * len(board.pieces(kind, color)) for kind, value in values.items())


def _at(refs: Iterable[PieceRef]) -> list[chess.Square]:
    return [chess.parse_square(ref.square) for ref in refs]


# --- 레이어 3: 근거와 이어지는 수순 ---------------------------------------------------


@dataclass(frozen=True)
class _Match:
    """근거 하나를 엔진의 수순과 대조한 결과."""

    plan: Layer3Plan | None = None
    anchor: PlanAnchor = PlanAnchor.UNKNOWN
    score: int = 0
    move: UciMove | None = None  # 타깃을 처음 노리는 수


@dataclass(frozen=True)
class _Plans:
    start: chess.Board
    color: chess.Color
    demo: DemoMode
    lines: tuple[tuple[UciMove, ...], ...]
    best_cp: int | None = None  # 최선 수순의 점수. 이미 있는 수순만 쓸 때는 모른다
    real: _Plans | None = None  # 한 수 쉰다고 본 수순과 따로 대조하는, 실제 국면의 최선 수순

    @property
    def best(self) -> Layer3Plan | None:
        """국면 전체의 계획. 특정 근거에 묶이지 않으므로 그 자체가 답이다."""
        return self._plan(self.lines[0], self.demo, aligned=True) if self.lines else None

    def matching(self, factor: Factor, proof: TargetPressure) -> _Match:
        """좋은 수순 가운데 근거의 타깃을 실제로 노리는 첫 수순과, 맞물리는 정도.

        한 수 쉰 국면의 위협을 먼저 보고, 실제 최선 수순에서도 같은 타깃을 노리면 점수를 더한다.
        둘 다 건드리지 않으면 최선을 넘기되 맞물리지 않는다고 표시한다.
        """
        again = self.real.matching(factor, proof) if self.real is not None else _Match()
        confirmed = again.score >= ANCHOR_THRESHOLD
        for order, line in enumerate(self.lines):
            score, move = _anchor_score(self.start, line, self.color, factor, proof)
            if move is None:
                continue
            if order:
                score = score * 3 // 4
            mode = self.demo
            if factor.kind is FactorKind.KING_FILE and factor.blockers:
                mode = DemoMode.BLOCKER_REMOVAL
            return _Match(
                self._plan(line, mode, aligned=True),
                PlanAnchor.BEST if order == 0 else PlanAnchor.GOOD,
                min(100, score + _CONFIRMED * confirmed),
                move,
            )
        if confirmed:
            return replace(again, anchor=PlanAnchor.GOOD, score=again.score * 3 // 4)
        if not self.lines:
            return _Match()
        return _Match(self._plan(self.lines[0], self.demo, aligned=False), PlanAnchor.MISSED)

    def _plan(self, line: tuple[UciMove, ...], demo: DemoMode, *, aligned: bool) -> Layer3Plan:
        moves = _trim(self.start, line, self.color)
        end = self.start.copy(stack=False)
        for uci in moves:
            end.push(chess.Move.from_uci(uci))
        return Layer3Plan(
            demo=demo,
            side=Side.WHITE if self.color else Side.BLACK,
            start_fen=self.start.fen(),
            assumes_pass=self.demo is DemoMode.NULL_MOVE_THREAT,
            demo_moves_uci=moves,
            plan_aligned=aligned,
            gain_cp=line_gain_cp(self.start, moves, self.color),
            mates=end.is_checkmate(),
        )


def _trim(board: chess.Board, line: Sequence[UciMove], color: chess.Color) -> tuple[UciMove, ...]:
    """시연할 만큼만 자른다. 계획의 주인이 둔 수로 끝나고, 되잡히는 도중에 끊지 않는다."""
    length = 3 if board.turn == color else 4
    steps = line_steps(board, line[: MAX_DEMO_PLIES])
    if length == 3 and len(steps) > 3:
        last, reply = steps[2].move, steps[3].move
        if steps[3].captured is not None and reply.to_square == last.to_square:
            length = 4
    return tuple(line[: min(length, len(line))])


_HUNTS_KING = (
    FactorKind.KING_FILE,
    FactorKind.KING_ATTACK,
    FactorKind.KING_CENTER,
    FactorKind.PAWN_SHIELD,
    FactorKind.CHECKMATE,
    FactorKind.BACK_RANK,
)
# 킹 둘레가 통째로 허술하다는 근거. 킹 옆 칸을 새로 겨누는 것도 타깃을 노리는 것이다
_HUNTS_ZONE = (FactorKind.KING_ATTACK, FactorKind.KING_CENTER, FactorKind.PAWN_SHIELD)
_OPENS_BY_LEAVING = (FactorKind.KING_FILE, FactorKind.PASSED_PAWN)


# 수순과 대조할 때의 점수. 시연하는 앞 4수 안에서 우리 쪽이 타깃을 직접 노려야만 기준을 넘는다
_STRIKES, _AIMS = 80, 60  # 타깃을 잡거나 준비해 둔 수를 둔다 / 새로 겨눈다
_SUPPORT, _MAX_SUPPORT = 15, 30  # 상대가 타깃을 지키는 데 수를 쓰거나, 5~6수째에 노린다
_CONFIRMED = 20  # 위협 수순과 실제 최선 수순이 같은 타깃을 노린다


@dataclass(frozen=True)
class _Contact:
    ply: int
    points: int
    move: UciMove


def _anchor_score(
    board: chess.Board,
    line: Sequence[UciMove],
    color: chess.Color,
    factor: Factor,
    proof: TargetPressure,
) -> tuple[int, UciMove | None]:
    """수순과 근거가 맞물리는 정도(0~100)와, 타깃을 처음 노리는 수. 노리지 않으면 0점이다."""
    shown = len(_trim(board, line, color))
    contacts = list(_contacts(board, line[:MAX_ANCHOR_PLIES], color, factor, proof))
    direct = [c for c in contacts if c.ply < shown and c.points > _SUPPORT]
    if not direct:
        return 0, None
    support = _SUPPORT * (len(contacts) - 1)
    return min(100, max(c.points for c in direct) + min(_MAX_SUPPORT, support)), direct[0].move


def _touches(
    board: chess.Board,
    line: Sequence[UciMove],
    color: chess.Color,
    factor: Factor,
    proof: TargetPressure,
) -> bool:
    return any(c.points > _SUPPORT for c in _contacts(board, line, color, factor, proof))


def _contacts(
    board: chess.Board,
    line: Sequence[UciMove],
    color: chess.Color,
    factor: Factor,
    proof: TargetPressure,
) -> Iterator[_Contact]:
    """수순이 증명된 타깃을 실제로 노리는 순간들. 근거의 기물이 움직였다는 것만으로는 인정하지 않는다.

    1. 타깃을 잡거나, 그 칸에 서거나, 새로 겨눈다(같은 줄에 겹쳐 서는 것 포함). 킹에 대한 근거면
       체크도 여기에 든다.
    2. 타깃을 지키느라 묶인 기물을 잡거나 새로 겨눈다.
    3. 길을 막던 상대 기물을 잡거나 새로 겨눠 쫓거나, 막던 기물이 비킨다. 수순 도중에 타깃 앞을
       막으러 들어온 기물도 막는 기물로 본다.
    4. 한 수 증원이나 수비 제거로 찾아 둔 바로 그 수를 둔다.
    상대가 타깃을 지키거나 피하는 데 쓴 수는 보조 점수만 준다.

    타깃이 없는 근거는 둘뿐이다. 기물 차이는 손해 없이 교환하는지, 통과 폰은 그 폰이 나아가는지 본다.
    """
    if factor.kind is FactorKind.MATERIAL or _is_forced(factor):
        line = _trim(board, line, color)  # 보여 줄 수순 안에서 얻는 이득만 견준다
        steps = line_steps(board, line)
        captures = [
            i for i, s in enumerate(steps) if s.captured is not None and s.before.turn == color
        ]
        wanted = 100 if _is_forced(factor) else 0
        if captures and line_gain_cp(board, line, color) >= wanted:
            yield _Contact(captures[0], _STRIKES, line[captures[0]])
        elif _mates(board, line, color):
            yield _Contact(0, _STRIKES, line[-1])
        return
    goals = {chess.parse_square(s) for s in proof.target_squares}
    goals |= {chess.parse_square(d.square) for d in proof.tied}
    hunts_king = factor.kind in _HUNTS_KING
    if hunts_king and (king := board.king(not color)) is not None:
        goals.add(king)
    walls = set(_at(factor.blockers)) if factor.kind in _OPENS_BY_LEAVING else set()
    if factor.kind is FactorKind.PASSED_PAWN:
        walls |= {chess.parse_square(b.square) for b in proof.blockers}
    goals |= {s for s in walls if board.color_at(s) != color}
    runners = set(_at(factor.pieces)) if factor.kind is FactorKind.PASSED_PAWN else set()
    prepared = {m.move for m in (*proof.reinforcer_moves, *proof.remover_moves)}
    for ply, step in enumerate(line_steps(board, line)):
        move, before = step.move, step.before
        uci = move.uci()
        if move.from_square in walls:
            yield _Contact(ply, _AIMS, uci)  # 막던 기물이 비켰다
        if before.turn != color:
            if hunts_king and before.is_check():
                yield _Contact(ply, _AIMS, uci)  # 이미 킹을 치고 있어서 상대가 피하는 데 한 수를 쓴다
            elif move.from_square in goals or _guards_more(before, move, goals, color):
                yield _Contact(ply, _SUPPORT, uci)
            shields = {s for s in goals if _interposes(before, move, s, color)}
            goals = {move.to_square if s == move.from_square else s for s in goals}
            if shields:
                goals.add(move.to_square)  # 타깃 앞을 막으러 들어온 기물도 이제 치워야 할 벽이다
            continue
        now = goals
        if factor.kind in _HUNTS_ZONE and (king := before.king(not color)) is not None:
            now = goals | set(chess.SquareSet(chess.BB_KING_ATTACKS[king]))
        after = before.copy(stack=False)
        after.push(move)
        if uci in prepared or (move.to_square in now and step.captured is not None):
            yield _Contact(ply, _STRIKES, uci)
        elif move.from_square in runners or move.to_square in now:
            yield _Contact(ply, _AIMS, uci)
        elif any(_newly_hit(before, after, move, goal, color) for goal in now):
            yield _Contact(ply, _AIMS, uci)
        if move.from_square in runners:
            runners = {move.to_square}


def _guards_more(
    before: chess.Board, move: chess.Move, goals: Iterable[chess.Square], color: chess.Color
) -> bool:
    """상대가 타깃의 수비를 늘리려고 둔 수인가."""
    after = before.copy(stack=False)
    after.push(move)
    return any(
        len(attackers_of(after, s, not color)) > len(attackers_of(before, s, not color))
        for s in goals
        if before.color_at(s) == (not color) and before.piece_type_at(s) != chess.KING
    )


def _interposes(
    before: chess.Board, move: chess.Move, goal: chess.Square, color: chess.Color
) -> bool:
    """상대가 color의 룩, 비숍, 퀸과 그 기물이 겨누던 goal 사이로 들어왔는지."""
    return any(
        move.to_square in chess.SquareSet.between(s, goal) for s in attackers_of(before, goal, color)
    )


def _newly_hit(
    before: chess.Board, after: chess.Board, move: chess.Move, goal: chess.Square, color: chess.Color
) -> bool:
    """이 수로 goal에 닿는 화력이 늘었는지. 같은 줄에 겹쳐 서는 것도 화력을 더하는 것이다.

    이미 겨누던 기물이 자리만 옮긴 것은 뺀다.
    """
    known = set(fire_on(before, goal, color))
    if move.from_square in known:
        known.add(move.to_square)
    return not set(fire_on(after, goal, color)) <= known


def _mates(board: chess.Board, line: Sequence[UciMove], color: chess.Color) -> bool:
    end = board.copy(stack=False)
    for uci in line:
        end.push(chess.Move.from_uci(uci))
    return end.is_checkmate() and end.turn != color


def _other(side: Side) -> Side:
    return Side.BLACK if side is Side.WHITE else Side.WHITE
