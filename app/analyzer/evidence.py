"""형세 근거를 3레이어(측정 → 가치 → 결과) 설명에 바로 쓸 수 있는 데이터로 만든다.

- 레이어 1: 판에서 셀 수 있는 수치(metrics)와 LED로 켤 칸 묶음(led_groups)
- 레이어 3: 그 근거와 이어지는 Stockfish 수순(demo_moves_uci)과, 정말 이어지는지 확인한 결과
레이어 2(왜 중요한지)는 국면과 무관해서 app/coach/concept_cards.py에 써 둔다.

근거를 억지로 만들지 않는다. 비슷한 형세면 EQUAL, 형세의 크기를 설명할 만한 정적 근거가
없으면 DYNAMIC_LINE_ONLY로 두고 수순만 넘긴다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import chess

from app.analyzer.activity import activity_of, escape_squares, forward_squares, piece_moves
from app.analyzer.eval_reasons import EvaluationReasoner, EvaluationReasons, PieceWorth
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
)
from app.analyzer.pressure import TargetPressure, king_zone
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
PLAN_TOLERANCE_CP = 50  # 최선과 이만큼까지 차이 나는 수순은 시연에 써도 되는 좋은 계획으로 본다

# 형세를 설명한다고 말하려면 근거가 이만큼은 커야 한다. 크게 기운 국면을 작은 약점 탓으로
# 돌리지 않기 위한 기준이다.
_ENOUGH_CP = {Severity.SLIGHT: 20, Severity.CLEAR: 30, Severity.WINNING: 75}
_WORTH_TELLING = 20  # 크게 기운 국면에서 이보다 작은 근거는 말하지 않는다
_MATE_TIER, _TACTIC_TIER, _MATERIAL_TIER, _KING_TIER = 10_000, 2_000, 1_000, 600
_TOP_POSITIONAL = 500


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
    OPEN_FILE = "open_file"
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


class EvaluationAxis(StrEnum):
    """형세를 판단하는 축. 적힌 순서가 치명적인 순서다."""

    KING_SAFETY = "king_safety"
    MATERIAL = "material"
    PIECE_ACTIVITY = "piece_activity"
    PAWN_STRUCTURE = "pawn_structure"
    SPACE_CENTER = "space_center"
    DEVELOPMENT_INITIATIVE = "development_initiative"  # 앞의 다섯을 돕는 동적인 축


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
    FactorKind.PASSED_PAWN: ConceptId.PASSED_PAWN,
    FactorKind.ISOLATED_PAWN: ConceptId.ISOLATED_PAWN,
    FactorKind.DOUBLED_PAWN: ConceptId.DOUBLED_PAWN,
    FactorKind.BACKWARD_PAWN: ConceptId.BACKWARD_PAWN,
    FactorKind.OUTPOST: ConceptId.OUTPOST,
    FactorKind.BAD_BISHOP: ConceptId.BAD_BISHOP,
    FactorKind.PASSIVE_PIECE: ConceptId.PIECE_ACTIVITY,
    FactorKind.BISHOP_PAIR: ConceptId.BISHOP_PAIR,
    FactorKind.ROOK_FILE: ConceptId.OPEN_FILE,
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
}

_AXIS_OF: dict[EvaluationAxis, tuple[FactorKind, ...]] = {
    EvaluationAxis.KING_SAFETY: (
        FactorKind.KING_FILE,
        FactorKind.KING_ATTACK,
        FactorKind.KING_CENTER,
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
    factor: Factor  # 기물, 막는 기물, 파일 등 문장에 쓰는 세부 내용

    @property
    def is_aimed(self) -> bool:
        """타깃과 그것을 겨누는 기물이 모두 판에서 확인된 근거."""
        proof = self.target_pressure
        return bool(proof.target_squares and proof.attackers)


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
    # 유리한 쪽에서 본 형세 점수 - 기물 차이. 비슷한 형세거나 수순이 승부를 정하면 None
    material_eval_divergence: int | None
    evidence: tuple[EvidenceItem, ...]  # 유리한 쪽의 근거. 중요한 순서다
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

        def items(factors: Iterable[Factor]) -> list[EvidenceItem]:
            found = (_item(board, f, severity, plans[f.favors], beyond) for f in factors)
            return _by_priority(item for item in found if item is not None)

        leader = reasons.leader
        causes = items(reasons.favoring(leader)) if leader is not None else []
        unnamed = [f for f in reasons.favoring(leader) if concept_of(f) is None] if leader else []
        causes = _distinct(causes)
        if beyond:
            causes = _bind_material(causes)
        kind = _kind_of(severity, causes, unnamed)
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
            material_eval_divergence=divergence,
            evidence=tuple(causes[:MAX_EVIDENCE]),
            counters=tuple(counters[:MAX_EVIDENCE]),
            observations=tuple(i for i in seen if (i.concept_id, i.side) not in told),
            line=plans[planner].best,
            other_line=plans[_other(planner)].best,
            worth=reasons.worth,
        )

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
        if not any(start.legal_moves):
            return _Plans(start, color, demo, ())
        found = await self._engine.analyze_position(
            start.fen(), PLAN_CANDIDATES, depth=self._depth
        )
        good = [
            line
            for line in found.lines
            if found.lines[0].score_cp - line.score_cp <= PLAN_TOLERANCE_CP
        ]
        return _Plans(start, color, demo, tuple([await self._extend(start, li) for li in good]))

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


def _distinct(causes: list[EvidenceItem]) -> list[EvidenceItem]:
    """앞선 근거와 같은 기물이 같은 곳을 겨누는 이야기는 뺀다. 물어보면 답하도록 관찰에는 남는다."""
    kept: list[EvidenceItem] = []
    for item in causes:
        if not any(_retells(first, item) for first in kept):
            kept.append(item)
    return kept


def _retells(first: EvidenceItem, later: EvidenceItem) -> bool:
    if ConceptCategory.TACTICAL in (first.category, later.category):
        return False
    told, proof = first.target_pressure, later.target_pressure
    if not told.attackers or [a.square for a in proof.attackers] != [told.attackers[0].square]:
        return False
    return bool(set(told.target_squares) & {*proof.target_squares, *(b.square for b in proof.blockers)})


def _bind_material(causes: list[EvidenceItem]) -> list[EvidenceItem]:
    """기물 차이를 혼자 앞세우지 않고, 가장 큰 타깃 근거 바로 뒤에 붙인다."""
    material = [i for i in causes if i.concept_id is ConceptId.MATERIAL]
    aimed = [
        i
        for i in causes
        if i.is_aimed and i.category is ConceptCategory.POSITIONAL and i not in material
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
    return next((_item(board, f, Severity.EQUAL, None, False) for f in found), None)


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
    return _item(board, factor, Severity.EQUAL, None, False)


def _kind_of(
    severity: Severity, causes: Sequence[EvidenceItem], unnamed: Sequence[Factor]
) -> DiagnosisKind:
    if severity is Severity.EQUAL:
        return DiagnosisKind.EQUAL
    # 이름 붙일 수 없는 수순으로 기물을 얻는 국면이면, 그 이득에 견줄 만한 근거만 까닭이 된다.
    enough = max(_ENOUGH_CP[severity], *(f.size_cp // 3 for f in unnamed), 0)
    if any(item.factor.size_cp >= enough for item in causes):
        return DiagnosisKind.EVIDENCE
    return DiagnosisKind.DYNAMIC_LINE_ONLY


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
_KING_KINDS = (FactorKind.KING_FILE, FactorKind.KING_ATTACK)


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
) -> EvidenceItem | None:
    concept = concept_of(factor)
    if concept is None:
        return None
    tactical = concept in TACTICAL_CONCEPTS
    proof = prove(board, factor)
    return EvidenceItem(
        concept_id=concept,
        category=ConceptCategory.TACTICAL if tactical else ConceptCategory.POSITIONAL,
        axis=AXIS_OF[factor.kind],
        priority_score=_priority(factor, severity, proof, beyond_material),
        side=factor.side,
        favors=factor.favors,
        target_pressure=proof,
        layer1_evidence=measure(board, factor, proof),
        layer3_plan=plans.matching(factor) if plans is not None else None,
        factor=factor,
    )


def _priority(
    factor: Factor, severity: Severity, proof: TargetPressure, beyond_material: bool
) -> int:
    """메이트 > 기물을 얻는 전술 > 이미 벌어진 기물 차이 > 킹 존에 겹친 화력 > 나머지 순서다.

    나머지는 크기에 축의 치명도를 더해 견준다. 겨누는 타깃이 없는 모양만의 근거는 반으로 줄인다.
    크게 기운 까닭이 이미 기물 차이에 있으면 겹폰 같은 작은 약점은 10분의 1로 줄인다.
    """
    size = factor.size_cp
    if factor.kind in (FactorKind.CHECKMATE, FactorKind.BACK_RANK) and size >= _MATE_TIER:
        return 2 * _MATE_TIER - factor.amount
    if _is_forced(factor):
        return _TACTIC_TIER + size
    if factor.kind is FactorKind.MATERIAL and size >= 100:
        return _MATERIAL_TIER + size
    aimed = bool(proof.target_squares and proof.attackers)
    if factor.kind is FactorKind.KING_ATTACK:
        # 엔진이 퀸을 빼 보고 잰 위험이 기물 하나만큼 크면 기물 차이와 나란히 견준다.
        grave = factor.engine_cp is not None and factor.engine_cp >= 100
        return (_MATERIAL_TIER if grave else _KING_TIER) + min(size, _TOP_POSITIONAL)
    score = min(size, _TOP_POSITIONAL)
    small = severity is Severity.WINNING and factor.kind not in _KING_KINDS and size < 75
    if small and not (beyond_material and aimed):
        return score // 10
    return score + _AXIS_EDGE[AXIS_OF[factor.kind]] if aimed else score // 2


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
            metrics |= {"pawns_on_file": 0, "blockers": len(factor.blockers)}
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
    """square의 기물을 노리는 상대 기물과 지키는 자기편 기물의 수."""
    color = board.color_at(square)
    assert color is not None
    return {
        f"{name}_attackers": len(board.attackers(not color, square)),
        f"{name}_defenders": len(board.attackers(color, square)),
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
class _Plans:
    start: chess.Board
    color: chess.Color
    demo: DemoMode
    lines: tuple[tuple[UciMove, ...], ...]

    @property
    def best(self) -> Layer3Plan | None:
        """국면 전체의 계획. 특정 근거에 묶이지 않으므로 그 자체가 답이다."""
        return self._plan(self.lines[0], self.demo, aligned=True) if self.lines else None

    def matching(self, factor: Factor) -> Layer3Plan | None:
        """좋은 수순 가운데 근거를 실제로 건드리는 첫 수순. 없으면 최선을 쓰고 표시한다."""
        for line in self.lines:
            demo = _trim(self.start, line, self.color)
            if _touches(self.start, demo, self.color, factor):
                mode = self.demo
                if factor.kind is FactorKind.KING_FILE and factor.blockers:
                    mode = DemoMode.BLOCKER_REMOVAL
                return self._plan(line, mode, aligned=True)
        return self._plan(self.lines[0], self.demo, aligned=False) if self.lines else None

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


def _touches(
    board: chess.Board, line: Sequence[UciMove], color: chess.Color, factor: Factor
) -> bool:
    """수순이 근거의 기물, 칸, 파일을 실제로 이용하거나 공격하는지."""
    actors = set(_at(factor.pieces if factor.good else factor.others))
    targets = set(_at(factor.others if factor.good else factor.pieces)) | set(_at(factor.blockers))
    area: set[chess.Square] = set()
    if factor.kind is FactorKind.WEAK_SQUARE and factor.key_square is not None:
        area = {chess.parse_square(factor.key_square)}
    king_hunt = factor.kind in (
        FactorKind.KING_FILE,
        FactorKind.KING_ATTACK,
        FactorKind.KING_CENTER,
        FactorKind.CHECKMATE,
        FactorKind.BACK_RANK,
    )
    if king_hunt and (king := board.king(not color)) is not None:
        targets |= set(chess.SquareSet(chess.BB_KING_ATTACKS[king]))
    if factor.file is not None and factor.kind in (FactorKind.KING_FILE, FactorKind.ROOK_FILE):
        area = set(chess.SquareSet(chess.BB_FILES[chess.FILE_NAMES.index(factor.file)]))
    if factor.kind in (FactorKind.ISOLATED_PAWN, FactorKind.BACKWARD_PAWN, FactorKind.DOUBLED_PAWN):
        step = 8 if color == chess.BLACK else -8  # 약한 폰의 앞 칸을 막는 것도 압박이다
        area = {s + step for s in targets if 0 <= s + step < 64}
    if factor.kind is FactorKind.CENTER_SPACE:
        area = set(WIDE_CENTER)
    if factor.kind is FactorKind.DEVELOPMENT:
        area = {chess.D4, chess.E4, chess.D5, chess.E5}  # 중앙을 열어 늦은 전개를 이용한다
    for step_ in line_steps(board, line):
        move, before = step_.move, step_.before
        if before.turn != color:
            if move.from_square in _at(factor.blockers):
                return True  # 막던 기물이 비켰다
            targets = {move.to_square if t == move.from_square else t for t in targets}
            continue
        if move.from_square in actors or move.to_square in targets | area:
            return True
        after = before.copy(stack=False)
        after.push(move)
        fresh = after.attacks(move.to_square) - before.attacks(move.from_square)
        if set(fresh) & targets or (king_hunt and after.is_check()):
            return True
        if factor.kind is FactorKind.MATERIAL and step_.captured is not None:
            return True  # 앞선 쪽은 교환할수록 유리하다
        if factor.kind in _TACTIC_KINDS and step_.captured is not None:
            if step_.captured.kind is not PieceKind.PAWN:
                return True
    return False


def _other(side: Side) -> Side:
    return Side.BLACK if side is Side.WHITE else Side.WHITE
