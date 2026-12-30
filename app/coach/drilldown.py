"""형세 질문이 가리키는 근거를 정한다.

말로 콕 집은 개념이나 기물이 있으면 그것을, 없으면 직전에 설명하던 근거를, 그것도 없으면 가장 큰
근거를 고른다.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from app.analyzer.activity import activity_of
from app.analyzer.evidence import (
    ConceptId,
    DiagnosisKind,
    EvidenceItem,
    Layer3Plan,
    PositionDiagnosis,
    concept_of,
    piece_evidence,
    static_evidence,
)
from app.analyzer.position_factors import FactorKind
from app.coach.korean import other
from app.coach.schemas import Actor, ExplanationContext, Layer, RouterDecision
from app.core.schemas import Side

_FILES = (ConceptId.OPEN_FILE, ConceptId.BLOCKED_OPEN_FILE)


@dataclass(frozen=True)
class Subject:
    """한 번의 답에서 다룰 내용."""

    layer: Layer
    concept: ConceptId | None = None
    evidence: EvidenceItem | None = None
    plan: Layer3Plan | None = None
    told: int = 0


def choose_subject(
    found: PositionDiagnosis,
    context: ExplanationContext | None,
    decision: RouterDecision,
    user_side: Side,
) -> Subject:
    layer = decision.layer if decision.layer is not None else Layer.DIAGNOSIS
    dynamic = found.kind is DiagnosisKind.DYNAMIC_LINE_ONLY
    if layer is Layer.DIAGNOSIS:
        return _diagnosis(found, context, decision)
    if decision.piece is not None:
        item = _about_piece(found, decision, user_side)
        about = item.concept_id if item is not None else ConceptId.PIECE_ACTIVITY
        return Subject(layer, about, item, told=_told(context))
    side = _side_of(decision.actor, user_side)
    concept, item = _named(found, context, decision)
    if layer is Layer.CONSEQUENCE:
        return _consequence(found, concept, item, side, _told(context))
    if concept is None and dynamic:
        # 셀 수 있는 약점이 없으므로 지어내지 않고 바로 수순을 보여 준다.
        return Subject(Layer.CONSEQUENCE, plan=found.line)
    return Subject(layer, concept, item, told=_told(context))


def _told(context: ExplanationContext | None) -> int:
    return context.told if context is not None else 0


def _diagnosis(
    found: PositionDiagnosis, context: ExplanationContext | None, decision: RouterDecision
) -> Subject:
    if found.kind is DiagnosisKind.DYNAMIC_LINE_ONLY and not decision.more:
        return Subject(Layer.DIAGNOSIS, plan=found.line)
    told = _told(context) if decision.more else 0
    if decision.more and context is not None and context.active_evidence is not None:
        told = max(told, 1)
    item = found.evidence[told] if told < len(found.evidence) else None
    if item is None and context is not None and decision.more:
        item = context.active_evidence  # 더 말할 근거가 없으면 하던 이야기를 이어 간다
    return Subject(
        Layer.DIAGNOSIS, item.concept_id if item is not None else None, item, told=told
    )


def _named(
    found: PositionDiagnosis, context: ExplanationContext | None, decision: RouterDecision
) -> tuple[ConceptId | None, EvidenceItem | None]:
    concept = decision.concept_id
    if context is not None and concept in (None, context.active_concept_id):
        if context.active_concept_id is not None:
            # 엔진 없이 만든 근거에는 수순이 없다. 진단에 같은 근거가 있으면 그쪽을 쓴다.
            item = context.active_evidence
            same = [i for i in _all(found) if item is not None and _same(i, item)]
            return context.active_concept_id, same[0] if same else item
    if concept is None:
        top = found.evidence[0] if found.evidence else None
        return (top.concept_id if top is not None else None), top
    board = chess.Board(found.fen)
    if concept in _FILES:
        # 막혔는지는 사용자의 말이 아니라 판을 보고 정한다. 킹을 노리는 파일이 먼저다.
        files = [i for i in _all(found) if i.concept_id in _FILES]
        files += [i for c in _FILES if (i := static_evidence(board, c)) is not None]
        files.sort(
            key=lambda i: (i.factor.kind is not FactorKind.KING_FILE, i.concept_id is not concept)
        )
        return (files[0].concept_id, files[0]) if files else (concept, None)
    # 형세의 근거로 꼽히지 않았어도 판에 그 모습이 있으면 그것으로 설명한다.
    return concept, found.find(concept) or static_evidence(board, concept)


def _all(found: PositionDiagnosis) -> tuple[EvidenceItem, ...]:
    return (*found.evidence, *found.counters, *found.observations)


def _same(first: EvidenceItem, second: EvidenceItem) -> bool:
    return (first.concept_id, first.factor.pieces, first.side) == (
        second.concept_id,
        second.factor.pieces,
        second.side,
    )


def _about_piece(
    found: PositionDiagnosis, decision: RouterDecision, user_side: Side
) -> EvidenceItem | None:
    """콕 집은 기물의 근거. 형세의 근거에 없으면 그 기물의 활동성을 재서 답한다."""
    board = chess.Board(found.fen)
    side = _side_of(decision.actor, user_side)
    squares = [
        square
        for square, piece in board.piece_map().items()
        if chess.piece_name(piece.piece_type) == decision.piece
        and (side is None or (piece.color == chess.WHITE) == (side is Side.WHITE))
        and decision.square in (None, chess.square_name(square))
    ]
    names = {chess.square_name(s) for s in squares}
    for item in _all(found):
        if item.factor.pieces and item.factor.pieces[0].square in names:
            if item.concept_id is not ConceptId.MATERIAL:
                return item
        if concept_of(item.factor) is ConceptId.PIN and item.factor.others[0].square in names:
            return item
    if not squares:
        return None
    worth = {w.piece.square: w.delta_cp for w in found.worth}
    square = min(squares, key=lambda s: _work(board, s))
    delta = worth.get(chess.square_name(square))
    return piece_evidence(board, square, delta > 0 if delta is not None else None)


def _work(board: chess.Board, square: chess.Square) -> float:
    if board.piece_type_at(square) in (chess.PAWN, chess.KING):
        return 0.0
    return activity_of(board, square).excess


def _consequence(
    found: PositionDiagnosis,
    concept: ConceptId | None,
    item: EvidenceItem | None,
    side: Side | None,
    told: int,
) -> Subject:
    if side is not None and item is not None and item.favors is not side:
        item = next((i for i in found.counters if i.favors is side), None)
        concept = item.concept_id if item is not None else None
    plan = item.layer3_plan if item is not None else None
    if plan is None:
        wanted = item.favors if item is not None else side
        lines = [line for line in (found.line, found.other_line) if line is not None]
        plan = next((li for li in lines if wanted in (None, li.side)), None)
    return Subject(Layer.CONSEQUENCE, concept, item, plan, told)


def _side_of(actor: Actor | None, user_side: Side) -> Side | None:
    if actor is None:
        return None
    return user_side if actor is Actor.ME else other(user_side)
