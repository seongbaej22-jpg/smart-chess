"""권하는 수의 목적, 막는 계획, 다른 수의 손해를 문장으로 옮긴다.

근거는 app/analyzer/move_advice.py가 확인한 것만 말한다. 목적은 수가 하는 일일 뿐이므로 '~하는 수예요'라고만
말하고, 그래서 더 좋다고는 하지 않는다. 비슷하게 좋은 수가 더 있으면 꼭 이 수는 아니라고 밝힌다.
"""

from __future__ import annotations

from collections.abc import Sequence

import chess

from app.analyzer.evidence import ConceptId
from app.analyzer.move_advice import (
    MoveAdvice,
    MovePurpose,
    PurposeKind,
    Stopped,
    StoppedPlan,
    move_purposes,
)
from app.analyzer.move_reasons import MoveReasons, track
from app.coach.concept_cards import card_of
from app.coach.korean import KIND_KO, SIDE_KO, fit, josa
from app.coach.move_why import (
    ONLY_GOOD_LINE,
    ONLY_LEGAL_LINE,
    UNCLEAR_LINE,
    comparison_beat,
    if_played,
    is_only_good,
    reason_beats,
)
from app.coach.moves import as_noun, leds, view_move
from app.core.schemas import Beat, HighlightTone, PieceKind, UciMove

SIMILAR_LINE = "비슷하게 좋은 수가 더 있어서 꼭 이 수는 아니에요."
MUST_LINE = "네, 다른 수를 두면 형세가 뚜렷이 나빠져요."
SLIGHT_LINE = "꼭은 아니지만 이 수가 조금 더 좋아요."
BETTER_LINE = "아니요, 이 수보다 조금 더 좋은 수가 있어요."
NO_REASON_LINE = "이 수만의 뚜렷한 까닭은 찾지 못했어요."
NO_OTHER_LINE = "다른 수로는 그 계획을 막기 어려워요."

_WINS_CP = 200  # 조용한 수로 시작하는 계획은, 이만큼은 벌어야 그 수 덕분이라고 말한다
_MANY = 5  # 비슷한 수가 이보다 많으면 세지 않는다. 후보를 몇 개까지만 보았기 때문이기도 하다

# 목적이 왜 중요한지 되물으면 꺼낼 개념 카드
_CONCEPTS = {
    PurposeKind.CASTLE: ConceptId.UNCASTLED_KING,
    PurposeKind.SAVE: ConceptId.HANGING_PIECE,
    PurposeKind.DEVELOP: ConceptId.DEVELOPMENT,
    PurposeKind.CENTER_PAWN: ConceptId.CENTRAL_SPACE,
    PurposeKind.SEVENTH: ConceptId.SEVENTH_RANK,
    PurposeKind.OPEN_FILE: ConceptId.ROOK_OPEN_FILE,
    PurposeKind.PASSED_PAWN: ConceptId.PASSED_PAWN,
}


def suggestion_beats(
    advice: MoveAdvice | None, why: MoveReasons | None, shown: Sequence[UciMove]
) -> list[Beat]:
    """추천에 붙이는 근거 하나. 나머지는 '왜?'라고 물으면 말한다."""
    if advice is None:
        return reason_beats(why, shown)
    why = _in_favour(advice, why)
    beats = _main_reason(advice, shown) or _idea(advice, shown, why)
    return beats + _openness(advice)


def why_this_beats(
    advice: MoveAdvice, why: MoveReasons | None, shown: Sequence[UciMove], *, won: bool = False
) -> list[Beat]:
    """'왜?'의 답. 까닭을 먼저, 없으면 목적을 말한다. won이면 기물을 얻는다는 말은 이미 했다."""
    why = _in_favour(advice, why)
    blocks = [_main_reason(advice, shown, full=True)]
    contrast = reason_beats(why, shown, 2, skip_material=won)
    if advice.similar or not (advice.explains or contrast):
        # 상대의 계획을 막는다고 이미 말했으면, 기물을 구한다는 말은 되풀이다
        saving = bool(advice.purposes) and advice.purposes[0].kind is PurposeKind.SAVE
        idea = [] if blocks[0] and saving else _idea(advice, shown, None)
        blocks.append(idea + _worth(advice) if idea else idea)
    if why is not None and contrast:
        blocks.append([comparison_beat(why, shown), *contrast])
    told = [block for block in blocks if block][:2]
    beats = [beat for block in told for beat in block]
    if beats or won:
        return beats + _openness(advice)
    if openness := _openness(advice):
        return [Beat(speak=NO_REASON_LINE), *openness] if advice.similar else openness
    return [Beat(speak=ONLY_GOOD_LINE if why is not None and is_only_good(why) else UNCLEAR_LINE)]


def must_beats(
    advice: MoveAdvice, why: MoveReasons | None, shown: Sequence[UciMove]
) -> list[Beat]:
    """'꼭 이 수여야 해?'의 답. 아니면 다른 수를 하나 알려 주고, 맞으면 그 까닭을 말한다."""
    board = chess.Board(advice.fen)
    if board.legal_moves.count() == 1:
        return [Beat(speak=ONLY_LEGAL_LINE)]
    if advice.similar:
        count = len(advice.similar)
        many = "많이" if count > _MANY else f"{count}개"
        other = next((u for u in advice.similar if move_purposes(board, u)), advice.similar[0])
        view = view_move(board, other)
        places = track(advice.fen, shown)
        beats = [
            Beat(speak=fit(f"아니요, 비슷하게 좋은 수가 {many} 더 있어요.")),
            Beat(
                speak=fit(f"예를 들어 {as_noun(view)}도 좋아요.", f"{as_noun(view)}도 좋아요."),
                highlight=leds(
                    [s for s in (places.get(view.src), view.dst) if s], HighlightTone.INFO
                ),
            ),
        ]
        purposes = move_purposes(board, other)
        return beats + ([Beat(speak=purpose_line(purposes[0], other))] if purposes else [])
    if advice.lead < 0:
        return [Beat(speak=BETTER_LINE)]
    beats = [Beat(speak=MUST_LINE if advice.only_good else SLIGHT_LINE)]
    reasons = _main_reason(advice, shown, full=True)
    return beats + (reasons or reason_beats(_in_favour(advice, why), shown))


def concept_of_purpose(advice: MoveAdvice | None) -> ConceptId | None:
    """목적만 말한 수를 두고 한 번 더 '왜?'라고 물으면 설명할 개념."""
    if advice is None or advice.explains or not advice.purposes:
        return None
    return _CONCEPTS.get(advice.purposes[0].kind)


def purpose_line(purpose: MovePurpose, move: UciMove) -> str:
    kind, file = KIND_KO[purpose.piece.kind], purpose.to[0]
    match purpose.kind:
        case PurposeKind.CASTLE:
            return "킹을 안쪽으로 숨기고 룩을 꺼내는 수예요."
        case PurposeKind.SAVE if purpose.piece.square == move[:2]:
            return f"잡힐 뻔한 {josa(kind, '을/를')} 피하게 하는 수예요."
        case PurposeKind.SAVE:
            return f"잡힐 뻔한 {purpose.piece.square} {josa(kind, '을/를')} 구하는 수예요."
        case PurposeKind.DEVELOP:
            return f"아직 안 쓴 {josa(kind, '을/를')} 꺼내는 수예요."
        case PurposeKind.CENTER_PAWN:
            return "폰으로 가운데 자리를 다투는 수예요."
        case PurposeKind.SEVENTH:
            return "룩을 상대 진영 깊숙이 넣는 수예요."
        case PurposeKind.OPEN_FILE:
            return f"룩을 같은 편 폰이 없는 {file}파일에 세우는 수예요."
        case PurposeKind.PASSED_PAWN:
            return "막을 상대 폰이 없는 폰을 앞으로 미는 수예요."
        case PurposeKind.KING_ACTIVE:
            return "기물이 적어져서 킹을 가운데로 보내는 수예요."
        case PurposeKind.PAWN_BREAK:
            return "폰을 부딪쳐 상대 폰 대열을 흔드는 수예요."


# --- 내부 ------------------------------------------------------------------------


def _in_favour(advice: MoveAdvice, why: MoveReasons | None) -> MoveReasons | None:
    """비슷하게 좋은 수를 두고 '무엇이 못한가'를 까닭처럼 말하지 않는다."""
    return None if why is not None and why.gap_cp < 0 and advice.similar else why


def _main_reason(
    advice: MoveAdvice, shown: Sequence[UciMove], *, full: bool = False
) -> list[Beat]:
    """이 수가 좋은 까닭으로 말해도 되는 것: 상대의 계획을 막거나, 다른 수가 손해를 보거나."""
    plan = advice.stops
    if plan is not None and plan.decisive:
        beats = _stop_beats(advice, plan, shown, full=full)
        if full and advice.only_good:
            beats.append(Beat(speak=NO_OTHER_LINE))
        return beats
    return _refuted_beats(advice, shown) if advice.refuted else []


def _idea(
    advice: MoveAdvice, shown: Sequence[UciMove], why: MoveReasons | None
) -> list[Beat]:
    """까닭이 뚜렷하지 않은 수의 아이디어. 비슷한 수가 많으면 목적이, 아니면 견준 까닭이 먼저다."""
    purpose = []
    if advice.purposes:
        first = advice.purposes[0]
        lit = leds([shown_at(advice, shown, first.piece.square), first.to], HighlightTone.GOOD)
        purpose = [Beat(speak=purpose_line(first, advice.move), highlight=lit)]
    contrast = reason_beats(why, shown)
    plan = advice.stops  # 다른 수로도 막을 수 있는 급한 일. 꼭 필요한 수였다면 앞에서 이미 말했다
    urgent = [] if plan is None or plan.decisive else _stop_beats(advice, plan, shown)
    if advice.similar:
        return urgent or purpose or contrast
    return contrast or urgent or purpose


def _worth(advice: MoveAdvice) -> list[Beat]:
    """목적이 왜 값진지 한 문장. 더 깊은 설명은 한 번 더 '왜?'라고 물으면 개념 카드로 한다."""
    concept = concept_of_purpose(advice)
    if concept is None or advice.stops is not None or concept is ConceptId.HANGING_PIECE:
        return []
    board = chess.Board(advice.fen)
    if concept is ConceptId.ROOK_OPEN_FILE:
        if board.pawns & chess.BB_FILES[ord(advice.purposes[0].to[0]) - ord("a")]:
            return []  # 상대 폰이 막고 있어 상대 진영까지 닿지 않는다
    if concept is ConceptId.UNCASTLED_KING and not board.pieces(chess.QUEEN, not board.turn):
        return []  # 상대 퀸이 없으면 가운데의 킹이 그만큼 위험하지 않다
    return [Beat(speak=card_of(concept).layer2_value.mechanism)]


def _openness(advice: MoveAdvice) -> list[Beat]:
    if chess.Board(advice.fen).legal_moves.count() == 1:
        return [Beat(speak=ONLY_LEGAL_LINE)]
    return [Beat(speak=SIMILAR_LINE)] if advice.similar else []


def shown_at(advice: MoveAdvice, shown: Sequence[UciMove], square: str) -> str:
    """advice.fen에서 square에 있던 기물이 지금 선 칸."""
    return track(advice.fen, shown).get(square, square)


def _stop_beats(
    advice: MoveAdvice, plan: StoppedPlan, shown: Sequence[UciMove], *, full: bool = False
) -> list[Beat]:
    """상대가 하려던 일, 그리고 이 수가 그것을 어떻게 막는지."""
    beats = [
        Beat(
            speak=_plan_line(plan),
            highlight=leds((plan.piece.square, plan.move[2:4]), HighlightTone.BAD),
        )
    ]
    quiet = plan.takes is None and plan.gain_cp < _WINS_CP and plan.mate_in is None
    if full and quiet and plan.purpose is not None:
        beats.append(Beat(speak=purpose_line(plan.purpose, plan.move)))
    kind = KIND_KO[plan.piece.kind]
    prey = KIND_KO[plan.takes.kind] if plan.takes is not None else "기물"
    answer = {
        Stopped.EVADED: f"노려지던 {josa(prey, '이/가')} 먼저 자리를 옮기는 수예요.",
        Stopped.CAPTURED: f"그래서 그 {josa(kind, '을/를')} 먼저 잡는 수예요.",
        Stopped.CHECKED: "먼저 체크를 걸어서 그럴 틈을 주지 않아요.",
        Stopped.BLOCKED: "이 수를 두면 상대가 그 수를 둘 수 없어요.",
        Stopped.HARMLESS: "이 수를 두면 그 수가 더는 통하지 않아요.",
    }[plan.how]
    here = shown_at(advice, shown, advice.move[:2])
    beats.append(
        Beat(speak=answer, highlight=leds((here, advice.move[2:4]), HighlightTone.GOOD))
    )
    return beats


def _plan_line(plan: StoppedPlan) -> str:
    side, kind, goal = SIDE_KO[plan.piece.side], KIND_KO[plan.piece.kind], plan.move[2:4]
    who = josa(f"{side} {kind}", "이/가")
    if plan.mate_in is not None:
        return f"가만히 있으면 {josa(side, '이/가')} {plan.mate_in}수 안에 체크메이트해요."
    if plan.takes is not None:
        prey = josa(f"{goal} {KIND_KO[plan.takes.kind]}", "을/를")
        return f"가만히 있으면 {who} {prey} 잡으려고 해요."
    if plan.piece.kind is PieceKind.KING and abs(ord(plan.move[0]) - ord(goal[0])) == 2:
        return f"가만히 있으면 {josa(side, '이/가')} 먼저 캐슬링하려고 해요."
    there = josa(goal, "으로/로")
    if plan.gain_cp >= _WINS_CP:
        pawns = round(plan.gain_cp / 100)
        return fit(
            f"가만히 있으면 {who} {there} 가서 폰 {pawns}개만큼 벌어요.",
            f"가만히 있으면 {who} {there} 가서 이득을 봐요.",
        )
    return f"가만히 있으면 {who} {there} 가려고 해요."


def _refuted_beats(advice: MoveAdvice, shown: Sequence[UciMove]) -> list[Beat]:
    """다른 수가 대부분 손해라는 것과, 그 예 하나."""
    if advice.rivals == 1:
        scope = "눈에 띄는 다른 수는 손해를 봐요."
    elif len(advice.refuted) == advice.rivals:
        scope = "눈에 띄는 다른 수는 모두 손해를 봐요."
    else:
        scope = "눈에 띄는 다른 수는 대부분 손해를 봐요."
    worst = advice.refuted[0]
    view = view_move(chess.Board(advice.fen), worst.move)
    origin = track(advice.fen, shown).get(view.src)
    lit = leds([s for s in (origin, view.dst) if s], HighlightTone.BAD)
    if worst.mated:
        example = f"{if_played(view)} 체크메이트까지 몰려요."
    else:
        example = f"{if_played(view)} 폰 {round(worst.loss_cp / 100)}개만큼 잃어요."
    return [Beat(speak=scope), Beat(speak=fit(f"예를 들어 {example}", example), highlight=lit)]
