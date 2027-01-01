"""팩트를 한국어 Beat로 옮기는 결정론적 해설 규칙.

LLM이 있어도 기물 이동과 LED는 항상 여기서 정한다. LLM은 문장만 다듬는다.
모든 문장은 한 Beat에 한 문장, 15~35자다.
"""

from __future__ import annotations

import chess

from app.analyzer.position_factors import Factor, FactorKind, position_factors
from app.analyzer.pressure import TargetPressure
from app.coach.korean import KIND_KO, SIDE_KO, fit, josa, other
from app.analyzer.proof import prove
from app.coach.layers import explain_layer, standing_line
from app.coach.pressure_lines import headline
from app.coach.moves import MoveView, as_event, as_noun, leds, move_beat, tactic_at, view_move
from app.coach.schemas import BeatRequest, CoachTool, HandPlacement
from app.core.schemas import (
    AnalysisFactBundle,
    Beat,
    GameEnd,
    HighlightTone,
    IllegalMoveFact,
    IllegalReason,
    MoveGrade,
    PieceRef,
    Side,
    TacticalTag,
    UndoAction,
)

BAD_GRADES = (MoveGrade.INACCURACY, MoveGrade.MISTAKE, MoveGrade.BLUNDER)
MAX_DEMO_PLIES = 3

_LASTING_WEAKNESSES = (
    FactorKind.KING_FILE,
    FactorKind.KING_ATTACK,
    FactorKind.KING_CENTER,
    FactorKind.PAWN_SHIELD,
    FactorKind.ISOLATED_PAWN,
    FactorKind.DOUBLED_PAWN,
    FactorKind.BACKWARD_PAWN,
)
ROLLBACK_LINE = "원래 국면으로 기물을 되돌려 놓을게요."


def narrate(request: BeatRequest) -> tuple[Beat, ...]:
    facts = request.facts
    if isinstance(facts, IllegalMoveFact):
        return _illegal(facts, request.placement)
    match request.tool:
        case CoachTool.COMMIT_MOVE | CoachTool.BARE_MOVE:
            return _move_request(request)
        case CoachTool.OUT_OF_SCOPE:
            return (Beat(speak="저는 체스에 대한 질문만 답할 수 있어요."),)
        case CoachTool.EXPLAIN_LAYER:
            return explain_layer(request)
        case CoachTool.EXPLAIN_POSITION if request.diagnosis is not None:
            return explain_layer(request)
        case _ if facts is None:
            return _without_analysis(request)
        case CoachTool.SUGGEST_BEST:
            return _suggestion(facts, request.demonstrate)
        case CoachTool.CONTINUE_LINE:
            return _continuation(facts)
        case _:
            return _what_if(facts, request)


# --- 도구별 해설 ----------------------------------------------------------------


def _move_request(request: BeatRequest) -> tuple[Beat, ...]:
    if request.fen is None:
        raise ValueError("착수 해설에는 국면이 필요합니다")
    if request.move is None and not request.candidates:
        return (Beat(speak="그 수를 둘 수 있는 기물을 찾지 못했어요."),)
    if request.move is None:
        return (
            Beat(
                speak="어느 기물인지 출발 칸도 함께 말해 주세요.",
                highlight=leds([uci[:2] for uci in request.candidates], HighlightTone.INFO),
            ),
        )
    view = view_move(chess.Board(request.fen), request.move)
    if request.tool is CoachTool.BARE_MOVE:
        text = fit(
            f"{josa(as_noun(view), '이/가')} 맞으면 확정이라고 해 주세요.",
            f"{josa(view.dst, '으로/로')} 두는 게 맞으면 확정이라고 해 주세요.",
        )
        return (Beat(speak=text, highlight=leds(view.squares, HighlightTone.INFO)),)
    if view.castling:
        text = f"{josa(SIDE_KO[view.side], '이/가')} {josa(view.castling, '으로/로')} 캐슬링할게요."
    elif view.promotion:
        text = f"{josa(view.who, '을/를')} {josa(KIND_KO[view.promotion], '으로/로')} 승격시킬게요."
    elif view.captured:
        victim = f"{view.captured_square} {KIND_KO[view.captured]}"
        text = f"{josa(view.who, '으로/로')} {josa(victim, '을/를')} 잡을게요."
    else:
        piece = f"{view.src} {KIND_KO[view.kind]}"
        text = f"{josa(piece, '을/를')} {josa(view.dst, '으로/로')} 옮길게요."
    return (move_beat(view, fit(text, f"좋아요, {text}"), HighlightTone.INFO),)


def _without_analysis(request: BeatRequest) -> tuple[Beat, ...]:
    board = chess.Board(request.fen) if request.fen is not None else None
    if board is not None and board.is_checkmate():
        return (Beat(speak="체크메이트로 이미 끝난 국면이에요."),)
    if board is not None and board.is_stalemate():
        return (Beat(speak="스테일메이트로 비긴 국면이에요."),)
    if board is not None and board.is_game_over():
        return (Beat(speak="더 둘 필요 없이 이미 끝난 국면이에요."),)
    return (Beat(speak="어떤 수인지 좌표로 다시 말해 주세요."),)


def _what_if(facts: AnalysisFactBundle, request: BeatRequest) -> tuple[Beat, ...]:
    demonstrate = request.demonstrate
    view = view_move(chess.Board(facts.fen_before), facts.move)
    bad = facts.grade in BAD_GRADES
    beats: list[Beat] = []
    if request.assumed_pass:
        turn, mover = SIDE_KO[other(facts.side)], SIDE_KO[facts.side]
        beats.append(Beat(speak=f"지금은 {turn} 차례지만 {mover}이 먼저 둔다고 볼게요."))
    if request.tool is CoachTool.EXPLAIN_MISTAKE:
        noun = josa(as_noun(view, past=True), "을/를")
        opening = fit(f"방금 {noun} 살펴볼게요.", f"방금 {noun} 볼게요.")
    else:
        noun = josa(as_noun(view, past=request.placement is HandPlacement.ON_BOARD), "을/를")
        opening = fit(f"{noun} 볼게요.", f"{noun} 함께 볼게요.")
    beats.append(
        move_beat(
            view,
            opening,
            HighlightTone.INFO,
            demonstrate=demonstrate and request.placement is HandPlacement.NOT_MOVED,
        )
    )
    beats.append(
        Beat(
            speak=_verdict(facts),
            highlight=leds((view.dst,), HighlightTone.BAD if bad else HighlightTone.GOOD),
        )
    )
    beats += _demonstration(facts, view.after, demonstrate)
    if bad:
        beats.append(_consequence(facts))
        beats.append(_alternative(facts))
    return tuple(beats)


def _verdict(facts: AnalysisFactBundle) -> str:
    if facts.game_end is GameEnd.CHECKMATE:
        return "이 수로 바로 체크메이트가 돼요."
    if facts.game_end is GameEnd.STALEMATE:
        return "이 수를 두면 스테일메이트로 비겨요."
    if facts.game_end is not None:
        return "이 수를 두면 기물이 부족해 비겨요."
    return {
        MoveGrade.BEST: "엔진이 가장 좋다고 보는 수예요.",
        MoveGrade.GOOD: "크게 손해 보지 않는 무난한 수예요.",
        MoveGrade.INACCURACY: "조금 아쉬운 부정확한 수예요.",
        MoveGrade.MISTAKE: "형세를 눈에 띄게 내주는 실수예요.",
        MoveGrade.BLUNDER: "형세를 크게 무너뜨리는 블런더예요.",
    }[facts.grade]


def _demonstration(
    facts: AnalysisFactBundle, after: chess.Board, demonstrate: bool
) -> list[Beat]:
    """상대의 응수를 판에서 보여 준다. 나쁜 수면 손해가 드러나는 지점까지 둔다."""
    beats: list[Beat] = []
    board = after
    for index, uci in enumerate(facts.refutation_pv[: demo_plies(facts)]):
        view = view_move(board, uci)
        by_opponent = view.side is not facts.side
        text = as_event(view, facts, index + 1)
        tone = HighlightTone.THREAT if by_opponent and _hurts(view, facts, index) else HighlightTone.INFO
        beats.append(move_beat(view, text, tone, demonstrate=demonstrate))
        board = view.after
    return beats


def demo_plies(facts: AnalysisFactBundle) -> int:
    """처음 시연에서 둘 반박 수순의 길이. 나머지는 '그다음은?'으로 이어 본다."""
    available = len(facts.refutation_pv)
    if facts.grade not in BAD_GRADES:
        return min(1, available)
    board = chess.Board(facts.fen_after)
    for index, uci in enumerate(facts.refutation_pv[:MAX_DEMO_PLIES]):
        view = view_move(board, uci)
        if view.side is not facts.side and (view.captured or view.mates or view.promotion):
            return index + 1
        board = view.after
    return min(2, available)


def _hurts(view: MoveView, facts: AnalysisFactBundle, index: int) -> bool:
    return (
        view.captured is not None
        or view.gives_check
        or tactic_at(facts, TacticalTag.FORK, index + 1, view) is not None
    )


def _consequence(facts: AnalysisFactBundle) -> Beat:
    side, enemy = SIDE_KO[facts.side], SIDE_KO[other(facts.side)]
    if facts.mate_in is not None and facts.mate_in < 0:
        return Beat(speak=f"이대로면 {enemy}이 {-facts.mate_in}수 안에 체크메이트해요.")
    if facts.material_delta_cp <= -100:
        pawns = -facts.material_delta_cp // 100
        return Beat(speak=f"결국 {side}이 폰 {pawns}개 가치만큼 손해를 봐요.")
    weakness = lasting_weakness(facts)
    if weakness is not None:
        factor, proof = weakness
        speak = headline(chess.Board(facts.fen_after), factor, proof)
        return Beat(speak=speak, highlight=leds(factor.squares, HighlightTone.BAD))
    return Beat(speak=_evaluation(facts))


def lasting_weakness(facts: AnalysisFactBundle) -> tuple[Factor, TargetPressure] | None:
    """기물을 잃지는 않지만 둔 쪽에 오래 남는 약점과, 그것을 겨누는 기물의 증명."""
    after = chess.Board(facts.fen_after)
    for factor in position_factors(after):
        if factor.kind in _LASTING_WEAKNESSES and factor.side is facts.side:
            return factor, prove(after, factor)
    return None


def _alternative(facts: AnalysisFactBundle) -> Beat:
    best = view_move(chess.Board(facts.fen_before), facts.best_moves[0].move)
    noun = josa(as_noun(best), "이/가")
    text = fit(f"대신 {noun} 더 좋았어요.", f"대신 {noun} 좋았어요.")
    return Beat(speak=text, highlight=leds(best.squares, HighlightTone.GOOD))


def _suggestion(facts: AnalysisFactBundle, demonstrate: bool) -> tuple[Beat, ...]:
    view = view_move(chess.Board(facts.fen_before), facts.move)
    noun = josa(as_noun(view), "이/가")
    text = fit(f"지금은 {noun} 가장 좋아요.", f"{noun} 가장 좋아요.")
    beats = [move_beat(view, text, HighlightTone.GOOD, demonstrate=demonstrate)]
    if facts.game_end is not None:
        return (*beats, Beat(speak=_verdict(facts)))
    if fork := tactic_at(facts, TacticalTag.FORK, 0, view):
        targets = [t.square for t in fork.targets]
        beats.append(
            Beat(
                speak=as_event(view, facts, 0),
                highlight=leds([view.dst, *targets], HighlightTone.GOOD),
            )
        )
    if demonstrate:
        beats += _demonstration(facts, view.after, demonstrate)
    if facts.material_delta_cp >= 100 and facts.mate_in is None:
        side, pawns = SIDE_KO[facts.side], facts.material_delta_cp // 100
        beats.append(Beat(speak=f"이 수순이면 {side}이 폰 {pawns}개 가치를 벌어요."))
    else:
        beats.append(
            Beat(speak=_evaluation(facts))
        )
    return tuple(beats)


def _continuation(facts: AnalysisFactBundle) -> tuple[Beat, ...]:
    """시연하던 수순을 두 수 더 이어서 둔다."""
    view = view_move(chess.Board(facts.fen_before), facts.move)
    beats = [move_beat(view, as_event(view, facts, 0), HighlightTone.INFO)]
    if facts.game_end is not None:
        return (*beats, Beat(speak=_verdict(facts)))
    if facts.refutation_pv:
        reply = view_move(view.after, facts.refutation_pv[0])
        beats.append(move_beat(reply, as_event(reply, facts, 1), HighlightTone.INFO))
    beats.append(Beat(speak=_evaluation(facts)))
    return tuple(beats)


def _evaluation(facts: AnalysisFactBundle) -> str:
    """둔 뒤의 점수를 말로 옮긴다."""
    sign = 1 if facts.side is Side.WHITE else -1
    if facts.mate_in == 0:
        return "체크메이트로 끝난 국면이에요."
    mate = sign * facts.mate_in if facts.mate_in is not None else None
    return standing_line(sign * facts.eval_after_cp, mate)


# --- 불법 수 --------------------------------------------------------------------


def _illegal(fact: IllegalMoveFact, placement: HandPlacement) -> tuple[Beat, ...]:
    """반박 수순 없이 규칙 위반 이유만 설명하고, 옮겨진 기물이 있으면 되돌린다."""
    src, dst = fact.move[:2], fact.move[2:4]
    beats = [
        Beat(
            speak="그 수는 규칙에 어긋나서 둘 수 없어요.",
            highlight=leds((src, dst), HighlightTone.BAD),
        )
    ]
    beats += _illegal_reason(fact)
    if placement is HandPlacement.DISPLACED:
        beats.append(
            Beat(
                speak="기물을 원래 자리로 되돌려 놓을게요.",
                board_action=UndoAction(count=1),
                highlight=leds((src,), HighlightTone.INFO),
            )
        )
    else:
        beats.append(
            Beat(
                speak="기물은 원래 자리에 그대로 둘게요.",
                highlight=leds((src,), HighlightTone.INFO),
            )
        )
    return tuple(beats)


def _illegal_reason(fact: IllegalMoveFact) -> list[Beat]:
    src, dst = fact.move[:2], fact.move[2:4]
    attacker = fact.attackers[0] if fact.attackers else None
    threat = leds(
        [ref.square for ref in (*fact.attackers, *((fact.king,) if fact.king else ()))]
        or [dst],
        HighlightTone.THREAT,
    )
    piece = f"{src} {KIND_KO[fact.piece.kind]}" if fact.piece else f"{src} 칸"
    king = f"{fact.king.square} 킹" if fact.king else "킹"

    def one(text: str) -> list[Beat]:
        return [Beat(speak=fit(text), highlight=threat if attacker else None)]

    match fact.reason:
        case IllegalReason.NO_PIECE:
            return one(f"{src} 칸에는 옮길 기물이 없어요.")
        case IllegalReason.NOT_YOUR_TURN if fact.piece is not None:
            turn = SIDE_KO[other(fact.piece.side)]
            return one(f"지금은 {turn} 차례라서 {SIDE_KO[fact.piece.side]}은 둘 수 없어요.")
        case IllegalReason.OWN_PIECE_ON_TARGET:
            return one(f"{dst} 칸에는 이미 같은 편 기물이 있어요.")
        case IllegalReason.PATH_BLOCKED:
            return one(f"{josa(piece, '이/가')} 가는 길을 다른 기물이 막아요.")
        case IllegalReason.PROMOTION_REQUIRED:
            return one("마지막 줄에서는 승격 기물을 정해야 해요.")
        case IllegalReason.PROMOTION_NOT_ALLOWED:
            return one("이 수에서는 승격을 할 수 없어요.")
        case IllegalReason.PINNED_PIECE if attacker is not None:
            return [
                Beat(
                    speak=fit(f"{josa(piece, '은/는')} {_name(attacker)}의 핀에 묶여 있어요."),
                    highlight=leds([src, *threat.squares], HighlightTone.THREAT),
                ),
                Beat(speak=fit(f"움직이면 {josa(king, '이/가')} 바로 공격받게 돼요."), highlight=threat),
            ]
        case IllegalReason.CHECK_NOT_RESOLVED if attacker is not None:
            return [
                Beat(speak="지금은 체크라서 킹부터 지켜야 해요.", highlight=threat),
                Beat(
                    speak=fit(f"{josa(_name(attacker), '이/가')} {josa(king, '을/를')} 계속 공격하고 있어요."),
                    highlight=threat,
                ),
            ]
        case IllegalReason.KING_INTO_CHECK if attacker is not None:
            return one(f"{dst} 칸은 {josa(_name(attacker), '이/가')} 공격하고 있어요.")
        case IllegalReason.EXPOSES_KING:
            return one(f"두고 나면 {josa(king, '이/가')} 공격에 노출돼요.")
        case IllegalReason.CASTLING_RIGHT_LOST:
            return one("킹이나 룩이 이미 움직여 캐슬링할 수 없어요.")
        case IllegalReason.CASTLING_BLOCKED:
            return one("킹과 룩 사이에 기물이 있어 캐슬링이 안 돼요.")
        case IllegalReason.CASTLING_OUT_OF_CHECK:
            return one("체크를 받는 중에는 캐슬링할 수 없어요.")
        case IllegalReason.CASTLING_THROUGH_CHECK:
            return one("킹이 지나는 칸이 공격받아 캐슬링이 안 돼요.")
        case _:
            name = KIND_KO[fact.piece.kind] if fact.piece else "기물"
            return one(f"{josa(name, '은/는')} {josa(dst, '으로/로')} 갈 수 있는 기물이 아니에요.")


def _name(ref: PieceRef) -> str:
    return f"{ref.square} {KIND_KO[ref.kind]}"
