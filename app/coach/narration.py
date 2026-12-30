"""팩트를 한국어 Beat로 옮기는 결정론적 해설 규칙.

LLM이 있어도 기물 이동과 LED는 항상 여기서 정한다. LLM은 문장만 다듬는다.
모든 문장은 한 Beat에 한 문장, 15~35자다.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import chess

from app.coach.korean import KIND_KO, SIDE_KO, fit, josa, kind_of, other, side_of
from app.coach.schemas import BeatRequest, CoachTool, HandPlacement
from app.core.schemas import (
    AnalysisFactBundle,
    Beat,
    CastlingStatus,
    GameEnd,
    Highlight,
    HighlightTone,
    IllegalMoveFact,
    IllegalReason,
    MoveAction,
    MoveGrade,
    PieceKind,
    PieceRef,
    PositionalFact,
    Side,
    SidePosition,
    TacticalFact,
    TacticalTag,
    UndoAction,
)

BAD_GRADES = (MoveGrade.INACCURACY, MoveGrade.MISTAKE, MoveGrade.BLUNDER)
MAX_DEMO_PLIES = 3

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
        case _ if facts is None:
            return _without_analysis(request)
        case CoachTool.EXPLAIN_POSITION:
            return _position(facts, request.position)
        case CoachTool.SUGGEST_BEST:
            return _suggestion(facts, request.demonstrate)
        case CoachTool.CONTINUE_LINE:
            return _continuation(facts)
        case _:
            return _what_if(facts, request)


# --- 수 하나를 말로 옮기기 --------------------------------------------------------


@dataclass(frozen=True)
class MoveView:
    """국면과 수에서 뽑은, 문장에 필요한 사실."""

    uci: str
    side: Side
    kind: PieceKind
    src: str
    dst: str
    captured: PieceKind | None
    captured_square: str
    castling: str | None  # '킹사이드' 또는 '퀸사이드'
    promotion: PieceKind | None
    gives_check: bool
    mates: bool
    escapes_check: bool
    after: chess.Board

    @property
    def who(self) -> str:
        return f"{SIDE_KO[self.side]} {KIND_KO[self.kind]}"

    @property
    def squares(self) -> tuple[str, ...]:
        return (self.src, self.dst)


def view_move(board: chess.Board, uci: str) -> MoveView:
    move = chess.Move.from_uci(uci)
    piece = board.piece_at(move.from_square)
    if piece is None:
        raise ValueError(f"{uci}: 출발 칸이 비어 있습니다")
    captured_at = move.to_square
    if board.is_en_passant(move):
        captured_at = chess.square(
            chess.square_file(move.to_square), chess.square_rank(move.from_square)
        )
    victim = board.piece_type_at(captured_at) if board.is_capture(move) else None
    castling = None
    if board.is_castling(move):
        castling = "킹사이드" if board.is_kingside_castling(move) else "퀸사이드"
    after = board.copy(stack=False)
    after.push(move)
    return MoveView(
        uci=uci,
        side=side_of(piece.color),
        kind=kind_of(piece.piece_type),
        src=chess.square_name(move.from_square),
        dst=chess.square_name(move.to_square),
        captured=kind_of(victim) if victim is not None else None,
        captured_square=chess.square_name(captured_at),
        castling=castling,
        promotion=kind_of(move.promotion) if move.promotion is not None else None,
        gives_check=after.is_check(),
        mates=after.is_checkmate(),
        escapes_check=board.is_check(),
        after=after,
    )


def _as_noun(view: MoveView, *, past: bool = False) -> str:
    """'백 나이트를 f3으로 옮기는 수'처럼 수를 명사구로 쓴다. 이미 뒀으면 '옮긴 수'."""
    if view.castling:
        return f"{SIDE_KO[view.side]}의 {view.castling} 캐슬링"
    if view.promotion:
        promoted = josa(KIND_KO[view.promotion], "으로/로")
        return f"{view.dst}에서 {promoted} 승격{'한' if past else '하는'} 수"
    if view.captured:
        victim = f"{view.captured_square} {KIND_KO[view.captured]}"
        verb = "잡은" if past else "잡는"
        return f"{josa(view.who, '으로/로')} {josa(victim, '을/를')} {verb} 수"
    verb = "옮긴" if past else "옮기는"
    return f"{josa(view.who, '을/를')} {josa(view.dst, '으로/로')} {verb} 수"


def _as_event(view: MoveView, facts: AnalysisFactBundle | None = None, ply: int = 0) -> str:
    """수순 속의 한 수를 문장으로 쓴다. 검증된 전술이 있으면 그것을 먼저 말한다."""
    side, who, dst = SIDE_KO[view.side], view.who, view.dst
    if view.mates:
        return fit(f"{josa(who, '이/가')} {josa(dst, '으로/로')} 가서 체크메이트가 돼요.")
    if fork := _tactic(facts, TacticalTag.FORK, ply, view):
        kinds = list(dict.fromkeys(KIND_KO[t.kind] for t in fork.targets))
        listed = (
            josa(kinds[0], "과/와") + " " + josa(kinds[1], "을/를")
            if len(kinds) > 1
            else f"{kinds[0]} 둘을"
        )
        return fit(f"{josa(who, '이/가')} {dst}에서 {listed} 함께 노려요.")
    if view.promotion:
        return fit(f"{josa(who, '이/가')} {dst}에서 {josa(KIND_KO[view.promotion], '으로/로')} 승격해요.")
    if view.captured:
        victim = f"{view.captured_square}의 {KIND_KO[view.captured]}"
        return fit(
            f"{josa(who, '이/가')} {josa(victim, '을/를')} 잡아요.",
            f"{josa(who, '이/가')} {josa(victim, '을/를')} 그대로 잡아요.",
        )
    if view.castling:
        return fit(f"{josa(side, '이/가')} {josa(view.castling, '으로/로')} 캐슬링해 킹을 옮겨요.")
    if pin := _tactic(facts, TacticalTag.PIN, ply, view):
        target = f"{pin.targets[0].square} {KIND_KO[pin.targets[0].kind]}"
        return fit(f"{josa(who, '이/가')} {dst}에서 {josa(target, '을/를')} 핀으로 묶어요.")
    if view.gives_check:
        return fit(f"{josa(who, '이/가')} {josa(dst, '으로/로')} 가면서 체크를 걸어요.")
    if view.escapes_check and view.kind is PieceKind.KING:
        return fit(f"{josa(who, '은/는')} {josa(dst, '으로/로')} 피해 체크에서 벗어나요.")
    return fit(
        f"{josa(side, '은/는')} {josa(KIND_KO[view.kind], '을/를')} {josa(dst, '으로/로')} 옮겨요.",
        f"이어서 {josa(side, '은/는')} {josa(KIND_KO[view.kind], '을/를')} {josa(dst, '으로/로')} 옮겨요.",
    )


def _tactic(
    facts: AnalysisFactBundle | None, tag: TacticalTag, ply: int, view: MoveView
) -> TacticalFact | None:
    """이 수가 만든, 수순에서 실제로 실현되는 전술만 찾는다."""
    if facts is None:
        return None
    for fact in facts.tactics:
        if (
            fact.tag is tag
            and fact.ply == ply
            and fact.realized
            and fact.side is view.side
            and fact.actor is not None
            and fact.actor.square == view.dst
        ):
            return fact
    return None


def _move_beat(
    view: MoveView, speak: str, tone: HighlightTone, *, demonstrate: bool = True
) -> Beat:
    return Beat(
        speak=speak,
        board_action=MoveAction(uci=view.uci) if demonstrate else None,
        highlight=_leds(view.squares, tone),
    )


def _leds(squares: Iterable[str], tone: HighlightTone) -> Highlight:
    return Highlight(squares=tuple(dict.fromkeys(squares)), tone=tone)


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
                highlight=_leds([uci[:2] for uci in request.candidates], HighlightTone.INFO),
            ),
        )
    view = view_move(chess.Board(request.fen), request.move)
    if request.tool is CoachTool.BARE_MOVE:
        text = fit(
            f"{josa(_as_noun(view), '이/가')} 맞으면 확정이라고 해 주세요.",
            f"{josa(view.dst, '으로/로')} 두는 게 맞으면 확정이라고 해 주세요.",
        )
        return (Beat(speak=text, highlight=_leds(view.squares, HighlightTone.INFO)),)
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
    return (_move_beat(view, fit(text, f"좋아요, {text}"), HighlightTone.INFO),)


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
        noun = josa(_as_noun(view, past=True), "을/를")
        opening = fit(f"방금 {noun} 살펴볼게요.", f"방금 {noun} 볼게요.")
    else:
        noun = josa(_as_noun(view, past=request.placement is HandPlacement.ON_BOARD), "을/를")
        opening = fit(f"{noun} 볼게요.", f"{noun} 함께 볼게요.")
    beats.append(
        _move_beat(
            view,
            opening,
            HighlightTone.INFO,
            demonstrate=demonstrate and request.placement is HandPlacement.NOT_MOVED,
        )
    )
    beats.append(
        Beat(
            speak=_verdict(facts),
            highlight=_leds((view.dst,), HighlightTone.BAD if bad else HighlightTone.GOOD),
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
        text = _as_event(view, facts, index + 1)
        tone = HighlightTone.THREAT if by_opponent and _hurts(view, facts, index) else HighlightTone.INFO
        beats.append(_move_beat(view, text, tone, demonstrate=demonstrate))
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
        or _tactic(facts, TacticalTag.FORK, index + 1, view) is not None
    )


def _consequence(facts: AnalysisFactBundle) -> Beat:
    side, enemy = SIDE_KO[facts.side], SIDE_KO[other(facts.side)]
    if facts.mate_in is not None and facts.mate_in < 0:
        return Beat(speak=f"이대로면 {enemy}이 {-facts.mate_in}수 안에 체크메이트해요.")
    if facts.material_delta_cp <= -100:
        pawns = -facts.material_delta_cp // 100
        return Beat(speak=f"결국 {side}이 폰 {pawns}개 가치만큼 손해를 봐요.")
    weaknesses = _weaknesses(_of(facts.positional, facts.side), facts.side)
    if weaknesses:
        return weaknesses[0]
    return Beat(speak=evaluation_line(facts.side, facts.eval_after_cp, facts.mate_in))


def _alternative(facts: AnalysisFactBundle) -> Beat:
    best = view_move(chess.Board(facts.fen_before), facts.best_moves[0].move)
    noun = josa(_as_noun(best), "이/가")
    text = fit(f"대신 {noun} 더 좋았어요.", f"대신 {noun} 좋았어요.")
    return Beat(speak=text, highlight=_leds(best.squares, HighlightTone.GOOD))


def _suggestion(facts: AnalysisFactBundle, demonstrate: bool) -> tuple[Beat, ...]:
    view = view_move(chess.Board(facts.fen_before), facts.move)
    noun = josa(_as_noun(view), "이/가")
    text = fit(f"지금은 {noun} 가장 좋아요.", f"{noun} 가장 좋아요.")
    beats = [_move_beat(view, text, HighlightTone.GOOD, demonstrate=demonstrate)]
    if facts.game_end is not None:
        return (*beats, Beat(speak=_verdict(facts)))
    if fork := _tactic(facts, TacticalTag.FORK, 0, view):
        targets = [t.square for t in fork.targets]
        beats.append(
            Beat(
                speak=_as_event(view, facts, 0),
                highlight=_leds([view.dst, *targets], HighlightTone.GOOD),
            )
        )
    if demonstrate:
        beats += _demonstration(facts, view.after, demonstrate)
    if facts.material_delta_cp >= 100 and facts.mate_in is None:
        side, pawns = SIDE_KO[facts.side], facts.material_delta_cp // 100
        beats.append(Beat(speak=f"이 수순이면 {side}이 폰 {pawns}개 가치를 벌어요."))
    else:
        beats.append(
            Beat(speak=evaluation_line(facts.side, facts.eval_after_cp, facts.mate_in))
        )
    return tuple(beats)


def _continuation(facts: AnalysisFactBundle) -> tuple[Beat, ...]:
    """시연하던 수순을 두 수 더 이어서 둔다."""
    view = view_move(chess.Board(facts.fen_before), facts.move)
    beats = [_move_beat(view, _as_event(view, facts, 0), HighlightTone.INFO)]
    if facts.game_end is not None:
        return (*beats, Beat(speak=_verdict(facts)))
    if facts.refutation_pv:
        reply = view_move(view.after, facts.refutation_pv[0])
        beats.append(_move_beat(reply, _as_event(reply, facts, 1), HighlightTone.INFO))
    beats.append(Beat(speak=evaluation_line(facts.side, facts.eval_after_cp, facts.mate_in)))
    return tuple(beats)


def _position(
    facts: AnalysisFactBundle, position: PositionalFact | None
) -> tuple[Beat, ...]:
    beats = [
        Beat(speak=evaluation_line(facts.side, facts.eval_before_cp, facts.mate_in_before))
    ]
    if position is not None:
        # 불리한 쪽의 약점을 먼저 말하고, 없으면 반대쪽을 본다.
        worse = facts.side if facts.eval_before_cp < 0 else other(facts.side)
        found = _weaknesses(_of(position, worse), worse) or _weaknesses(
            _of(position, other(worse)), other(worse)
        )
        beats += found[:2]
        if abs(position.mobility_diff) >= 8 and len(beats) < 3:
            wider = "백" if position.mobility_diff > 0 else "흑"
            beats.append(Beat(speak=f"기물의 활동 범위는 {wider}이 더 넓어요."))
    threat = facts.null_move_threat
    if threat is not None and threat.is_serious:
        passed = chess.Board(facts.fen_before)
        passed.push(chess.Move.null())
        view = view_move(passed, threat.move)
        beats.append(
            Beat(
                speak=fit(f"{SIDE_KO[view.side]}은 다음에 {_intention(view)}."),
                highlight=_leds(view.squares, HighlightTone.THREAT),
            )
        )
    if len(beats) == 1:
        beats.append(Beat(speak="두 진영 모두 뚜렷한 약점은 없어요."))
    return tuple(beats)


def _intention(view: MoveView) -> str:
    kind = KIND_KO[view.kind]
    if view.captured:
        victim = f"{view.captured_square} {KIND_KO[view.captured]}"
        return f"{josa(kind, '으로/로')} {josa(victim, '을/를')} 잡으려고 해요"
    if view.castling:
        return f"{view.castling} 캐슬링을 하려고 해요"
    return f"{josa(kind, '을/를')} {josa(view.dst, '으로/로')} 보내려고 해요"


def evaluation_line(side: Side, cp: int, mate_in: int | None) -> str:
    """side 관점의 점수를 말로 옮긴다."""
    if mate_in is not None and mate_in != 0:
        winner = side if mate_in > 0 else other(side)
        return f"{SIDE_KO[winner]}이 {abs(mate_in)}수 안에 체크메이트할 수 있어요."
    if abs(cp) < 50:
        return "지금은 양쪽 형세가 거의 비슷해요."
    leader = SIDE_KO[side if cp > 0 else other(side)]
    if abs(cp) < 150:
        return f"지금은 {leader}이 조금 더 편한 형세예요."
    if abs(cp) < 400:
        return f"지금은 {leader}이 확실히 유리한 형세예요."
    return f"지금은 {leader}이 크게 앞서 있는 형세예요."


def _of(position: PositionalFact, side: Side) -> SidePosition:
    return position.white if side is Side.WHITE else position.black


def _weaknesses(position: SidePosition, side: Side) -> list[Beat]:
    name, king = SIDE_KO[side], position.king_square
    beats: list[Beat] = []
    if position.in_check:
        beats.append(
            Beat(
                speak=f"{name} 킹이 지금 체크를 받고 있어요.",
                highlight=_leds((king,), HighlightTone.THREAT),
            )
        )
    heavy = position.enemy_heavy_pieces_on_those_files
    if position.king_on_open_file and position.castling is not CastlingStatus.AVAILABLE:
        beats.append(
            Beat(
                speak=f"{name} 킹이 열린 {king[0]}파일에 있어 불안해요.",
                highlight=_leds((king, *(p.square for p in heavy)), HighlightTone.THREAT),
            )
        )
    if position.isolated_pawns:
        pawn = position.isolated_pawns[0]
        beats.append(
            Beat(
                speak=f"{name}의 {pawn} 폰은 고립돼 지키기 어려워요.",
                highlight=_leds(position.isolated_pawns, HighlightTone.BAD),
            )
        )
    if position.doubled_pawn_files:
        file = position.doubled_pawn_files[0]
        beats.append(Beat(speak=f"{name}은 {file}파일에 폰이 겹쳐 있어요."))
    return beats


# --- 불법 수 --------------------------------------------------------------------


def _illegal(fact: IllegalMoveFact, placement: HandPlacement) -> tuple[Beat, ...]:
    """반박 수순 없이 규칙 위반 이유만 설명하고, 옮겨진 기물이 있으면 되돌린다."""
    src, dst = fact.move[:2], fact.move[2:4]
    beats = [
        Beat(
            speak="그 수는 규칙에 어긋나서 둘 수 없어요.",
            highlight=_leds((src, dst), HighlightTone.BAD),
        )
    ]
    beats += _illegal_reason(fact)
    if placement is HandPlacement.DISPLACED:
        beats.append(
            Beat(
                speak="기물을 원래 자리로 되돌려 놓을게요.",
                board_action=UndoAction(count=1),
                highlight=_leds((src,), HighlightTone.INFO),
            )
        )
    else:
        beats.append(
            Beat(
                speak="기물은 원래 자리에 그대로 둘게요.",
                highlight=_leds((src,), HighlightTone.INFO),
            )
        )
    return tuple(beats)


def _illegal_reason(fact: IllegalMoveFact) -> list[Beat]:
    src, dst = fact.move[:2], fact.move[2:4]
    attacker = fact.attackers[0] if fact.attackers else None
    threat = _leds(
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
                    highlight=_leds([src, *threat.squares], HighlightTone.THREAT),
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
