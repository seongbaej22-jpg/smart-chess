"""수 하나를 한국어 문장과 Beat로 옮긴다."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import chess

from app.coach.korean import KIND_KO, SIDE_KO, fit, josa, kind_of, side_of
from app.core.schemas import (
    AnalysisFactBundle,
    Beat,
    Highlight,
    HighlightTone,
    MoveAction,
    PieceKind,
    Side,
    TacticalFact,
    TacticalTag,
)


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


def as_noun(view: MoveView, *, past: bool = False) -> str:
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


def as_event(view: MoveView, facts: AnalysisFactBundle | None = None, ply: int = 0) -> str:
    """수순 속의 한 수를 문장으로 쓴다. 검증된 전술이 있으면 그것을 먼저 말한다."""
    side, who, dst = SIDE_KO[view.side], view.who, view.dst
    if view.mates:
        return fit(f"{josa(who, '이/가')} {josa(dst, '으로/로')} 가서 체크메이트가 돼요.")
    if fork := tactic_at(facts, TacticalTag.FORK, ply, view):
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
    if pin := tactic_at(facts, TacticalTag.PIN, ply, view):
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


def tactic_at(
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


def move_beat(
    view: MoveView, speak: str, tone: HighlightTone, *, demonstrate: bool = True
) -> Beat:
    return Beat(
        speak=speak,
        board_action=MoveAction(uci=view.uci) if demonstrate else None,
        highlight=leds(view.squares, tone),
    )


def leds(squares: Iterable[str], tone: HighlightTone) -> Highlight:
    return Highlight(squares=tuple(dict.fromkeys(squares)), tone=tone)
