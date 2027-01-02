"""어떤 수가 다른 수보다 왜 좋은지(또는 못한지)를 문장으로 옮긴다.

까닭은 app/analyzer/move_reasons.py가 두 수의 미래를 견주어 찾은 것만 말한다. 미래에서 되풀이해 나타난
일이지 반드시 일어나는 일은 아니므로 '~하기 쉬워요'라고 말한다. 뚜렷한 까닭이 없으면 없다고 말한다.

기물은 지금 판에 선 자리로 부른다. 수를 시연한 뒤라면 그사이 옮긴 기물은 옮겨 간 칸으로 부른다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import chess

from app.analyzer.move_reasons import After, MoveReason, MoveReasons, ReasonForm, Verdict, track
from app.analyzer.position_factors import FactorKind
from app.coach.korean import KIND_KO, SIDE_KO, fit, josa, other, side_of
from app.coach.moves import MoveView, as_noun, leds, view_move
from app.core.schemas import Beat, HighlightTone, PieceKind, Side, UciMove

UNCLEAR_LINE = "더 좋은 수지만 뚜렷한 까닭 하나를 꼽기는 어려워요."
ONLY_LEGAL_LINE = "지금 규칙에 맞게 둘 수 있는 수가 이것뿐이에요."
ONLY_GOOD_LINE = "다른 수를 두면 형세가 이보다 크게 나빠져요."
UNCLEAR_BAD_LINE = "아쉬운 수지만 뚜렷한 까닭 하나를 꼽기는 어려워요."
FINE_LINE = "이 수를 두어도 크게 나빠지지 않아요."
CLOSE_LINE = "비슷하게 좋은 수가 더 있어서 차이가 크지 않아요."
SHOW_LINE_HINT = "'그다음은?'이라고 하면 이어지는 수를 보여 드려요."

_ONLY_GOOD_CP = 200  # 둘째로 나은 수와 이만큼 벌어지면, 다른 수는 다 나쁘다는 것이 가장 분명한 까닭이다

_KING_KINDS = (
    FactorKind.KING_FILE,
    FactorKind.KING_ATTACK,
    FactorKind.KING_CENTER,
    FactorKind.PAWN_SHIELD,
    FactorKind.BACK_RANK,
)


@dataclass(frozen=True)
class _Event:
    """미래에 벌어지는 일. '고립되기 쉬워요'와 '고립되는 걸 막아요'로 활용한다."""

    subject: str  # 조사까지 붙은 주어
    ki: str  # '고립되기'
    neun: str  # '고립되는'


def concerns(why: MoveReasons, shown: Sequence[UciMove]) -> list[MoveReason]:
    """지금 판에서 가리킬 수 있는 까닭만. 그사이 잡힌 기물의 계획은 말하지 않는다."""
    places = track(why.fen, shown)
    return [
        r
        for r in why.reasons
        if r.form is not ReasonForm.PLAN or (r.piece is not None and r.piece.square in places)
    ]


def reason_beats(
    why: MoveReasons | None, shown: Sequence[UciMove] = (), limit: int = 1, *, skip_material: bool = False
) -> list[Beat]:
    """shown은 why.fen부터 지금 판까지 둔 수다."""
    if why is None:
        return []
    found = [
        r
        for r in concerns(why, shown)
        if not (skip_material and r.kind is FactorKind.MATERIAL)
    ]
    return [_reason_beat(why, reason, shown) for reason in found[:limit]]


def comparison_beat(why: MoveReasons, shown: Sequence[UciMove]) -> Beat:
    """어느 수와 견주는지 먼저 알린다."""
    assert why.against is not None
    view = view_move(chess.Board(why.fen), why.against)
    origin = track(why.fen, shown).get(view.src)
    noun = josa(as_noun(view), "과/와")
    return Beat(
        speak=fit(f"{noun} 견줘 볼게요.", f"{noun} 볼게요."),
        highlight=leds([s for s in (origin, view.dst) if s], HighlightTone.INFO),
    )


def why_beats(
    why: MoveReasons, shown: Sequence[UciMove], *, skip_material: bool = False
) -> list[Beat]:
    """'왜?'라고 물었을 때의 온전한 답: 견준 수, 까닭들. 까닭이 없으면 없다고 말한다."""
    if why.verdict is Verdict.CLOSE:
        return [Beat(speak=close_line(why))]
    beats = reason_beats(why, shown, len(why.reasons), skip_material=skip_material)
    if not beats:
        line = ONLY_GOOD_LINE if is_only_good(why) else UNCLEAR_LINE
        return [Beat(speak=line)] if why.gap_cp > 0 else []
    return [comparison_beat(why, shown), *beats]


def is_only_good(why: MoveReasons) -> bool:
    return why.gap_cp >= _ONLY_GOOD_CP


def close_line(why: MoveReasons) -> str:
    """견줄 수가 없는 까닭: 둘 수 있는 수가 하나뿐이거나, 비슷하게 좋은 수가 여럿이거나."""
    return ONLY_LEGAL_LINE if chess.Board(why.fen).legal_moves.count() == 1 else CLOSE_LINE


def _reason_beat(why: MoveReasons, reason: MoveReason, shown: Sequence[UciMove]) -> Beat:
    places = track(why.fen, shown)
    here = places.get(reason.piece.square) if reason.piece is not None else None
    mover = side_of(chess.Board(why.fen).turn)
    welcome = (reason.side is mover) == reason.good  # 둔 쪽에 이로운 일인가
    prevented = reason.after is After.AGAINST and not welcome
    event = _event(why, reason, _name(why, reason, here, prevented))
    if prevented and reason.takes is not None and why.against and reason.to == why.against[2:4]:
        # 견준 수로 옮긴 바로 그 기물이 잡힌다. 지금 판에는 없는 자리라 그 수부터 말해야 알아듣는다
        assert reason.piece is not None
        hunter = f"{SIDE_KO[reason.side]} {here} {KIND_KO[reason.piece.kind]}에게 잡히기 쉬워요."
        rival = view_move(chess.Board(why.fen), why.against)
        speak = fit(f"{if_played(rival)} {hunter}", f"그 수라면 {hunter}")
    elif prevented:
        # 견준 수를 두면 생기는 나쁜 일이다. 이 수의 좋은 점은 그것을 막는 데 있다
        verb = "피해요" if reason.side is mover else "막아요"
        text = f"{event.subject} {event.neun} 걸 {verb}."
        speak = fit(f"이 수는 {text}", f"이 수로 {text}", text)
    else:
        text = f"{event.subject} {event.ki} 쉬워요."
        if reason.after is After.MOVE:
            speak = fit(f"이 수 뒤에는 {text}", f"이제 {text}", text)
        else:
            assert why.against is not None
            rival = view_move(chess.Board(why.fen), why.against)
            speak = fit(f"{if_played(rival)} {text}", f"그 수라면 {text}", text)
    lit = [s for s in (here, reason.to) if s]
    if not lit and reason.kind in _KING_KINDS:
        king = chess.Board(why.fen).king(reason.side is Side.WHITE)
        lit = [places[chess.square_name(king)]] if king is not None else []
    good = welcome == (reason.after is After.MOVE)
    tone = HighlightTone.GOOD if good or reason.after is After.AGAINST else HighlightTone.BAD
    return Beat(speak=speak, highlight=leds(lit, tone) if lit else None)


def if_played(view: MoveView) -> str:
    kind = KIND_KO[view.kind]
    if view.castling:
        return f"{view.castling} 캐슬링이면"
    if view.promotion:
        return f"{josa(KIND_KO[view.promotion], '으로/로')} 승격하면"
    if view.captured:
        return f"{josa(kind, '으로/로')} {view.dst}에서 잡으면"
    return f"{josa(kind, '이/가')} {josa(view.dst, '으로/로')} 가면"


def _name(why: MoveReasons, reason: MoveReason, here: str | None, prevented: bool) -> str | None:
    """주인공 기물의 이름에 조사까지 붙인다. 짚을 기물이 없으면 None."""
    if reason.piece is None or here is None or reason.kind in _KING_KINDS:
        return None
    side, kind, first = SIDE_KO[reason.side], KIND_KO[reason.piece.kind], reason.piece.square
    if reason.after is After.AGAINST and not prevented and why.against is not None:
        if why.against[:2] == first:  # '폰이 b5로 가면' 바로 뒤에 오는 같은 기물
            return josa(f"그 {kind}", "이/가")
    if reason.form is ReasonForm.PLAN and (here != first or why.move[:2] == first):
        return josa(f"{side} {kind}", "이/가")  # 이미 움직인 기물의 옛 칸이나 새 칸은 헷갈리기만 한다
    return josa(f"{side} {here} {kind}", "이/가")


def _event(why: MoveReasons, reason: MoveReason, one: str | None) -> _Event:
    side = SIDE_KO[reason.side]
    if reason.form is ReasonForm.PLAN:
        return _plan(why, reason, one)
    owner = josa(side, "이/가")
    match reason.kind:
        case FactorKind.MATERIAL:
            pawns = max(1, round(reason.gain_cp / 100))
            return _Event(owner, f"폰 {pawns}개만큼 벌기", f"폰 {pawns}개만큼 버는")
        case FactorKind.KING_FILE:
            return _Event(f"{side} 킹 쪽 파일이", "열리기", "열리는")
        case FactorKind.KING_ATTACK:
            hunter = SIDE_KO[other(reason.side)]
            return _Event(f"{side} 킹 쪽에 {hunter} 기물이", "모이기", "모이는")
        case FactorKind.KING_CENTER:
            return _Event(f"{side} 킹이", "캐슬링 없이 남기", "캐슬링 없이 남는")
        case FactorKind.PAWN_SHIELD:
            return _Event(f"{side} 킹 앞의 폰 방패가", "무너지기", "무너지는")
        case FactorKind.BACK_RANK:
            return _Event(f"{side} 킹이", "맨 뒤 줄에 갇히기", "맨 뒤 줄에 갇히는")
        case FactorKind.PASSED_PAWN:
            if one is None:
                return _Event(f"{side}에게 통과 폰이", "생기기", "생기는")
            return _Event(one, "통과 폰이 되기", "통과 폰이 되는")
        case FactorKind.ISOLATED_PAWN:
            if one is None:
                return _Event(f"{side}에게 고립된 폰이", "남기", "남는")
            return _Event(one, "고립되기", "고립되는")
        case FactorKind.DOUBLED_PAWN:
            return _Event(one or f"{side} 폰이", "한 줄에 겹치기", "한 줄에 겹치는")
        case FactorKind.BACKWARD_PAWN:
            return _Event(one or f"{side} 폰이", "뒤처지기", "뒤처지는")
        case FactorKind.OUTPOST:
            return _Event(one or owner, "전초기지를 얻기", "전초기지를 얻는")
        case FactorKind.BAD_BISHOP:
            return _Event(one or f"{side} 비숍이", "제 폰에 막히기", "제 폰에 막히는")
        case FactorKind.PASSIVE_PIECE:
            return _Event(one or f"{side} 기물이", "갈 곳이 줄기", "갈 곳이 주는")
        case FactorKind.BISHOP_PAIR:
            return _Event(owner, "비숍 한 쌍을 지키기", "비숍 한 쌍을 지키는")
        case FactorKind.ROOK_FILE:
            return _Event(one or owner, "열린 파일을 잡기", "열린 파일을 잡는")
        case FactorKind.ROOK_SEVENTH:
            return _Event(one or f"{side} 룩이", "상대 진영에 들어가기", "상대 진영에 들어가는")
        case FactorKind.WEAK_SQUARE:
            return _Event(owner, "상대의 약한 칸을 누르기", "상대의 약한 칸을 누르는")
        case FactorKind.CROSS_FIRE:
            return _Event(one or f"{side} 기물이", "여러 기물에 겨눠지기", "여러 기물에 겨눠지는")
        case FactorKind.PRESSURE_POINT:
            return _Event(one or f"{side} 기물이", "공격에 몰리기", "공격에 몰리는")
        case FactorKind.PIN:
            return _Event(owner, "상대 기물을 핀으로 묶기", "상대 기물을 핀으로 묶는")
        case FactorKind.TRAPPED_PIECE:
            return _Event(one or f"{side} 기물이", "갇히기", "갇히는")
        case FactorKind.DEVELOPMENT:
            return _Event(f"{side}의 전개가", "늦어지기", "늦어지는")
        case FactorKind.CENTER_SPACE:
            return _Event(owner, "중앙을 넓게 쓰기", "중앙을 넓게 쓰는")
        case FactorKind.MOBILITY:
            return _Event(f"{side} 기물이", "더 자유롭게 움직이기", "더 자유롭게 움직이는")
        case _:
            raise ValueError(f"문장이 없는 요소입니다: {reason.kind}")


def _plan(why: MoveReasons, reason: MoveReason, subject: str | None) -> _Event:
    side, piece, goal = SIDE_KO[reason.side], reason.piece, reason.to
    if piece is None or goal is None or subject is None:
        raise ValueError("계획에는 기물과 가는 칸이 필요합니다")
    if piece.kind is PieceKind.KING and abs(ord(piece.square[0]) - ord(goal[0])) == 2:
        return _Event(josa(side, "이/가"), "캐슬링하기", "캐슬링하는")
    if reason.takes is not None:
        victim = chess.Board(why.fen).piece_at(chess.parse_square(goal))
        there = victim is not None and chess.piece_name(victim.piece_type) == reason.takes
        # 아직 그 칸에 없는 기물이면 'a5 비숍'이라고 부를 수 없다
        prey = josa(f"{goal}{'' if there else '에서'} {KIND_KO[reason.takes]}", "을/를")
        return _Event(subject, f"{prey} 잡기", f"{prey} 잡는")
    where = josa(goal, "으로/로")
    return _Event(subject, f"{where} 가기", f"{where} 가는")
