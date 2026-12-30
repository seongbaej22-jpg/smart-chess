"""'a8 룩이 a3 폰을 겨눠요'처럼 기물 사이의 관계를 말한 문장을 판과 대조한다.

좌표와 기물 이름이 모두 맞아도 관계가 거짓일 수 있으므로 text_check.py와 따로 본다. 뜻이 분명한
문장만 읽고, 문장이 말한 관계가 주어진 판 가운데 어느 하나와도 맞지 않을 때만 틀렸다고 한다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import chess

from evals import truth

_SQ = r"(?<![A-Za-z0-9])([a-h][1-8])(?![0-9])"
_KIND = r"(?:킹|퀸|룩|비숍|나이트|폰)"
_NAMED = _SQ + r"\s*" + _KIND
_COLORS = {"백": chess.WHITE, "흑": chess.BLACK}

_AIM = re.compile(r"겨눠|겨누|겹쳐|함께 노려|동시에 노려")
# 줄을 막은 기물 너머를 말하는 문장. 직접 겨누지 않는 것이 맞다
_NOT_DIRECT = re.compile(r"묶|막혀|막혔|각각")
_ACTOR = re.compile(_NAMED + r"(?=\s*(?:이|가|과|와|은|는))")
_OBJECT = re.compile(_SQ + r"\s*" + _KIND + r"?\s*(?:을|를|에)")
_TIED = re.compile(_NAMED + r"\s*(?:은|는|이|가) " + _SQ + r"[^.]{0,6}(?:을|를) 지키느라")
_ALONE = re.compile(_SQ + r"[^.]{0,6}(?:을|를) 지키는 기물(?:이|은) (?:하나도 )?없")
_COUNTS = re.compile(
    _SQ + r"[^.]{0,8}공격(?:은|을|이)? (\d+)개[^.]{0,8}수비(?:는|를|도)? (\d+)개"
)
_PRESS_BOTH = re.compile(r"누르는 칸이 (백|흑)(?:은|이)? (\d+)개, (백|흑)(?:은|이)? (\d+)개")
_PRESS_ONE = re.compile(_NAMED + r"[^.]{0,4}앞에서 누르는 칸이 (\d+)개")
_NO_CENTER = re.compile(_NAMED + r"(?:은|는) 중앙이나 적진에 (?:갈 안전한 칸이 없|바로 못)")
_NO_FORWARD = re.compile(_NAMED + r"(?:은|는) 앞으로 나갈 안전한 칸이 없")
_NO_NEIGHBOUR = re.compile(r"옆 폰이 없는 (?:백|흑)?\s*" + _SQ + "|" + _SQ + r" 폰은 옆에 자기편 폰이 없")
_FREE_RUN = re.compile(_SQ + r" 폰은 막을 폰이 없")
_HOLE = re.compile(r"(백|흑) 폰이 못 지키는 " + _SQ)
_UNCHASED = re.compile(_NAMED + r"(?:은|는) (?:폰에 쫓기지 않|안 쫓기|폰으로 쫓아낼 수 없)")
_TRIP = re.compile(_NAMED + r"(?:은|는) " + _SQ + r"(?:을|를) 지키러 오는 데 (\d+)수")
_CAUGHT = re.compile(_NAMED + r"(?:이|가|은|는) " + _SQ + r"(?:으로|로) 나오면 " + _NAMED + "에게 잡")
_NO_CASTLING = re.compile(_SQ + r"[^.]{0,3}(?:을|를) 겨눠서 (백|흑)은 (긴|짧은) 캐슬링을 못")


def problems(text: str, boards: Sequence[chess.Board]) -> list[str]:
    """어느 판에서도 성립하지 않는 관계."""
    found = _aim_problems(text, boards)

    def check(pattern: re.Pattern[str], rule: Callable[[chess.Board, re.Match[str]], bool], why: str) -> None:
        for m in pattern.finditer(text):
            if not any(rule(b, m) for b in boards):
                found.append(why.format(*(g or "" for g in m.groups())))

    check(_TIED, lambda b, m: guards(b, _at(m[1]), _at(m[2])), "{0}은(는) {1}을(를) 지키고 있지 않음")
    check(_ALONE, lambda b, m: 0 in _guard_counts(b, _at(m[1])), "{0}을(를) 지키는 기물이 있음")
    check(_COUNTS, _counts_match, "{0}의 공격·수비 수가 {1}개·{2}개가 아님")
    check(_PRESS_BOTH, _press_both, "앞에서 누르는 칸 수가 {0} {1}개, {2} {3}개가 아님")
    check(
        _PRESS_ONE,
        lambda b, m: len(truth.forward_squares(b, _at(m[1]))) == int(m[2]),
        "{0} 기물이 앞에서 누르는 칸은 {1}개가 아님",
    )
    check(_NO_CENTER, lambda b, m: not _central(b, _at(m[1])), "{0} 기물이 중앙이나 적진에 안전하게 갈 수 있음")
    check(_NO_FORWARD, lambda b, m: not _ahead(b, _at(m[1])), "{0} 기물이 앞으로 안전하게 나갈 수 있음")
    check(_NO_NEIGHBOUR, _isolated, "{0}{1}은(는) 고립 폰이 아님")
    check(_FREE_RUN, _passed, "{0}은(는) 통과 폰이 아님")
    check(
        _HOLE,
        lambda b, m: not truth.pawn_chasers(b, _at(m[2]), not _COLORS[m[1]]),
        "{1}은(는) {0} 폰이 지킬 수 있는 칸임",
    )
    check(_UNCHASED, _unchased, "{0} 기물은 상대 폰이 쫓아낼 수 있음")
    check(_TRIP, _trip, "{0} 기물이 {1}을(를) 지키러 오는 데 걸리는 수가 {2}수가 아님")
    check(
        _CAUGHT,
        lambda b, m: _at(m[2]) in b.attacks(_at(m[1])) and aims(b, _at(m[3]), _at(m[2])),
        "{0} 기물이 {1}로 나와도 {2} 기물이 잡을 수 없음",
    )
    check(_NO_CASTLING, _castling_stopped, "{0}이(가) 공격받아 {1}이 {2} 캐슬링을 못 하는 것이 아님")
    return found


# --- 겨누기 -------------------------------------------------------------------------


def aims(board: chess.Board, attacker: chess.Square, target: chess.Square) -> bool:
    """attacker가 target을 바로 노리거나, 같은 줄로 움직이는 자기편 기물 뒤에서 함께 노리는지."""
    if target in board.attacks(attacker):
        return True
    color, kind = board.color_at(attacker), board.piece_type_at(attacker)
    if color is None or kind not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        return False
    view = board.copy(stack=False)
    for square in chess.SquareSet.between(attacker, target) & board.occupied:
        if board.color_at(square) != color or target not in board.attacks(square):
            return False
        view.remove_piece_at(square)
    return target in view.attacks(attacker)


def guards(board: chess.Board, guard: chess.Square, target: chess.Square) -> bool:
    """guard가 자기편 기물이나 빈칸 target을 지키는지. 길목에 직접 서 있는 것도 지키는 것이다."""
    color = board.color_at(guard)
    if color is None or board.color_at(target) == (not color):
        return False
    return guard == target or aims(board, guard, target)


def _aim_problems(text: str, boards: Sequence[chess.Board]) -> list[str]:
    found: list[str] = []
    for clause in re.split(r"[.?!]", text):
        verb = _AIM.search(clause)
        if verb is None or _NOT_DIRECT.search(clause):
            continue
        goals = list(_OBJECT.finditer(clause, 0, verb.start()))
        if not goals:
            continue
        goal = goals[-1]
        for actor in _ACTOR.finditer(clause, 0, verb.start()):
            if actor[1] != goal[1] and not any(aims(b, _at(actor[1]), _at(goal[1])) for b in boards):
                found.append(f"{actor[1]} 기물은 {goal[1]}을(를) 겨누지 않음")
    return found


# --- 나머지 관계 ----------------------------------------------------------------------


def _at(name: str) -> chess.Square:
    return chess.parse_square(name)


def _duels(board: chess.Board, square: chess.Square) -> set[tuple[int, int]]:
    """(공격 수, 수비 수)로 볼 수 있는 값. 빈칸은 어느 쪽이 공격인지 몰라 둘 다, 핀은 세는 법 둘 다."""
    owner = board.color_at(square)
    defenders = chess.COLORS if owner is None else [owner]
    return {
        (len(count(board, square, not side)), len(count(board, square, side)))
        for side in defenders
        for count in (truth.attackers, truth.free_attackers)
    }


def _guard_counts(board: chess.Board, square: chess.Square) -> set[int]:
    return {guards for _, guards in _duels(board, square)}


def _counts_match(board: chess.Board, m: re.Match[str]) -> bool:
    return (int(m[2]), int(m[3])) in _duels(board, _at(m[1]))


def _press_both(board: chess.Board, m: re.Match[str]) -> bool:
    return all(
        len(truth.army_forward(board, _COLORS[side])) == int(count)
        for side, count in ((m[1], m[2]), (m[3], m[4]))
    )


def _central(board: chess.Board, square: chess.Square) -> bool:
    color = board.color_at(square)
    return color is not None and any(
        truth.advance(s, color) >= 5 or s in truth.WIDE_MIDDLE for s in truth.safe_squares(board, square)
    )


def _ahead(board: chess.Board, square: chess.Square) -> bool:
    color = board.color_at(square)
    return color is not None and any(
        truth.advance(s, color) > truth.advance(square, color) for s in truth.safe_squares(board, square)
    )


def _pawn_has(
    board: chess.Board, name: str, finder: Callable[[chess.Board, chess.Color], frozenset[str]]
) -> bool:
    color = board.color_at(_at(name))
    return color is not None and name in finder(board, color)


def _isolated(board: chess.Board, m: re.Match[str]) -> bool:
    return _pawn_has(board, m[1] or m[2], truth.isolated_pawns)


def _passed(board: chess.Board, m: re.Match[str]) -> bool:
    return _pawn_has(board, m[1], truth.passed_pawns)


def _unchased(board: chess.Board, m: re.Match[str]) -> bool:
    color = board.color_at(_at(m[1]))
    return color is not None and not truth.pawn_chasers(board, _at(m[1]), color)


def _trip(board: chess.Board, m: re.Match[str]) -> bool:
    """위험을 따지지 않은 최단 수와, 안전한 칸으로만 다닌 최단 수 사이면 맞는 말로 본다."""
    fastest = truth.moves_to_attack(board, _at(m[1]), _at(m[2]), safely=False)
    careful = truth.moves_to_attack(board, _at(m[1]), _at(m[2]), safely=True)
    return fastest is not None and fastest <= int(m[3]) and (careful is None or int(m[3]) <= careful)


def _castling_stopped(board: chess.Board, m: re.Match[str]) -> bool:
    color = _COLORS[m[2]]
    return m[1] in truth.castling_stoppers(board, color, long=m[3] == "긴")
