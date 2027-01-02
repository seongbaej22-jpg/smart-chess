"""수 하나를 부르는 체스 용어. 그 수를 두기 전과 둔 뒤의 판만 보고, 정의에 맞을 때만 이름을 붙인다.

자리의 용어(terms.py)는 '무엇이 있다'이고, 여기는 '무엇을 한다'이다. 그 수로 새로 생기거나 사라지는 자리의 용어도 함께 찾는다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange
from app.coach.korean import josa
from experiments.review_loop.ask.facts import FACTS, View
from experiments.review_loop.ask.terms import TERMS, Checked, Mark, check, marks
from experiments.review_loop.deeds import Does, deeds
from experiments.review_loop.evidence import after
from experiments.review_loop.outlook.see import names, side_name
from experiments.review_loop.outlook.weak import rank_of
from experiments.review_loop.words import piece


@dataclass(frozen=True)
class Act:
    key: str
    name: str
    text: str  # 그 수가 하는 일. '…요'로 끝난다


def _break(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    if board.piece_type_at(move.from_square) != chess.PAWN or board.is_capture(move):
        return ""
    prey = [s for s in then.attacks(move.to_square) & then.pieces(chess.PAWN, then.turn)]
    return f"{side_name(then.turn)}의 {josa(piece(then, prey[0]), '과/와')} 맞부딪혀서, 바꾸면 길이 열려요" if prey else ""


def _storm(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    me, foe = board.king(board.turn), board.king(not board.turn)
    if board.piece_type_at(move.from_square) != chess.PAWN or me is None or foe is None or rank_of(move.to_square, board.turn) < 3:
        return ""
    file = chess.square_file(move.to_square)
    far = abs(chess.square_file(me) - file) >= 3
    home = rank_of(foe, not board.turn) <= 1 and chess.square_file(foe) not in (3, 4)
    return f"자기 킹과 떨어진 쪽에서 {side_name(not board.turn)} 킹 앞으로 폰을 밀어 방패를 흔들어요" if far and home and abs(chess.square_file(foe) - file) <= 1 else ""


def _minority(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    if board.piece_type_at(move.from_square) != chess.PAWN or board.is_capture(move) or rank_of(move.to_square, board.turn) < 3:
        return ""
    wing = next((w for w in ((0, 1, 2), (5, 6, 7)) if chess.square_file(move.to_square) in w), None)
    foe = board.king(not board.turn)
    if wing is None or foe is None or chess.square_file(foe) in wing:
        return ""
    lanes = chess.SquareSet(sum(chess.BB_FILES[f] for f in wing))
    mine, theirs = len(board.pieces(chess.PAWN, board.turn) & lanes), len(board.pieces(chess.PAWN, not board.turn) & lanes)
    chain = {chess.square_file(s) for s in board.pieces(chess.PAWN, not board.turn) & lanes}
    fits = mine < theirs and theirs == 3 and len(chain) == 3 and mine == 2
    return f"폰 {mine}개로 {side_name(not board.turn)} 폰 {theirs}개가 있는 쪽을 밀어요. 바꾸고 나면 {side_name(not board.turn)}에게 지켜 줄 폰이 없는 폰이 남기 쉬워요" if fits else ""


def _lift(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    if board.piece_type_at(move.from_square) != chess.ROOK or chess.square_file(move.from_square) != chess.square_file(move.to_square) or board.is_capture(move):
        return ""
    row = chess.SquareSet(chess.BB_RANKS[chess.square_rank(move.to_square)])
    free = [s for s in then.attacks(move.to_square) & row if then.piece_at(s) is None and not then.attackers(then.turn, s) & then.pawns]
    fits = rank_of(move.from_square, board.turn) <= 1 and rank_of(move.to_square, board.turn) in (2, 3) and len(free) >= 3
    king = then.king(then.turn)
    return f"룩을 앞으로 올려 옆으로 움직이게 해요. 그래서 {names(sorted(free, key=lambda s: abs(chess.square_file(s) - chess.square_file(king or 0)))[:1])} 같은 칸으로 옮겨 공격에 쓸 수 있어요" if fits else ""


def _luft(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    king = board.king(board.turn)
    if king is None or board.piece_type_at(move.from_square) != chess.PAWN or chess.square_file(king) in (3, 4):
        return ""
    # 사람이 숨구멍이라고 부르는 것은 가장자리 폰을 한 칸 미는 수다. f폰을 밀어도 칸은 생기지만 그렇게 부르지 않는다.
    if chess.square_file(move.from_square) not in (0, 1, 6, 7) or chess.square_distance(move.from_square, move.to_square) != 1:
        return ""
    if not board.pieces(chess.ROOK, not board.turn) | board.pieces(chess.QUEEN, not board.turn):
        return ""
    stuck = FACTS["no_air"]
    return "킹이 첫 줄에서 위로 나갈 칸이 생겨서, 백랭크 메이트 걱정이 없어져요" if stuck.holds(View(board, king, board.turn)) and not stuck.holds(View(then, king, board.turn)) else ""


def _uncover(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    """비키면서 뒤에 있던 제 기물의 길을 열어 더 귀하거나 안 지켜진 것을 겨눈다."""
    for spot in chess.SquareSet(then.occupied_co[then.turn]):
        kind = then.piece_type_at(spot)
        new = [s for s in then.attackers(board.turn, spot) - board.attackers(board.turn, spot) if s != move.to_square and then.piece_type_at(s) != chess.PAWN]
        if kind == chess.PAWN or not new:
            continue
        worth = kind == chess.KING or PIECE_VALUES[kind or chess.PAWN] > PIECE_VALUES[then.piece_type_at(new[0]) or chess.PAWN] or not then.attackers(then.turn, spot)
        if worth:
            return f"비키면서 뒤에 있던 {josa(piece(then, new[0]), '이/가')} {side_name(then.turn)}의 {josa(piece(then, spot), '을/를')} 겨누게 돼요"
    return ""


def _exchange(board: chess.Board, then: chess.Board, move: chess.Move) -> str:
    prey = board.piece_type_at(move.to_square)
    fits = board.piece_type_at(move.from_square) == chess.ROOK and prey in (chess.KNIGHT, chess.BISHOP) and best_exchange(then, move.to_square) > 0
    return f"룩을 내주고 {side_name(then.turn)}의 {josa(piece(board, move.to_square), '을/를')} 없애요" if fits else ""


_DEEDS = {Does.FORK: ("fork", "포크"), Does.GUARD: ("remove_guard", "수비 기물 잡기"), Does.CHASE: ("tempo", "템포를 버는 수")}
_ACTS: tuple[tuple[str, str, Callable[[chess.Board, chess.Board, chess.Move], str]], ...] = (
    ("pawn_break", "폰 브레이크", _break), ("pawn_storm", "폰 스톰", _storm), ("minority_attack", "마이너리티 어택", _minority),
    ("rook_lift", "룩 리프트", _lift), ("luft", "숨구멍", _luft), ("discovered_attack", "디스커버드 어택", _uncover), ("exchange_sacrifice", "교환 희생", _exchange),
)  # fmt: skip


def acts(board: chess.Board, uci: str, line: tuple[str, ...] = ()) -> list[Act]:
    """그 수를 부르는 용어."""
    move, then = chess.Move.from_uci(uci), after(board, uci)
    safe = best_exchange(then, move.to_square) <= 0
    found = [Act(key, name, text) for key, name, by in _ACTS if (text := by(board, then, move)) and (safe or key in ("pawn_break", "exchange_sacrifice", "discovered_attack"))]
    for deed in deeds(board, uci, side_name(not board.turn) + "의", line=line):
        if deed.does in _DEEDS and not deed.faint and not any(a.key in ("fork", "discovered_attack") for a in found):
            key, name = _DEEDS[deed.does]
            found.append(Act(key, name, deed.hurt))
    return found


def settled(board: chess.Board, line: tuple[str, ...]) -> chess.Board:
    """첫 수를 둔 판. 서로 잡는 중이면 주고받기가 끝난 판까지 간다."""
    then, last = after(board, line[0]), chess.Move.from_uci(line[0])
    taking = board.is_capture(last)
    for uci in line[1:5]:
        step = chess.Move.from_uci(uci)
        if not then.is_capture(step) or not (taking or step.to_square == last.to_square):
            break
        then, last, taking = after(then, uci), step, True
    return then


def changes(board: chess.Board, line: tuple[str, ...]) -> tuple[list[Checked], list[Checked]]:
    """수순의 첫 수로 (새로 생긴 것, 없어진 것). 서로 잡는 중이면 주고받기가 끝난 판까지 간다."""
    then = settled(board, line)
    told = [t for t in TERMS.values() if t.told]
    was, now = marks(board, told), marks(then, told)
    first = chess.Move.from_uci(line[0])
    was = [Mark(m.term, first.to_square, m.side) if m.square == first.from_square and m.term.where == "piece" else m for m in was]  # 옮긴 기물이 그대로 가진 이름은 바뀐 것이 아니다
    kings = {(m.term.key, m.side) for m in was if m.term.where == "king"}, {(m.term.key, m.side) for m in now if m.term.where == "king"}
    new = [check(m.term, then, m.square, m.side) for m in now if m not in was and not (m.term.where == "king" and (m.term.key, m.side) in kings[0])]
    gone = []
    for m in was:
        if m in now or (m.term.where == "king" and (m.term.key, m.side) in kings[1]) or (m.term.key == "king_center" and not board.is_castling(first)):
            continue  # 킹이 한 칸 비킨 것은 안전해진 것이 아니다
        origin = first.from_square if m.square == first.to_square and m.side == board.turn else m.square
        gone.append(check(m.term, board, origin if m.term.where == "piece" else m.square, m.side))
    return new, gone


__all__ = ["Act", "acts", "changes", "settled"]
