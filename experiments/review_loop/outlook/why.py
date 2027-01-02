"""수의 까닭에 이어서 "그래서 왜 좋은지"를 한 문장으로 붙인다.

쫓는다, 연다, 못 오게 한다는 말은 참이어도 왜 좋은지는 들려주지 않는다. 여기서는 판과 수순에서 확인되는 것만 대고,
댈 것이 없으면 None이다.
"""

from __future__ import annotations

import re

import chess

from app.analyzer.fact_extractor import best_exchange
from app.coach.korean import josa
from experiments.review_loop.evidence import skip
from experiments.review_loop.outlook.see import chasers, side_name
from experiments.review_loop.outlook.weak import (
    Kind,
    Weakness,
    pawn_weakness,
    rank_of,
    weaknesses,
)
from experiments.review_loop.words import kind_name, piece

_SPOT = r"([a-h][1-8])"
_CHASE = re.compile(_SPOT + r" (?:나이트|비숍|룩|퀸)[을를] 쫓으려고$")
_STOP = re.compile(_SPOT + r" (?:나이트|비숍)[이가] " + _SPOT + r"(?:으로|로) 못 오게 하려고$")
_PAWN = re.compile(_SPOT + r" 폰을 (?:공격|압박)하려고$")
_OPEN = re.compile(r"맞바꿔 ([a-h])파일을 열려고$")
_FILE = re.compile(r"열린 ([a-h])파일을 차지하려고$")


def because(board: chess.Board, line: tuple[str, ...], goal: str, late: bool = False) -> str | None:
    """line의 첫 수를 goal 때문에 둘 때, 그래서 왜 좋은가. late는 상대 킹이 늦은 것이 이 판의 까닭임을 재서 확인했다는 뜻이다."""
    then = board.copy(stack=False)
    then.push_uci(line[0])
    if found := _CHASE.search(goal):
        return (_tempo(then, line, chess.parse_square(found[1])) if late else None) or _relied(then, chess.parse_square(found[1]))
    if found := _STOP.search(goal):
        return entry(board, chess.parse_square(found[1]), chess.parse_square(found[2]))
    if found := _PAWN.search(goal):
        return _guards(then, chess.parse_square(found[1]))
    if found := _OPEN.search(goal):
        return _opened(board, line, chess.FILE_NAMES.index(found[1]))
    if found := _FILE.search(goal):
        return _deep(then, chess.Move.from_uci(line[0]).to_square)
    return None


def _tempo(then: chess.Board, line: tuple[str, ...], prey: chess.Square) -> str | None:
    """쫓긴 기물이 피하느라 캐슬링할 수를 잃는가. 수순에서 정말 그 기물이 움직일 때만."""
    side, home = then.turn, then.king(then.turn)
    if home not in (chess.E1, chess.E8) or not then.has_castling_rights(side) or len(line) < 2 or chess.parse_square(line[1][:2]) != prey:
        return None
    return f"{side_name(side)}은 캐슬링할 한 수를 {josa(piece(then, prey), '을/를')} 피하는 데 써야 해요"


def _relied(then: chess.Board, prey: chess.Square) -> str | None:
    """쫓기는 기물이 떠나면 잃는 것이 있는가."""
    side = then.turn
    gone = then.copy(stack=False)
    gone.remove_piece_at(prey)
    gone.turn, gone.ep_square = not side, None
    before = skip(then)
    if before is None or not gone.is_valid():
        return None
    for ward in sorted(then.attacks(prey) & then.occupied_co[side] & ~then.kings, key=lambda s: -(then.piece_type_at(s) or 0)):
        if best_exchange(before, ward) < 80 <= best_exchange(gone, ward):
            return f"{josa(piece(then, prey), '이/가')} 떠나면 {josa(piece(then, ward), '을/를')} 지킬 기물이 모자라요"
    return None


def entry(board: chess.Board, who: chess.Square, spot: chess.Square) -> str | None:
    """who가 spot을 거쳐 쫓겨나지 않는 칸에 들어가는 길이 있는가. 그 길을 막는 것이 좋은 까닭이다."""
    kind, side = board.piece_type_at(who), board.color_at(who)
    if kind != chess.KNIGHT or side is None:
        return None
    then = board.copy(stack=False)
    then.remove_piece_at(who)
    then.set_piece_at(spot, chess.Piece(kind, side))
    holes = {w.hole: w for w in weaknesses(board, not side) if w.hole is not None}
    found = []
    for deep in then.attacks(spot):
        if then.piece_at(deep) is not None or rank_of(deep, side) not in (4, 5) or deep in board.attacks(who):
            continue
        if chasers(then, deep, not side) or not then.attackers(side, deep) & then.pawns or then.attackers(not side, deep) & then.pawns:
            continue
        found.append(deep)
    if not found:
        return None
    best = min(found, key=lambda s: (s not in holes, -rank_of(s, side), s))
    name, owner = chess.square_name(best), side_name(not side)
    text = f"나이트가 {josa(chess.square_name(spot), '을/를')} 거쳐 {josa(name, '으로/로')} 들어오면 {owner}은 폰으로 쫓아낼 수 없어요"
    if best in holes:
        text = text.removesuffix("없어요") + f"없고, {piece(board, holes[best].square)}도 못 나아가요"
    return text


def _guards(then: chess.Board, pawn: chess.Square) -> str | None:
    """그 폰을 누가 지키는가. 아무도 없거나 하나뿐일 때만 말한다."""
    side = then.color_at(pawn)
    if side is None or then.turn != side:
        return None
    guards = list(then.attackers(side, pawn))
    idle = skip(then)
    if idle is None:
        return None
    if not guards and best_exchange(idle, pawn) >= 80:
        return "지키는 기물이 없어서 그대로 두면 잡을 수 있어요"
    if len(guards) != 1 or then.piece_type_at(guards[0]) in (chess.PAWN, chess.KING) or best_exchange(idle, pawn) > 0:
        return None
    idle.remove_piece_at(guards[0])
    if not idle.is_valid() or best_exchange(idle, pawn) < 80:
        return None
    return f"지키는 기물이 {piece(then, guards[0])} 하나라서 이제 그 자리를 떠나기 어려워요"


def _opened(board: chess.Board, line: tuple[str, ...], file: int) -> str | None:
    """파일을 열면 좋은 까닭: 그 줄의 킹, 맞바꾼 뒤의 고립된 폰, 들어갈 수 있는 칸."""
    side, first = board.turn, chess.Move.from_uci(line[0])
    home, owner = board.king(not side), side_name(not side)
    told: list[str] = []
    if home is not None and chess.square_file(home) == file:
        text = f"{owner} 킹이 바로 이 파일에 서 있어요"
        then = board.copy(stack=False)
        then.push(first)
        for take in then.generate_legal_captures(to_mask=chess.BB_SQUARES[first.to_square]):
            if then.piece_type_at(take.from_square) != chess.PAWN:
                continue
            taken = then.copy(stack=False)
            taken.push(take)
            backs = [m for m in taken.generate_legal_captures(to_mask=chess.BB_SQUARES[first.to_square]) if taken.gives_check(m) and best_exchange(_after(taken, m), m.to_square) == 0]
            if backs:
                text += f". {owner}이 {josa(piece(then, take.from_square), '으로/로')} 잡으면 {josa(piece(taken, backs[0].from_square), '이/가')} 되잡으면서 체크해요"
                break
        told.append(text)
    weak = _left_alone(board, line)
    if weak is not None:
        told.append(f"{'잡지 않아도 ' if told and '잡으면' in told[0] else ''}맞바꾸고 나면 {owner}의 {josa(f'{chess.square_name(weak)} 폰', '은/는')} 고립된 폰이 돼요")
    if not told:
        then = board.copy(stack=False)
        for uci in line:
            move, mover = chess.Move.from_uci(uci), then.turn
            then.push(move)
            if mover == side and chess.square_file(move.to_square) == file and then.piece_type_at(move.to_square) in (chess.ROOK, chess.QUEEN):
                return _deep(then, move.to_square)
    return ". ".join(told) or None


def _after(board: chess.Board, move: chess.Move) -> chess.Board:
    then = board.copy(stack=False)
    then.push(move)
    return then


def _left_alone(board: chess.Board, line: tuple[str, ...]) -> chess.Square | None:
    """수순에서 폰을 맞바꾼 뒤 상대에게 새로 생기는 고립된 폰."""
    side, then, first = board.turn, board.copy(stack=False), chess.Move.from_uci(line[0])
    near = {first.to_square, *(s for s in _after(board, first).attacks(first.to_square) if board.piece_at(s) == chess.Piece(chess.PAWN, not side))}
    old = {w.square for w in weaknesses(board, not side) if w.kind is Kind.ISOLATED}
    swaps = 0
    for uci in line[:6]:
        move = chess.Move.from_uci(uci)
        swaps += then.is_capture(move) and move.to_square in near
        then.push(move)
        if swaps >= 2:
            new = [s for s in then.pieces(chess.PAWN, not side) if s in near and s not in old]
            alone: list[Weakness | None] = [pawn_weakness(then, s) for s in new]
            return next((w.square for w in alone if w is not None and w.kind is Kind.ISOLATED), None)
    return None


def _deep(then: chess.Board, rook: chess.Square) -> str | None:
    """파일을 따라 상대 진영의, 지키는 기물이 없는 칸까지 들어갈 수 있는가."""
    side = then.color_at(rook)
    if side is None:
        return None
    line = chess.SquareSet(chess.BB_FILES[chess.square_file(rook)])
    deep = [s for s in then.attacks(rook) & line if rank_of(s, side) >= 6 and then.color_at(s) != side and not then.attackers(not side, s)]
    if not deep:
        return None
    spot = min(deep, key=lambda s: rank_of(s, side))
    return f"{josa(chess.square_name(spot), '을/를')} 지키는 기물이 없어서 {josa(kind_name(then.piece_type_at(rook) or chess.ROOK), '이/가')} 거기까지 들어갈 수 있어요"


__all__ = ["because", "entry"]
