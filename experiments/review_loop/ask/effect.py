"""말과 판이 함께 쓰는 낱말.

의도, 걱정, 반박은 모두 "누가 무엇을 하게 된다" 또는 "못 하게 된다"로 옮길 수 있다. 여기서는 그 "무엇"을 여섯 가지 관계로만
나타내고, 부정은 따로 둔다. 그래서 '지킨다'는 '상대가 못 잡는다'이고, '막는다'는 '상대가 거기 못 선다'이다.
관계마다 어떤 수가 그것을 이루는지를 판만 보고 정하므로, 말로 한 의도를 엔진에 물을 수 있다.

약한 칸, 뒤처진 폰, 공간은 새 관계가 아니라 관계에 붙는 이름이다. 이름이 붙으면 판이 그 이름의 정의(concept.py)에 맞는지도 잰다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, exchange_gain
from app.coach.korean import josa
from experiments.review_loop.ask.terms import Term, called_at, holds, subject
from experiments.review_loop.evidence import after
from experiments.review_loop.outlook.see import side_name
from experiments.review_loop.words import kind_name, piece

SOUND = 80  # 이만큼은 남아야 잡아서 얻었다고 한다


class Relation(StrEnum):
    TAKES = "takes"  # square의 기물을 잡아서 얻는다
    HITS = "hits"  # square의 기물을 새로 공격한다. 킹이면 그 둘레를 겨눈다
    STANDS = "stands"  # square에 잡히지 않게 선다
    OPENS = "opens"  # file에서 제 폰을 치우거나, 제 폰이 없는 file에 룩이나 퀸을 놓는다
    TRADES = "trades"  # kind끼리 맞바꾼다
    CASTLES = "castles"
    BECOMES = "becomes"  # term이라는 이름이 square에서 새로 맞게 된다. 체스 용어로 말한 의도는 모두 이것으로 잰다


class Idea(StrEnum):
    HOLE = "hole"  # 약한 칸에 나이트나 비숍이 선다
    BACKWARD = "backward"  # 뒤처진 폰을 공격하거나 잡거나, 못 나오게 한다
    SPACE = "space"  # square까지 폰을 밀어 상대 기물이 쓰던 칸을 빼앗는다


@dataclass(frozen=True)
class Effect:
    relation: Relation
    who: chess.Color  # 그 일을 하는 쪽
    square: chess.Square | None = None
    kind: chess.PieceType | None = None
    file: int | None = None
    never: bool = False  # 그 일이 일어나지 않게 한다
    idea: Idea | None = None  # 그 일을 부르는 이름
    term: Term | None = None  # 그 일의 대상을 부르는 체스 용어. BECOMES면 그 용어가 맞게 되는 것 자체가 그 일이다


def true_at(effect: Effect, board: chess.Board) -> bool:
    """effect가 부르는 용어가 이 판에서 맞는가."""
    assert effect.term is not None
    weak = effect.term.good is False  # 킹처럼 편 전체를 부르는 약점은 그 일을 당하는 쪽의 것이다
    found = subject(effect.term, board, effect.square, (effect.who ^ weak) if effect.term.where == "king" else None if effect.term.where == "piece" else effect.who)
    return found is not None and holds(effect.term, board, *found)


def happens(effect: Effect, board: chess.Board, move: chess.Move) -> bool:
    """effect.who가 board에서 move를 두면 그 일이 일어나는가. never는 따지지 않는다."""
    if effect.relation is Relation.CASTLES:
        return board.is_castling(move)
    spot, mover = effect.square, board.piece_type_at(move.from_square)
    if effect.relation is Relation.TAKES:
        return move.to_square == spot and board.is_capture(move) and effect.kind in (None, mover) and exchange_gain(board, move) >= SOUND
    if effect.relation is Relation.TRADES:
        return board.is_capture(move) and board.piece_type_at(move.to_square) == effect.kind == mover and best_exchange(after(board, move.uci()), move.to_square) > 0
    if effect.relation is Relation.STANDS:
        if move.to_square != spot or effect.kind not in (None, mover):
            return False
        if effect.idea is Idea.HOLE and effect.kind is None and mover not in (chess.KNIGHT, chess.BISHOP):
            return False
        return not _hangs(board, move)
    then = after(board, move.uci())
    if effect.relation is Relation.BECOMES:
        return not true_at(effect, board) and true_at(effect, then) and not _hangs(board, move)
    if effect.relation is Relation.HITS:
        if spot is None or then.color_at(spot) != (not effect.who) or effect.kind not in (None, mover) or _hangs(board, move):
            return False
        if then.piece_type_at(spot) == chess.KING:
            zone = chess.SquareSet(chess.BB_KING_ATTACKS[spot]) | chess.SquareSet([spot])
            return bool((then.attacks(move.to_square) & zone) - board.attacks(move.from_square))
        return bool(then.attackers(effect.who, spot) - board.attackers(effect.who, spot))
    assert effect.file is not None
    lane = chess.SquareSet(chess.BB_FILES[effect.file])
    if then.pieces(chess.PAWN, effect.who) & lane or _hangs(board, move):
        return False
    heavy = then.piece_type_at(move.to_square) in (chess.ROOK, chess.QUEEN) and move.to_square in lane and move.from_square not in lane
    return heavy or bool(board.pieces(chess.PAWN, effect.who) & lane)


def chances(effect: Effect, board: chess.Board) -> list[chess.Move]:
    """board에서 effect.who가 바로 그 일을 할 수 있는 수."""
    return [m for m in board.legal_moves if happens(effect, board, m)] if board.turn == effect.who else []


def helps(effect: Effect, board: chess.Board, move: chess.Move) -> bool:
    """그 일을 바로 이루지는 않아도 거드는가. 노리는 칸을 함께 겨누거나, 앞의 제 기물 뒤에서 받쳐 준다."""
    if effect.square is None or effect.never:
        return False
    then = after(board, move.uci())
    spot, mover = move.to_square, then.piece_type_at(move.to_square)
    for own in chess.SquareSet(then.occupied_co[effect.who] & (then.queens | then.rooks | then.bishops)):
        if own != spot and mover != chess.PAWN:
            then.remove_piece_at(own)
    return effect.square in then.attacks(spot) and effect.square not in board.attacks(move.from_square)


def _hangs(board: chess.Board, move: chess.Move) -> bool:
    """둔 기물을 잃는가. 잡은 것을 빼고 센다."""
    got = 0 if not board.is_capture(move) else PIECE_VALUES[board.piece_type_at(move.to_square) or chess.PAWN]
    return best_exchange(after(board, move.uci()), move.to_square) > got


def said(effect: Effect, board: chess.Board) -> str:
    """그 일을 부르는 말의 줄기: '백이 c6 폰을 잡'. 뒤에 '는'이나 '지 못하게 하려는'을 붙인다."""
    who = josa(side_name(effect.who), "이/가")
    actor = f"{side_name(effect.who)}의 {josa(kind_name(effect.kind), '이/가')}" if effect.kind else who
    spot = effect.square
    if effect.idea is Idea.SPACE:
        return f"{who} {'' if spot is None else f'{chess.square_name(spot)}까지 폰을 밀어 '}공간을 넓히"
    if effect.idea is Idea.HOLE:
        return f"{actor} 약한 칸 {josa(chess.square_name(spot or 0), '을/를')} 차지하"
    if effect.idea is Idea.BACKWARD and effect.relation is Relation.STANDS:
        return f"{who} 뒤처진 폰을 {josa(chess.square_name(spot or 0), '으로/로')} 밀"
    if effect.relation is Relation.BECOMES:
        assert effect.term is not None
        name, weak = josa(effect.term.name, "을/를"), effect.term.good is False
        if spot is not None and effect.term.where == "cell":
            return f"{who} {josa(called_at(effect.term, spot), '을/를')} {josa(effect.term.name, '으로/로')} 만들"
        cell = "" if spot is None or effect.term.where == "king" else f"{chess.square_name(spot)}에 "
        # 칸을 댔는데 아직 비어 있으면 누구의 기물이 설지 모르므로 상대의 것이라고 말하지 않는다.
        owner = not effect.who if weak and spot is None else effect.who if spot is None or board.piece_at(spot) is None else board.color_at(spot)
        return f"{who} {side_name(not effect.who)}에게 {cell}{name} 남기" if weak and owner != effect.who else f"{who} {cell}{name} 만들"
    late = "뒤처진 " if effect.idea is Idea.BACKWARD else f"{effect.term.name}인 " if effect.term is not None else ""
    match effect.relation:
        case Relation.TAKES:
            return f"{actor} {late}{josa(piece(board, spot), '을/를')} 잡"
        case Relation.HITS:
            return f"{actor} {late}{josa(piece(board, spot), '을/를')} 공격하"
        case Relation.STANDS:
            return f"{actor} {josa(chess.square_name(spot or 0), '으로/로')} 가"
        case Relation.OPENS:
            return f"{who} {josa(chess.FILE_NAMES[effect.file or 0] + '파일', '을/를')} 열"
        case Relation.TRADES:
            return f"{who} {josa(kind_name(effect.kind or chess.QUEEN), '을/를')} 맞바꾸"
        case Relation.CASTLES:
            return f"{who} 캐슬링하"


def wish(effect: Effect, board: chess.Board) -> str:
    """의도로 말한다: '백이 c6 폰을 잡으려는', '흑의 나이트가 d3으로 가지 못하게 하려는'."""
    stem = said(effect, board)
    if effect.never:
        return f"{stem}지 못하게 하려는"
    return stem + ("으려는" if _closed(stem) and not stem.endswith(("열", "밀", "만들")) else "려는")


def done(effect: Effect, board: chess.Board) -> str:
    """뒤에 '수 있어요'를 붙이는 말: '백이 c6 폰을 잡을'."""
    stem = said(effect, board)
    if stem.endswith(("열", "밀", "만들")):
        return stem
    return stem + "을" if _closed(stem) else stem[:-1] + chr(ord(stem[-1]) + 8)


def _closed(stem: str) -> bool:
    return (ord(stem[-1]) - ord("가")) % 28 != 0


__all__ = ["SOUND", "Effect", "Idea", "Relation", "chances", "done", "happens", "helps", "said", "true_at", "wish"]
