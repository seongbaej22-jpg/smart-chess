"""정답을 문장으로 옮긴다. 채점기가 바른 말을 알아듣는지 볼 때와, 틀린 답을 만드는 바탕으로 쓴다."""

from __future__ import annotations

import chess

from evals_cause.outlook.contract import Outlook
from evals_cause.outlook.facts import Facts, Kind, Support
from evals_cause.probe import josa
from evals_cause.review.words import NAMES, along

WORDS = {symbol: word for word, symbol in NAMES.items()}
_GONE = {Kind.QUEENS: "퀸", Kind.ROOKS: "룩", Kind.HEAVY: "기물", Kind.MINORS: "기물"}


def side(color: chess.Color) -> str:
    return "백" if color else "흑"


def call(board: chess.Board, square: str) -> str:
    piece = board.piece_at(chess.parse_square(square))
    assert piece is not None
    return f"{square} {WORDS[piece.symbol().upper()]}"


def causes(facts: Facts) -> list[Support]:
    """큰 까닭부터. 좋은 쪽 기물의 자리는 다른 까닭을 거드는 것이라 앞세우지 않는다."""
    return sorted((s for s in facts.supports if s.is_main and s.kind is not Kind.MINE), key=lambda s: -s.excess)


def denied(board: chess.Board, leader: chess.Color) -> list[tuple[str, list[str]]]:
    """좋은 쪽의 앞선 폰이 지켜서 상대 기물이 못 쓰는 칸."""
    found = []
    for pawn in board.pieces(chess.PAWN, leader):
        depth = chess.square_rank(pawn) if leader else 7 - chess.square_rank(pawn)
        goals = [s for s in board.attacks(pawn) if board.color_at(s) != leader]
        if depth >= 3 and goals:
            found.append((chess.square_name(pawn), [chess.square_name(s) for s in goals]))
    return found


def grounds(board: chess.Board, leader: chess.Color) -> list[str]:
    """참인 관계와 그 결과 둘. 폰이 지켜서 상대가 못 쓰는 칸이 먼저이고, 모자라면 갈 곳이 적은 상대 기물로 채운다."""
    bad = side(not leader)
    told = [
        f"{side(leader)}의 {p} 폰이 {josa(', '.join(goals), '을/를')} 지켜서 {bad} 기물이 그 칸을 못 써요."
        for p, goals in denied(board, leader)
    ]
    return [*told, *narrow(board, leader)][:2]


def narrow(board: chess.Board, leader: chess.Color) -> list[str]:
    """갈 수 있는 칸이 하나에서 셋뿐인 상대 기물."""
    told = []
    for square in chess.SquareSet(board.occupied_co[not leader]):
        if board.piece_type_at(square) in (chess.PAWN, chess.KING):
            continue
        free = [
            chess.square_name(s)
            for s in board.attacks(square)
            if board.color_at(s) == leader
            or board.color_at(s) is None
            and not any(board.piece_type_at(a) == chess.PAWN for a in board.attackers(leader, s))
        ]
        if 0 < len(free) <= 3:
            told.append(f"{josa(call(board, chess.square_name(square)), '은/는')} {', '.join(free)}로만 갈 수 있어요.")
    return sorted(told, key=len)


def bare(board: chess.Board, leader: chess.Color) -> list[str]:
    """맞지만 그래서 무엇이 좋은지는 없는 말 둘."""
    told = [f"{side(leader)}의 {p} 폰이 {josa(', '.join(goals), '을/를')} 지켜요." for p, goals in denied(board, leader)]
    for square in chess.SquareSet(board.occupied_co[leader]):
        if board.piece_type_at(square) in (chess.PAWN, chess.KING):
            continue
        guarded = [s for s in board.attacks(square) if board.color_at(s) == leader and board.piece_type_at(s) != chess.KING]
        if guarded:
            name = call(board, chess.square_name(square))
            told.append(f"{josa(name, '이/가')} {josa(chess.square_name(guarded[0]), '을/를')} 지켜요.")
    return told[:2]


def reason(facts: Facts, support: Support) -> str:
    board = chess.Board(facts.position.fen)
    good, bad = side(facts.leader), side(not facts.leader)
    if support.kind in _GONE:
        gone = _GONE[support.kind]
        return f"{josa(gone, '이/가')} 바뀌면 {good}의 공격이 약해져서, {good}은 {josa(gone, '을/를')} 바꾸지 않는 게 좋아요."
    if support.kind is Kind.TEMPO:
        return f"{good}은 서둘러야 해요."
    if support.kind is Kind.SPACE:
        return f"그래서 {bad} 기물이 갈 칸이 적어요."
    return f"{josa(call(board, support.square), '은/는')} 멀리 있어서 수비를 못 도와요."


def plan(facts: Facts) -> str:
    board = chess.Board(facts.position.fen)
    steps = [step for line in facts.lines for step in zip([board, *along(board, line)], line, strict=False)]
    view, uci = next((view, uci) for view, uci in steps if view.turn == facts.leader)
    return f"다음은 {josa(call(view, uci[:2]), '을/를')} {uci[2:4]}로 보내려고 해요."


def write(facts: Facts) -> Outlook:
    board = chess.Board(facts.position.fen)
    return Outlook(text=" ".join([*grounds(board, facts.leader), reason(facts, causes(facts)[0]), plan(facts)]))
