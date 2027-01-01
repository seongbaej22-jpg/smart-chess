"""찾은 사실을 한국어 문장으로 옮긴다. 기물은 "e8 룩"처럼 칸과 함께 부른다."""

from __future__ import annotations

import chess

from app.analyzer.position_factors import FactorKind, side_of
from app.coach.korean import KIND_KO, josa, kind_of
from experiments.review_loop.evidence import Haul, Prize


def piece(board: chess.Board, square: chess.Square | None) -> str:
    """판에 있는 기물의 이름. 그 칸이 비었으면 칸 이름만 말한다."""
    if square is None:
        return "기물"
    kind = board.piece_type_at(square)
    name = chess.square_name(square)
    return name if kind is None else f"{name} {KIND_KO[kind_of(kind)]}"


def kind_name(kind: chess.PieceType) -> str:
    return KIND_KO[kind_of(kind)]


def worth(haul: Haul) -> str:
    """얻는 기물의 크기."""
    if haul.taken == chess.QUEEN and haul.amount >= 500:
        return "퀸"
    if haul.taken == chess.ROOK and haul.amount >= 400:
        return "룩"
    if haul.taken == chess.ROOK and haul.amount >= 150:
        return "룩과 작은 기물의 차이"
    if haul.taken in (chess.KNIGHT, chess.BISHOP) and 250 <= haul.amount <= 450:
        return kind_name(haul.taken)
    if haul.taken is None and haul.amount >= 700:
        return "새 퀸 하나"
    if 550 <= haul.amount <= 720:
        return "기물 두 개"
    if haul.amount > 950:
        return "기물 여러 개"
    pawns = max(1, round(haul.amount / 100))
    return "폰 하나" if pawns == 1 else f"폰 {pawns}개만큼의 기물"


def sent(board: chess.Board, move: str) -> str:
    """'e8 룩을 e2로 보내', 'e8 룩으로 e4 나이트를 잡아'."""
    step = chess.Move.from_uci(move)
    if board.is_castling(step):
        return "캐슬링해서"
    who, to = piece(board, step.from_square), chess.square_name(step.to_square)
    if board.is_capture(step):
        prey = piece(board, step.to_square) if board.piece_at(step.to_square) else f"{to}에서 폰"
        return f"{josa(who, '으로/로')} {josa(prey, '을/를')} 잡아"
    if step.promotion:
        return f"{josa(who, '을/를')} {to}에서 {josa(kind_name(step.promotion), '으로/로')} 승격해"
    return f"{josa(who, '을/를')} {josa(to, '으로/로')} 보내"


def done(board: chess.Board, move: str) -> str:
    """내 수의 이름: 'e2 비숍을 f3으로 옮긴 수'."""
    step = chess.Move.from_uci(move)
    if board.is_castling(step):
        return "캐슬링"
    who, to = piece(board, step.from_square), chess.square_name(step.to_square)
    if board.is_capture(step):
        prey = piece(board, step.to_square) if board.piece_at(step.to_square) else f"{to}에서 폰"
        return f"{josa(who, '으로/로')} {josa(prey, '을/를')} 잡은 수"
    return f"{josa(who, '을/를')} {josa(to, '으로/로')} 옮긴 수"


def aim(board: chess.Board, haul: Haul, whose: str = "내") -> str | None:
    """얻으려는 것: '내 e4 나이트를 잡으려고 해요'의 앞부분. 말로 옮길 수 없으면 None."""
    target = f"{whose} {piece(board, haul.target)}"
    if haul.prize is Prize.MATE:
        return f"{josa(target, '을/를')} 메이트하려고"
    if haul.prize is Prize.MATERIAL:
        if haul.target is None or board.piece_at(haul.target) is None:
            return f"{josa(worth(haul), '을/를')} 벌려고"
        return f"{josa(target, '을/를')} 잡아 {josa(worth(haul), '을/를')} 벌려고"
    return shape(board, haul, whose)


def can(goal: str) -> str:
    """'압박하려고' → '압박할 수 있어요'."""
    stem = goal.removesuffix("려고")
    final = (ord(stem[-1]) - ord("가")) % 28
    return (stem if final else stem[:-1] + chr(ord(stem[-1]) + 8)) + " 수 있어요"


def shape(board: chess.Board, haul: Haul, whose: str = "내") -> str | None:
    """판의 모양으로 얻는 것. whose는 얻는 쪽의 상대를 부르는 말이다."""
    factor = haul.factor
    assert factor is not None
    ours = factor.side is side_of(haul.side)  # 얻는 쪽이 가진 좋은 것인가, 상대가 떠안은 나쁜 것인가
    ref = next(iter(factor.pieces), None)
    name = "" if ref is None else piece(board, haul.hunter if ours else haul.target)  # 지금 판에서 부를 수 있는 자리로
    hit = "" if haul.other is None else piece(board, haul.other)
    match factor.kind:
        case FactorKind.KING_FILE:
            return f"열린 {factor.file}파일로 {whose} 킹을 압박하려고" if factor.file else f"{whose} 킹 쪽 파일을 열려고"
        case FactorKind.KING_ATTACK:
            return f"{whose} 킹 쪽에 기물을 모아 공격하려고"
        case FactorKind.KING_CENTER:
            return f"{whose} 킹이 캐슬링하지 못하게 하려고"
        case FactorKind.PAWN_SHIELD:
            return f"{whose} 킹 앞의 폰을 무너뜨리려고"
        case FactorKind.BACK_RANK:
            return f"맨 뒤 줄에 갇힌 {whose} 킹을 노리려고"
        case FactorKind.PASSED_PAWN if ours and ref is not None:
            return f"{josa(name, '을/를')} 막기 어려운 통과 폰으로 만들려고"
        case FactorKind.ISOLATED_PAWN | FactorKind.DOUBLED_PAWN | FactorKind.BACKWARD_PAWN if not ours and ref is not None:
            how = {FactorKind.ISOLATED_PAWN: "고립시켜", FactorKind.DOUBLED_PAWN: "겹치게 해"}.get(factor.kind, "뒤처지게 해")
            return f"{whose} {josa(name, '을/를')} {how} 약점으로 만들려고"
        case FactorKind.OUTPOST if ours and ref is not None:
            return f"{josa(name, '을/를')} 쫓아낼 수 없는 {ref.square}에 두려고"
        case FactorKind.BAD_BISHOP | FactorKind.PASSIVE_PIECE | FactorKind.TRAPPED_PIECE if not ours and ref is not None:
            return f"{whose} {josa(name, '을/를')} 갇히게 하려고"
        case FactorKind.BISHOP_PAIR if ours:
            return "비숍 한 쌍을 얻으려고"
        case FactorKind.ROOK_FILE if ours and factor.file:
            tail = f"{whose} {josa(hit, '을/를')} 누르려고" if hit else "차지하려고"
            return f"열린 {josa(factor.file + '파일', '을/를')} 잡아 {tail}" if hit else f"열린 {josa(factor.file + '파일', '을/를')} {tail}"
        case FactorKind.ROOK_SEVENTH if ours and ref is not None:
            return f"{KIND_KO[ref.kind]}을 {whose} 진영 깊이 들여보내려고"
        case FactorKind.WEAK_SQUARE if factor.key_square:
            return f"약한 칸 {josa(factor.key_square, '을/를')} 차지하려고"
        case FactorKind.CROSS_FIRE if not ours and ref is not None:
            return f"{whose} {josa(name, '을/를')} 여러 기물로 함께 겨누려고"
        case FactorKind.PIN if hit:
            return f"{whose} {josa(hit, '을/를')} 핀으로 묶으려고"
        case FactorKind.CENTER_SPACE if ours:
            return "중앙을 넓게 차지하려고"
        case _:
            return None
