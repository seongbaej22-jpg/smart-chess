"""찾은 사실을 한국어 문장으로 옮긴다. 기물은 "e8 룩"처럼 칸과 함께 부른다."""

from __future__ import annotations

import chess

from app.analyzer.fact_extractor import PIECE_VALUES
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


def acts(board: chess.Board, move: str) -> str:
    """'e8 룩을 e2로 보내요', 'e8 룩으로 e4 나이트를 잡아요'."""
    return sent(board, move).removesuffix("서") + "요"


def given(board: chess.Board, move: str) -> str:
    """'e8 룩을 e2로 보내면', 'e8 룩으로 e4 나이트를 잡으면'."""
    text = sent(board, move)
    for end, when in (("잡아", "잡으면"), ("해서", "하면"), ("해", "하면")):
        if text.endswith(end):
            return text.removesuffix(end) + when
    return text + "면"


def spoils(board: chess.Board, haul: Haul) -> list[str]:
    """잡히는 기물의 이름. 둘이 넘으면 처음 것과 나머지 가운데 가장 큰 것만 댄다."""
    squares = list(haul.prey) if haul.settled else [] if haul.target is None else [haul.target]
    if len(squares) > 2:
        rest = max(squares[1:], key=lambda s: PIECE_VALUES[board.piece_type_at(s) or chess.PAWN])
        squares = [squares[0], rest]
    return [piece(board, square) for square in squares]


def loses(board: chess.Board, haul: Haul) -> str:
    """잡히는 쪽에서 본 말: 'f3 나이트를 잃고 폰만 얻어요'. 폰 몇 개만큼인지 세지 않고 오가는 기물을 그대로 댄다."""
    names = spoils(board, haul)
    if not names:
        return f"상대가 {josa(worth(haul), '을/를')} 얻어요"
    both = josa(names[0], "을/를") if len(names) == 1 else f"{josa(names[0], '과/와')} {josa(names[1], '을/를')}"
    if haul.swapped and haul.paid:
        both = f"맞바꾼 것을 빼고도 {both}"
    elif haul.swapped:
        mine, yours = (kind_name(kind) for kind in haul.swapped[0])
        both = f"{josa(mine, '을/를') if mine == yours else josa(mine, '과/와') + ' ' + josa(yours, '을/를')} 맞바꾸고 {both}"
    if not haul.settled or not haul.paid:
        return f"{both} 잃어요"
    if len(haul.paid) > 2:
        return f"{both} 잃고 그보다 적게 얻어요"
    back = [kind_name(kind) for kind in sorted(haul.paid, key=lambda k: -PIECE_VALUES[k])]
    return f"{both} 잃고 {back[0] if len(back) == 1 else josa(back[0], '과/와') + ' ' + back[1]}만 얻어요"


def told(board: chess.Board, move: str) -> str:
    """지난 일로: 'f7 폰으로 e6 비숍을 잡았어요'. 잡은 수에만 쓴다."""
    return sent(board, move).removesuffix("잡아") + "잡았어요"


def hit_together(board: chess.Board, move: str, haul: Haul) -> str | None:
    """조용한 수 하나로 내 기물 둘이 한꺼번에 걸렸을 때: 'c4 퀸과 d4 룩이 이중 공격을 받아'. 그중 하나를 잃을 때만 말한다.

    옮긴 기물 하나가 둘을 노리면 포크, 둘을 노리는 기물이 서로 다르면 이중 공격이다."""
    step = chess.Move.from_uci(move)
    if board.is_capture(step) or haul.target is None:
        return None
    then = board.copy(stack=False)
    then.push(step)
    mine, hit = then.turn, []
    for square in chess.SquareSet(then.occupied_co[mine] & ~then.pawns & ~then.kings):
        by = [s for s in then.attackers(not mine, square) if not then.is_pinned(not mine, s) or square in then.pin(not mine, s)]
        value = PIECE_VALUES[then.piece_type_at(square) or chess.PAWN]
        if by and (not then.is_attacked_by(mine, square) or min(PIECE_VALUES[then.piece_type_at(s) or chess.PAWN] or 10_000 for s in by) < value):
            hit.append((square, by))
    if len(hit) != 2 or haul.target not in (square for square, _ in hit):
        return None
    if not any(step.to_square in by for _, by in hit):
        return None
    hit.sort(key=lambda h: -PIECE_VALUES[then.piece_type_at(h[0]) or chess.PAWN])
    names = f"{josa(piece(then, hit[0][0]), '과/와')} {josa(piece(then, hit[1][0]), '이/가')}"
    return f"{names} {'포크에 걸려' if all(step.to_square in by for _, by in hit) else '이중 공격을 받아'}"


def ways_out(board: chess.Board, square: chess.Square) -> set[chess.Square]:
    """그 칸의 기물이 잃지 않고 갈 수 있는 칸. 판에서 바로 보이는 것만 센다."""
    kind, side = board.piece_type_at(square), board.color_at(square)
    if kind is None or side is None:
        return set()
    now, found = board.copy(stack=False), set()
    now.turn, now.ep_square = side, None
    for move in now.legal_moves:
        if move.from_square != square:
            continue
        then = now.copy(stack=False)
        then.push(move)
        by = then.attackers(not side, move.to_square)
        cheap = any(0 < PIECE_VALUES[then.piece_type_at(s) or chess.PAWN] < PIECE_VALUES[kind] for s in by)
        if not by or (not cheap and then.is_attacked_by(side, move.to_square)):
            found.add(move.to_square)
    return found


def shut_in(board: chess.Board, move: str) -> list[tuple[chess.Square, str]]:
    """상대의 조용한 수가 갈 길을 막아, 이제 갈 곳이 많아야 하나인 내 기물과 그것을 부르는 말: 'h7 비숍의 퇴로를 끊고'.

    체크는 다른 까닭으로 수가 줄므로 세지 않는다. 정말 잡으러 오는지는 부르는 쪽이 확인한다."""
    step = chess.Move.from_uci(move)
    if board.is_capture(step) or board.gives_check(step):
        return []
    then = board.copy(stack=False)
    then.push(step)
    found: list[tuple[int, chess.Square, str]] = []
    for square in chess.SquareSet(board.occupied_co[not board.turn] & ~board.pawns & ~board.kings):
        left = ways_out(then, square)
        if len(left) <= 1 and ways_out(board, square) - left:
            name = piece(board, square)
            found.append((len(left), square, f"{josa(name, '을/를')} 가두고" if not left else f"{name}의 퇴로를 끊고"))
    return [(square, text) for _, square, text in sorted(found)]


_CENTER = (chess.D4, chess.E4, chess.D5, chess.E5)


def role(board: chess.Board, square: chess.Square, moved: bool = False) -> str | None:
    """그 칸의 기물이 지금 하는 일 하나: '이 나이트는 중앙의 d4와 e5를 지키고 있어요'. 판에서 바로 보이는 것만 말한다.

    moved면 방금 그 칸으로 옮긴 기물이라, 어느 칸에서 하는 일인지 함께 말한다."""
    kind, side = board.piece_type_at(square), board.color_at(square)
    if kind is None or side is None or kind in (chess.KING, chess.QUEEN):
        return None  # 퀸은 까닭을 대지 않아도 크다
    me, reach = f"이 {josa(kind_name(kind), '은/는')}", board.attacks(square)
    if moved:
        me = f"{josa(chess.square_name(square), '으로/로')} 옮긴 {josa(kind_name(kind), '은/는')}"
    worth_more = [s for s in reach & board.occupied_co[not side] if PIECE_VALUES[board.piece_type_at(s) or chess.PAWN] > PIECE_VALUES[kind]]
    if worth_more:
        prey = max(worth_more, key=lambda s: PIECE_VALUES[board.piece_type_at(s) or chess.PAWN])
        return f"{me} {josa(piece(board, prey), '을/를')} 겨누고 있어요"
    for other in reach & board.occupied_co[side] & ~board.kings:
        if board.attackers(side, other) == chess.SquareSet([square]) and board.is_attacked_by(not side, other):
            return f"{me} {josa(piece(board, other), '을/를')} 혼자 지키고 있어요"
    king = board.king(side)
    if kind in (chess.PAWN, chess.KNIGHT, chess.BISHOP) and king is not None and king not in _WAY_OUT:
        if chess.square_distance(king, square) == 1:
            return f"{me} 내 {piece(board, king)} 앞을 막아 주고 있어요"
    if kind is chess.ROOK:
        file = chess.square_file(square)
        if not board.pawns & chess.BB_FILES[file]:
            return f"{me} 열린 {chess.FILE_NAMES[file]}파일을 잡고 있어요"
        return None
    center = [chess.square_name(s) for s in _CENTER if s in reach and board.color_at(s) is not (not side)]
    if center:
        names = josa(center[0], "을/를") if len(center) == 1 else f"{josa(center[0], '과/와')} {josa(center[1], '을/를')}"
        return f"{me} 중앙의 {names} 지키고 있어요"
    return None


_WAY_OUT = (chess.E1, chess.D1, chess.E8, chess.D8)  # 아직 가운데에 선 킹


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
        names = spoils(board, haul)
        if len(names) == 2 and haul.target == haul.prey[0]:
            return f"{josa(target, '을/를')} 잡고 이어서 {names[1]}까지 잡으려고"
        return f"{josa(target, '을/를')} 잡으려고"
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
