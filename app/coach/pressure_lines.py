"""타깃과 화력(TargetPressure)을 말로 옮긴다.

근거를 "무엇이 열려 있다"는 이름표로 끝내지 않고 "어디로 무엇을 누가 겨누고, 상대는 왜 버티기
어려운가"로 말한다. 칸, 기물, 숫자는 모두 TargetPressure와 판에서 다시 세어 쓴다.
"""

from __future__ import annotations

from collections.abc import Sequence

import chess

from app.analyzer.activity import activity_of, escape_squares, forward_squares, turns_to_reach
from app.analyzer.evidence import EvidenceItem
from app.analyzer.fact_extractor import PIECE_VALUES
from app.analyzer.position_factors import Factor, FactorKind, is_undeveloped, own_view, side_of
from app.analyzer.pressure import (
    OFFICERS,
    TargetPressure,
    attackers_of,
    king_zone,
    tied_defenders,
)
from app.coach.concept_cards import Physics
from app.coach.korean import KIND_KO, SIDE_KO, fit, fits_beat, josa, kind_of, other
from app.core.schemas import PieceKind, PieceRef, Side


def claims(board: chess.Board, factor: Factor, proof: TargetPressure) -> tuple[str, ...]:
    """근거 하나를 한두 문장으로. 첫 문장은 겨누는 모습, 둘째는 상대가 버티기 어려운 까닭이다."""
    first = headline(board, factor, proof)
    if factor.kind is FactorKind.BAD_BISHOP:
        return tuple(filter(None, (first, _wall(board, factor))))
    if factor.kind is FactorKind.DEVELOPMENT:
        ready = _ready(board, factor.favors)
        rival = SIDE_KO[factor.favors]
        return (first, f"{rival}은 벌써 나이트와 비숍 {ready}개가 나와 있어요.") if ready >= 2 else (first,)
    if factor.kind is FactorKind.PRESSURE_POINT:
        now = None if not proof.one_ply else tie_line(board, factor, proof) or _holding(board, proof)
        return tuple(filter(None, (first, now)))
    if factor.kind is FactorKind.ROOK_SEVENTH and proof.metrics["cages_king"]:
        return (first,)
    if factor.kind in _WEAK_PAWNS and (coming := _against(proof, proof.target_squares[0])):
        return (first, _one_move_away(board, coming, spot(board, proof.target_squares[0])))
    if factor.kind in _SELF_EXPLAINED or not (proof.target_squares and proof.attackers):
        return (first,)
    second = strain(board, factor, proof)
    return (first,) if second is None else (first, second)


_WEAK_PAWNS = (FactorKind.ISOLATED_PAWN, FactorKind.DOUBLED_PAWN, FactorKind.BACKWARD_PAWN)
# 첫 문장이 이미 결과까지 말하거나, 겨누는 칸의 수비를 세는 것이 뜻이 없는 근거
_SELF_EXPLAINED = (
    FactorKind.PIN,
    FactorKind.PASSED_PAWN,
    FactorKind.CHECKMATE,
    FactorKind.BACK_RANK,
    FactorKind.FORK,
    FactorKind.SKEWER,
    FactorKind.DISCOVERED_ATTACK,
    FactorKind.HANGING_PIECE,
    FactorKind.TRAPPED_PIECE,
    FactorKind.CENTER_SPACE,
    FactorKind.MOBILITY,
)


def headline(board: chess.Board, factor: Factor, proof: TargetPressure) -> str:
    """근거 하나를 요약한 한 문장."""
    side, rival = SIDE_KO[factor.side], SIDE_KO[other(factor.side)]
    piece = name(factor.pieces[0]) if factor.pieces else ""
    target = proof.target_squares[0] if proof.target_squares else ""
    goal = spot(board, target) if target else ""
    # 근거에 적힌 공격 기물 전체가 아니라, 바로 이 타깃을 실제로 겨누는 기물만 이름을 부른다
    hunter = _hunter(board, target, factor.favors) if target else ""
    aimed = bool(hunter)
    match factor.kind:
        case FactorKind.MATERIAL:
            return material(factor)
        case FactorKind.CROSS_FIRE:
            return fit(
                f"{josa(team(board, factor, proof), '이/가')} {side} {josa(goal, '을/를')} 함께 겨눠요."
            )
        case FactorKind.PRESSURE_POINT if not proof.one_ply:
            taker = _cheapest(board, target, factor.favors)
            return fit(f"{josa(taker, '이/가')} {side} {josa(goal, '을/를')} 바로 잡으면 이득이에요.")
        case FactorKind.PRESSURE_POINT:
            return _one_move_away(board, proof, goal)
        case FactorKind.WEAK_SQUARE if goal != target:
            holder = josa(goal.removeprefix(f"{target} "), "이/가")
            return fit(
                f"{rival} 폰이 못 지키는 {target}에 {side} {holder} 자리 잡았어요.",
                f"{rival} 폰이 못 지키는 {target}에 {holder} 서 있어요.",
            )
        case FactorKind.WEAK_SQUARE:
            verb = "겹쳐요" if len(factor.pieces) > 1 else "들어갈 수 있어요"
            return fit(
                f"{rival} 폰이 못 지키는 {goal}에 {josa(team(board, factor, proof), '이/가')} {verb}.",
                f"{rival} 폰이 못 지키는 {goal}에 {side} 화력이 겹쳐요.",
            )
        case FactorKind.KING_ATTACK:
            if proof.metrics["overlapped_squares"]:
                return fit(
                    f"{josa(team(board, factor, proof), '이/가')} {side} 킹 옆 {goal}에 겹쳐 꽂혀요.",
                    f"{rival} 화력이 {side} 킹 옆 {goal}에 겹쳐 꽂혀요.",
                )
            zone = king_zone(board, factor.side is Side.WHITE)
            if zone is not None and len(zone.attackers) == 2:
                names = _joined([spot(board, chess.square_name(s)) for s in zone.attackers])
                return fit(
                    f"{josa(names, '이/가')} {side} 킹과 둘레 칸을 겨눠요.",
                    f"{josa(names, '이/가')} {side} 킹과 둘레를 겨눠요.",
                )
            return f"폰을 빼고 {rival} 기물 {factor.amount}개가 {side} 킹과 둘레 칸을 겨눠요."
        case FactorKind.KING_FILE if factor.blockers:
            attacker = josa(name(factor.others[0]), "이/가")
            return fit(
                f"{attacker} {side} 킹 쪽 줄에 있지만 아직 막혀 있어요.",
                f"{attacker} {side} 킹 쪽에 있지만 아직 막혔어요.",
            )
        case FactorKind.KING_FILE:
            attacker = josa(name(factor.others[0]), "이/가")
            where = f"{side} 킹을" if factor.amount else f"{side} 킹 옆 {josa(goal, '을/를')}"
            assert factor.file is not None
            half = board.pawns & chess.BB_FILES[chess.FILE_NAMES.index(factor.file)]
            state = "반열린" if half else "열린"
            return fit(f"{state} {factor.file}파일에서 {attacker} {where} 겨눠요.")
        case FactorKind.PAWN_SHIELD if aimed:
            return fit(
                f"{side} 킹 앞 {target}에 방패 폰이 없고 {josa(hunter, '이/가')} 겨눠요.",
                f"방패 폰이 없는 {side} 킹 앞 {target}에 {josa(hunter, '이/가')} 겨눠요.",
            )
        case FactorKind.PAWN_SHIELD:
            return f"{side} 킹 앞 {target}에 방패가 되어 줄 폰이 없어요."
        case FactorKind.KING_CENTER if aimed and target == factor.pieces[0].square:
            return fit(f"캐슬링 못 한 {side} 킹을 {josa(hunter, '이/가')} 직접 겨눠요.")
        case FactorKind.KING_CENTER if aimed:
            return fit(
                f"캐슬링 못 한 {side} 킹 옆 {josa(goal, '을/를')} {josa(hunter, '이/가')} 겨눠요.",
                f"캐슬링 못 한 {side} 킹 옆을 {josa(hunter, '이/가')} 겨눠요.",
            )
        case FactorKind.KING_CENTER if factor.pieces[0].square[0] == "f":
            return f"{side} 킹이 캐슬링을 못 하고 구석의 룩을 가두고 있어요."
        case FactorKind.KING_CENTER:
            return f"{side} 킹이 캐슬링하지 못하고 가운데 남아 있어요."
        case FactorKind.BACK_RANK:
            return f"{side} 킹이 첫 줄에 갇혀 있어서 위험해요."
        case FactorKind.ROOK_SEVENTH if proof.metrics["cages_king"]:
            king = josa(f"{rival} {goal}", "을/를")
            return fit(
                f"7번째 줄의 {josa(piece, '이/가')} {king} 맨 뒤 줄에 가뒀어요.",
                f"{josa(piece, '이/가')} {king} 맨 뒤 줄에 가뒀어요.",
            )
        case FactorKind.ROOK_SEVENTH:
            way = f"열린 {factor.file}파일로" if factor.file else f"{factor.amount}번째 줄까지"
            return fit(
                f"{way} 들어온 {josa(piece, '이/가')} {josa(goal, '을/를')} 겨눠요.",
                f"{way} 들어온 {piece}이 {josa(goal, '을/를')} 겨눠요.",
            )
        case FactorKind.ROOK_FILE:
            return fit(
                f"열린 {factor.file}파일에서 {josa(piece, '이/가')} {josa(goal, '을/를')} 겨눠요."
            )
        case FactorKind.PASSED_PAWN if proof.blockers:
            wall = f"{proof.blockers[0].square} {KIND_KO[proof.blockers[0].piece]}"
            return fit(
                f"통과 폰인 {side} {josa(piece, '을/를')} {josa(wall, '이/가')} 막고 있어요."
            )
        case FactorKind.PASSED_PAWN:
            return fit(
                f"{side} {josa(piece, '은/는')} 막을 폰이 없어 {goal}까지 갈 수 있어요.",
                f"{side} {josa(piece, '은/는')} 막을 폰이 없는 통과 폰이에요.",
            )
        case FactorKind.ISOLATED_PAWN if aimed:
            return fit(f"옆 폰이 없는 {side} {josa(piece, '을/를')} {josa(hunter, '이/가')} 겨눠요.")
        case FactorKind.ISOLATED_PAWN:
            return f"{side}의 {piece}은 옆에 자기편 폰이 없는 고립 폰이에요."
        case FactorKind.DOUBLED_PAWN if aimed:
            return fit(f"겹쳐 선 {side} {josa(piece, '을/를')} {josa(hunter, '이/가')} 겨눠요.")
        case FactorKind.DOUBLED_PAWN:
            return f"{side}은 {factor.file}파일에 폰이 겹쳐 있어요."
        case FactorKind.BACKWARD_PAWN if aimed:
            return fit(f"뒤처진 {side} {josa(piece, '을/를')} {josa(hunter, '이/가')} 겨눠요.")
        case FactorKind.BACKWARD_PAWN if guard := _hunter(
            board, proof.target_squares[1], factor.favors
        ):
            return fit(
                f"뒤처진 {side} {josa(piece, '은/는')} 한 칸 나가면 {guard}에게 잡혀요.",
                f"{side} {josa(piece, '은/는')} 한 칸 나가면 {guard}에게 잡혀요.",
            )
        case FactorKind.BACKWARD_PAWN:
            return f"{side}의 {piece}은 앞 칸이 막혀 나가지 못해요."
        case FactorKind.OUTPOST if aimed:
            return fit(
                f"{josa(piece, '은/는')} 폰에 쫓기지 않으며 {josa(goal, '을/를')} 겨눠요.",
                f"{josa(piece, '은/는')} 안 쫓기며 {josa(goal, '을/를')} 겨눠요.",
            )
        case FactorKind.OUTPOST:
            return fit(f"{side} {josa(piece, '은/는')} 폰으로 쫓아낼 수 없는 칸에 있어요.")
        case FactorKind.BAD_BISHOP:
            return f"{side}의 {josa(piece, '은/는')} 자기 폰들에 길이 막혔어요."
        case FactorKind.PASSIVE_PIECE | FactorKind.WEAK_PIECE:
            return _idle(board, factor)
        case FactorKind.STRONG_PIECE if aimed:
            return fit(f"{side} {josa(piece, '이/가')} {josa(goal, '을/를')} 겨누고 있어요.")
        case FactorKind.STRONG_PIECE:
            ahead = activity_of(board, chess.parse_square(factor.pieces[0].square)).forward
            if ahead:
                return fit(f"{side} {josa(piece, '은/는')} {ahead[0]}까지 안전하게 나갈 수 있어요.")
            return fit(f"{side} {josa(piece, '은/는')} 자리를 지키며 제 몫을 해요.")
        case FactorKind.TRAPPED_PIECE:
            return f"{side}의 {josa(piece, '이/가')} 도망갈 곳 없이 갇혀 있어요."
        case FactorKind.HANGING_PIECE if stuck := _pinned_guard(board, proof, factor.favors):
            return stuck
        case FactorKind.HANGING_PIECE:
            return f"{side}의 {josa(piece, '을/를')} 지키는 기물이 하나도 없어요."
        case FactorKind.BISHOP_PAIR:
            return f"{side}만 비숍 두 개로 양쪽 색 칸을 다 겨눠요."
        case FactorKind.PIN:
            pinned, behind = (name(ref) for ref in factor.others[:2])
            return fit(
                f"{josa(piece, '이/가')} {josa(pinned, '을/를')} {behind} 앞에 묶었어요.",
                f"{josa(piece, '이/가')} {josa(pinned, '을/를')} {KIND_KO[factor.others[1].kind]} 앞에 묶었어요.",
            )
        case FactorKind.FORK:
            return fit(
                f"{josa(piece, '이/가')} 기물 {len(factor.others)}개를 함께 노리는 포크가 있어요.",
                f"{josa(piece, '으로/로')} 거는 포크가 있어요.",
            )
        case FactorKind.SKEWER:
            return fit(f"{josa(piece, '이/가')} 한 줄에 선 두 기물을 꿰뚫어요.")
        case FactorKind.DISCOVERED_ATTACK:
            return fit(f"{piece}의 길을 열며 공격하는 수가 있어요.")
        case FactorKind.DEVELOPMENT:
            return f"{side}은 시작 칸에서 못 나온 기물이 {len(factor.pieces)}개예요."
        case FactorKind.CENTER_SPACE if len(proof.target_squares) >= 2:
            first, second = proof.target_squares[:2]
            return fit(
                f"{side}이 {josa(first, '과/와')} {josa(second, '을/를')} 눌러 {rival}이 나오기 어려워요."
            )
        case FactorKind.CENTER_SPACE:
            return f"{side}이 중앙에서 더 많은 칸을 누르고 있어요."
        case FactorKind.MOBILITY:
            mine, theirs = (len(forward_squares(board, s is Side.WHITE)) for s in (factor.side, other(factor.side)))
            if mine > theirs:
                return f"앞에서 누르는 칸이 {side} {mine}개, {rival} {theirs}개예요."
            return f"{side} 기물들이 {rival}보다 더 앞에서 일하고 있어요."
        case FactorKind.CHECKMATE:
            return f"{side} 킹이 체크메이트를 피할 수 없는 상태예요."
        case FactorKind.TACTIC:
            return f"이어지는 수순에서 {side}이 폰 {factor.amount // 100}개만큼 벌어요."


def material(factor: Factor) -> str:
    side, kinds = SIDE_KO[factor.side], list(dict.fromkeys(factor.surplus))
    if not factor.deficit and len(kinds) == 1:
        count = len(factor.surplus)
        amount = "하나" if count == 1 else f"{count}개"
        return f"{side}이 {josa(KIND_KO[kinds[0]], '을/를')} {amount} 더 가지고 있어요."
    return f"기물 가치로는 {side}이 폰 {factor.amount // 100}개만큼 앞서 있어요."


# 상대 기물이 할 일을 못 하는 것이 요점이라 '압박'이라고 하면 어색한 근거
_BETTER_PLACED = (
    FactorKind.PASSIVE_PIECE,
    FactorKind.WEAK_PIECE,
    FactorKind.MOBILITY,
    FactorKind.CENTER_SPACE,
    FactorKind.PASSED_PAWN,
)


def bound_material(factor: Factor, reason: Factor, *, pressed: bool = True) -> str:
    """기물 차이보다 형세가 훨씬 좋을 때. 바로 이어지는 근거(reason)와 한 이야기로 묶는다."""
    side = SIDE_KO[factor.side]
    more = "자리까지 더 좋아요" if reason.kind in _BETTER_PLACED else "압박까지 겹쳤어요"
    if not pressed:  # 아직 겨누는 기물이 없는 약점이다
        more = f"{SIDE_KO[other(factor.side)]}에게 약점도 있어요"
    if factor.surplus and set(factor.surplus) == {PieceKind.PAWN} and not factor.deficit:
        count = "하나" if len(factor.surplus) == 1 else f"{len(factor.surplus)}개"
        return f"{side}은 폰 {count} 앞선 데다 {more}."
    return f"{side}은 기물도 앞선 데다 {more}."


def _wall(board: chess.Board, factor: Factor) -> str | None:
    """나쁜 비숍의 앞 대각선에 바로 선 자기 폰."""
    square, color = chess.parse_square(factor.pieces[0].square), factor.side is Side.WHITE
    pawns = board.attacks(square) & board.pieces(chess.PAWN, color)
    ahead = [s for s in pawns if own_view(s, color)[1] > own_view(square, color)[1]]
    if not ahead:
        return None
    names = [spot(board, chess.square_name(s)) for s in sorted(ahead, key=lambda s: own_view(s, color))]
    return f"{josa(_joined(names), '이/가')} 앞쪽 대각선을 막고 서 있어요."


def _ready(board: chess.Board, side: Side) -> int:
    color = side is Side.WHITE
    minors = board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color)
    return sum(not is_undeveloped(board, s) for s in minors)


def outweighed_material(factor: Factor, reason: Factor, *, pressed: bool = True) -> str:
    """기물은 적은데 형세가 좋을 때."""
    more = "자리가 더 좋아요" if reason.kind in _BETTER_PLACED else "압박이 더 커요"
    if not pressed:
        more = "약점이 더 커요"
    return f"기물은 {SIDE_KO[factor.side]}이 더 많지만 {more}."


def _idle(board: chess.Board, factor: Factor) -> str:
    square, color = chess.parse_square(factor.pieces[0].square), factor.side is Side.WHITE
    piece, side = josa(name(factor.pieces[0]), "은/는"), SIDE_KO[factor.side]
    if ahead := activity_of(board, square).forward:
        return fit(f"{side}의 {piece} 앞에서 누르는 칸이 {len(ahead)}개뿐이에요.")
    rank = own_view(square, color)[1]
    if any(own_view(s, color)[1] > rank for s in escape_squares(board, square)):
        return fit(
            f"{side}의 {piece} 중앙이나 적진에 갈 안전한 칸이 없어요.",
            f"{side}의 {piece} 중앙이나 적진에 바로 못 가요.",
        )
    return fit(f"{side}의 {piece} 앞으로 나갈 안전한 칸이 없어요.")


# --- 상대가 버티기 어려운 까닭 ---------------------------------------------------------


def strain(board: chess.Board, factor: Factor, proof: TargetPressure) -> str | None:
    """묶인 수비, 막힌 캐슬링, 모자란 수비 가운데 판에서 확인되는 첫 번째 것."""
    rival = SIDE_KO[other(factor.favors)]
    for metric, kind in (("stops_long_castling", "긴"), ("stops_short_castling", "짧은")):
        if proof.metrics.get(metric):
            home = next(s for s in proof.target_squares if s[1] in "18" and s[0] in "cdfg")
            return fit(f"{josa(home, '을/를')} 겨눠서 {rival}은 {kind} 캐슬링을 못 해요.")
    return tie_line(board, factor, proof) or count_line(board, proof, factor.favors)


def tie_line(board: chess.Board, factor: Factor, proof: TargetPressure) -> str | None:
    """수비에 묶인 기물 하나. 폰보다 큰 기물이 묶인 것을 먼저 말한다."""
    by = factor.favors is Side.WHITE
    held = [
        (board.piece_type_at(guard) not in OFFICERS, order, own_view(guard, by), guard, goal)
        for order, goal in enumerate(proof.target_squares)
        for guard in tied_defenders(board, chess.parse_square(goal), by)
        if chess.square_name(guard) not in proof.target_squares  # 자기도 타깃이면 지키는 처지가 아니다
    ]
    if not held:
        return None
    *_, guard, goal = min(held)
    keeper = josa(spot(board, chess.square_name(guard)), "은/는")
    return fit(
        f"{keeper} {josa(spot(board, goal), '을/를')} 지키느라 묶여 있어요.",
        f"{keeper} {josa(goal, '을/를')} 지키느라 묶였어요.",
    )


def count_line(board: chess.Board, proof: TargetPressure, favors: Side) -> str | None:
    """주 타깃을 겨누는 수와 지키는 수. 수비가 더 많으면 약점이라고 할 수 없으므로 말하지 않는다."""
    hits, guards = proof.metrics["attacker_count"], proof.metrics["defender_count"]
    if not hits or guards > hits:
        return None
    goal = proof.target_squares[0]
    owner = board.color_at(chess.parse_square(goal))
    if owner is not None and side_of(owner) is favors:
        # 이미 차지한 칸이다. 지키는 쪽이 아니라 쫓아낼 상대가 있는지를 말한다
        rival = SIDE_KO[other(favors)]
        return None if guards else f"지금 {goal}을 겨누는 {rival} 기물은 하나도 없어요."
    if stuck := _pinned_guard(board, proof, favors):
        return stuck
    if len(board.attackers(favors is Side.WHITE, chess.parse_square(goal))) > hits:
        return None  # 핀에 묶인 공격 기물이 섞여 있으면 수를 견주어 말하지 않는다
    if not guards:
        return f"지금 {josa(spot(board, goal), '을/를')} 지키는 기물은 없어요."
    if guards == hits == 1:
        return None  # 하나씩이면 흔한 모습이라 어려운 까닭이 되지 않는다
    if guards == hits:
        return f"{goal} 공격이 {hits}개, 수비도 {guards}개라 여유가 없어요."
    return f"{goal} 공격은 {hits}개인데 수비는 {guards}개뿐이에요."


def _pinned_guard(board: chess.Board, proof: TargetPressure, favors: Side) -> str | None:
    """주 타깃을 지키는 것처럼 보이지만 핀에 묶여 되잡지 못하는 기물."""
    goal, color = chess.parse_square(proof.target_squares[0]), favors is not Side.WHITE
    stuck = [s for s in board.attackers(color, goal) if goal not in board.pin(color, s)]
    if not stuck:
        return None
    keeper = josa(spot(board, chess.square_name(stuck[0])), "은/는")
    return fit(
        f"{josa(proof.target_squares[0], '을/를')} 지키는 {keeper} 핀에 묶여 되잡지 못해요.",
        f"{proof.target_squares[0]} 수비인 {keeper} 핀에 묶여 있어요.",
    )


# --- 한 수 앞의 위협 ---------------------------------------------------------------


def _against(proof: TargetPressure, target: str) -> TargetPressure | None:
    """target 하나를 노리는 한 수만 남긴 증명. 그런 수가 없으면 None."""
    only = proof.model_copy(
        update={
            "reinforcer_moves": tuple(m for m in proof.reinforcer_moves if m.target == target),
            "remover_moves": tuple(m for m in proof.remover_moves if m.target == target),
        }
    )
    return only if only.one_ply else None


def _one_move_away(board: chess.Board, proof: TargetPressure, goal: str) -> str:
    """지금은 버티는 타깃을 무너뜨리는 한 수. 엔진이 실제로 두는 수가 있으면 그 수를 말한다."""
    coming = proof.one_ply[0]
    origin, landing = coming.move[:2], coming.move[2:4]
    mover, held = josa(spot(board, origin), "이/가"), josa(goal, "을/를")
    if coming.guard == landing:
        guard = josa(spot(board, landing), "을/를")
        return fit(f"{mover} {guard} 잡으면 {held} 못 지켜요.")
    if coming.guard is not None:
        guard = josa(spot(board, coming.guard), "을/를")
        return fit(
            f"{mover} {josa(landing, '으로/로')} 가서 {guard} 쫓으면 {held} 못 지켜요.",
            f"{landing}에서 {guard} 쫓으면 {held} 못 지켜요.",
        )
    prey = board.piece_at(chess.parse_square(landing)) is not None
    step = f"{josa(spot(board, landing), '을/를')} 잡으면" if prey else f"{josa(landing, '으로/로')} 가면"
    if coming.wins:
        return fit(f"{mover} {step} {josa(goal, '이/가')} 버티지 못해요.")
    return fit(f"{mover} {step} {goal} 공격이 수비보다 많아져요.")


def _holding(board: chess.Board, proof: TargetPressure) -> str | None:
    hits, guards = proof.metrics["attacker_count"], proof.metrics["defender_count"]
    if not guards:
        return None
    return fit(f"지금은 {spot(board, proof.target_squares[0])} 공격 {hits}개를 수비 {guards}개로 버텨요.")


# --- 판에서 일어나는 물리 원리 ----------------------------------------------------------


def physics_line(board: chess.Board, item: EvidenceItem, physics: Physics) -> str | None:
    """원리가 지금 판에서 실제로 일어나는 모습 하나. 확인되는 것이 없으면 None."""
    factor, proof = item.factor, item.target_pressure
    by = item.favors is Side.WHITE
    lines = {
        Physics.TRADE_DOWN: lambda: _what_remains(factor),
        Physics.DENIAL: lambda: _denied(board, proof, by),
        Physics.TEMPO: lambda: _too_slow(board, proof, by),
        Physics.TIE_DOWN: lambda: tie_line(board, factor, proof),
    }
    order = [physics, *(p for p in (Physics.TIE_DOWN, Physics.DENIAL) if p is not physics)]
    found = (lines[p]() for p in order)
    return next((text for text in found if text is not None and fits_beat(text)), None)


def _what_remains(factor: Factor) -> str | None:
    if factor.kind is not FactorKind.MATERIAL or factor.deficit or set(factor.surplus) != {PieceKind.PAWN}:
        return None
    return f"나머지를 다 바꾸면 {SIDE_KO[factor.side]} 폰 {len(factor.surplus)}개가 더 남아요."


def _denied(board: chess.Board, proof: TargetPressure, by: chess.Color) -> str | None:
    """상대 기물이 나오고 싶어도, 나오면 잡히는 타깃 칸."""
    for goal in proof.target_squares:
        square = chess.parse_square(goal)
        guards = attackers_of(board, square, by)
        if board.piece_at(square) is not None or not guards:
            continue
        for runner in attackers_of(board, square, not by):
            if board.piece_type_at(runner) in OFFICERS and square not in escape_squares(board, runner):
                mover = josa(spot(board, chess.square_name(runner)), "이/가")
                keeper = spot(board, chess.square_name(guards[0]))
                return f"{mover} {josa(goal, '으로/로')} 나오면 {keeper}에게 잡혀요."
    return None


def _too_slow(board: chess.Board, proof: TargetPressure, by: chess.Color) -> str | None:
    """주 타깃을 지키러 오는 데 가장 오래 걸리는 상대 기물."""
    if not proof.target_squares or not proof.attackers:
        return None
    goal = chess.parse_square(proof.target_squares[0])
    trips = [
        (turns, own_view(square, by), square)
        for kind in OFFICERS
        for square in board.pieces(kind, not by)
        if square != goal and (turns := turns_to_reach(board, square, goal)) is not None
    ]
    if not trips or max(trips)[0] < 2:
        return None
    turns, _, square = max(trips)
    keeper = josa(spot(board, chess.square_name(square)), "은/는")
    return f"{keeper} {josa(proof.target_squares[0], '을/를')} 지키러 오는 데 {turns}수 걸려요."


# --- 이름 ----------------------------------------------------------------------


def name(ref: PieceRef) -> str:
    return f"{ref.square} {KIND_KO[ref.kind]}"


def spot(board: chess.Board, square: str) -> str:
    """기물이 있으면 'a6 폰', 빈칸이면 'a6'."""
    kind = board.piece_type_at(chess.parse_square(square))
    return square if kind is None else f"{square} {KIND_KO[kind_of(kind)]}"


def team(board: chess.Board, factor: Factor, proof: TargetPressure) -> str:
    """주 타깃을 겨누는 기물들. 둘까지는 이름을 부르고, 더 많으면 센다."""
    by = factor.favors is Side.WHITE
    goal = chess.parse_square(proof.target_squares[0])
    names = [
        spot(board, chess.square_name(s))
        for s in attackers_of(board, goal, by)
        if board.piece_type_at(s) != chess.KING
    ]
    return _joined(names) if len(names) <= 2 else f"{SIDE_KO[factor.favors]} 기물 {len(names)}개"


def _joined(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{josa(names[0], '과/와')} {names[1]}"


def _hunter(board: chess.Board, target: str, side: Side) -> str:
    """target을 지금 실제로 겨누는 side의 첫 기물. 없으면 빈 말."""
    found = attackers_of(board, chess.parse_square(target), side is Side.WHITE)
    return spot(board, chess.square_name(found[0])) if found else ""


def _cheapest(board: chess.Board, target: str, side: Side) -> str:
    """target을 겨누는 side의 기물 가운데 가장 싼 것. 교환은 싼 기물부터 하기 때문이다."""
    found = attackers_of(board, chess.parse_square(target), side is Side.WHITE)
    price = {s: PIECE_VALUES[board.piece_type_at(s) or chess.PAWN] or 10_000 for s in found}
    return spot(board, chess.square_name(min(found, key=lambda s: price[s])))
