"""코치가 든 근거가 판에서 사실인지, truth.py의 독립 계산으로 판정한다."""

from __future__ import annotations

from collections.abc import Callable

import chess

from evals import truth
from evals.answer import Evidence

# 판의 모양만으로는 참거짓을 가릴 수 없는 개념. 사실 점수에 넣지 않는다.
UNDECIDABLE = frozenset({"dynamic", "equal"})


def holds(evidence: Evidence, board: chess.Board, *, forced_mate: bool = False) -> bool | None:
    """근거가 판에서 사실이면 True, 틀리면 False, 판정할 수 없으면 None."""
    concept = evidence.concept
    if concept in UNDECIDABLE:
        return None
    if concept == "mate_threat":
        return forced_mate
    if evidence.side not in truth.SIDES or evidence.favors not in truth.SIDES:
        return False
    rule = _RULES.get(concept)
    if rule is None:
        return None
    return rule(board, evidence, truth.color_of(evidence.side), truth.color_of(evidence.favors))


def named_pieces(evidence: Evidence, board: chess.Board) -> frozenset[str]:
    """근거가 가리키는, side의 기물(폰과 킹 제외)이 선 칸."""
    owner = truth.color_of(evidence.side)
    return frozenset(
        name
        for name in evidence.squares
        if board.color_at(square := chess.parse_square(name)) == owner
        and board.piece_type_at(square) not in (chess.PAWN, chess.KING)
    )


Rule = Callable[[chess.Board, Evidence, chess.Color, chess.Color], bool | None]


def _marks(finder: Callable[[chess.Board, chess.Color], frozenset[str]]) -> Rule:
    """LED로 짚은 칸 가운데 하나가 실제로 그 특징을 가졌는지 본다."""

    def rule(board: chess.Board, e: Evidence, owner: chess.Color, _: chess.Color) -> bool:
        return bool(finder(board, owner) & e.squares)

    return rule


def _open_file(board: chess.Board, e: Evidence, owner: chess.Color, _: chess.Color) -> bool:
    return any(not f.blockers and f.attacker in e.squares for f in truth.king_files(board, owner))


def _blocked_file(board: chess.Board, e: Evidence, owner: chess.Color, _: chess.Color) -> bool:
    named = e.squares | set(e.blockers)
    return any(f.blockers and named & set(f.blockers) for f in truth.king_files(board, owner))


def _king_safety(board: chess.Board, _: Evidence, owner: chess.Color, __: chess.Color) -> bool:
    return (
        truth.missing_shield(board, owner) >= 1
        or len(truth.king_zone_attackers(board, owner)) >= 2
        or any(not f.blockers for f in truth.king_files(board, owner))
    )


def _king_center(board: chess.Board, _: Evidence, owner: chess.Color, __: chess.Color) -> bool:
    file = chess.square_file(truth.king_square(board, owner))
    return 2 <= file <= 5 and truth.castling_state(board, owner) != "castled"


def _bad_bishop(board: chess.Board, e: Evidence, owner: chess.Color, _: chess.Color) -> bool:
    total = len(board.pieces(chess.PAWN, owner))
    for square in board.pieces(chess.BISHOP, owner):
        if chess.square_name(square) not in e.squares:
            continue
        if (
            2 * len(truth.same_color_pawns(board, square)) >= total
            or len(truth.reachable(board, square)) <= 4
        ):
            return True
    return False


def _activity(board: chess.Board, e: Evidence, owner: chess.Color, favors: chess.Color) -> bool | None:
    """활발하다는 기물이 상대의 같은 기물 평균보다 좁거나, 답답하다는 기물이 더 넓으면 틀렸다."""
    verdicts = []
    for square in map(chess.parse_square, named_pieces(e, board)):
        kind = board.piece_type_at(square)
        assert kind is not None
        rivals = [len(truth.reachable(board, s)) for s in board.pieces(kind, not owner)]
        if rivals:
            gap = len(truth.reachable(board, square)) - sum(rivals) / len(rivals)
            verdicts.append(gap >= 0 if owner == favors else gap <= 0)
    return any(verdicts) if verdicts else None


def _pin(board: chess.Board, e: Evidence, _: chess.Color, favors: chess.Color) -> bool:
    return any(p.pinner in e.squares and p.pinned in e.squares for p in truth.pins(board, not favors))


def positions(board: chess.Board, e: Evidence) -> list[chess.Board]:
    """지금 판과, 근거에 딸린 시연 수순을 따라간 국면들."""
    view = chess.Board(e.demo_fen) if e.demo_fen is not None else board.copy()
    boards = [board, view.copy()]
    for uci in e.demo:
        move = chess.Move.from_uci(uci)
        if move not in view.legal_moves:
            break
        view.push(move)
        boards.append(view.copy())
    return boards


def _fork(board: chess.Board, e: Evidence, _: chess.Color, favors: chess.Color) -> bool:
    """지금이나 시연 수순의 한 국면에서, 두 기물을 함께 노리는 기물이 있는지."""
    return any(
        truth.fork_squares(b, s)
        for b in positions(board, e)
        for s in chess.SquareSet(b.occupied_co[favors])
    )


def _outpost(board: chess.Board, e: Evidence, _: chess.Color, favors: chess.Color) -> bool:
    """전초기지에 선 기물이거나, 상대 폰이 못 지키는 약한 칸을 충분한 기물로 노리는 경우."""
    return bool((truth.outposts(board, favors) | truth.holes(board, favors)) & e.squares)


def _hanging(board: chess.Board, e: Evidence, _: chess.Color, favors: chess.Color) -> bool:
    return bool(truth.hanging(board, not favors) & e.squares) or _demo_gain(board, e, favors) > 0


def _material(board: chess.Board, e: Evidence, _: chess.Color, favors: chess.Color) -> bool:
    lead = truth.material_lead(board) * (1 if favors == chess.WHITE else -1)
    return lead > 0 or _demo_gain(board, e, favors) > 0


def _demo_gain(board: chess.Board, e: Evidence, favors: chess.Color) -> int:
    """시연 수순이 끝났을 때 favors가 번 기물 가치."""
    view = chess.Board(e.demo_fen) if e.demo_fen is not None else board.copy()
    start = truth.material(view, favors) - truth.material(view, not favors)
    for uci in e.demo:
        move = chess.Move.from_uci(uci)
        if move not in view.legal_moves:
            return 0
        view.push(move)
    return truth.material(view, favors) - truth.material(view, not favors) - start


def _trapped(board: chess.Board, e: Evidence, owner: chess.Color, _: chess.Color) -> bool:
    """안전하게 갈 칸이 하나도 없는 기물. 시연 수순에서 갇히는 것도 포함한다."""
    return any(
        truth.trapped(b, s) or not _safe_exits(b, s)
        for b in positions(board, e)
        for s in map(chess.parse_square, e.squares)
        if b.color_at(s) == owner and b.piece_type_at(s) not in (chess.PAWN, chess.KING)
    )


def _safe_exits(board: chess.Board, square: chess.Square) -> int:
    piece = board.piece_at(square)
    if piece is None:
        return 0
    view = truth.seen_from(board, piece.color)
    safe = 0
    for move in list(view.legal_moves):
        if move.from_square == square:
            view.push(move)
            safe += truth.exchange(view, move.to_square) == 0
            view.pop()
    return safe


def _space(board: chess.Board, _: Evidence, __: chess.Color, favors: chess.Color) -> bool:
    return any(
        measure(board, favors) > measure(board, not favors)
        for measure in (truth.pawn_front, truth.enemy_half_control)
    )


def _center_pawns(board: chess.Board, color: chess.Color) -> int:
    return len(board.pieces(chess.PAWN, color) & truth.CENTER)


def _center(board: chess.Board, _: Evidence, __: chess.Color, favors: chess.Color) -> bool:
    return any(
        measure(board, favors) > measure(board, not favors)
        for measure in (_center_pawns, truth.center_attacks)
    )


def _development(board: chess.Board, _: Evidence, __: chess.Color, favors: chess.Color) -> bool:
    return len(truth.undeveloped(board, not favors)) > len(truth.undeveloped(board, favors))


def _mobility(board: chess.Board, _: Evidence, __: chess.Color, favors: chess.Color) -> bool:
    """둘 수 있는 수가 더 많거나, 앞에서 안전하게 누르는 칸이 더 많아야 한다."""
    return truth.legal_move_count(board, favors) > truth.legal_move_count(board, not favors) or len(
        truth.army_forward(board, favors)
    ) > len(truth.army_forward(board, not favors))


_RULES: dict[str, Rule] = {
    "isolated_pawn": _marks(truth.isolated_pawns),
    "doubled_pawn": _marks(truth.doubled_pawns),
    "backward_pawn": _marks(truth.backward_pawns),
    "passed_pawn": _marks(truth.passed_pawns),
    "outpost": _outpost,
    "cross_fire": lambda b, e, _, favors: bool(
        truth.shared_targets(b, favors) & (set(e.aimed[:1]) or e.squares)
    ),
    "rook_open_file": _marks(truth.rooks_on_open_files),
    "rook_seventh": _marks(truth.rooks_on_seventh),
    "open_file": _open_file,
    "blocked_file": _blocked_file,
    "king_safety": _king_safety,
    "king_center": _king_center,
    "castling": lambda b, _, owner, __: truth.castling_state(b, owner) != "castled",
    "bad_bishop": _bad_bishop,
    "bishop_pair": lambda b, _, __, favors: truth.bishop_pair(b, favors),
    "pin": _pin,
    "fork": _fork,
    "back_rank": lambda b, _, owner, __: truth.back_rank_weak(b, owner),
    "trapped_piece": _trapped,
    "hanging_piece": _hanging,
    "material": _material,
    "space": _space,
    "center": _center,
    "development": _development,
    "mobility": _mobility,
    "piece_activity": _activity,
}
