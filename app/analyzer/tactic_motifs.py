"""기물을 얻거나 메이트로 끝나는 엔진 수순에서 전술의 이름을 찾는다.

모양만 있는 전술에는 이름을 붙이지 않는다. 수순에서 실제로 잡힌 기물을 되짚어, 그 기물이
왜 잡혔는지를 판에서 확인한 것만 포크, 스큐어, 무방비 기물 등으로 부른다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import chess

from app.analyzer.activity import escape_squares
from app.analyzer.fact_extractor import PIECE_VALUES, find_pins, fork_targets
from app.analyzer.position_factors import (
    Factor,
    FactorKind,
    king_escapes,
    piece_ref,
    side_of,
)
from app.analyzer.pressure import attackers_of
from app.core.schemas import PieceKind, PieceRef

_SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)
_MIN_GAIN_CP = 100


@dataclass(frozen=True)
class _Step:
    before: chess.Board
    move: chess.Move
    captured: PieceRef | None


def line_steps(board: chess.Board, line: Sequence[str]) -> list[_Step]:
    view, steps = board.copy(stack=False), []
    for uci in line:
        move = chess.Move.from_uci(uci)
        captured = None
        if view.is_capture(move):
            square = move.to_square
            if view.is_en_passant(move):
                square = chess.square(
                    chess.square_file(move.to_square), chess.square_rank(move.from_square)
                )
            captured = piece_ref(view, square)
        steps.append(_Step(view.copy(stack=False), move, captured))
        view.push(move)
    return steps


def line_gain_cp(board: chess.Board, line: Sequence[str], side: chess.Color) -> int:
    """수순이 끝났을 때 side가 얻은 기물 가치. 잃었으면 음수다."""
    view = board.copy(stack=False)
    start = _balance(view, side)
    for uci in line:
        view.push(chess.Move.from_uci(uci))
    return _balance(view, side) - start


def mate_factor(board: chess.Board, line: Sequence[str], white_mate_in: int) -> Factor:
    """강제 메이트. 첫 줄에 갇힌 킹을 룩이나 퀸이 잡으면 백랭크 메이트라고 부른다."""
    winner = white_mate_in > 0
    king = board.king(not winner)
    kind, key = FactorKind.CHECKMATE, None
    others: tuple[PieceRef, ...] = ()
    steps = line_steps(board, line)
    if steps:
        end = steps[-1].before.copy(stack=False)
        end.push(steps[-1].move)
        last = steps[-1].move.to_square
        if end.is_checkmate() and end.turn != winner:
            key = chess.square_name(last)
            home = 7 if winner else 0
            mated = end.king(not winner)
            if (
                mated is not None
                and chess.square_rank(mated) == home == chess.square_rank(last)
                and end.piece_type_at(last) in (chess.ROOK, chess.QUEEN)
                and not king_escapes(end, not winner)
            ):
                kind = FactorKind.BACK_RANK
        first = next((s for s in steps if s.before.turn == winner), None)
        if first is not None and (ref := _at_root(board, steps, first)) is not None:
            others = (ref,)
    return Factor(
        kind=kind,
        side=side_of(not winner),
        good=False,
        pieces=(piece_ref(board, king),) if king is not None else (),
        others=others,
        key_square=key,
        amount=abs(white_mate_in),
        weight_cp=10_000,
        engine_cp=10_000,
    )


def tactic_factor(
    board: chess.Board, line: Sequence[str], winner: chess.Color, gain_cp: int
) -> Factor | None:
    """winner가 line에서 기물을 얻는 까닭. 이득이 작으면 None, 이름을 못 붙이면 TACTIC."""
    if gain_cp < _MIN_GAIN_CP:
        return None
    steps = line_steps(board, line)
    wins = [
        (PIECE_VALUES[_type(step.captured)], -ply)
        for ply, step in enumerate(steps)
        if step.captured is not None and step.before.turn == winner
    ]
    if not wins:
        return None
    ply = -max(wins)[1]
    prey = steps[ply].captured
    assert prey is not None
    found = (
        _fork(board, steps, ply, winner)
        or _along_line(board, steps, ply, winner)
        or _pin(board, steps, ply, prey)
        or _loose(board, steps, ply, winner, prey)
    )
    if found is None or not _on_board(board, found):
        found = Factor(
            kind=FactorKind.TACTIC,
            side=side_of(winner),
            good=True,
            others=(prey,) if _root_square(steps, ply) is not None else (),
            weight_cp=gain_cp,
        )
    return found.model_copy(update={"amount": gain_cp, "weight_cp": gain_cp, "engine_cp": gain_cp})


def _on_board(board: chess.Board, factor: Factor) -> bool:
    """수순 도중에 옮겨 온 기물은 아직 그 칸에 없다. 그런 기물의 이름은 말할 수 없다."""
    return all(
        board.piece_at(chess.parse_square(ref.square)) is not None
        and piece_ref(board, chess.parse_square(ref.square)) == ref
        for ref in (*factor.pieces, *factor.others)
    )


def _fork(
    board: chess.Board, steps: list[_Step], ply: int, winner: chess.Color
) -> Factor | None:
    """잡기 직전에 그 기물이 둘 이상을 노리고 있었는지."""
    if ply < 1:
        return None
    hunter, view = steps[ply].move.from_square, steps[ply - 1].before
    if view.color_at(hunter) != winner:
        return None
    targets = fork_targets(view, hunter)
    if chess.square_name(steps[ply].move.to_square) not in {t.square for t in targets}:
        return None
    planted = steps[ply - 2] if ply >= 2 and steps[ply - 2].move.to_square == hunter else None
    actor = _at_root(board, steps, planted) if planted else _ref_if(board, hunter, winner)
    if actor is None:
        return None
    if planted is None and not {t.square for t in targets} <= {
        t.square for t in fork_targets(board, hunter)
    }:
        return None  # 수순 도중에 앞 기물이 비켜야 둘을 노리게 된다. 지금 노리고 있다고 하면 틀린 말이다
    return Factor(
        kind=FactorKind.FORK,
        side=side_of(winner),
        good=True,
        pieces=(actor,),
        others=tuple(targets),
        key_square=chess.square_name(hunter),
        weight_cp=0,
    )


def _along_line(
    board: chess.Board, steps: list[_Step], ply: int, winner: chess.Color
) -> Factor | None:
    """앞의 기물이 비켜서 뒤가 잡혔으면 스큐어, 내 기물이 비키며 열린 공격이면 디스커버드 어택."""
    step = steps[ply]
    if ply < 1 or step.before.piece_type_at(step.move.from_square) not in _SLIDERS:
        return None
    path = chess.SquareSet.between(step.move.from_square, step.move.to_square)
    view, reply = steps[ply - 1].before, steps[ply - 1].move
    hunter = view.piece_at(step.move.from_square)
    if hunter is None or hunter.color != winner or step.captured is None:
        return None
    front = chess.SquareSet(path & view.occupied)
    value = PIECE_VALUES[_type(step.captured)]
    if len(front) == 1 and reply.from_square in front:
        kind = view.piece_type_at(reply.from_square)
        if kind is not None and (kind == chess.KING or PIECE_VALUES[kind] >= value):
            actor = (
                _at_root(board, steps, steps[ply - 2])
                if ply >= 2 and steps[ply - 2].move.to_square == step.move.from_square
                else _ref_if(board, step.move.from_square, winner)
            )
            if actor is not None:
                return Factor(
                    kind=FactorKind.SKEWER,
                    side=side_of(winner),
                    good=True,
                    pieces=(actor,),
                    others=(piece_ref(view, reply.from_square), step.captured),
                    key_square=chess.square_name(step.move.from_square),
                    weight_cp=0,
                )
    if ply >= 2 and steps[ply - 2].move.from_square in path:
        opener = _at_root(board, steps, steps[ply - 2])
        behind = _ref_if(board, step.move.from_square, winner)
        # 판에서 앞 기물 하나만 비키면 곧바로 닿을 때만 말할 수 있다. 다른 기물도 비켜야 했다면 아니다.
        if (
            opener is not None
            and behind is not None
            and path & board.occupied == chess.SquareSet([chess.parse_square(opener.square)])
        ):
            return Factor(
                kind=FactorKind.DISCOVERED_ATTACK,
                side=side_of(winner),
                good=True,
                pieces=(behind, opener),
                others=(step.captured,),
                key_square=chess.square_name(steps[ply - 2].move.to_square),
                weight_cp=0,
            )
    return None


def _pin(
    board: chess.Board, steps: list[_Step], ply: int, prey: PieceRef
) -> Factor | None:
    if _root_square(steps, ply) is None:
        return None
    for pin in find_pins(board):
        if pin.pinned == prey:
            return Factor(
                kind=FactorKind.PIN,
                side=pin.pinner.side,
                good=True,
                pieces=(pin.pinner,),
                others=(pin.pinned, pin.behind),
                weight_cp=0,
            )
    return None


def _loose(
    board: chess.Board, steps: list[_Step], ply: int, winner: chess.Color, prey: PieceRef
) -> Factor | None:
    """지금 자리에서 그대로 잡히는 기물. 지키는 기물이 없거나 도망갈 곳이 없는 경우다.

    킹 앞에 묶여 되잡지 못하는 기물은 지키는 기물로 세지 않는다.
    """
    root = _root_square(steps, ply)
    pawn = prey.kind is PieceKind.PAWN
    if root is None or (pawn and _gain_is_shared(steps, ply)):
        return None
    hunters = attackers_of(board, root, winner)
    guards = attackers_of(board, root, not winner)
    if hunters and not guards:
        kind = FactorKind.HANGING_PIECE
    elif not pawn and not escape_squares(board, root):
        kind = FactorKind.TRAPPED_PIECE
    else:
        return None
    return Factor(
        kind=kind,
        side=side_of(not winner),
        good=False,
        pieces=(prey,),
        others=tuple(piece_ref(board, s) for s in hunters),
        weight_cp=0,
    )


def _gain_is_shared(steps: list[_Step], ply: int) -> bool:
    """폰 하나를 잡는 동안 다른 기물도 오갔으면 그 폰이 이득의 까닭이라고 하기 어렵다."""
    return any(step.captured is not None for i, step in enumerate(steps) if i != ply)


def _root_square(steps: list[_Step], ply: int) -> chess.Square | None:
    """ply에서 잡힌 기물이 처음부터 그 자리에 있었으면 그 칸."""
    square = steps[ply].move.to_square
    if any(step.move.to_square == square for step in steps[:ply]):
        return None
    captured = steps[ply].captured
    return chess.parse_square(captured.square) if captured is not None else None


def _at_root(board: chess.Board, steps: list[_Step], step: _Step) -> PieceRef | None:
    """step에서 움직인 기물이 수순을 시작하기 전에 있던 자리."""
    square = step.move.from_square
    for earlier in reversed(steps[: steps.index(step)]):
        if earlier.move.to_square == square:
            square = earlier.move.from_square
    return _ref_if(board, square, step.before.turn)


def _ref_if(board: chess.Board, square: chess.Square, color: chess.Color) -> PieceRef | None:
    return piece_ref(board, square) if board.color_at(square) == color else None


def _type(ref: PieceRef | None) -> chess.PieceType:
    assert ref is not None
    return chess.PIECE_NAMES.index(ref.kind.value)


def _balance(board: chess.Board, side: chess.Color) -> int:
    return sum(
        value * (len(board.pieces(kind, side)) - len(board.pieces(kind, not side)))
        for kind, value in PIECE_VALUES.items()
    )
