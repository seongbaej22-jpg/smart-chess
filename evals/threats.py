"""시연 수순이 물어본 약점을 정말 건드리는지, python-chess로 한 수씩 확인한다."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class Targets:
    """유리한 쪽이 노려야 할 것. 정답지의 expected_threat_targets."""

    squares: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    pieces: tuple[str, ...] = ()  # 노릴 상대 기물이 선 칸
    blockers: tuple[str, ...] = ()  # 치워야 할, 길을 막은 기물이 선 칸
    why: str = ""

    def __str__(self) -> str:
        blockers = (f"{b}(막는 기물)" for b in self.blockers)
        return ", ".join([*self.pieces, *self.squares, *(f"{f}파일" for f in self.files), *blockers])

    @property
    def places(self) -> tuple[str, ...]:
        return (*self.pieces, *self.squares, *self.blockers)


def hits(fen: str, moves: Sequence[str], side: chess.Color, targets: Targets) -> tuple[str, ...]:
    """side의 수 가운데 대상을 잡거나, 차지하거나, 새로 노리거나, 파일을 여는 수와 그 까닭.

    이미 노리고 있던 것은 세지 않는다. 그 수를 두어 공격이 늘어나야 한다.
    상대가 방금 잡은 칸에서 되잡는 수는 당연한 대꾸이지 계획이 아니므로 역시 세지 않는다.
    """
    board = chess.Board(fen)
    found: list[str] = []
    taken: chess.Square | None = None  # 상대가 방금 기물을 잡은 칸
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            break
        before = board.copy(stack=False)
        board.push(move)
        retakes = move.to_square == taken and not board.is_checkmate()
        taken = move.to_square if before.is_capture(move) else None
        if before.turn != side or retakes:
            continue
        if (reason := _hit(before, board, move, side, targets)) is not None:
            found.append(f"{uci}: {reason}")
    return tuple(found)


def _hit(
    before: chess.Board, after: chess.Board, move: chess.Move, side: chess.Color, targets: Targets
) -> str | None:
    if after.is_checkmate():
        return "체크메이트"
    landed = chess.square_name(move.to_square)
    if landed in targets.places:
        return f"{landed}을(를) 잡음" if before.is_capture(move) else f"{landed}을(를) 차지함"
    for name in targets.places:
        square = chess.parse_square(name)
        if len(after.attackers(side, square)) > len(before.attackers(side, square)):
            return f"{name}을(를) 새로 노림"
    for file in targets.files:
        mask = chess.BB_FILES[chess.FILE_NAMES.index(file)]
        if chess.popcount(after.pawns & mask) < chess.popcount(before.pawns & mask):
            return f"{file}파일의 폰을 치움"
        heavy = before.piece_type_at(move.from_square) in (chess.ROOK, chess.QUEEN)
        came = landed[0] == file and chess.square_name(move.from_square)[0] != file
        if heavy and came:
            return f"{file}파일을 차지함"
    return None
