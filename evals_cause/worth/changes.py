"""판에서 바꿔 볼 수 있는 것을 모두 모은다. 무엇으로 바꿀지는 늘 채점기가 정한다. 설명하는 쪽은 까닭이 무엇인지만 댄다.

evals_cause.edits의 다섯 가지에 셋을 더한다.
- king(이기는 쪽): 앞으로 나온 킹을 첫 줄로 물린다
- space: 이기는 쪽의 앞선 폰을 모두 한 칸이나 두 칸 물린다
- develop: 지는 쪽의 첫 줄에 남은 기물을 모두 함께 평범한 칸으로 옮긴다
- time: 지는 쪽에 한 수를 더 준다
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import Edit, Feature, features, is_fair

KINDS = ("material", "king", "piece", "pawn", "file", "space", "develop", "time")
WHOLE = ("material", "space", "develop", "time")  # 칸을 대지 않는 까닭
MOST, WIDEST = 3, 3  # 까닭은 큰 것부터 셋까지, 까닭 하나에 묶는 기물도 셋까지만 본다


class Reason(BaseModel):
    """설명이 댄 까닭 하나. squares는 그 기물이나 폰이 지금 선 칸이고, file은 줄의 글자("e")이다.

    칸을 여럿 대면 함께 바꿔 잰다("못 나온 룩과 나이트").
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: str
    squares: tuple[str, ...] = ()

    @property
    def parts(self) -> tuple[str, ...]:
        return (self.kind,) if self.kind in WHOLE else tuple(f"{self.kind}:{s}" for s in self.squares[:WIDEST])


@dataclass(frozen=True)
class Tempo(Edit):
    """지는 쪽이 한 수를 더 둔다. 지는 쪽 차례면 first를 두고 또 두고, 이기는 쪽 차례면 그 차례를 건너뛴다."""

    first: chess.Move | None = None

    def apply(self, board: chess.Board) -> chess.Board:
        view = board.copy(stack=False)
        if self.first is not None and view.is_legal(self.first):
            view.push(self.first)
        view.turn, view.ep_square = not view.turn, None
        view.clear_stack()
        return view


def changeable(board: chess.Board, leader: chess.Color, reply: chess.Move | None = None) -> dict[str, Feature]:
    """reply는 지는 쪽 차례일 때 그쪽의 가장 좋은 수. time을 재는 데 쓴다."""
    found = features(board, leader)
    found += [*_forward_king(board, leader), *_space(board, leader), *_develop(board, leader, found)]
    tempo = Tempo("한 수 더", first=reply if board.turn != leader else None)
    if (board.turn == leader or reply) and tempo.apply(board).is_valid():
        found.append(Feature("time", (), not leader, (tempo,)))
    return {name(f): f for f in found if f.edits}


def name(feature: Feature) -> str:
    return feature.kind if feature.kind in WHOLE else feature.id


def joined(board: chess.Board, parts: Sequence[Feature], turn: int) -> chess.Board | None:
    """여럿을 함께 바꾼 판. turn마다 다른 방법을 쓴다. 같은 칸을 건드리면 다음 방법을 찾고, 없으면 None."""
    view, used = board.copy(stack=False), set[chess.Square]()
    for part in sorted(parts, key=lambda p: p.kind == "time"):  # 차례는 맨 나중에 바꾼다
        for step in range(len(part.edits)):
            edit = part.edits[(turn + step) % len(part.edits)]
            after = edit.apply(view)
            if part.kind == "time" and after.is_valid():
                view = after
                break
            if not (used & edit.touched) and after.is_valid() and after.is_check() == board.is_check():
                view, used = after, used | edit.touched
                break
        else:
            return None
    return view


def _up(square: chess.Square, side: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if side else 7 - rank


def _forward_king(board: chess.Board, side: chess.Color) -> Iterator[Feature]:
    king = board.king(side)
    if king is None or _up(king, side) < 2:
        return
    edits = []
    for to in chess.SQUARES:
        if _up(to, side) > 1 or board.piece_at(to) or board.attackers(not side, to):
            continue
        edit = Edit(f"킹→{chess.square_name(to)}", ((king, None), (to, chess.Piece(chess.KING, side))))
        if is_fair(board, edit.apply(board), ()):
            edits.append((chess.square_distance(king, to), to, edit))
    yield Feature("king", (king,), side, tuple(e for _, _, e in sorted(edits, key=lambda o: o[:2])[:4]))


def _space(board: chess.Board, side: chess.Color) -> Iterator[Feature]:
    front = [s for s in board.pieces(chess.PAWN, side) if _up(s, side) >= 4]
    edits = []
    for step in (8, 16):
        moved = {s: s - step if side else s + step for s in front}
        if any(_up(t, side) < 1 or (board.piece_at(t) and t not in moved) for t in moved.values()):
            continue
        put = (*((s, None) for s in front), *((t, chess.Piece(chess.PAWN, side)) for t in moved.values()))
        edit = Edit(f"앞선 폰을 {step // 8}칸 물림", put)
        after = edit.apply(board)
        if after.is_valid() and after.is_check() == board.is_check():
            edits.append(edit)
    if front:
        yield Feature("space", tuple(front), side, tuple(edits))


def _develop(board: chess.Board, leader: chess.Color, found: Sequence[Feature]) -> Iterator[Feature]:
    home = [f for f in found if f.kind == "piece" and f.edits and f.side != leader and _up(f.squares[0], f.side) == 0]
    if len(home) < 2:
        return
    edits = []
    for turn in range(3):
        put: tuple[tuple[chess.Square, chess.Piece | None], ...] = ()
        view = board
        for feature in home:
            for step in range(len(feature.edits)):
                edit = feature.edits[(turn + step) % len(feature.edits)]
                after = edit.apply(view)
                taken = any(piece and view.piece_at(s) for s, piece in edit.put)
                if not taken and after.is_valid() and after.is_check() == board.is_check():
                    view, put = after, (*put, *edit.put)
                    break
        if len(put) >= 4:
            edits.append(Edit(f"전개 {turn + 1}", put))
    yield Feature("develop", tuple(f.squares[0] for f in home), not leader, tuple(edits))
