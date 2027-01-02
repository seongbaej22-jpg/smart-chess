"""판에서 바꿔 볼 수 있는 것을 모두 모으고, 하나씩 평범하게 바꾼 판을 만든다.

채점기(evals_cause)의 바꾸는 법은 가져다 쓰지 않는다. 같은 방법으로 재면 채점기를 베끼는 셈이 되기 때문이다.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange
from app.analyzer.position_factors import is_passed
from experiments.review_loop.outlook.measure import tidy
from experiments.review_loop.outlook.weak import rank_of

OFFICERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
POINTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
EVEN = 8  # 상대와 같아지게 전개시키는 방법의 수
TRIES = 5  # 하나를 이만큼 다른 방법으로 바꿔 보고 가운데 값을 쓴다
_REACH = {chess.KNIGHT: 5, chess.BISHOP: 7, chess.ROOK: 8, chess.QUEEN: 13}  # 평범한 자리에서 갈 수 있는 칸

Put = tuple[tuple[chess.Square, chess.Piece | None], ...]


@dataclass(frozen=True)
class Thing:
    """까닭일 수 있는 것 하나. puts는 그것만 평범하게 바꾸는 여러 방법이다."""

    kind: str  # material, king, piece, pawn, file, space, develop, time
    side: chess.Color  # 그것을 가진 쪽
    squares: tuple[chess.Square, ...] = ()
    puts: tuple[Put, ...] = ()

    @property
    def key(self) -> tuple[str, tuple[chess.Square, ...]]:
        return self.kind, self.squares


def put_on(board: chess.Board, put: Put) -> chess.Board | None:
    then = board.copy(stack=False)
    for square, piece in put:
        if piece is None:
            then.remove_piece_at(square)
        else:
            then.set_piece_at(square, piece)
    ready = tidy(then)
    return ready if ready is not None and ready.is_check() == board.is_check() else None


def skip_turn(board: chess.Board, good: chess.Color, reply: chess.Move | None) -> chess.Board | None:
    """나쁜 쪽이 한 수를 더 둔 판. 나쁜 쪽 차례면 그쪽의 좋은 수를 두고 또 둔다."""
    then = board.copy(stack=False)
    if then.turn != good:
        if reply is None or reply not in then.legal_moves:
            return None
        then.push(reply)
    if then.is_check():
        return None
    then.turn = not then.turn
    return tidy(then)


def things(board: chess.Board, good: chess.Color) -> list[Thing]:
    found = [*_material(board, good), *_pieces(board), *_pawns(board), *_kings(board, good), *_files(board, good), *_space(board, good)]
    found += _develop(board, good, found)
    return [t for t in found if t.puts]


def _risk(board: chess.Board) -> set[chess.Square]:
    """차례를 어느 쪽에 주어도 그냥 잡히는 기물."""
    found = set()
    for side in chess.COLORS:
        view = board.copy(stack=False)
        view.turn = not side
        found |= {s for s in chess.SquareSet(board.occupied_co[side] & ~board.kings) if best_exchange(view, s) >= 80}
    return found


def _calm(board: chess.Board, put: Put, old: set[chess.Square]) -> bool:
    """바꾸면서 새로 잡히는 기물이 생기지 않았나."""
    then = put_on(board, put)
    return then is not None and not (_risk(then) - old)


def _material(board: chess.Board, good: chess.Color) -> Iterator[Thing]:
    """양쪽이 더 가진 기물을 빼서 수를 맞춘다. 나은 쪽의 점수가 앞설 때만 까닭이다."""
    more = {k: len(board.pieces(k, good)) - len(board.pieces(k, not good)) for k in POINTS}
    if sum(POINTS[k] * n for k, n in more.items()) < 1:
        return
    old, puts = _risk(board), []
    for turn in range(12):
        gone: list[chess.Square] = []
        for kind, n in more.items():
            spots = sorted(board.pieces(kind, good if n > 0 else not good))
            gone += [spots[(turn + i * max(1, len(spots) // abs(n))) % len(spots)] for i in range(abs(n))] if n else []
        put: Put = tuple((s, None) for s in sorted(set(gone)))
        if put not in puts and _calm(board, put, old):
            puts.append(put)
    yield Thing("material", good, (), tuple(puts[:TRIES]))


def _pieces(board: chess.Board) -> Iterator[Thing]:
    """나이트, 비숍, 룩, 퀸을 제 진영 쪽의 평범한 칸으로 옮긴다."""
    old = _risk(board)
    for square in chess.SquareSet(board.occupied & ~board.pawns & ~board.kings):
        piece = board.piece_at(square)
        assert piece is not None
        ranked = []
        for to in chess.SquareSet(~board.occupied & chess.BB_ALL):
            if rank_of(to, piece.color) > 2 or (piece.piece_type == chess.BISHOP and (chess.BB_LIGHT_SQUARES >> to & 1) != (chess.BB_LIGHT_SQUARES >> square & 1)):
                continue
            put: Put = ((square, None), (to, piece))
            then = put_on(board, put)
            if then is None:
                continue
            reach = len(then.attacks(to) & ~then.occupied_co[piece.color])
            ranked.append((abs(reach - _REACH[piece.piece_type]), chess.square_distance(to, square), to, put))
        ranked.sort(key=lambda r: r[:3])
        puts = []
        for *_, to, put in ranked:
            then = put_on(board, put)
            if then is not None and not _strikes(then, to) and not _risk(then) - old:
                puts.append(put)
            if len(puts) == TRIES:
                break
        yield Thing("piece", piece.color, (square,), tuple(puts))


def _strikes(board: chess.Board, square: chess.Square) -> bool:
    """놓자마자 더 비싼 기물이나 지키지 않는 기물을 공격하나."""
    kind, side = board.piece_type_at(square), board.color_at(square)
    assert kind is not None and side is not None
    return any(
        PIECE_VALUES[board.piece_type_at(s) or chess.PAWN] > PIECE_VALUES[kind] or not board.is_attacked_by(not side, s)
        for s in board.attacks(square) & board.occupied_co[not side] & ~board.kings
    )


def _pawns(board: chess.Board) -> Iterator[Thing]:
    """폰을 옆이나 뒤로 한 칸 옮긴다. 이름을 붙일 것이 없는 평범한 폰은 까닭으로 들지 않는다."""
    old = _risk(board)
    for square in chess.SquareSet(board.pawns):
        side = bool(board.color_at(square))
        if not _notable(board, square, side):
            continue
        pawn, back, puts = chess.Piece(chess.PAWN, side), -8 if side else 8, []
        for df, step in ((0, back), (-1, 0), (1, 0), (-1, back), (1, back), (0, 2 * back)):
            file, to = chess.square_file(square) + df, square + df + step
            if not 0 <= file <= 7 or not 8 <= to < 56 or board.piece_at(to):
                continue
            put: Put = ((square, None), (to, pawn))
            if _calm(board, put, old):
                puts.append(put)
        yield Thing("pawn", side, (square,), tuple(puts[:TRIES]))


def _notable(board: chess.Board, square: chess.Square, side: chess.Color) -> bool:
    """통과했거나, 지켜 줄 폰이 없거나, 겹쳤거나, 공격받는 폰."""
    file = chess.square_file(square)
    mine = [s for s in board.pieces(chess.PAWN, side) if s != square]
    beside = [s for s in mine if abs(chess.square_file(s) - file) == 1]
    lonely = all(rank_of(s, side) > rank_of(square, side) for s in beside)
    doubled = any(chess.square_file(s) == file for s in mine)
    return lonely or doubled or is_passed(board, square, side) or board.is_attacked_by(not side, square)


def _kings(board: chess.Board, good: chess.Color) -> Iterator[Thing]:
    """나쁜 쪽 킹은 더 안전한 곳으로, 앞에 나온 나은 쪽 킹은 제 진영으로 옮긴다."""
    old = _risk(board)
    for side in chess.COLORS:
        home = board.king(side)
        assert home is not None
        if side == good and rank_of(home, side) < 2:
            continue
        ranked = []
        for to in chess.SquareSet(~board.occupied & chess.BB_ALL):
            if rank_of(to, side) > 1 or chess.square_distance(to, home) < 2 or board.attackers(not side, to):
                continue
            put: Put = ((home, None), (to, chess.Piece(chess.KING, side)))
            then = put_on(board, put)
            if then is None or then.attackers(not side, to) or _risk(then) - old:
                continue
            ring = chess.SquareSet(chess.BB_KING_ATTACKS[to])
            cover = len(ring & then.pieces(chess.PAWN, side)) - len({a for s in ring for a in then.attackers(not side, s)})
            ranked.append((-cover if side != good else chess.square_distance(to, home), to, put))
        ranked.sort(key=lambda r: r[:2])
        puts = [r[-1] for r in ranked[:3]]
        if side != good:
            puts += _castled(board, side)
        yield Thing("king", side, (home,), tuple(puts))


def _castled(board: chess.Board, side: chess.Color) -> list[Put]:
    """캐슬링을 마친 자리."""
    base = 0 if side else 56
    king, rook, found = chess.Piece(chess.KING, side), chess.Piece(chess.ROOK, side), list[Put]()
    if board.king(side) != base + 4:
        return found
    for corner, lands, near in ((7, 6, 5), (0, 2, 3)):
        if board.piece_at(base + corner) != rook or any(board.piece_at(base + f) for f in range(min(corner, 4) + 1, max(corner, 4))):
            continue
        put: Put = ((base + 4, None), (base + corner, None), (base + lands, king), (base + near, rook))
        then = put_on(board, put)
        if then is not None and not then.attackers(not side, base + lands):
            found.append(put)
    return found


def _files(board: chess.Board, good: chess.Color) -> Iterator[Thing]:
    """나은 쪽 룩이나 퀸이 선 열린 파일에 폰을 하나씩 세워 닫는다."""
    old = _risk(board)
    for file, lane in enumerate(chess.BB_FILES):
        if board.pawns & lane or not (board.rooks | board.queens) & lane & board.occupied_co[good]:
            continue
        puts = []
        for low, high in ((1, 6), (2, 5), (2, 6), (1, 5), (3, 4)):
            white, black = chess.square(file, low), chess.square(file, high)
            put: Put = ((white, chess.Piece(chess.PAWN, True)), (black, chess.Piece(chess.PAWN, False)))
            if not board.piece_at(white) and not board.piece_at(black) and _calm(board, put, old):
                puts.append(put)
        yield Thing("file", good, tuple(chess.SquareSet((board.rooks | board.queens) & lane & board.occupied_co[good])), tuple(puts))


def _space(board: chess.Board, good: chess.Color) -> Iterator[Thing]:
    """나은 쪽의 다섯째 줄 너머 폰을 모두 물린다."""
    front = [s for s in board.pieces(chess.PAWN, good) if rank_of(s, good) >= 4]
    if len(front) < 2:
        return
    puts = []
    for step in (1, 2):
        to = {s: s - 8 * step if good else s + 8 * step for s in front}
        if not any(board.piece_at(t) and t not in to for t in to.values()):
            puts.append((*((s, None) for s in front), *((t, chess.Piece(chess.PAWN, good)) for t in to.values())))
    yield Thing("space", good, tuple(front), tuple(puts))


def slow(board: chess.Board, side: chess.Color) -> list[chess.Square]:
    """아직 안 나온 나이트와 비숍, 그리고 퀸이 있는데 가운데에 남은 킹."""
    row = chess.BB_RANK_1 if side else chess.BB_RANK_8
    found = list(chess.SquareSet((board.knights | board.bishops) & board.occupied_co[side] & row))
    king = board.king(side)
    if king is not None and king in ((chess.D1, chess.E1) if side else (chess.D8, chess.E8)) and board.queens:
        found.append(king)
    return found


def _develop(board: chess.Board, good: chess.Color, found: list[Thing]) -> list[Thing]:
    """나쁜 쪽을 상대와 같아질 만큼만 전개시킨다.

    못 나온 기물을 모두 옮기면 네댓 수를 거저 주는 셈이라, 전개가 까닭이 아닌 판에서도 우세가 사라진다.
    """
    bad = not good
    late, behind = slow(board, bad), len(slow(board, bad)) - len(slow(board, good))
    ways = {t.squares[0]: t.puts for t in found if t.kind == "piece" and t.side == bad and t.squares[0] in late}
    if (king := board.king(bad)) in late and king is not None and (castled := _castled(board, bad)):
        ways[king] = tuple(castled)
    ways = {s: w for s, w in ways.items() if w}
    if behind < 1 or not ways:
        return []
    puts: list[Put] = []
    for turn in range(4):
        for some in combinations(ways.items(), min(behind, len(ways))):
            put, used = Put(), set[chess.Square]()
            for n, (_, options) in enumerate(some):
                for step in range(len(options)):
                    one = options[(turn + n + step) % len(options)]
                    if not used & {s for s, _ in one} and put_on(board, (*put, *one)) is not None:
                        put, used = (*put, *one), used | {s for s, _ in one}
                        break
            if put and put not in puts:
                puts.append(put)
    return [Thing("develop", bad, tuple(late), tuple(puts[:: max(1, len(puts) // EVEN)][:EVEN]))]
