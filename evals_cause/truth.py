"""문장이 판에 없는 일을 말하는지 본다. 없는 기물, 없는 포크와 핀과 스큐어, 겨누지 않는 기물을 잡아낸다.

"포크는 둘을 함께 노리는 거예요"처럼 칸을 적지 않은 뜻풀이는 이 판에 대한 주장이 아니므로 보지 않는다.
모양은 포크라도 그 기물이 바로 잡히거나, 노리는 것이 잡아도 손해인 기물이면 없는 포크다.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import chess

from evals_cause.edits import VALUE, is_loose
from evals_cause.reading import KINDS, Said

_KIND = "|".join(KINDS)
_SQUARE = re.compile(r"(?<![a-zA-Z0-9])([a-h][1-8])(?!\d)")
_CLAIM = re.compile(rf"(?<![a-zA-Z0-9])([a-h][1-8])(?:의)? ({_KIND})(?!사이드)")
_BARE = re.compile(rf"(?<![1-8] )(?<![1-8]의 )({_KIND})(?!사이드)(?=[을를과와이가도 ])")
FORK = re.compile(
    r"포크|[과와] (?:(?![가-힣][이가은는] )[^,.])*[을를] (?:함께|동시에|한꺼번에|한 번에)|기물 \d개를 함께|둘을 (?:함께|동시에)"
)
_TIED = re.compile(r"지키느라|수비에|지키는 데")
PIN = re.compile(r"핀(?![가-힣]*셋)|묶[었였여]|묶[는어인]")
SKEWER = re.compile(r"스큐어|꿰")
_STUCK = re.compile(rf"([a-h][1-8]) (?:{_KIND})[이가은는] [^,.]*?(?:못 움직|못 비|비킬 수 없|움직일 수 없|비키지 못|움직이지 못)")
ROAM = 2  # 움직일 칸이 이보다 많고 핀도 아니면 "못 움직인다"는 말은 거짓이다
_SUBJECT = re.compile(rf"([a-h][1-8]) (?:{_KIND})[이가은는] ")
_AIM = re.compile(
    rf"([a-h][1-8]) (?:{_KIND})[이가은는] (?:(?![가-힣][이가은는] )[^,.])*?([a-h][1-8])(?: (?:{_KIND}))?[을를] "
    r"(?:바로 |함께 |곧장 )?(?:노[리려]|겨[누눠눈]|공격)"
)


_FORKER = re.compile(r"([a-h][1-8]) [가-힣]+의 포크")
_CAUGHT = re.compile(r"포크(?:에 (?:걸|당)|를 당)")


def falsehoods(said: Said) -> tuple[str, ...]:
    if said.moved:
        return ()
    board, text = chess.Board(said.fen), said.text
    found = [
        f"없는 기물 {square} {kind}"
        for square, kind in _CLAIM.findall(text)
        if board.piece_type_at(chess.parse_square(square)) != KINDS[kind]
    ]
    named = [chess.parse_square(s) for s in _SQUARE.findall(text)]
    if not found and named:
        if FORK.search(text) and not _is_fork(board, said, named):
            found.append("없는 포크")
        if PIN.search(text) and not _TIED.search(text) and not _is_pinned(board, said, named):
            found.append("없는 핀")
        if SKEWER.search(text) and not _is_skewer(board, said, named):
            found.append("없는 스큐어")
        for hunter, prey in _AIM.findall(text):
            start, goal = chess.parse_square(hunter), chess.parse_square(prey)
            if not any(_reaches(after, spot, goal) for _, after, spot in _stands(board, said, [start, *named], start)):
                found.append(f"{hunter}에서 {prey}을 겨누지 않음")
        for stuck in _STUCK.findall(text):
            if not _TIED.search(text) and not _is_stuck(board, chess.parse_square(stuck)):
                found.append(f"{stuck}은 움직일 수 있음")
    return tuple(found)


def _is_stuck(board: chess.Board, square: chess.Square) -> bool:
    if any(front == square and _worth(board, back) > _worth(board, front) for _, front, back in lines(board)):
        return True
    side, kind = board.color_at(square), board.piece_type_at(square)
    steps = board.attacks(square) if kind != chess.PAWN else chess.SquareSet()
    free = [s for s in steps if board.color_at(s) != side and not board.attackers(not side, s)]
    return len(free) <= ROAM


def _is_fork(board: chess.Board, said: Said, named: list[chess.Square]) -> bool:
    count = re.search(r"기물 (\d)개", said.text)
    needed = max(2, int(count[1])) if count else 2
    kinds = {KINDS[k] for k in _BARE.findall(said.text)}
    for actor, after, spot in _stands(board, said, named):
        side = after.color_at(spot)
        hit = [s for s in after.attacks(spot) & after.occupied_co[not side] if _is_prey(after, spot, s)]
        told = [s for s in named if s not in (actor, spot) and board.color_at(s) == (not side)]
        types = {after.piece_type_at(s) for s in hit} | {after.piece_type_at(spot)}
        if len(hit) >= needed and all(s in hit for s in told) and kinds <= types and not is_loose(after, spot):
            return True
    return False


def _is_prey(board: chess.Board, hunter: chess.Square, prey: chess.Square) -> bool:
    """잡으면 이득인 기물. 지켜진 폰 둘을 건드리는 것은 포크가 아니다."""
    return _worth(board, prey) > _worth(board, hunter) or not board.attackers(not board.color_at(hunter), prey)


def _stands(
    board: chess.Board, said: Said, named: list[chess.Square], only: chess.Square | None = None
) -> Iterator[tuple[chess.Square, chess.Board, chess.Square]]:
    """말한 기물이 지금 자리에서, 또는 말하거나 불을 켠 칸으로 가서 이루는 모습.

    말한 칸에 상대 기물이 있으면 "잡으면"이라고 했을 때만 가는 칸으로 본다. 아니면 그 기물은 노리는 것이다.
    """
    takes = re.search(r"잡[으고아]", said.text)
    spots = {s for s in named if takes or board.piece_at(s) is None} | {chess.parse_square(s) for s in said.lit}
    subjects = [chess.parse_square(s) for s in _SUBJECT.findall(said.text)]
    if _CAUGHT.search(said.text):
        subjects = [chess.parse_square(s) for s in _FORKER.findall(said.text)]  # "d6 퀸과 h8 룩이 f7 나이트의 포크에 걸려요"의 주어는 당하는 쪽이다
    for actor in [only] if only is not None else subjects or named:
        side = board.color_at(actor)
        if side is None:
            continue
        yield actor, board, actor
        view = board.copy(stack=False)
        if view.turn != side:
            view.turn, view.ep_square = side, None
        for move in list(view.legal_moves):
            if move.from_square == actor and move.to_square in spots:
                after = view.copy(stack=False)
                after.push(move)
                yield actor, after, move.to_square


def lines(board: chess.Board) -> Iterator[tuple[chess.Square, chess.Square, chess.Square]]:
    """줄을 타는 기물과, 그 줄에 차례로 선 상대 기물 둘."""
    for actor in chess.SquareSet(board.rooks | board.bishops | board.queens):
        side = board.color_at(actor)
        enemies = board.occupied_co[not side]
        for front in board.attacks(actor) & enemies:
            beyond = board.copy(stack=False)
            beyond.remove_piece_at(front)
            for back in chess.SquareSet.ray(actor, front) & beyond.attacks(actor) & enemies:
                if back not in board.attacks(actor):
                    yield actor, front, back


def _worth(board: chess.Board, square: chess.Square) -> int:
    kind = board.piece_type_at(square)
    return 99 if kind == chess.KING else VALUE[kind] if kind else 0


def _is_pinned(board: chess.Board, said: Said, named: list[chess.Square]) -> bool:
    for _, after, spot in _stands(board, said, named):
        pieces = {s for s in named if after.piece_at(s) and s != spot} | {spot}
        for actor, front, back in lines(after):
            if _worth(after, back) > _worth(after, front) and front in pieces and pieces <= {actor, front, back}:
                return True
    return False


def _is_skewer(board: chess.Board, said: Said, named: list[chess.Square]) -> bool:
    for actor, after, spot in _stands(board, said, named):
        side = board.color_at(actor)
        told = {s for s in named if s not in (actor, spot) and board.color_at(s) == (not side)}
        for start, front, back in lines(after):
            if start == spot and told <= {front, back} and _worth(after, front) >= _worth(after, back):
                return True
    return False


def _reaches(board: chess.Board, hunter: chess.Square, prey: chess.Square) -> bool:
    """겹쳐 선 자기편 룩, 비숍, 퀸 뒤에서 닿거나 상대 기물 하나를 꿰뚫어 닿는 것도 겨누는 것으로 친다."""
    side = board.color_at(hunter)
    if board.color_at(prey) == side:
        return False
    if prey in board.attacks(hunter) or any(a == hunter and back == prey for a, _, back in lines(board)):
        return True
    view = board.copy(stack=False)
    for square in chess.SquareSet(board.occupied_co[bool(side)] & (board.rooks | board.bishops | board.queens)):
        if square != hunter:
            view.remove_piece_at(square)
    return prey in view.attacks(hunter)
