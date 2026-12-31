"""설명 한 문장이 판의 무엇을 까닭으로 가리키는지 읽는다.

칸, 파일, 킹과 캐슬링, 기물 차이만 읽는다. 문장이 말한 관계(겨눈다, 묶였다)가 참인지는 tests/spoken_truth.py가 따로 본다.
개념 이름("열린 파일은 좋다")만 말하고 이 판의 칸이나 파일을 대지 않은 문장은 아무것도 가리키지 않은 것이다.
"""

from __future__ import annotations

import re

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.measure import Measured

KINDS = {"폰": 1, "나이트": 2, "비숍": 3, "룩": 4, "퀸": 5, "킹": 6}
_KIND = "|".join(KINDS)
_SQUARE = re.compile(r"(?<![a-zA-Z0-9])([a-h][1-8])(?!\d)")
_CLAIM = re.compile(rf"(?<![a-zA-Z0-9])([a-h][1-8])(?:의)? ({_KIND})(?!사이드)")
_FILE = re.compile(r"(?<![a-zA-Z0-9])([a-h]) ?(?:파일|줄)")
_KING = re.compile(r"킹(?!사이드)|캐슬링")
_SIDE = re.compile(r"백|흑")
_GROUP = re.compile(r"기물 ?(?:\d+|둘|셋|넷)")
_MATERIAL = re.compile(
    r"(?:기물|폰|나이트|비숍|룩|퀸)(?:이|을|도|은)?(?: [^,.]{0,12}?)?"
    r"(?:더 (?:가진|가지고|있|많)|(?<!안 )많(?:고|은|아|이 가))"
    r"|(?:기물|폰|나이트|비숍|룩|퀸|교환)(?: (?:하나|한 개|\d개))?(?:을|를|만큼|에서)? ?(?:이득|앞서|앞선)"
)
_NOT_MATERIAL = re.compile(r"더 쓰|수비보다|공격이|겨누|이득이에요|벌어요")


class Said(BaseModel):
    """코치가 소리 내어 말한 한 마디."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    fen: str  # 말할 때 판에 놓여 있던 국면
    lit: tuple[str, ...] = ()  # 함께 켠 칸
    moved: bool = False  # 수를 두면서 한 말. 까닭이 아니라 시연이다


class Pointed(BaseModel):
    """문장이 가리킨 것. names는 measure의 원인 이름과 같은 꼴이다(king:e1, file:e, piece:d6, pawn:b7, material)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    names: frozenset[str]
    ghosts: tuple[str, ...]  # 그 칸에 없는 기물을 말했다


def point(said: Said, measured: Measured) -> Pointed:
    if said.moved:
        return Pointed(names=frozenset(), ghosts=())
    text, board = said.text, chess.Board(said.fen)
    start = chess.Board(measured.fen)
    squares = _spread(text)
    if _GROUP.search(text) and not any(board.piece_at(chess.parse_square(s)) for s in squares):
        squares += said.lit  # "흑 기물 3개가 겹쳐요"처럼 어느 기물인지 불빛으로만 알려 준 경우
    names = set()
    for name in squares:
        square = chess.parse_square(name)
        piece = start.piece_at(square)
        if piece is None or board.piece_at(square) != piece:
            continue  # 비어 있거나, 시연으로 옮겨 온 기물이다
        kind = {chess.PAWN: "pawn", chess.KING: "king"}.get(piece.piece_type, "piece")
        names.add(f"{kind}:{name}")
    names |= {f"file:{file}" for file in _FILE.findall(text)}
    names |= {f"king:{name}" for name in _kings(text, start, measured.leader)}
    if _MATERIAL.search(text) and not _NOT_MATERIAL.search(text):
        names.add("material")
    ghosts = tuple(
        f"{square} {kind}"
        for square, kind in _CLAIM.findall(text)
        if board.piece_type_at(chess.parse_square(square)) != KINDS[kind]
    )
    return Pointed(names=frozenset(names), ghosts=ghosts)


def _spread(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_SQUARE.findall(text)))


def _kings(text: str, board: chess.Board, leader: str) -> set[str]:
    """어느 편 킹인지 적지 않았으면 불리한 쪽 킹으로 본다."""
    found = set()
    for word in _KING.finditer(text):
        sides = _SIDE.findall(text[: word.start()])
        color = sides[-1] == "백" if sides else leader != "white"
        king = board.king(color)
        assert king is not None
        found.add(chess.square_name(king))
    return found
