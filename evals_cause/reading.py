"""설명 한 문장이 판의 무엇을 까닭으로 가리키는지 읽는다.

칸, 파일, 킹과 캐슬링, 기물 차이만 읽는다. 문장이 말한 관계(겨눈다, 묶였다)가 참인지는 truth.py가 따로 본다.
개념 이름("열린 파일은 좋다")만 말하고 이 판의 칸이나 파일을 대지 않은 문장과, "당장은 괜찮아요"처럼 까닭이 아니라고
말한 문장은 아무것도 가리키지 않은 것이다.
"""

from __future__ import annotations

import re

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.measure import Measured

KINDS = {"폰": 1, "나이트": 2, "비숍": 3, "룩": 4, "퀸": 5, "킹": 6}
_KIND = "|".join(KINDS)
_SQUARE = re.compile(r"(?<![a-zA-Z0-9])([a-h][1-8])(?!\d)")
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
DENIES = re.compile(r"중요하지 않|상관없|괜찮|문제(?:가|는|도)? ?(?:안 |아니|없)|까닭(?:은|이)? ?아니|때문은 아니|때문이 아니")
_LOSES = re.compile(  # 상대가 잃거나 못 하게 되는 것
    r"묶[이여였]|못 (?:움직|비|나오|나가|들어|지키|막|쓰|피|맞|가)|(?:지|오|가) ?못|갇[히혀]|수를 (?:더 )?(?:써|쓰|들|잃)|늦|잃|내[줘주]|모자라|무너"
)
_WINS = re.compile(r"얻|따[요내낸]|잡아요|잡을|잡고|잡기만|이득|뚫|들어가|파고|앞서가|벌[어고]|남아|퀸이 되|승진|메이트")


class Said(BaseModel):
    """코치가 소리 내어 말한 한 마디."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    fen: str  # 말할 때 판에 놓여 있던 국면
    lit: tuple[str, ...] = ()  # 함께 켠 칸
    moved: bool = False  # 수를 두면서 한 말. 까닭이 아니라 시연이다


def point(said: Said, measured: Measured) -> frozenset[str]:
    """문장이 까닭으로 가리킨 것. measure의 원인 이름과 같은 꼴이다(king:e1, file:e, piece:d6, pawn:b7, material)."""
    if said.moved or DENIES.search(said.text):
        return frozenset()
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
    return frozenset(names)


def tells_gain(said: Said, leader: str) -> bool:
    """유리한 쪽이 이 판에서 무엇을 얻는지, 상대가 무엇을 잃는지 말했는가.

    "폰 2개 가치를 벌어요"는 크기일 뿐 무엇인지가 아니므로 세지 않는다. 편이 거꾸로면 이득이 아니라 손해다.
    """
    text = said.text
    if said.moved or DENIES.search(text) or "가치를 벌" in text:
        return False
    loses, wins = _LOSES.search(text), _WINS.search(text)
    if not (loses or wins) or not re.search(rf"[a-h][1-8]|[a-h] ?파일|{_KIND}|기물", text):
        return False
    subject = re.match(r"(?:그래서 |그러면 |그사이 )?(백|흑)(?:은|이|에게)", text)
    if subject is None:
        return True
    is_leader = (subject[1] == "백") == (leader == "white")
    return bool(wins) if is_leader else bool(loses)


def _spread(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_SQUARE.findall(text)))


def _kings(text: str, board: chess.Board, leader: str) -> set[str]:
    """어느 편 킹인지 적지 않았으면 불리한 쪽 킹으로 본다. 편도 칸도 없는 "킹은 안전해야 해요"는 격언이다."""
    found: set[str] = set()
    if not _SIDE.search(text) and not _SQUARE.search(text):
        return found
    for word in _KING.finditer(text):
        sides = _SIDE.findall(text[: word.start()])
        color = sides[-1] == "백" if sides else leader != "white"
        king = board.king(color)
        assert king is not None
        found.add(chess.square_name(king))
    return found
