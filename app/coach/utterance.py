"""한국어 발화에서 칸, 기물, 수, 의도 단서를 결정론적으로 찾는다.

LLM은 수를 계산하지 않으므로, 라우터가 내보내는 uci는 모두 여기나 손 이동에서 나온다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import chess

from app.core.schemas import UciMove

KIND_KO: dict[chess.PieceType, str] = {
    chess.PAWN: "폰",
    chess.KNIGHT: "나이트",
    chess.BISHOP: "비숍",
    chess.ROOK: "룩",
    chess.QUEEN: "퀸",
    chess.KING: "킹",
}
_KIND_OF = {name: kind for kind, name in KIND_KO.items()}

_SQUARE = re.compile(r"(?<![A-Za-z0-9])([A-Ha-h][1-8])(?![0-9])")
# '핸드폰', '워킹'처럼 다른 낱말 안에 든 글자는 기물로 보지 않는다.
_PIECE = re.compile(
    r"(?<![가-힣A-Za-z])(?:백|흑|상대|내)?\s?(나이트|비숍|폰|룩|퀸|킹)(?!카|트|받|사이드|메이커)"
)
_CASTLE = re.compile(r"캐슬링|[Oo0]-[Oo0](?:-[Oo0])?")
_QUEENSIDE = re.compile(r"퀸\s?사이드|[Oo0]-[Oo0]-[Oo0]|롱\s?캐슬|긴\s?캐슬")
_UCI = re.compile(
    r"(?<![A-Za-z0-9])([A-Ha-h][1-8])"
    r"(?:\s*(?:에서|->|→|-|~)\s*|\s+)?"
    r"([A-Ha-h][1-8])(?![0-9])\s?=?([QRBNqrbn](?![A-Za-z]))?"
)
# 'e2 폰을 e4로'처럼 출발 칸과 도착 칸 사이에 기물 이름이 낀 말
_NAMED_ORIGIN = re.compile(
    r"(?<![A-Za-z0-9])([A-Ha-h][1-8])\s?(?:칸)?\s?(?:에\s?있는|의)?\s?"
    r"(?:백|흑)?\s?(?:나이트|비숍|폰|룩|퀸|킹)(?:을|를|이|가|은|는)?\s*"
    r"([A-Ha-h][1-8])(?![0-9])()"
)
_SAN = re.compile(
    r"(?<![A-Za-z0-9])([KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8])(=?[QRBN])?[+#]?"
)
_MOVER = re.compile(
    r"(나이트|비숍|폰|룩|퀸|킹)(?:을|를|이|가|은|는|으로|로)?\s*[A-Ha-h][1-8]|"
    r"[A-Ha-h][1-8](?:에|로|으로|의)?\s?(나이트|비숍|폰|룩|퀸|킹)"
)
_PROMOTION = re.compile(r"(퀸|룩|비숍|나이트)\s?(?:으로|로)\s?(?:승격|프로모션|바꾸|바꿔)")

# 코치에게 시키는 말만 넣는다. '실수했네', '불리한데' 같은 혼잣말은 여기 걸리면 안 된다.
_CONTROL = re.compile(
    r"취소|복기|힌트|리셋|초기화|알겠|이해했|원래대로|원위치|되돌|돌아가|무르|무를|물러(?!서|나|날)|"
    r"확정|착수|추천|그\s?다음|다음\s?수|설명|분석|대국|그만|승격"
)
_DEICTIC = re.compile(
    r"이렇게|요렇게|저렇게|그렇게|이거|이걸|이건|이게|요거|저거|그거|여기|여길|저기|거기|"
    r"이리로|저리로|이\s?수|이\s?자리|방금"
)
_QUESTION = re.compile(
    r"안\s?돼|안\s?되|안되|못\s?두|왜|어때|어떻|뭐|뭘|무슨|어떤|괜찮|가능|되나|하면|두면|가면"
)
# 문장 끝까지 묻는 말. 대국 중에는 이 정도로 분명해야 질문으로 본다.
_DIRECT_QUESTION = re.compile(
    r"\?|(?:나|나요|까요|니|냐|는지|는가|을지|죠|지요|가요|건가|어때|어때요|돼|돼요|뭐야|뭐예요)\s*[.!~]*$"
)
_MUSING = re.compile(r"(?:둘까|갈까|할까|놓을까|잡을까|말까|텐데|려나|으려나|을까)")
_COMMIT = re.compile(
    r"둘게|둘께|두겠|둔다|두자|둬\s?줘|둬라|놓을게|놓는다|놓자|갈게|갈께|간다|가자|할게|할께|"
    r"확정|결정했|결정할|착수|옮겨|옮길게|이걸로|잡을게|잡는다|잡아\s?줘"
)
_NEGATION = re.compile(r"아직|말고|하지\s?마|지\s?말|못\s?하|못\s?두|안\s?할|안\s?둘")
_OPPONENT = re.compile(r"상대|저쪽|적이|적군")
_ME = re.compile(r"내가|나는|난\s|제가|저는|우리")
# 수만 말했는지 볼 때 지우는 조사와 군말
_FILLER = re.compile(
    r"에서|으로|로|에|를|을|이|가|은|는|칸|백|흑|요|음|어|자|그럼|그러면|[\s.,!~…\-→>=+#x]"
)


def has_square(text: str) -> bool:
    return bool(squares_in(text))


def squares_in(text: str) -> frozenset[str]:
    pairs = [square for match in _UCI.finditer(text) for square in match.groups()[:2]]
    return frozenset(s.lower() for s in (*pairs, *_SQUARE.findall(text)))


def has_piece(text: str) -> bool:
    return _PIECE.search(text) is not None


def piece_in(text: str) -> chess.PieceType | None:
    """발화가 말한 기물 종류. 서로 다른 기물을 여럿 말했으면 None."""
    kinds = {_KIND_OF[name] for name in _PIECE.findall(text)}
    return kinds.pop() if len(kinds) == 1 else None


def has_control_word(text: str) -> bool:
    return _CONTROL.search(text) is not None


def is_chess_related(text: str) -> bool:
    return (
        has_square(text)
        or has_piece(text)
        or has_control_word(text)
        or _SAN.search(text) is not None
        or _CASTLE.search(text) is not None
    )


def is_deictic(text: str) -> bool:
    return _DEICTIC.search(text) is not None


def is_question(text: str) -> bool:
    return is_direct_question(text) or _QUESTION.search(text) is not None


def is_direct_question(text: str) -> bool:
    return _DIRECT_QUESTION.search(text.strip()) is not None


def is_musing(text: str) -> bool:
    """혼자 망설이는 말투. 물음표가 있으면 코치에게 묻는 말로 본다."""
    return "?" not in text and _MUSING.search(text) is not None


def is_commit(text: str) -> bool:
    return _COMMIT.search(text) is not None and _NEGATION.search(text) is None


def mentions_opponent(text: str) -> bool:
    return _OPPONENT.search(text) is not None


def mentions_me(text: str) -> bool:
    return _ME.search(text) is not None


@dataclass(frozen=True)
class MoveMention:
    """발화에서 찾은 수. 하나로 정해지지 않으면 uci 없이 후보만 담는다."""

    uci: UciMove | None
    candidates: tuple[UciMove, ...]
    bare: bool  # 수 말고는 다른 말이 없으면 True


def find_move(text: str, board: chess.Board) -> MoveMention | None:
    """발화가 가리키는 수를 board에서 해석한다. 불법 수도 뜻이 분명하면 그대로 돌려준다."""
    if found := _find_castling(text, board):
        return found
    if match := _UCI.search(text) or _NAMED_ORIGIN.search(text):
        src, dst = match[1].lower(), match[2].lower()
        if board.piece_at(chess.parse_square(src)) is not None:
            uci = src + dst + _promotion(board, src, dst, text, match[3])
            return MoveMention(uci, (uci,), _is_bare(text, match[0]))
    if match := _SAN.search(text):
        return _from_san(match, text, board)
    return _from_destination(text, board)


def _find_castling(text: str, board: chess.Board) -> MoveMention | None:
    match = _CASTLE.search(text)
    if match is None:
        return None
    rank = "1" if board.turn == chess.WHITE else "8"
    kingside, queenside = f"e{rank}g{rank}", f"e{rank}c{rank}"
    rest = re.sub(r"[퀸킹롱숏긴짧은]+\s?(?:사이드)?", "", text.replace(match[0], ""))
    bare = _is_bare(rest, "")
    if _QUEENSIDE.search(text):
        return MoveMention(queenside, (queenside,), bare)
    if re.search(r"킹\s?사이드|숏\s?캐슬|짧은\s?캐슬|[Oo0]-[Oo0]", text):
        return MoveMention(kingside, (kingside,), bare)
    legal = [u for u in (kingside, queenside) if _is_legal(board, u)]
    if len(legal) == 2:
        return MoveMention(None, tuple(legal), bare)
    uci = legal[0] if legal else kingside
    return MoveMention(uci, (uci,), bare)


def _from_san(match: re.Match[str], text: str, board: chess.Board) -> MoveMention | None:
    bare = _is_bare(text, match[0])
    san = match[1] + (match[2] or "")
    try:
        uci = board.parse_san(san).uci()
    except ValueError:
        # 핀에 걸린 기물처럼 규칙 때문에 막힌 수도 '왜 안 되는지' 물을 수 있어야 한다.
        letter = match[1][0]
        kind = chess.Piece.from_symbol(letter).piece_type if letter.isupper() else chess.PAWN
        return _mention(board, _reaching(board, kind, match[1][-2:]), bare, text)
    return MoveMention(uci, (uci,), bare)


def _from_destination(text: str, board: chess.Board) -> MoveMention | None:
    squares = [s.lower() for s in _SQUARE.findall(text)]
    if len(set(squares)) != 1:
        return None
    dst = squares[0]
    piece = _PIECE.search(_PROMOTION.sub("", text))
    # 'e4 두면 나이트가 잡히나'의 나이트는 두는 기물이 아니다. 좌표 바로 옆의 이름만 본다.
    mover = _MOVER.search(_PROMOTION.sub("", text))
    kind = _KIND_OF[mover[1] or mover[2]] if mover else None
    rest = text if piece is None else text.replace(piece[0], "")
    bare = _is_bare(rest, *_SQUARE.findall(text))
    if kind is not None:
        return _mention(board, _reaching(board, kind, dst), bare, text)
    # 기물을 말하지 않은 좌표는 체스 기보처럼 폰의 수로 먼저 읽는다.
    pawns = _reaching(board, chess.PAWN, dst, legal_only=True)
    if pawns:
        return _mention(board, pawns, bare, text)
    others = [
        uci
        for other in KIND_KO
        if other != chess.PAWN
        for uci in _reaching(board, other, dst, legal_only=True)
    ]
    return _mention(board, others, bare, text)


def _mention(
    board: chess.Board, candidates: list[str], bare: bool, text: str
) -> MoveMention | None:
    if not candidates:
        return None
    completed = tuple(
        uci + _promotion(board, uci[:2], uci[2:4], text, None) for uci in candidates
    )
    return MoveMention(completed[0] if len(completed) == 1 else None, completed, bare)


def _reaching(
    board: chess.Board, kind: chess.PieceType, dst: str, *, legal_only: bool = False
) -> list[str]:
    """dst로 갈 수 있는 kind 기물의 수. 합법 수가 없으면 행마만 맞는 수를 찾는다."""
    target = chess.BB_SQUARES[chess.parse_square(dst)]
    origins = board.pieces_mask(kind, board.turn)
    legal = {m.uci()[:4] for m in board.generate_legal_moves(origins, target)}
    if legal or legal_only:
        return sorted(legal)
    return sorted({m.uci()[:4] for m in board.generate_pseudo_legal_moves(origins, target)})


def _promotion(
    board: chess.Board, src: str, dst: str, text: str, letter: str | None
) -> str:
    if letter:
        return letter.lower()
    piece = board.piece_at(chess.parse_square(src))
    last_rank = "8" if piece is not None and piece.color == chess.WHITE else "1"
    if piece is None or piece.piece_type != chess.PAWN or dst[1] != last_rank:
        return ""
    named = _PROMOTION.search(text)
    return chess.piece_symbol(_KIND_OF[named[1]]) if named else "q"


def _is_legal(board: chess.Board, uci: str) -> bool:
    return chess.Move.from_uci(uci) in list(board.legal_moves)


def _is_bare(text: str, *tokens: str) -> bool:
    for token in tokens:
        text = text.replace(token, "")
    return not _FILLER.sub("", _PIECE.sub("", text))
