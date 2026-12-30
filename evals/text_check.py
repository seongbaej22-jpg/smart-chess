"""코치가 한 말에서 칸·기물·수를 뽑아 실제 판과 대조한다.

판에 없는 것을 말했을 때만 잡는다. 뜻이 여러 가지인 문장은 건드리지 않으므로 '문제가 없다'가
'문장이 맞다'는 뜻은 아니다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import chess

from evals import truth
from evals.answer import Answer, Spoken

KINDS = {
    "킹": chess.KING,
    "퀸": chess.QUEEN,
    "룩": chess.ROOK,
    "비숍": chess.BISHOP,
    "나이트": chess.KNIGHT,
    "폰": chess.PAWN,
}
COLORS = {"백": chess.WHITE, "흑": chess.BLACK}
_SQ = r"(?<![A-Za-z0-9])([a-h][1-8])(?![0-9])"
_COLOR = r"(?:(백|흑)(?:의)?\s*)?"
_KIND = r"(킹(?!사이드)|퀸(?!사이드)|룩|비숍|나이트|(?<!스마트)폰)"

# 'c6의 나이트', 'c6 흑 나이트'
_PIECE_ON = re.compile(_SQ + r"(?:에 있는|에 놓인|에 선|칸의|\s칸의|의)?\s*" + _COLOR + _KIND)
# '백 나이트가 d5에서', '나이트는 d5에 있어요'
_PIECE_AT = re.compile(_COLOR + _KIND + r"(?:이|가|은|는|을|를|도)?\s*" + _SQ + r"(?:에서|에 (?:있|서|박|버티|묶))")
# '나이트를 d5로'
_PIECE_TO = re.compile(_COLOR + _KIND + r"(?:이|가|은|는|을|를)?\s*" + _SQ + r"(?:으로|로)(?!부터)")
_COLORED = re.compile(r"(백|흑)(?:의)?\s*" + _KIND)
_OPEN_FILE = re.compile(r"열린\s*([a-h])\s?파일|([a-h])\s?파일(?:이|은|도)?\s*(?:열려|열린|뚫려|비어)")
_NOT_OPEN = re.compile(r"(?:닫힌|막힌|반쯤 열린)\s*$")
_MATE = re.compile(r"(\d+)\s?수\s?(?:안에|만에|뒤에|메이트)")
# 'd5 퀸을 지키는 기물이 하나도 없어요'
_UNGUARDED = re.compile(_SQ + r"[^.]{0,12}지키는 기물이 (?:하나도 )?없")
# 'c6 나이트는 갈 수 있는 칸이 5개', 'b2 비숍은 2칸만 갈 수 있고'
_ROOM = re.compile(_SQ + r"[^.]{0,12}?(?:갈 수 있는 칸이 (\d+)|(\d+)\s?칸(?:만|까지)? 갈 수)")
# 'd4 폰은 공격 1개를 받고 수비는 2개'
_DUEL = re.compile(_SQ + r"[^.]{0,8}공격(?:은|을)? (\d+)개[^.]{0,8}수비(?:는|를)? (\d+)개")
# 'e8 룩이 멀리까지 닿아요'
_FAR = re.compile(_SQ + r"[^.]{0,6}멀리(?:까지)?\s*(?:닿|뻗|본|바라)")
_FAR_SQUARES = 3  # 한 방향으로 이만큼도 못 가면 멀리 닿는다고 할 수 없다
_SAN = re.compile(r"(?<![A-Za-z])([KQRBN][a-h1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)")


def problems(line: Spoken, base_fen: str, *, mate_known: int | None = None) -> list[str]:
    """한 문장에서 판과 어긋나는 말. 문장은 말하기 전과 후, 질문할 때의 판 중 하나와 맞으면 된다."""
    boards = [chess.Board(f) for f in dict.fromkeys((line.fen_before, line.fen_after, base_fen))]
    text = line.text
    found: list[str] = []
    for m in _PIECE_ON.finditer(text):
        found += _check_on(boards, m[1], m[2], m[3])
    for m in _PIECE_AT.finditer(text):
        found += _check_on(boards, m[3], m[1], m[2])
    for m in _PIECE_TO.finditer(text):
        if not any(_can_reach(b, m[1], m[2], m[3]) for b in boards):
            found.append(f"{m[1] or ''} {m[2]}은(는) {m[3]}(으)로 갈 수 없음".strip())
    for m in _COLORED.finditer(text):
        if not any(b.pieces(KINDS[m[2]], COLORS[m[1]]) for b in boards):
            found.append(f"판에 {m[1]} {m[2]}이(가) 없음")
    for m in _OPEN_FILE.finditer(text):
        file = m[1] or m[2]
        half = "반" in text[max(0, m.start() - 4) : m.start()]
        if _NOT_OPEN.search(text[: m.start()]) or half:
            continue
        if not any(_is_open(b, file) for b in boards):
            found.append(f"{file}파일은 열려 있지 않음")
    for m in _SAN.finditer(text):
        if not any(_legal_san(b, m[1]) for b in boards):
            found.append(f"둘 수 없는 수 {m[1]}")
    for m in _UNGUARDED.finditer(text):
        if not any(_guards(b, m[1]) == 0 for b in boards):
            found.append(f"{m[1]}을(를) 지키는 기물이 있음")
    for m in _ROOM.finditer(text):
        said = int(m[2] or m[3])
        if not any(said == len(truth.free_squares(b, chess.parse_square(m[1]))) for b in boards):
            found.append(f"{m[1]} 기물이 갈 수 있는 칸은 {said}개가 아님")
    for m in _DUEL.finditer(text):
        if not any((int(m[2]), int(m[3])) == (_hunters(b, m[1]), _guards(b, m[1])) for b in boards):
            found.append(f"{m[1]}의 공격·수비 수가 다름")
    for m in _FAR.finditer(text):
        along = re.search(r"([a-h])\s?파일", text[: m.start()])
        file = along[1] if along is not None else None
        if not any(truth.longest_reach(b, chess.parse_square(m[1]), file) >= _FAR_SQUARES for b in boards):
            found.append(f"{m[1]} 기물은 가까이에서 길이 막혀 멀리 닿지 않음")
    mate = _MATE.search(text) if "메이트" in text else None
    if mate is not None and mate_known is None:
        found.append(f"강제 메이트가 아닌데 {mate[1]}수 메이트라고 말함")
    return list(dict.fromkeys(found))


def answer_problems(answer: Answer, base_fen: str, *, mate_known: int | None = None) -> list[str]:
    found: list[str] = []
    for line in answer.spoken:
        found += [f"“{line.text}” → {p}" for p in problems(line, base_fen, mate_known=mate_known)]
        for square in line.squares:
            if square not in chess.SQUARE_NAMES:
                found.append(f"없는 칸에 LED: {square}")
    return found


def named_squares(text: str) -> frozenset[str]:
    return frozenset(re.findall(_SQ, text))


def names_piece(text: str, board: chess.Board, square: str) -> bool:
    """square의 기물을 칸 이름이나 기물 이름으로 말했는지."""
    if square in text:
        return True
    kind = board.piece_type_at(chess.parse_square(square))
    return any(word in text for word, value in KINDS.items() if value == kind)


def _check_on(boards: Iterable[chess.Board], square: str, color: str | None, kind: str) -> list[str]:
    for board in boards:
        piece = board.piece_at(chess.parse_square(square))
        if piece is None or piece.piece_type != KINDS[kind]:
            continue
        if color is None or piece.color == COLORS[color]:
            return []
    return [f"{square}에 {(color + ' ') if color else ''}{kind}이(가) 없음"]


def _can_reach(board: chess.Board, color: str | None, kind: str, square: str) -> bool:
    target = chess.parse_square(square)
    piece = board.piece_at(target)
    if piece is not None and piece.piece_type == KINDS[kind] and color in (None, *_word(piece.color)):
        return True  # 이미 그 칸에 가 있다
    for side in chess.COLORS if color is None else (COLORS[color],):
        view = truth.seen_from(board, side)
        if any(
            m.to_square == target and view.piece_type_at(m.from_square) == KINDS[kind]
            for m in view.legal_moves
        ):
            return True
    return False


def _guards(board: chess.Board, square: str) -> int | None:
    """그 칸의 기물을 지키는 자기편 기물 수. 빈칸이면 None."""
    color = board.color_at(chess.parse_square(square))
    return None if color is None else len(board.attackers(color, chess.parse_square(square)))


def _hunters(board: chess.Board, square: str) -> int | None:
    color = board.color_at(chess.parse_square(square))
    return None if color is None else len(board.attackers(not color, chess.parse_square(square)))


def _word(color: chess.Color) -> tuple[str, ...]:
    return tuple(word for word, value in COLORS.items() if value == color)


def _is_open(board: chess.Board, file: str) -> bool:
    """폰이 하나도 없거나, 한쪽 폰만 없는 파일. '열린'이라고 줄여 말하는 것까지 허용한다."""
    half = truth.half_open_files(board, chess.WHITE) | truth.half_open_files(board, chess.BLACK)
    return file in truth.open_files(board) | half


def _legal_san(board: chess.Board, san: str) -> bool:
    for color in chess.COLORS:
        try:
            truth.seen_from(board, color).parse_san(san.rstrip("+#"))
        except ValueError:
            continue
        return True
    return False
