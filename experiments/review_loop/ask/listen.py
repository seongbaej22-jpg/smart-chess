"""사람의 말에서 주장의 칸을 채운다.

질문의 종류는 가리지 않는다. 말에 나온 수와 의도를 찾아 주장의 어느 칸인지만 정하고, 말하지 않은 칸은 앞의 주장에서 이어받는다.
수는 지금 판에서만이 아니라 방금 보여 준 수순의 어느 대목에서도 찾는다. 하나로 정해지지 않으면 짐작하지 않고 되묻는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import exchange_gain
from app.coach import utterance as speech
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import SOUND, Effect, Relation
from experiments.review_loop.evidence import after, skip

_KINDS = {name: kind for kind, name in speech.KIND_KO.items()}
_NAMES = "나이트|비숍|폰|룩|퀸|킹"
_KIND = re.compile(rf"({_NAMES})(?!사이드)")
_SQUARE = re.compile(r"(?<![A-Za-z0-9])([A-Ha-h])\s?([1-8])(?![0-9])")
_FILE = re.compile(r"(?<![A-Za-z])([A-Ha-h])\s?(?:파일|줄)")
_TAKE = re.compile(r"잡(?!고\s?있)|먹|따(?:면|버|먹|내|는)")
_HIT = re.compile(r"압박|공격|노리|노려|노린|쫓|위협|괴롭|건드|겨누|겨눠")
_GUARD = re.compile(r"지키|지켜|지킬|보호|방어")
_NEVER = re.compile(r"못\s?(?:오|가|들어|나|두|하|움직|쓰|뛰|잡|먹)|막(?!기물)|차단|방해|수\s?없")
_GO = re.compile(r"놓|보내|보낼|가[려서는고게]|갈|두[려는고]|세우|들어|차지|자리|올|오[려는게]|옮기")
# 의도를 말하는 대목의 끝. 이 앞이 의도다
_MEANT = re.compile(
    r"려고|려는|려던|려면|기\s?위해|고\s?싶|[는을할]\s?(?:의도|생각|목적|계획)|[러]는\s?거|수\s?(?:있|없)|게\s?하(?:려|는)|(?<=못 오)게|(?<=못 가)게|(?<=못하)게"
)
# 수를 말한 대목의 끝. 이 뒤가 의도다
_PLAYED = re.compile(
    r"(?:둔|두는|보낸|보내는|간|가는|민|미는|옮긴|옮기는|잡은|잡는|한|하는|놓은)\s?(?:건|거는|거야|것은|게|이유는?|수는)|"
    r"(?:두|가|밀|보내|옮기|잡|먹|버리|하|놓)(?:으)?면|(?:둬|가|밀어|보내|옮겨|잡아|먹어|해|놓아)서|[로에]\s?(?:둬|가|보내|옮겨|밀어)"
)
# '나이트를 쫓으면'처럼 수를 말하는 대목에 섞인 뜻. 여기 나온 기물은 움직이는 기물이 아니다
_TOWARD = re.compile(rf"(?:[A-Ha-h]\s?[1-8]\s?)?(?:{_NAMES})[을를]\s?(?:쫓|공격|노리|노려|압박|위협|괴롭|지키|지켜)\S*")
_TOLD = re.compile(r"[.?!\n,]|잖아|는데|은데|다음에|그다음|뒤에|후에|나서|했을\s?때|고\s?나면")
_INSTEAD = re.compile(r"대신(?:에)?|말고|보다(?!도)")
_HEDGE = re.compile(r"그러려면|그럴\s?(?:거면|려면)|그게\s?목적이면|그\s?뜻이면")


@dataclass(frozen=True)
class Heard:
    claim: Claim
    fresh: bool = False  # 의도를 이번 말에서 새로 들었다
    options: tuple[str, ...] = ()  # 수가 하나로 정해지지 않을 때
    barred: tuple[chess.PieceType, chess.Square] | None = None  # 뜻은 분명하지만 둘 수 없는 수
    vague: bool = False  # 수도 의도도 찾지 못했다


@dataclass
class _Found:
    board: chess.Board
    move: str | None = None
    options: tuple[str, ...] = ()
    barred: tuple[chess.PieceType, chess.Square] | None = None


def squares_in(text: str) -> list[chess.Square]:
    return [chess.parse_square(f.lower() + r) for f, r in _SQUARE.findall(text)]


def kinds_in(text: str) -> list[chess.PieceType]:
    return [_KINDS[k] for k in _KIND.findall(text)]


def moves_in(text: str, board: chess.Board, topic: chess.Square | None = None) -> list[chess.Move]:
    """text가 말하는, board에서 둘 수 있는 수."""
    moves = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
    squares, kinds, takes = squares_in(text), kinds_in(text), _TAKE.search(text) is not None
    if "캐슬" in text:
        return [m for m in moves if board.is_castling(m)]
    if not squares and not (takes and kinds):
        return []
    if len(squares) >= 2:
        pair = [m for m in moves if m.from_square == squares[0] and m.to_square == squares[-1]]
        if pair or board.color_at(squares[0]) == board.turn:
            return pair
    if squares and board.color_at(squares[-1]) != board.turn:
        mover = _mover(text, kinds, board, squares[-1])
        found = [m for m in moves if m.to_square == squares[-1] and mover in (None, board.piece_type_at(m.from_square))]
        pawns = [m for m in found if board.piece_type_at(m.from_square) == chess.PAWN]
        return pawns if mover is None and pawns and not takes else found
    if not takes:
        return []
    who = [m for m in moves if board.is_capture(m)]
    if squares:
        found = [m for m in who if m.from_square == squares[-1]]
    else:
        found = [m for m in who if board.piece_type_at(m.from_square) == kinds[0]]
        if len(kinds) > 1:  # '비숍으로 나이트를 잡으면'
            found = [m for m in found if board.piece_type_at(m.to_square) == kinds[1]]
    if len(found) > 1:  # 이야기하던 기물이 있으면 그것, 아니면 잡아서 얻는 것이 하나일 때만 그것
        named = [m for m in found if m.to_square == topic]
        sound = [m for m in found if exchange_gain(board, m) >= SOUND]
        found = named if len(named) == 1 else sound if len(sound) == 1 else found
    return found


def _mover(text: str, kinds: list[chess.PieceType], board: chess.Board, spot: chess.Square) -> chess.PieceType | None:
    """움직이는 기물의 종류. 'c6 폰을 퀸으로 잡으면'의 폰은 잡히는 기물이다."""
    if len(kinds) > 1:
        by = re.search(rf"({_NAMES})(?:으로|로|이|가)(?![가-힣])", text)
        rest = [k for k in kinds if k != board.piece_type_at(spot)]
        return _KINDS[by[1]] if by else (rest or kinds)[0]
    if kinds and board.piece_type_at(spot) == kinds[0] and re.search(rf"[1-8]\s?(?:에\s?있는|의)?\s?(?:{_NAMES})", text):
        return None
    return kinds[0] if kinds else None


def effect_in(text: str, board: chess.Board, side: chess.Color) -> Effect | None:
    """side가 바라는 일. 막거나 지키는 말은 상대가 하는 일의 부정으로 옮긴다."""
    squares, kinds = squares_in(text), kinds_in(text)
    spot, kind = (squares[-1] if squares else None), (kinds[0] if kinds else None)
    theirs, mine = _one(board, squares, kinds, not side), _one(board, squares, kinds, side)
    never = _NEVER.search(text) is not None
    if "캐슬" in text:
        return Effect(Relation.CASTLES, side ^ never, never=never)
    if lane := _FILE.search(text):
        return Effect(Relation.OPENS, side ^ never, file=chess.FILE_NAMES.index(lane[1].lower()), never=never)
    if mine is not None and (_GUARD.search(text) or (never and _TAKE.search(text))):
        return Effect(Relation.TAKES, not side, mine, never=True)
    if never:
        if spot is None:
            return None
        who = kind if kind is not None and board.piece_type_at(spot) != kind else None
        return Effect(Relation.STANDS, not side, spot, who, never=True)
    if re.search(r"바꾸|바꿔|바꿀|교환", text) and kind is not None:
        return Effect(Relation.TRADES, side, kind=kind)
    if "메이트" in text or ("킹" in text and _HIT.search(text)):
        return Effect(Relation.HITS, side, board.king(not side))
    if theirs is not None and _TAKE.search(text):
        return Effect(Relation.TAKES, side, theirs)
    if theirs is not None and _HIT.search(text):
        return Effect(Relation.HITS, side, theirs)
    if spot is not None and board.color_at(spot) != side and _GO.search(text):
        return Effect(Relation.STANDS, side, spot, kind)
    return None


def _one(board: chess.Board, squares: list[chess.Square], kinds: list[chess.PieceType], side: chess.Color) -> chess.Square | None:
    """말한 칸에 있는 side의 기물. 칸을 말하지 않았으면 그 종류가 하나뿐일 때만."""
    for spot in reversed(squares):
        if board.color_at(spot) == side:
            return spot
    for kind in reversed(kinds):
        if not squares and len(found := list(board.pieces(kind, side))) == 1:
            return found[0]
    return None


class Ear:
    """한 판과 그 판에서 보여 준 수순을 두고 말을 듣는다."""

    def __init__(self, start: chess.Board, line: tuple[str, ...] = (), topic: chess.Square | None = None) -> None:
        self.line, self.topic = line, topic
        self.told: dict[str, set[str]] = {}  # 판마다 앞에서 말이 오간 수. 같은 말이 두 수를 가리키면 이쪽이다
        self.boards = [chess.Board(start.fen())]
        self.aside: list[chess.Board] = []  # 마지막 대답에서 말한 수순의 판들
        for uci in line:
            self.mention(self.boards[-1].fen(), uci)
            self.boards.append(after(self.boards[-1], uci))

    def mention(self, fen: str, move: str) -> None:
        self.told.setdefault(fen, set()).add(move)

    def follow(self, fen: str, lines: list[tuple[str, ...]], most: int = 6) -> None:
        """대답에서 말한 수순. 다음 말은 그 안의 어느 판을 가리킬 수 있다."""
        self.aside = []
        for line in lines:
            board = chess.Board(fen)
            self.mention(fen, line[0])
            for uci in line[:most]:
                board = after(board, uci)
                self.aside.append(board)

    def hear(self, text: str, last: Claim | None = None) -> Heard:
        here, rest = self._place(text, last.board if last is not None else self.boards[0])
        meant, played = _split(_HEDGE.sub(" ", rest))
        if last is not None and here.fen() == last.fen and (reply := self._reply(played, last)):
            return Heard(last.turned(reply=reply))
        if not meant and (toward := _TOWARD.search(played)):
            meant, played = toward[0], played[: toward.start()] + " " + played[toward.end() :]
        foil = None
        if cut := _INSTEAD.search(played):
            foil = self._find(played[: cut.start()], here, last)
            played = played[cut.end() :]
        found = self._find(played, here, last)
        board = found.board
        same = last is not None and last.fen == board.fen()
        claim = last if last is not None and same else Claim(board.fen())
        if last is not None and not same and last.effect is not None and last.board.turn == board.turn:
            claim = claim.turned(effect=last.effect)
        slots: dict[str, object] = {}
        if found.move is not None:
            slots["move"] = found.move
        if foil is not None and foil.move is not None and foil.board.fen() == board.fen():
            slots["foil"] = foil.move
        elif found.move is not None:
            slots["foil"] = None
        effect = effect_in(meant, board, board.turn) if meant else None
        if effect is not None:
            slots["effect"] = effect
        elif found.move is not None and (claim.effect is None or not _HEDGE.search(text)) and chess.Move.from_uci(found.move) in board.legal_moves:
            # 의도를 말하지 않아도, 잡는 수의 뜻은 분명하다
            move = chess.Move.from_uci(found.move)
            if board.is_capture(move) and board.piece_at(move.to_square):
                slots["effect"] = Effect(Relation.TAKES, board.turn, move.to_square)
        unread = effect is None and bool(meant or _GUARD.search(played) or _HIT.search(played) or _NEVER.search(played))  # 뜻을 말했는데 못 옮겼다
        vague = not slots and not found.options and found.barred is None
        return Heard(claim.turned(**slots), "effect" in slots and slots["effect"] != claim.effect, found.options, found.barred, vague or unread)

    def _reply(self, text: str, last: Claim) -> str | None:
        """상대가 두는 수를 말했으면 응수다. 앞에서 말한 수 다음의 판에서 찾는다."""
        if last.move is None or chess.Move.from_uci(last.move) not in last.board.legal_moves:
            return None
        met = after(last.board, last.move)
        if re.search(r"상대[가는도]?\s" + ("|백[이은도]\\s" if met.turn else "|흑[이은도]\\s"), text) is None:
            return None
        found = moves_in(text, met, self.topic)
        return found[0].uci() if len(found) == 1 else None

    def _place(self, text: str, now: chess.Board) -> tuple[chess.Board, str]:
        """수순을 되짚는 앞말로 대목을 찾고, 묻는 말만 남긴다."""
        parts = [p for p in _TOLD.split(text) if p and p.strip()]
        asked = next((i for i in range(len(parts) - 1, -1, -1) if _speaks(parts[i])), len(parts) - 1)
        here, first = -1, 0
        for i, part in enumerate(parts[:asked]):
            at = [n for n, uci in enumerate(self.line) if chess.Move.from_uci(uci) in moves_in(part, self.boards[n])]
            if at and not _MEANT.search(part):
                here, first = max(here, at[0] + 1), i + 1
        return now if here < 0 else self.boards[here], " ".join(parts[first:]) if parts else text

    def _find(self, text: str, here: chess.Board, last: Claim | None) -> _Found:
        """말한 수를 둘 수 있는 판. 이야기하던 판, 방금 대답한 수순, 처음 보여 준 수순의 차례로 찾는다."""
        rest = [b for b in (*self.aside, *self.boards) if last is None or b.turn == last.board.turn]
        if not any(_pictured(text, b) for b in (here, *rest)):
            rest += _imagined(text, here)
        for board in (here, *rest):
            if not _pictured(text, board):
                continue
            found = moves_in(text, board, self.topic)
            if len(found) > 1:
                told = [m for m in found if m.uci() in self.told.get(board.fen(), ())]
                found = told if len(told) == 1 else found
            if len(found) == 1:
                return _Found(board, found[0].uci())
            if found:  # 이 대목에서 둘 이상으로 읽히면 다른 대목을 뒤지지 않고 묻는다
                return _Found(board, options=tuple(m.uci() for m in found))
        squares, kinds = squares_in(text), kinds_in(text)
        if squares and kinds:
            for board in (here, *rest):
                kind = _mover(text, kinds, board, squares[-1])
                if kind is not None and _pictured(text, board) and board.pieces(kind, board.turn) and board.color_at(squares[-1]) != board.turn:
                    return _Found(board, barred=(kind, squares[-1]))
        return _Found(here)


def _pictured(text: str, board: chess.Board) -> bool:
    """말에 나온 '칸 + 기물'이 그 판에 정말 있는가. 'd3 나이트'라고 하면 나이트가 d3에 온 뒤의 판을 말하는 것이다."""
    named = re.findall(rf"([A-Ha-h])\s?([1-8])\s?(?:에\s?있는|의)?\s?({_NAMES})", text)
    return all(board.piece_type_at(chess.parse_square(f.lower() + r)) == _KINDS[k] for f, r, k in named)


def _imagined(text: str, board: chess.Board) -> list[chess.Board]:
    """상대가 한 수를 더 두어 말한 모습이 되는 판. 그런 수가 하나뿐일 때만."""
    free = skip(board)
    found = [] if free is None else [b for m in free.legal_moves if _pictured(text, b := after(free, m.uci()))]
    return found if len(found) == 1 else []


def _speaks(part: str) -> bool:
    return bool(_TAKE.search(part) or squares_in(part) or _FILE.search(part) or "캐슬" in part)


def _split(text: str) -> tuple[str, str]:
    """의도를 말한 대목과 수를 말한 대목."""
    found = _MEANT.search(text)
    if found is None:
        return "", text
    before, rest = text[: found.end()], text[found.end() :]
    cut = [m.end() for m in _PLAYED.finditer(text[: found.start()])]
    return (before[cut[-1] :], before[: cut[-1]] + rest) if cut else (before, rest)


__all__ = ["Ear", "Heard", "effect_in", "kinds_in", "moves_in", "squares_in"]
