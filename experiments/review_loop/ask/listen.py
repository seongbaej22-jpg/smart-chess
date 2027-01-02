"""사람의 말에서 주장의 칸을 채운다.

질문의 종류는 가리지 않는다. 말에 나온 수와 의도를 찾아 주장의 어느 칸인지만 정하고, 말하지 않은 칸은 앞의 주장에서 이어받는다.
수는 지금 판에서만이 아니라 방금 보여 준 수순의 어느 대목에서도 찾는다. 하나로 정해지지 않으면 짐작하지 않고 되묻는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import chess

from app.analyzer.fact_extractor import exchange_gain
from app.coach import utterance as speech
from experiments.review_loop.ask import concept
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import SOUND, Effect, Idea, Relation
from experiments.review_loop.evidence import after, skip

_KINDS = {name: kind for kind, name in speech.KIND_KO.items()}
_NAMES = "나이트|비숍|폰|룩|퀸|킹"
_KIND = re.compile(rf"({_NAMES})(?!사이드)")
_SQUARE = re.compile(r"(?<![A-Za-z0-9])([A-Ha-h])\s?([1-8])(?![0-9])")
_FILE = re.compile(r"(?<![A-Za-z])([A-Ha-h])\s?(?:파일|줄)")
_NOTE = re.compile(r"(?<![A-Za-z0-9])(?:[O0]-[O0](?:-[O0])?|[NBRQK][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8])(?![0-9])")
_TAKE = re.compile(r"잡(?!고\s?있)|먹|따(?:면|버|먹|내|는)")
_HIT = re.compile(r"압박|공격|노리|노려|노린|쫓|위협|괴롭|건드|겨누|겨눠")
_GUARD = re.compile(r"지키|지켜|지킬|보호|방어")
_NEVER = re.compile(r"못\s?(?:오|가|들어|나|두|하|움직|쓰|뛰|잡|먹)|막(?!기물)|차단|방해|수\s?없")
_GO = re.compile(r"놓|보내|보낼|가[려서는고게]|갈|두[려는고]|세우|들어|차지|자리|올|오[려는게]|옮기")
# 의도를 말하는 대목의 끝. 이 앞이 의도다
_MEANT = re.compile(
    r"려고|려는|려던|려면|기\s?위해|고\s?싶|[는을할]\s?(?:의도|생각|목적|계획)|[러]는\s?거|수\s?(?:있|없)|게\s?하(?:려|는)|(?<=못 오)게|(?<=못 가)게|(?<=못하)게|(?<=못 들어오)게|(?<=못 들어가)게|(?<=못 쓰)게|(?<=못 나오)게|(?<=못 밀)게"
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

_CELL = r"(?<![A-Za-z0-9])[A-Ha-h]\s?[1-8](?![0-9])"
_OF = r"\s?(?:에\s?있는\s|에\s?|자리|칸|폰)?\s?(?:은|는|이|가|을|를|의|라는|인)?\s?(?:상대|흑|백|내|제|우리|나의)?(?:의|에게는?|한테는?|이|은)?\s?(?:이미\s|아직\s|원래\s|완전히\s|사실\s)?"
_NAMED = {
    Idea.BACKWARD: r"뒤처[진져]\S*|뒤쳐[진져]\S*|백워드",
    Idea.HOLE: r"약한\s?(?:칸|자리)|약칸|빈\s?구멍|구멍|전초\s?기지|아웃\s?포스트|"
    r"폰(?:으로|이|한테|에게)?\s?(?:더는\s|다시는\s|절대\s|영영\s)?(?:못\s?(?:쫓|지키|건드|막|노리)\S*|(?:쫓|쫓아낼|지킬|건드릴|막을|공격할)\s?수\s?(?:가\s)?없\S*)(?:\s?(?:칸|자리))?",
    Idea.SPACE: r"공간|영역|영토|활동\s?반경|(?:자리|땅)[을를]?\s?(?=넓|더\s?넓|많이|뺏|빼앗|좁)|(?:답답|갑갑|비좁|좁)(?:하게|게)\s?(?:만들|하)\S*",
}
# '뒤처진 c6 폰', 'c5가 약한 칸', '약한 칸인 c5', '약한 c5 칸'에서 이름과 칸을 함께 떼어 낸다
_PHRASE = {
    idea: re.compile(rf"(?:(?P<a>{_CELL}){_OF})?(?:{words})(?:[이인]\s)?(?:\s?(?:상대|흑|백)?의?\s?(?P<b>{_CELL})(?!\s?(?:로|으로|에|까지)))?(?:\s?(?:폰|칸|자리))?(?:이?니까|이?라서|이?잖아|이?라고|이?라|이?고|이?지만)?[을를이가은는에]?")
    for idea, words in _NAMED.items()
}
_WEAK_AT = re.compile(rf"약한\s?(?P<a>{_CELL})\s?(?:칸|자리)?[을를이가은는에]?")
_SEAT = re.compile(r"차지|세우|세워|놓|들어|자리\s?잡|서\s?있|버티|앉|점령|박")
# 그래서 누가 무엇을 하게 되는지 정해지지 않은 넓은 말. 짐작하지 않고 어느 쪽인지 되묻는다
_BROAD = (
    (re.compile(r"주도권|이니셔티브|선수를?\s?잡"), "주도권은 여러 뜻이 있어요. 킹을 공격하려는 건가요, 아니면 상대가 막느라 수를 쓰게 해서 시간을 벌려는 건가요?"),
    (re.compile(r"중앙|센터"), "중앙에서 무엇을 하려는 건가요? 폰을 밀어 공간을 넓히려는 건가요, 아니면 기물을 어느 칸에 세우려는 건가요?"),
    (re.compile(r"활동성|활발|활약|편하게|좋은\s?자리|나은\s?자리|좋은\s?위치|전개|발전"), "그 기물로 무엇을 하려는 건가요? 가려는 칸이나 노리는 기물이 있으면 말씀해 주세요."),
    (re.compile(r"압박|압력|공격적|공세"), "무엇을 압박하려는 건가요? 킹인가요, 아니면 노리는 폰이나 기물이 있나요?"),
    (re.compile(r"유리|우위|우세|이득|이점|포지션|흐름|템포|균형|안정|단단|튼튼|구조|약점"), "어떤 점이 좋아진다고 보셨어요? 잡거나 공격하려는 기물, 차지하려는 칸, 넓히려는 자리 가운데 어느 쪽에 가까운가요?"),
)
_PRESS = re.compile(r"그래도|그렇지만|하지만|정말|진짜|확실|아니야|아닌가|아냐|않아|않나|맞잖|맞지|괜찮|좋은\s?거|왜\b|다시")


@dataclass(frozen=True)
class Heard:
    claim: Claim
    fresh: bool = False  # 의도를 이번 말에서 새로 들었다
    options: tuple[str, ...] = ()  # 수가 하나로 정해지지 않을 때
    barred: tuple[chess.PieceType, chess.Square] | None = None  # 뜻은 분명하지만 둘 수 없는 수
    vague: bool = False  # 수도 의도도 찾지 못했다
    ask: str = ""  # 넓은 말이라 어느 뜻인지 되묻는 말
    again: bool = False  # 새로 말한 칸 없이 앞의 주장을 다시 물었다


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
    for note in _NOTE.findall(text):  # 'exd4', 'Nf3'
        try:
            return [board.parse_san(note.replace("0", "O"))]
        except ValueError:
            continue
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


def _idea(text: str) -> tuple[Idea | None, chess.Square | None, str]:
    """약한 칸, 뒤처진 폰, 공간을 부르는 말과 거기 붙은 칸을 떼어 낸다. 남은 말에서 수를 찾는다."""
    hits = [(idea, m) for idea, words in _PHRASE.items() if (m := words.search(text))]
    if not hits and (m := _WEAK_AT.search(text)):
        hits = [(Idea.HOLE, m)]
    if not hits:
        return None, None, text
    by = {idea: m for idea, m in hits}
    idea = hits[0][0]
    if Idea.BACKWARD in by and Idea.HOLE in by:  # '뒤처진 폰 앞의 약한 칸을 차지하려고'
        idea = Idea.HOLE if _SEAT.search(text) else Idea.BACKWARD
    told = by[idea].groupdict()
    cell = told.get("b") or told.get("a")
    rest = text
    if idea is Idea.SPACE and told.get("b"):  # '답답하게 만들려고 b4로 밀면'의 칸은 수의 칸이다
        rest, cell = text[: by[idea].start("b")] + " " + text[by[idea].start("b") :], told.get("a")
        by = {idea: re.compile(re.escape(text[by[idea].start() : by[idea].start("b")])).search(rest) or by[idea]}
        hits = [(idea, by[idea])]
    for _, m in sorted(hits, key=lambda h: -h[1].start()):
        rest = rest[: m.start()] + " " + rest[m.end() :]
    return idea, None if cell is None else chess.parse_square(re.sub(r"\s", "", cell).lower()), rest


def _promise(idea: Idea, named: chess.Square | None, board: chess.Board, move: str | None, text: str, meant: str) -> Effect | None:
    """이름을 부른 의도를 관계로. 칸을 말하지 않았으면 수와 판에서 하나로 정해질 때만 채운다."""
    side, step = board.turn, chess.Move.from_uci(move) if move else None
    own = {step.from_square, step.to_square} if step else set()
    spots = [s for s in (squares_in(meant) or squares_in(text)) if s not in own]
    spot = named if named is not None else spots[-1] if spots else None
    never = _NEVER.search(text) is not None or _GUARD.search(text) is not None
    then = after(board, step.uci()) if step is not None and step in board.legal_moves else board
    if idea is Idea.SPACE:
        if never and not re.search(r"넓|빼앗|뺏|좁|답답|갑갑", text):
            return None
        if spot is not None and never and board.color_at(spot) is not side and re.search(r"상대|못\s?넓|넓히지\s?못", text):
            return Effect(Relation.STANDS, not side, spot, chess.PAWN, never=True, idea=idea)
        if step is not None and board.piece_type_at(step.from_square) == chess.PAWN:
            spot = step.to_square
        return Effect(Relation.STANDS, side, spot, chess.PAWN, idea=idea) if step is not None else None
    if idea is Idea.HOLE:
        mover = board.piece_type_at(step.from_square) if step else None
        if spot is None and step is not None and mover in concept.MINORS:
            spot = step.to_square
        if spot is None:
            found = [s.square for s in concept.signs(then, not side) if s.idea is Idea.HOLE]
            spot = found[0] if len(found) == 1 else None
        if spot is None:
            return None
        mine = never and concept.hole(board, spot, not side) is None  # 내 약한 칸에 상대가 못 오게
        kinds = [k for k in kinds_in(meant) if k in concept.MINORS] or ([mover] if mover in concept.MINORS and not mine else [])
        return Effect(Relation.STANDS, side ^ mine, spot, kinds[0] if kinds else None, never=mine, idea=idea)
    if spot is not None and board.piece_type_at(spot) != chess.PAWN:
        late = concept.hole(board, spot, not side)  # '뒤처진 폰이 c5로 못 나오게'
        if late is not None and late.pawn is not None and never:
            return Effect(Relation.STANDS, not side, spot, chess.PAWN, never=True, idea=idea)
        spot = None
    if spot is None:
        found = [s.square for c in (not side, side) for s in concept.signs(then, c) if s.idea is Idea.BACKWARD]
        foes = [s for s in found if board.color_at(s) != side]
        spot = foes[0] if len(foes) == 1 else found[0] if len(found) == 1 else None
    if spot is None:
        return None
    if board.color_at(spot) == side:
        return Effect(Relation.TAKES, not side, spot, never=True, idea=idea)
    if never and re.search(r"못\s?(?:나오|밀|움직|나가|전진|풀)|막", text):
        front = spot + (8 if side == chess.BLACK else -8)
        return Effect(Relation.STANDS, not side, front, chess.PAWN, never=True, idea=idea)
    return Effect(Relation.TAKES if _TAKE.search(text) else Relation.HITS, side, spot, idea=idea)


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
        idea, named, text = _idea(text)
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
        if idea is not None and found.move is None and not found.options:
            found = self._near(text, here, last) or found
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
        move = found.move or (claim.move if found.barred is None and not found.options else None)
        effect, lost = None, False
        if idea is not None:
            effect = _promise(idea, named, board, move, text, meant)
            lost = effect is None
        elif meant:
            effect = effect_in(meant, board, board.turn)
        if idea is None and effect is None and claim.effect is not None and claim.effect.idea is Idea.SPACE and found.move and claim.move:
            if claim.effect.square == chess.parse_square(claim.move[2:4]) and board.piece_type_at(chess.parse_square(found.move[:2])) == chess.PAWN:
                slots["effect"] = replace(claim.effect, square=chess.parse_square(found.move[2:4]))  # 미는 폰을 바꾸면 넓히는 자리도 따라간다
        if effect is not None:
            slots["effect"] = effect
        elif "effect" in slots:
            pass
        elif found.move is not None and (claim.effect is None or not _HEDGE.search(text)) and chess.Move.from_uci(found.move) in board.legal_moves:
            # 의도를 말하지 않아도, 잡는 수의 뜻은 분명하다
            step = chess.Move.from_uci(found.move)
            if board.is_capture(step) and board.piece_at(step.to_square):
                slots["effect"] = Effect(Relation.TAKES, board.turn, step.to_square)
        unread = effect is None and bool(meant or _GUARD.search(played) or _HIT.search(played) or _NEVER.search(played))  # 뜻을 말했는데 못 옮겼다
        vague = not slots and not found.options and found.barred is None
        if effect is None and idea is None and not found.options and found.barred is None and (broad := next((ask for words, ask in _BROAD if words.search(text)), "")):
            return Heard(claim.turned(**{**slots, "effect": None if "move" in slots else claim.effect}), ask=broad)
        if lost and not found.options and found.barred is None:
            asks = {Idea.BACKWARD: "어느 폰을 말씀하시는 거예요? 칸을 함께 말씀해 주세요.", Idea.HOLE: "어느 칸을 말씀하시는 거예요? c5처럼 칸을 함께 말씀해 주세요."}
            return Heard(claim.turned(**slots), ask=asks.get(idea or Idea.SPACE, "어느 폰을 밀어 공간을 넓히려는 건가요?"))
        if last is not None and last.move is not None and re.search(r"상대[가는도]?\s.*(?:면|다면)(?:\s|\?|$)", text) and found.move is None and effect is None:
            return Heard(last, ask="상대의 어느 수를 말씀하시는 거예요? 기물과 가는 칸을 함께 말씀해 주세요.")
        if vague and last is not None and last.move is not None and not unread and _PRESS.search(text):
            return Heard(last, again=True)
        if last is not None and claim.turned(**slots) == last and last.move is not None and not unread:
            return Heard(last, again=True)
        return Heard(claim.turned(**slots), "effect" in slots and slots["effect"] != claim.effect, found.options, found.barred, vague or unread)

    def _near(self, text: str, here: chess.Board, last: Claim | None) -> _Found | None:
        """이름을 부른 말에는 수의 칸과 노리는 칸이 섞인다. 칸을 하나씩만 남기고 둘 수 있는 수를 찾는다."""
        cells = [m.span() for m in _SQUARE.finditer(text)]
        for keep in cells:
            kept = "".join(c if keep[0] <= i < keep[1] or not any(a <= i < b for a, b in cells) else " " for i, c in enumerate(text))
            found = self._find(kept, here, last)
            if found.move is not None:
                return found
        return None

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
    if found is None:  # '나이트를 e5로 보내서 c6을 공격하면'
        first = re.search(r"(?:보내|옮겨|밀어|두어|둬|가|놓아|빼)서\s", text)
        if first is not None and (_HIT.search(text, first.end()) or _TAKE.search(text, first.end()) or _SEAT.search(text, first.end())):
            return text[first.end() :], text[: first.end()]
        return "", text
    before, rest = text[: found.end()], text[found.end() :]
    cut = [m.end() for m in _PLAYED.finditer(text[: found.start()])]
    return (before[cut[-1] :], before[: cut[-1]] + rest) if cut else (before, rest)


__all__ = ["Ear", "Heard", "effect_in", "kinds_in", "moves_in", "squares_in"]
