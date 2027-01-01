"""구도 설명 한 편을 채점한다. 엔진 없이 facts.py의 정답과 문장만 본다.

- 까닭(40): 바꾸면 우세가 정말 줄어드는 조건을 댔나. 가장 큰 것 하나나, 큰 것 둘을 대야 만점이다
- 근거(25): 어느 기물이 어느 칸을 지키거나 겨누거나 못 가는지를 말했고, 그 말이 판에서 참인가
- 앞으로(20): 실제로 좋은 수순에 나오는 계획을 말했나
- 구별(15): 설명만 읽고 같은 대국의 다른 장면들 가운데 이 판을 골라낼 수 있나

없는 일을 말하면 25점씩(50점까지), 우세와 상관없는 조건을 까닭이라고 하거나, "공간"이나 "열린다"를 근거 없이 말하거나,
너무 길면 10점씩 깎는다.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence

import chess

from evals_cause.outlook.contract import Frozen, Outlook
from evals_cause.outlook.facts import TRADES, Facts, Kind, Support
from evals_cause.review.words import KIND, NAMED, NAMES, SENTENCE, SQUARE, along, untrue

CAUSE, GROUND, PLAN, APART = 40, 25, 20, 15
LESS_CAUSE, LESS_GROUND, LESS_PLAN = 25, 12, 10  # 절반만 맞았을 때
FALSE, EMPTY = 25, 10
PASS = 70  # 글 하나가 이만하면 괜찮다. 사용자의 평가와 대조한 뒤에 확정한다
LONG = 420
SPREAD = 5  # 한 문장에서 갈 칸을 이보다 많이 대면 계획이 아니다
GUESSES = 4  # 조건을 이보다 많이 대면 아무것이나 늘어놓은 것이라 까닭을 고른 것으로 치지 않는다
IDLE = 0.15  # 바꿔도 우세가 이만큼도 안 줄면 까닭이 아니다
SLOW = 0.4  # 상대에게 한 수를 주어도 우세가 이만큼 안 줄면 서두르지 않아도 된다

_SPOT = r"(?<![a-zA-Z0-9])[a-h][1-8](?!\d)"
_SPOTS = rf"{_SPOT}(?:(?:, ?|[과와] |이?나 |이랑 |하고 ){_SPOT})*"
_SIDE = re.compile(rf"(백|흑)(?:의)? ({_SPOTS}) ({KIND})")
_GUARDS = re.compile(rf"({_SPOTS}) ({KIND})[이가은는도] (?:(?:이제|함께|모두|다|바로) )*({_SPOTS})[을를] (?:(?:모두|다|함께|바로|같이) )*(?:지[켜킨]|지키(?![러려]))")
_DENIES = re.compile(rf"({_SPOTS}) 폰(?: 때문에|이 지켜서|들 때문에) ({_SPOTS})[에로은는을를]")
_LONE = re.compile(rf"({_SPOT})[은는을를] (?:이제 )?({KIND})(?:만|밖에)")
_AIMS = re.compile(rf"({_SPOTS}) ({KIND})[이가은는도] (?:(?:이제|바로|곧장|함께|모두) )*({_SPOTS})(?: (?:{KIND}))?[을를] (?:(?:바로|곧장|함께|모두) )*(?:겨[누눠냥]|노[려리]|공격|눌러|압박)")
_ONLY = re.compile(
    rf"({_SPOT}) ({KIND})[은는도이가] (?:(?:이제|앞으로) )?(?:갈 (?:곳|칸|데)[이은]? (?:이제 )?({_SPOTS})(?:뿐|밖에)|({_SPOTS})(?:로|으로)?(?:만|밖에) (?:갈|못 가|움직|나갈))"
)
_PASSED = re.compile(r"(백|흑)[은이의] ((?:[a-h](?:, ?|[과와] )?)+) ?폰[이은도] (?:모두 )?통과")
_BETTER = re.compile(r"(백|흑)[이은]? ?(?:조금 |훨씬 |확실히 |더 )*(?:좋[아은]|유리|편[하해]|앞서|낫)")

_IF = re.compile(r"[가-힣]면[ ,]|끝내기|오히려|나중")

_TRADE = {
    Kind.QUEENS: re.compile(r"퀸(?:을|이|끼리)? ?(?:서로 )?(?:바[꾸꿔뀌]|교환|없|빠지|사라|남)"),
    Kind.ROOKS: re.compile(r"룩(?:을|이|끼리)? ?(?:서로 )?(?:바[꾸꿔뀌]|교환|없|빠지|사라|남)"),
    Kind.HEAVY: re.compile(r"기물(?:을|이|끼리)? ?(?:서로 |많이 |더 )*(?:바[꾸꿔뀌]|교환|줄|남|빠지)|끝내기|엔드게임"),
}
# "퀸을 바꾸지 마세요"는 결론이다. 바꾸면 무엇이 달라지는지를 같은 문장에서 말해야 까닭이다
_LINK = re.compile(r"(?:자리|칸|공간)[이가]? ?(?:\S+ )?(?:모자라|적|부족|좁|넓)|공격|압박|겨[누눠냥]|노[려리]|통과|약[해한점]|지[켜키]|막[을아히혀]|묶|갇")
_FAST = re.compile(r"서둘|서두르[지면]? ?(?:않으면|못하면)|시간을 주[면지]|한 수(?:만|가|도)? ?(?:늦|급|더 주)|늦[으어]면|지금 바로|시간이 없|급[하해]")
_CALM = re.compile(r"서두[르를] ?(?:필요|이유|것)[은이도가]? ?없|서두르지 않아도|급하지 않|천천히|느긋")
_ROOM = re.compile(r"공간|(?:갈|쓸|나갈|놓을|움직일) (?:곳|칸|자리|데)|칸이 (?:적|모자라|부족)|자리가 (?:모자라|부족|없|좁)|놓기 어려|갇[히혀]|좁")
_STUCK = re.compile(r"갇[히혀]|못 (?:나|돌아|움직|지키|끼)|갈 (?:곳|칸|데)|멀|놀고|떨어져|구석|가장자리|일을 못|할 일이 없|막[혀힌]|빠져")
_CRAMPED = re.compile(r"(백|흑)(?:의)?(?: 기물| 나이트와 비숍| 나이트| 비숍)?[은이]? (?:[^,.]*?)(?:칸|자리|공간|곳)[이가]? ?(?:거의 |더 )?(?:적|모자라|부족|좁|없)")
_CORE = re.compile(r"핵심|가장 큰|까닭은|이유는|덕분|때문에 (?:백|흑)?[이가은]? ?(?:좋|유리|편)")
_VAGUE = re.compile(r"공간|열[려린리]|활동|활발|압박|주도권|조화|구도|약점|편[하해안]|답답|숨")
_TAKES = re.compile(r"[KQRBNa-h]x([a-h][1-8])")  # exd4처럼 적은 수
_MOVES = re.compile(r"밀|보내|옮[기겨]|[두놓]|다음|하려고|[으]?려고|들어[가오갈]|겹[치쳐]|올[리려]|잡[아고으]|가면|노[려리]|계획")


class Graded(Frozen):
    id: str
    total: int
    cause: int = 0
    ground: int = 0
    plan: int = 0
    apart: int = 0
    wrong: tuple[str, ...] = ()  # 판에 없는 일을 말한 것
    notes: tuple[str, ...] = ()  # 점수를 덜 준 까닭


class Claim(Frozen):
    """판에서 참과 거짓을 가릴 수 있는 말 하나."""

    what: str  # named, side, guards, lone, aims, only, passed
    subjects: tuple[str, ...]
    kind: str = ""
    objects: tuple[str, ...] = ()
    side: chess.Color | None = None

    def holds(self, board: chess.Board) -> bool:
        check = {
            "named": self._stands,
            "side": self._stands,
            "guards": self._guards,
            "aims": self._guards,
            "lone": self._lone,
            "only": self._only,
            "passed": self._passed,
        }
        return check[self.what](board)

    def _stands(self, board: chess.Board) -> bool:
        pieces = [board.piece_at(chess.parse_square(s)) for s in self.subjects]
        return all(
            p is not None and p.symbol().upper() == self.kind and (self.side is None or p.color == self.side) for p in pieces
        )

    def _guards(self, board: chess.Board) -> bool:
        """주어마다 하나는 지키고, 칸마다 하나는 지켜 준다."""
        if not self._stands(board):
            return False
        reach = [set(chess.SquareSet(board.attacks(chess.parse_square(s)))) for s in self.subjects]
        goals = {chess.parse_square(s) for s in self.objects}
        return all(r & goals for r in reach) and goals <= set().union(*reach)

    def _lone(self, board: chess.Board) -> bool:
        square = chess.parse_square(self.subjects[0])
        for side in chess.COLORS:
            guards = [board.piece_type_at(s) for s in board.attackers(side, square) if s != square]
            if guards and {chess.piece_symbol(k).upper() for k in guards if k} == {self.kind}:
                return True
        return False

    def _only(self, board: chess.Board) -> bool:
        """말한 칸은 갈 수 있고, 말하지 않은 칸은 막혔거나 더 싼 기물이 지켜서 못 간다."""
        if not self._stands(board):
            return False
        start = chess.parse_square(self.subjects[0])
        side = board.color_at(start)
        open_to = {s for s in board.attacks(start) if board.color_at(s) != side}
        goals = {chess.parse_square(s) for s in self.objects}
        free = {s for s in open_to if not any(board.piece_type_at(a) == chess.PAWN for a in board.attackers(not side, s))}
        return goals <= open_to and free <= goals

    def _passed(self, board: chess.Board) -> bool:
        side = self.side
        assert side is not None
        return all(
            any(chess.square_file(s) == chess.FILE_NAMES.index(f) and _is_passed(board, s, side) for s in board.pieces(chess.PAWN, side))
            for f in self.subjects
        )


def _is_passed(board: chess.Board, pawn: chess.Square, side: chess.Color) -> bool:
    file, rank = chess.square_file(pawn), chess.square_rank(pawn)
    return not any(
        abs(chess.square_file(s) - file) <= 1 and (chess.square_rank(s) > rank) == side and chess.square_rank(s) != rank
        for s in board.pieces(chess.PAWN, not side)
    )


def room(board: chess.Board, side: chess.Color) -> int:
    """기물이 갈 수 있는 칸의 수. 상대 폰이 지키는 칸은 들어가면 손해라 세지 않는다."""
    kinds = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    return sum(
        not any(board.piece_type_at(a) == chess.PAWN for a in board.attackers(not side, to))
        for kind in kinds
        for square in board.pieces(kind, side)
        for to in board.attacks(square)
        if board.color_at(to) != side
    )


def claims(text: str) -> Iterator[Claim]:
    for side, spots, kind in _SIDE.findall(text):
        yield Claim(what="side", subjects=_split(spots), kind=NAMES[kind], side=side == "백")
    for square, kind in NAMED.findall(text):
        yield Claim(what="named", subjects=(square,), kind=NAMES[kind])
    for what, pattern in (("guards", _GUARDS), ("aims", _AIMS)):
        for spots, kind, goals in pattern.findall(text):
            yield Claim(what=what, subjects=_split(spots), kind=NAMES[kind], objects=_split(goals))
    for spots, goals in _DENIES.findall(text):
        yield Claim(what="guards", subjects=_split(spots), kind="P", objects=_split(goals))
    for square, kind in _LONE.findall(text):
        yield Claim(what="lone", subjects=(square,), kind=NAMES[kind])
    for square, kind, first, second in _ONLY.findall(text):
        yield Claim(what="only", subjects=(square,), kind=NAMES[kind], objects=_split(first or second))
    for side, files in _PASSED.findall(text):
        yield Claim(what="passed", subjects=tuple(re.findall(r"[a-h]", files)), side=side == "백")


def _split(spots: str) -> tuple[str, ...]:
    return tuple(SQUARE.findall(spots))


def grade(facts: Facts, said: Outlook) -> Graded:
    text, board = said.text.strip(), chess.Board(facts.position.fen)
    if not text:
        return Graded(id=facts.position.id, total=0, notes=("아무 말도 하지 않음",))
    notes: list[str] = []
    sentences = [t for t in SENTENCE.split(text) if t]
    boards = [board, *_ahead(board, facts.lines), *along(board, said.line)]
    wrong = list(dict.fromkeys(w for t in sentences for w in _falsehoods(facts, t, boards)))
    if said.line and len(along(board, said.line)) < len(said.line):
        wrong.append("둘 수 없는 수순")
    flipped = any(_is_flipped(t, facts.leader) for t in sentences)
    if flipped:
        wrong.append("나쁜 쪽을 좋다고 함")
    cause, refuted = _cause(facts, sentences, notes)
    ground, vague = _ground(sentences, boards, notes)
    cells = {"cause": cause, "ground": ground, "plan": _plan(facts, board, sentences, notes), "apart": _apart(facts, text, notes)}
    total = sum(cells.values()) - min(2 * FALSE, FALSE * (len(wrong) + flipped)) - EMPTY * (refuted + vague)
    if len(text) > LONG:
        notes.append("너무 김")
        total -= EMPTY
    return Graded(id=facts.position.id, total=max(0, total), **cells, wrong=tuple(wrong), notes=tuple(notes))


def _ahead(board: chess.Board, lines: Sequence[Sequence[str]]) -> Iterator[chess.Board]:
    for line in lines:
        yield from along(board, line)


# --- 칸별 점수 ------------------------------------------------------------------


def _cause(facts: Facts, sentences: Sequence[str], notes: list[str]) -> tuple[int, bool]:
    board, text = chess.Board(facts.position.fen), " ".join(sentences)
    told = [s for s in facts.supports if _tells(facts, s, sentences, board)]
    real = [s for s in told if s.is_real]
    idle = [s for s in told if s.high < IDLE and (s.kind in TRADES or s.kind is Kind.TEMPO or _is_core(s, sentences))]
    tempo = next((s for s in facts.supports if s.kind is Kind.TEMPO), None)
    if any(s.kind in (Kind.HEAVY, Kind.MINORS) for s in real):
        idle = [s for s in idle if s.kind not in (Kind.HEAVY, Kind.MINORS)]  # "기물을 바꾸지 않는다"는 둘 중 하나만 맞아도 맞다
    if _CALM.search(text) and tempo is not None and tempo.low >= SLOW:
        idle.append(tempo)
    if idle:
        notes.append("까닭: 바꿔도 우세가 줄지 않는 조건을 댐 (" + ", ".join(dict.fromkeys(s.kind.value for s in idle)) + ")")
    if not real:
        notes.append("까닭: 우세를 떠받치는 조건을 말하지 않음")
        return 0, bool(idle)
    if len({(s.kind, s.square) for s in told}) > GUESSES:
        notes.append("까닭: 조건을 너무 많이 늘어놓음")
        return 0, bool(idle)
    if all(s.kind in TRADES for s in real) and not any(_LINK.search(t) for t in sentences if any(p.search(t) for p in _TRADE.values())):
        notes.append("까닭: 바꾸지 말라고만 하고 왜 그런지는 빠짐")
        return LESS_CAUSE, bool(idle)
    top = max((s for s in facts.supports if s.kind is not Kind.MINE), key=lambda s: s.excess)
    points = {"기물" if s.kind in (Kind.HEAVY, Kind.MINORS) else s.kind.value + s.square for s in real if s.is_main}
    if _CALM.search(text) and tempo is not None and tempo.high < SLOW:
        points.add("급하지 않음")
    if top in real or len(points) > 1:
        return CAUSE, bool(idle)
    notes.append("까닭: 가장 큰 까닭이 따로 있음")
    return LESS_CAUSE, bool(idle)


def _tells(facts: Facts, support: Support, sentences: Sequence[str], board: chess.Board) -> bool:
    text = " ".join(sentences)
    if support.kind in _TRADE:
        hit = bool(_TRADE[support.kind].search(text))
        both = support.kind is Kind.HEAVY and all(_TRADE[k].search(text) for k in (Kind.QUEENS, Kind.ROOKS))
        return hit or both
    if support.kind is Kind.MINORS:
        return bool(_TRADE[Kind.HEAVY].search(text)) and not re.search("끝내기|엔드게임", text)
    if support.kind is Kind.TEMPO:
        return bool(_FAST.search(_CALM.sub("", text)))
    if support.kind is Kind.SPACE:
        # 공간은 내 폰이 지켜서 상대가 못 쓰는 칸을 함께 대야 말한 것이다
        return bool(_ROOM.search(text)) and any(
            c.what == "guards" and c.kind == "P" and c.holds(board) and board.color_at(chess.parse_square(c.subjects[0])) == facts.leader
            for c in claims(text)
        )
    piece = board.piece_at(chess.parse_square(support.square))
    assert piece is not None
    call = re.compile(rf"(?<![a-zA-Z0-9]){support.square} {_word(piece)}")
    # 좋은 쪽 기물은 옮기면 거의 늘 나빠진다. 그 기물이 무엇을 지킨다는 말만으로는 까닭을 댄 것이 아니다
    words = _STUCK if support.kind is Kind.THEIRS else _CORE
    return any(call.search(t) and (words.search(t) or _CORE.search(t)) for t in sentences)


def _is_core(support: Support, sentences: Sequence[str]) -> bool:
    return any(support.square in SQUARE.findall(t) and _CORE.search(t) for t in sentences)


def _word(piece: chess.Piece) -> str:
    return next(word for word, symbol in NAMES.items() if symbol == piece.symbol().upper())


def _ground(sentences: Sequence[str], boards: Sequence[chess.Board], notes: list[str]) -> tuple[int, bool]:
    """참인 관계를 몇 개 말했나. "공간"이나 "열린다"는 같은 문장이나 앞뒤 문장에 그런 관계가 있어야 한다."""
    found = [
        {c for c in claims(t) if c.what not in ("named", "side") and any(c.holds(b) for b in boards)} for t in sentences
    ]
    near = [any(found[max(0, i - 1) : i + 2]) for i in range(len(found))]
    vague = [t for t, grounded in zip(sentences, near, strict=True) if _VAGUE.search(t) and not grounded]
    if vague:
        notes.append("근거: 막연한 말에 칸과 기물이 없음")
    count = len(set().union(*found))
    if not count:
        notes.append("근거: 어느 기물이 어느 칸을 어떻게 하는지 말하지 않음")
    return (GROUND if count > 1 else LESS_GROUND * count), bool(vague)


def _plan(facts: Facts, board: chess.Board, sentences: Sequence[str], notes: list[str]) -> int:
    goals = {uci[2:4] for line in facts.lines for uci in line}
    advice = False
    for text in sentences:
        if not _MOVES.search(text):
            continue
        plain = _DENIES.sub(" ", _GUARDS.sub(" ", text))
        told = set(SQUARE.findall(NAMED.sub(" ", plain))) | set(_TAKES.findall(text))
        if len(told) > SPREAD:
            continue
        if told and 2 * len(told & goals) >= len(told):
            return PLAN
        advice = True
    strategic = any(s.is_real and _tells(facts, s, sentences, board) for s in facts.supports if s.kind in TRADES)
    if advice and strategic:
        notes.append("앞으로: 방향만 말하고 어떤 수인지는 빠짐")
        return LESS_PLAN
    notes.append("앞으로: 좋은 수순에 나오는 계획을 말하지 않음")
    return 0


def _apart(facts: Facts, text: str, notes: list[str]) -> int:
    told = list(claims(text))
    fooled = [fen for fen in facts.siblings if all(c.holds(chess.Board(fen)) for c in told)]
    if not facts.siblings:
        return APART if told else 0
    if fooled:
        notes.append(f"구별: 같은 대국의 다른 장면 {len(facts.siblings)}개 가운데 {len(fooled)}개에도 맞는 말")
    return round(APART * (1 - len(fooled) / len(facts.siblings)))


# --- 없는 일 --------------------------------------------------------------------


def _is_flipped(text: str, leader: chess.Color) -> bool:
    """"퀸이 바뀌면 흑이 편해져요"처럼 조건을 단 말은 지금 누가 좋은지를 말한 것이 아니다."""
    better = {m[1] == "백" for m in _BETTER.finditer(text) if not _IF.search(text[: m.start()])}
    return better == {not leader}


def _falsehoods(facts: Facts, text: str, boards: Sequence[chess.Board]) -> Iterator[str]:
    for claim in claims(text):
        if not any(claim.holds(b) for b in boards):
            words = {"named": "없는 기물", "side": "편이 다른 기물", "guards": "지키지 않는 칸", "aims": "겨누지 않는 칸"}
            words |= {"lone": "그 기물만 지키는 것이 아님", "only": "갈 수 있는 칸이 다름", "passed": "통과한 폰이 아님"}
            yield f"{words[claim.what]}: {' '.join(claim.subjects)} {' '.join(claim.objects)}".strip()
    for side in _CRAMPED.findall(text):
        if all(room(b, side == "백") >= room(b, side != "백") for b in boards):
            yield f"{side}의 기물이 갈 칸이 더 적지 않음"
    if not any(True for _ in claims(text)):
        yield from untrue(text, list(boards))
