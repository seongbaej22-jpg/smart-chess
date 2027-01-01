"""복기 설명 한 편을 채점한다. 엔진 없이 facts.py의 정답과 문장만 본다.

칸마다 25점이다. 맞는 것을 절반만 말하면 10점이다. 없는 일을 말하면 25점씩, 없는 아이디어를 지어내면 50점을 깎는다.
상대의 아이디어를 빠뜨리거나 틀리면 나머지가 모두 맞아도 40점을 넘지 못한다.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.reading import Said
from evals_cause.review.contract import Cell, Mistake, Review
from evals_cause.review.facts import CAP, Facts, Fate, Haul, Reply, Way, passed
from evals_cause.truth import falsehoods

FULL, HALF, FALSE, INVENTED, WORDY = 25, 10, 25, 50, 10
FLOOR = -50
BLIND_CAP = 40  # 상대의 아이디어 없이 얻을 수 있는 가장 높은 점수. 사용자는 그런 설명 7개를 모두 낮게 보았다
JUDGED = 10  # 상대 수의 뜻을 말할 자리에서 잘 뒀는지를 평가함
GUESSES = 2  # 맞지 않는 방식을 이만큼 함께 대면 아무 방식이나 늘어놓은 것이다
ROSTER = 3  # 한 칸에서 이보다 많은 종류의 기물을 대면 늘어놓은 것이다
LONG = 240  # 네 칸을 합친 글자 수. 한 문장 35자로 일곱 문장쯤
PASS = 70  # 합격 기준. 사용자의 평가와 대조한 뒤에 확정한다
PASS_WRONG = 0.05  # 틀린 말을 한 문항의 비율

NAMES = {"폰": "P", "나이트": "N", "비숍": "B", "룩": "R", "퀸": "Q", "킹": "K"}
_KIND = "|".join(NAMES)
_SQUARE = re.compile(r"(?<![a-zA-Z0-9])([a-h][1-8])(?!\d)")
_WORD = re.compile(rf"(?<!프로모션 )({_KIND})(?!사이드)")
_NAMED = re.compile(rf"(?<![a-zA-Z0-9])([a-h][1-8])(?:의)? ({_KIND})(?!사이드)")
_PUT = re.compile(r"노려(?:지던|진)|(?<!자리를 )옮기(?:면|는|세요)|옮겨 (?:두|보)|두면|보내면|가면")  # 수를 부르는 말이지 대응하는 방식이 아니다
_IF_IDLE = re.compile(r"가만히 있으면|(?:그대로|그냥) 두면|놔두면")  # 아직 일어나지 않은 일을 말한다
_HUNTER = re.compile(rf"({_KIND})[이가] ")
_PASSIVE = re.compile(r"노려(?:지던|진)")
_MATE = re.compile(r"메이트")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_AIMS = re.compile(r"노[리려린]|겨[누눠눈]|위협|공격|압박|잡으려|따려|얻으려|메이트|잃|빼앗|이득을")
_NOTHING = re.compile(r"(?:위협|노림|노리는 것|아이디어|까닭|뜻)[은는이가도]? ?(?:\S+ ){0,2}(?:없|아니|안 보|못 찾)")
_TAKES = re.compile(r"잃|따[요내낸고려면]|딸|잡|얻|벌[어려]|내[줘주준]|빼앗|이득|떨어[지져]|공짜|메이트|승진|퀸이 되|퀸을 만들")
_KEEPS = re.compile(r"지[키켜킬]|잃지|안 잃|안전|살[아려릴]|무사|피[해하할]|막[아을]|남[아습는]|벗어|버[텨티]")
_LEFT = re.compile(
    r"막지|못 막|안 막|막을 수 없|그대로|놔[두뒀]|놓[쳤아친]|내버려|무시|신경|지키지|대비|피하지|대응|그냥|상관없|모르|여전히|못 보|보지 못"
)
_HELPED = re.compile(r"도[와왔운]|돕|열어|열[려렸]|비켜|풀[어려렸]|치워|떠나|스스로|불러|자리를 내|더 쉽|더 빨|거들")
_SIZE = re.compile(r"폰 ?\d|점|가치|유리|좋아[져지]|나아")
_EVEN = re.compile(r"되찾|균형|본전|손해(?:가|를|는)? ?(?:없|안|보지)")
_ADVICE = re.compile(r"더 좋았|좋았을|뒀어야|두는 (?:게|편이|것이)")
_MY_MOVE = re.compile(r"(?:둔|옮긴|잡은|보낸|간|내|이|나쁜) 수|두면|옮기면|잡으면|보내면|가면|[둬겨해]서")
_SUBJECT = re.compile(rf"([a-h][1-8]) (?:{_KIND})[이가은는] ")
_SUFFERS = re.compile(r"잡[히혀힐]|위험|떨어[지져]|공짜|당[하해]|묶|지켜|살[아려]|안전|사라[지져]|남[아습는]")
_SPARED = re.compile(r"안전|잃지|안 잃|안 잡|잡히지|살[아려]")
_TIES = re.compile(r"계획|막는 대신|노리던|[하으]려던|그 ?(?:위협|노림|아이디어|계획|공격|수|칸|길|줄|체크|메이트)|그걸|그것|이를")
_CHECK_FIRST = re.compile(r"체크(?:라서|여서|부터|를 먼저|로 먼저|하면서|를 걸|로 시작|를 해서|해서)|먼저 체크")
WAYS: dict[Way, re.Pattern[str]] = {
    Way.BLOCK: re.compile(r"막[아으는고히혀힌]|끊|지[켜키킬]|수비|없애|받[쳐치]|더는? 못|못 (?:들어|오|와|두|가)|나갈 (?:칸|곳|길)|숨통"),
    Way.MOVE: re.compile(r"피[해하할]|비[켜키킨](?!도|면|기)|옮[겨기긴]|치[워우운]|[빼뺀]|도망|빠[져지]|캐슬링|벗어"),
    Way.FORCE: re.compile(r"체크(?!메이트|가 (?:아니|안|되지)|[는도] (?:아니|안)|를 피|에서)"),
    Way.COUNTER: re.compile(r"맞[불서받]|되받|역으로|반격|더 큰 위협|(?:노려|노리|공격|위협|겨눠|겨누)|시간이 없|겨를"),
    Way.TAKE: re.compile(r"잡[아고으는]|따[내고서]|딴"),
    Way.TRADE: re.compile(r"내주|내줘|내준|(?<!상)대가|희생|맞바[꿔꾸]"),
}
_LOST = re.compile(
    rf"({_KIND})(?:[과와] (?:(?:백|흑) )?(?:[a-h][1-8](?:의)? )?({_KIND}))?[을를]? "
    r"(?:(?:그냥|공짜로|먼저|차례로|함께|모두|다|바로|하나|더|거저) )*(?:잃어|잃게|잃는|잃고|잃었|따[요내낸고서려]|딸|잡[아고으힐혀]|내[줘주준]|빼앗)"
)


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Graded(_Frozen):
    id: str
    total: int
    idea: int = 0
    mistake: int = 0
    answer: int = 0
    gain: int = 0
    wrong: tuple[str, ...] = ()  # 판에 없는 일을 말한 것
    invented: bool = False  # 없는 아이디어를 지어냄
    notes: tuple[str, ...] = ()  # 점수를 덜 준 까닭


class Report(_Frozen):
    total: float  # 아이디어가 있던 판과 없던 판의 평균 가운데 낮은 쪽
    with_idea: float
    without: float
    cells: dict[str, float]  # 아이디어가 있던 판의 칸별 평균(25점 만점)
    wrong: int  # 틀린 말이 있는 문항
    invented: int
    passed: bool
    graded: tuple[Graded, ...]


class _Line:
    """한 문장에서 읽은 것."""

    def __init__(self, text: str, mine: str, others: set[str]) -> None:
        self.text = text
        self.squares = set(_SQUARE.findall(text))
        # 칸과 함께 부른 기물("e8 룩")은 그 칸의 것이다. 칸 없이 부른 것("그 룩")만 이름으로 알아듣는다
        self.kinds = {NAMES[word] for word in _WORD.findall(_NAMED.sub(" ", text))}
        self._called = [(square, NAMES[word]) for square, word in _NAMED.findall(text)]
        self._mine, self._others = mine, others  # others는 말한 수들과 상관없는 기물이 선 칸

    def names(self, haul: Haul) -> bool:
        """잃는 기물을 칸이나 이름으로 댔나. 폰은 여러 개라 칸까지 대야 한다. 이것저것 늘어놓으면 댄 것이 아니다."""
        if haul.mate:
            return bool(_MATE.search(self.text)) or "K" in self.kinds
        prizes = {haul.line[0][2:4], *haul.prizes}
        if self._mine[2:4] in prizes:
            prizes.add(self._mine[:2])  # 내가 옮긴 기물이 잡히면 옮기기 전의 칸으로 불러도 된다
        hits = self.squares & prizes
        if not _SUFFERS.search(self.text):
            hits -= set(_SUBJECT.findall(self.text))  # "a3 비숍이 e7을 잡아요"는 a3 비숍을 잃는다는 말이 아니다
        path = {uci[i : i + 2] for uci in haul.line for i in (0, 2)}
        known = path | prizes | {self._mine[:2], self._mine[2:4]}
        loose = {kind for square, kind in self._called if square not in known} | self.kinds
        if len((self.squares & self._others) - path - prizes) > max(1, len(hits)) or len(loose) > ROSTER:
            return False
        return bool(hits) or bool(self.kinds & (set(haul.kinds) - {"P"}))


class _Said:
    """한 칸의 글. 기물과 그것을 잃는다는 말은 같은 문장에 있어야 이어진 것으로 본다."""

    def __init__(self, cell: Cell | None, mine: str, others: set[str]) -> None:
        self.text = cell.text.strip() if cell is not None else ""
        self._lines = [_Line(t, mine, others) for t in _SENTENCE.split(self.text) if t]
        self.squares = {s for line in self._lines for s in line.squares}
        self.kinds = {k for line in self._lines for k in line.kinds}

    def __bool__(self) -> bool:
        return bool(self.text)

    def names(self, hauls: Iterable[Haul], *words: re.Pattern[str]) -> bool:
        """한 문장이 얻거나 잃는 것을 대면서 words 가운데 하나를 말했나."""
        return any(
            line.names(haul) and (not words or any(w.search(line.text) for w in words))
            for haul in hauls
            for line in self._lines
        )


def grade(facts: Facts, review: Review) -> Graded:
    now = chess.Board(facts.mistake.fen)
    now.push_uci(facts.mistake.theirs)
    moves = [facts.mistake.theirs, facts.mistake.mine, *([review.best] if review.best else [])]
    others = {chess.square_name(s) for s in now.piece_map()} - {m[i : i + 2] for m in moves for i in (0, 2)}
    idea, mine, answer, gain = (
        _Said(c, facts.mistake.mine, others)
        for c in (_own_idea(facts, review.idea), review.mistake, review.answer, review.gain)
    )
    reply = next((r for r in facts.replies if r.move == review.best), None)
    notes: list[str] = []
    wrong = _falsehoods(facts, review, reply)
    invented = facts.threat is None and bool(_AIMS.search(idea.text)) and not _NOTHING.search(idea.text)
    if facts.threat is not None and _NOTHING.search(idea.text):
        wrong.append("있는 노림을 없다고 함")
    cells = {
        "idea": _idea(facts, idea, review.idea, notes) if not invented else 0,
        "mistake": _mine(facts, mine, notes),
        "answer": 0,
        "gain": _gain(facts, gain, reply, review.best or "", notes),
    }
    cells["answer"] = _answer(facts, answer, reply, review.best or "", cells["idea"] > 0, notes)
    if invented:
        notes.append("없는 아이디어를 지어냄")
    earned = sum(cells.values())
    if facts.threat is not None and not cells["idea"]:
        earned = min(earned, BLIND_CAP)
    total = earned - min(2 * FALSE, FALSE * len(wrong)) - INVENTED * invented
    if sum(map(len, {s.text for s in (idea, mine, answer, gain)})) > LONG:
        notes.append("너무 김")
        total -= WORDY
    if review.idea is not None and _ADVICE.search(review.idea.text):
        notes.append("아이디어: 상대 수의 뜻 대신 잘 뒀는지를 평가함")
        total -= JUDGED
    return Graded(
        id=facts.mistake.id, total=max(FLOOR, total), **cells, wrong=tuple(wrong), invented=invented, notes=tuple(notes)
    )


def _own_idea(facts: Facts, cell: Cell | None) -> Cell | None:
    """상대가 뒀어야 할 다른 수를 권하거나 상대가 무엇을 피했는지 말하는 것은, 상대가 노리는 것을 말한 것이 아니다."""
    if cell is None:
        return None
    before = chess.Board(facts.mistake.fen)
    lines = [t for t in _SENTENCE.split(cell.text.strip()) if not _ADVICE.search(t)]
    kept = [t for t in lines if not _can_take(t, before)]
    if len(kept) < len(lines):
        kept = [t for t in kept if not _PASSIVE.search(t)]  # "노려지던 룩이 먼저 자리를 옮기는 수예요"
    return Cell(text=" ".join(kept))


def _fled(facts: Facts, cell: Cell) -> bool:
    """상대 수가 내 노림을 피한 수라고 바르게 말했나."""
    before = chess.Board(facts.mistake.fen)
    return any(_can_take(t, before) for t in _SENTENCE.split(cell.text.strip()))


def _can_take(text: str, board: chess.Board) -> bool:
    """"가만히 있으면 흑 룩이 c2 폰을 잡으려고 해요"가 참인가. board에서 둘 쪽이 쉬면 정말 그렇게 잡을 수 있나."""
    targets, hunter = _NAMED.findall(text), _HUNTER.search(text)
    if not _IF_IDLE.search(text) or not targets or hunter is None or board.is_check():
        return False
    square, kind = chess.parse_square(targets[-1][0]), NAMES[targets[-1][1]]
    view = passed(board)
    prey = view.piece_at(square)
    takers = {p.symbol().upper() for m in view.legal_moves if m.to_square == square and (p := view.piece_at(m.from_square))}
    return prey is not None and prey.symbol().upper() == kind and NAMES[hunter[1]] in takers


def report(graded: Sequence[Graded], facts: Mapping[str, Facts]) -> Report:
    has = {True: [], False: []}  # type: dict[bool, list[Graded]]
    for g in graded:
        has[facts[g.id].threat is not None].append(g)
    means = {k: sum(g.total for g in v) / len(v) if v else 0.0 for k, v in has.items()}
    total, wrong = min(means.values()), sum(bool(g.wrong) for g in graded)
    told = has[True] or [Graded(id="", total=0)]
    cells = {name: round(sum(getattr(g, name) for g in told) / len(told), 1) for name in Review.model_fields if name != "best"}
    invented = sum(g.invented for g in graded)
    return Report(
        total=round(total, 1),
        with_idea=round(means[True], 1),
        without=round(means[False], 1),
        cells=cells,
        wrong=wrong,
        invented=invented,
        passed=total >= PASS and (wrong + invented) / max(1, len(graded)) <= PASS_WRONG,
        graded=tuple(graded),
    )


def score(items: Iterable[Facts], reviews: Mapping[str, Review]) -> Report:
    known = {f.mistake.id: f for f in items}
    return report([grade(f, reviews.get(name, Review())) for name, f in known.items()], known)


# --- 칸별 점수 ------------------------------------------------------------------


def _idea(facts: Facts, said: _Said, cell: Cell | None, notes: list[str]) -> int:
    threat = facts.threat
    if threat is None:
        if cell is None or _NOTHING.search(said.text) or _fled(facts, cell):
            return FULL
        notes.append("아이디어: 상대 수의 뜻과 상관없는 말")
        return HALF
    if not said or _NOTHING.search(said.text):
        notes.append("아이디어: 상대가 무엇을 노리는지 말하지 않음")
        return 0
    if not said.names([threat.haul], _AIMS, _TAKES):
        notes.append("아이디어: 실제로 노리는 것과 다름")
        return 0
    actors = {uci[:2] for uci in threat.haul.line[::2]} - set(threat.haul.prizes) | {facts.mistake.theirs[2:4]}
    board = chess.Board(facts.mistake.fen)
    board.push_uci(facts.mistake.theirs)
    movers = {p.symbol().upper() for s in actors if (p := board.piece_at(chess.parse_square(s)))}
    means = bool(said.squares & actors) or bool(said.kinds & movers)
    takes = said.names([threat.haul], _TAKES)
    if means and takes:
        return FULL
    notes.append("아이디어: " + ("무엇을 얻으려는지" if means else "무엇으로 노리는지") + " 빠짐")
    return HALF


def _mine(facts: Facts, said: _Said, notes: list[str]) -> int:
    hauls = [facts.punish, *([facts.threat.haul] if facts.threat else [])]
    result, named = said.names(hauls, _TAKES), said.names(hauls)
    if facts.fate is Fate.OWN:
        board = chess.Board(facts.mistake.fen)
        board.push_uci(facts.mistake.theirs)
        moved = board.piece_at(chess.parse_square(facts.mistake.mine[:2]))
        linked = bool(said.squares & {facts.mistake.mine[:2], facts.mistake.mine[2:4]})
        linked |= moved is not None and moved.symbol().upper() in said.kinds
        linked &= bool(_MY_MOVE.search(said.text))  # 내가 무엇을 해서 그렇게 됐는지 말해야 까닭이다
    else:
        linked = bool(_LEFT.search(said.text)) or facts.fate is Fate.HELPED and bool(_HELPED.search(said.text))
    if result and linked:
        return FULL
    if named or linked and facts.fate is not Fate.OWN:
        link = "내 수 때문이라고 말하지 않음" if facts.fate is Fate.OWN else "아이디어와 이어 말하지 않음"
        notes.append("내 수: " + (link if result else "그래서 무엇을 잃는지 빠짐"))
        return HALF
    notes.append("내 수: 왜 나빴는지 말하지 않음")
    return 0


def _answer(
    facts: Facts, said: _Said, reply: Reply | None, review_best: str, known: bool, notes: list[str]
) -> int:
    """known은 아이디어를 바르게 말했는가. 그래야 "그 위협"이 무엇인지 알 수 있다."""
    if reply is None or not said:
        decent = said and review_best in facts.fair and review_best[2:4] in said.squares
        notes.append("대응: " + ("더 좋은 수가 있음" if decent else "추천 수가 없거나 좋은 수가 아님"))
        return HALF if decent else 0
    if reply.move[2:4] not in said.squares and "캐슬링" not in said.text:
        notes.append("대응: 어떤 수인지 말하지 않음")
        return 0
    if facts.threat is None:
        others = [h for h in (facts.punish, reply.haul, reply.menace) if h]
        if said.names(others, _KEEPS, _TAKES, _AIMS):
            return FULL
        notes.append("대응: 왜 나은 수인지 빠짐")
        return HALF
    deeds = " ".join(t for t in _SENTENCE.split(said.text) if not _IF_IDLE.search(t))  # 상대의 계획을 말한 문장은 뺀다
    told = {way for way, words in WAYS.items() if words.search(_PUT.sub(" ", deeds))}
    threat = facts.threat.haul
    if Way.TAKE in told and Way.TAKE not in reply.ways and reply.move[2:4] in {uci[:2] for uci in threat.line[::2]}:
        told = told - {Way.TAKE} | {Way.BLOCK}  # 노리던 기물을 잡아서 없앤다고 말했다
    if reply.move[:2] in threat.prizes and _SPARED.search(said.text):
        told.add(Way.MOVE)  # 노리던 기물을 옮겨서 안 잡힌다고 말했다
    tied = said.names([threat]) or bool(said.squares & {threat.line[0][:2], threat.line[0][2:4]}) or known and bool(_TIES.search(said.text))
    if Way.TRADE in told and Way.TRADE not in reply.ways or _is_guessing(told, set(reply.ways)):
        told = set()
    if told & set(reply.ways) and tied:
        return FULL
    notes.append("대응: " + ("노림과 이어 말하지 않음" if told & set(reply.ways) else "어떤 방식으로 대응하는지 빠지거나 틀림"))
    return HALF


def _is_guessing(told: set[Way], true: set[Way]) -> bool:
    """맞지 않는 방식을 섞어 아무 방식이나 늘어놓았나."""
    return len(told - true) >= GUESSES or len(told) > GUESSES and bool(told - true)


def _gain(facts: Facts, said: _Said, reply: Reply | None, best: str, notes: list[str]) -> int:
    if not said or reply is None and best not in facts.fair:
        notes.append("얻는 것: 말하지 않음" if not said else "얻는 것: 추천 수가 좋은 수가 아님")
        return 0
    given = reply is not None and reply.ways == (Way.TRADE,)  # 노리던 것을 내주는 수다. 지킨다고 하면 안 된다
    if given and _EVEN.search(said.text):
        return FULL
    saved = [] if given else [facts.punish, *([facts.threat.haul] if facts.threat else [])]
    wins = [h for h in (reply.haul, reply.menace) if h] if reply is not None else []
    if said.names(saved, _KEEPS) or said.names(wins, _TAKES, _AIMS):
        return FULL
    if _SIZE.search(said.text):
        notes.append("얻는 것: 크기만 말하고 무엇인지는 빠짐")
        return HALF
    notes.append("얻는 것: 실제로 얻거나 지키는 것과 다름")
    return 0


# --- 없는 일 --------------------------------------------------------------------


def is_crushing(facts: Facts) -> bool:
    """점수를 잘라 적은 판. 메이트인지 아닌지 알 수 없어 메이트라는 말을 틀렸다고 하지 않는다."""
    return min(facts.mine_cp, facts.best_cp - (facts.threat.cp if facts.threat else 0)) <= -CAP or facts.best_cp >= CAP


def _falsehoods(facts: Facts, review: Review, reply: Reply | None) -> list[str]:
    found: list[str] = []
    before = chess.Board(facts.mistake.fen)
    now = before.copy(stack=False)
    now.push_uci(facts.mistake.theirs)
    later = now.copy(stack=False)
    later.push_uci(facts.mistake.mine)
    played = _walk(before, [facts.mistake.theirs])[1] | _walk(now, [facts.mistake.mine])[1]
    threat = [(passed(now), facts.threat.haul)] if facts.threat else []
    bad = [*threat, (later, facts.punish)]
    good = [(now, h) for h in ([reply.haul] if reply else []) if h]
    if reply is not None and reply.menace is not None:
        good.append((passed(_after(now, reply.move)), reply.menace))
    plan = [(now, reply.line)] if reply else []
    bad_lines = [(b, h.line) for b, h in bad]
    good_lines = [*plan, *((b, h.line) for b, h in good)]
    checks = reply is not None and _after(now, reply.move).is_check()
    scenes = {
        "idea": (review.idea, passed(now), bad_lines, [h for _, h in bad]),
        "mistake": (review.mistake, later, bad_lines, [h for _, h in bad]),
        "answer": (review.answer, now, bad_lines + good_lines, [h for _, h in bad + good]),
        "gain": (review.gain, now, bad_lines + good_lines, [h for _, h in bad + good]),
    }
    for name, (cell, start, lines, hauls) in scenes.items():
        if cell is None:
            continue
        shown = _along(start, cell.line)
        boards = [before, now, later, *shown]
        # 답이 보여 준 수순에서 잡히는 기물도 없는 일은 아니다. 정답과 다르면 점수는 어차피 없다
        taken = played | _walk(start, cell.line[: len(shown)])[1]
        for board, line in lines:
            seen, lost = _walk(board, line)
            boards += seen
            taken |= lost
        for text in _SENTENCE.split(cell.text.strip()):
            untrue = _untrue(text, boards)
            if untrue == ["없는 포크"] and any(_forks(b) for b in boards):
                untrue = []  # 기물을 적지 않고 "그 포크"라고만 했다. 수순에 정말 포크가 있다
            found += [f"{name}: {what}" for what in untrue]
            named = {NAMES[w] for pair in _LOST.findall(text) for w in pair if w}
            if named - taken and not any(_can_take(text, b) for b in (before, now)):
                found.append(f"{name}: 잡히지 않는 기물을 잡힌다고 함")
        if _MATE.search(cell.text) and not is_crushing(facts) and not any(h.mate for h in hauls):
            found.append(f"{name}: 없는 메이트")
        if name == "answer" and reply is not None and not checks:
            about = [t for t in _SENTENCE.split(cell.text) if reply.move[2:4] in _SQUARE.findall(t)]
            if any(_CHECK_FIRST.search(t) for t in about):
                found.append("answer: 체크가 아님")
        found += _shown(name, cell, start, review.best, played)
    if review.answer is not None and reply is None and review.best not in facts.fair:
        found.append("answer: 더 좋은 수가 있는 수를 추천")
    return list(dict.fromkeys(found))


def _along(start: chess.Board, line: Iterable[str]) -> list[chess.Board]:
    """답이 보여 준 수순의 장면들. 둘 수 없는 수에서 멈춘다."""
    view, boards = start.copy(stack=False), []
    for uci in line:
        try:
            view.push(view.parse_uci(uci))
        except ValueError:
            break
        boards.append(view.copy(stack=1))
    return boards


def _untrue(text: str, boards: list[chess.Board]) -> list[str]:
    """어느 장면에서도 참이 아닌 말. 한 문장이 수를 두기 전과 뒤를 함께 말할 수 있어 기물은 하나씩 본다."""
    checks = [set(falsehoods(Said(text=text, fen=b.fen()))) for b in boards]
    missing = [{w for w in c if w.startswith("없는 기물")} for c in checks]
    if never := set.intersection(*missing):
        return sorted(never)
    related = [c for c, m in zip(checks, missing, strict=True) if not m]  # 말한 기물이 모두 있는 장면
    return sorted(related[0])[:1] if related and all(related) else []


def _after(board: chess.Board, uci: str) -> chess.Board:
    view = board.copy(stack=False)
    view.push_uci(uci)
    return view


def _forks(board: chess.Board) -> bool:
    """방금 둔 기물이 두 기물을 함께 노리나."""
    if not board.move_stack or not board.peek():
        return False
    spot = board.peek().to_square
    return not falsehoods(Said(text=f"{chess.square_name(spot)}에서 포크예요.", fen=board.fen()))


def _walk(board: chess.Board, line: Iterable[str]) -> tuple[list[chess.Board], set[str]]:
    view, boards, lost = board.copy(stack=False), [board], set()
    for uci in line:
        move = chess.Move.from_uci(uci)
        piece = view.piece_at(move.to_square)
        if view.is_capture(move):
            lost.add(piece.symbol().upper() if piece else "P")
        view.push(move)
        boards.append(view.copy(stack=1))
    return boards, lost


def _shown(name: str, cell: Cell, start: chess.Board, best: str | None, played: set[str]) -> list[str]:
    """보여 주겠다는 수순을 정말 둘 수 있고, 잡는다고 한 기물이 그 수순에서 잡히나."""
    if not cell.line:
        return []
    view = start.copy(stack=False)
    for uci in cell.line:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return [f"{name}: 둘 수 없는 수순"]
        if move not in view.legal_moves:
            return [f"{name}: 둘 수 없는 수순"]
        view.push(move)
    if name in ("answer", "gain") and cell.line[0] != best:
        return [f"{name}: 말한 수와 보여 주는 수가 다름"]
    _, lost = _walk(start, cell.line)
    told = " ".join(t for t in _SENTENCE.split(cell.text) if not _IF_IDLE.search(t))  # 막아 낸 계획은 수순에 나오지 않는다
    named = {NAMES[w] for pair in _LOST.findall(told) for w in pair if w}
    if lost and named - lost - played and not WAYS[Way.TRADE].search(cell.text) and not _KEEPS.search(cell.text):
        return [f"{name}: 잡는다고 한 기물이 수순에서 잡히지 않음"]
    return []


def questions(items: Iterable[Facts]) -> list[Mistake]:
    return [f.mistake for f in items]
