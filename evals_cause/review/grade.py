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

from evals_cause.review.contract import Cell, Mistake, Review
from evals_cause.review.facts import CAP, Facts, Fate, Haul, Reply, Way, passed
from evals_cause.review.words import (
    ADVICE,
    AIMS,
    CHECK_FIRST,
    EVEN,
    HELPED,
    IF_IDLE,
    KEEPS,
    LEFT,
    LOST,
    MATE,
    MY_MOVE,
    NAMED,
    NAMES,
    NOTHING,
    PASSIVE,
    PUT,
    SENTENCE,
    SIZE,
    SPARED,
    SQUARE,
    SUBJECT,
    SUFFERS,
    TAKES,
    TIES,
    WAYS,
    WORD,
    after,
    along,
    can_take,
    check_shown,
    forks,
    is_guessing,
    untrue,
    walk,
)

FULL, HALF, FALSE, INVENTED, WORDY = 25, 10, 25, 50, 10
FLOOR = -50
BLIND_CAP = 40  # 상대의 아이디어 없이 얻을 수 있는 가장 높은 점수. 사용자는 그런 설명 7개를 모두 낮게 보았다
JUDGED = 10  # 상대 수의 뜻을 말할 자리에서 잘 뒀는지를 평가함
ROSTER = 3  # 한 칸에서 이보다 많은 종류의 기물을 대면 늘어놓은 것이다
LONG = 240  # 네 칸을 합친 글자 수. 한 문장 35자로 일곱 문장쯤
PASS = 70  # 합격 기준. 사용자의 평가와 대조한 뒤에 확정한다
PASS_WRONG = 0.05  # 틀린 말을 한 문항의 비율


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


class Line:
    """한 문장에서 읽은 것."""

    def __init__(self, text: str, mine: str, others: set[str]) -> None:
        self.text = text
        self.squares = set(SQUARE.findall(text))
        # 칸과 함께 부른 기물("e8 룩")은 그 칸의 것이다. 칸 없이 부른 것("그 룩")만 이름으로 알아듣는다
        self.kinds = {NAMES[word] for word in WORD.findall(NAMED.sub(" ", text))}
        self._called = [(square, NAMES[word]) for square, word in NAMED.findall(text)]
        self._mine, self._others = mine, others  # others는 말한 수들과 상관없는 기물이 선 칸

    def names(self, haul: Haul) -> bool:
        """잃는 기물을 칸이나 이름으로 댔나. 폰은 여러 개라 칸까지 대야 한다. 이것저것 늘어놓으면 댄 것이 아니다."""
        if haul.mate:
            return bool(MATE.search(self.text)) or "K" in self.kinds
        prizes = {haul.line[0][2:4], *haul.prizes}
        if self._mine[2:4] in prizes:
            prizes.add(self._mine[:2])  # 내가 옮긴 기물이 잡히면 옮기기 전의 칸으로 불러도 된다
        hits = self.squares & prizes
        if not SUFFERS.search(self.text):
            hits -= set(SUBJECT.findall(self.text))  # "a3 비숍이 e7을 잡아요"는 a3 비숍을 잃는다는 말이 아니다
        path = {uci[i : i + 2] for uci in haul.line for i in (0, 2)}
        known = path | prizes | {self._mine[:2], self._mine[2:4]}
        loose = {kind for square, kind in self._called if square not in known} | self.kinds
        if len((self.squares & self._others) - path - prizes) > max(1, len(hits)) or len(loose) > ROSTER:
            return False
        return bool(hits) or bool(self.kinds & (set(haul.kinds) - {"P"}))


class Passage:
    """한 칸의 글. 기물과 그것을 잃는다는 말은 같은 문장에 있어야 이어진 것으로 본다."""

    def __init__(self, cell: Cell | None, mine: str, others: set[str]) -> None:
        self.text = cell.text.strip() if cell is not None else ""
        self._lines = [Line(t, mine, others) for t in SENTENCE.split(self.text) if t]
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
        Passage(c, facts.mistake.mine, others)
        for c in (own_idea(facts.mistake, review.idea), review.mistake, review.answer, review.gain)
    )
    reply = next((r for r in facts.replies if r.move == review.best), None)
    notes: list[str] = []
    wrong = _falsehoods(facts, review, reply)
    invented = facts.threat is None and bool(AIMS.search(idea.text)) and not NOTHING.search(idea.text)
    if facts.threat is not None and NOTHING.search(idea.text):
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
    if review.idea is not None and ADVICE.search(review.idea.text):
        notes.append("아이디어: 상대 수의 뜻 대신 잘 뒀는지를 평가함")
        total -= JUDGED
    return Graded(
        id=facts.mistake.id, total=max(FLOOR, total), **cells, wrong=tuple(wrong), invented=invented, notes=tuple(notes)
    )


def own_idea(mistake: Mistake, cell: Cell | None) -> Cell | None:
    """상대가 뒀어야 할 다른 수를 권하거나 상대가 무엇을 피했는지 말하는 것은, 상대가 노리는 것을 말한 것이 아니다."""
    if cell is None:
        return None
    before = chess.Board(mistake.fen)
    lines = [t for t in SENTENCE.split(cell.text.strip()) if not ADVICE.search(t)]
    kept = [t for t in lines if not can_take(t, before)]
    if len(kept) < len(lines):
        kept = [t for t in kept if not PASSIVE.search(t)]  # "노려지던 룩이 먼저 자리를 옮기는 수예요"
    return Cell(text=" ".join(kept))


def fled(mistake: Mistake, cell: Cell) -> bool:
    """상대 수가 내 노림을 피한 수라고 바르게 말했나."""
    before = chess.Board(mistake.fen)
    return any(can_take(t, before) for t in SENTENCE.split(cell.text.strip()))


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


def _idea(facts: Facts, said: Passage, cell: Cell | None, notes: list[str]) -> int:
    threat = facts.threat
    if threat is None:
        if cell is None or NOTHING.search(said.text) or fled(facts.mistake, cell):
            return FULL
        notes.append("아이디어: 상대 수의 뜻과 상관없는 말")
        return HALF
    if not said or NOTHING.search(said.text):
        notes.append("아이디어: 상대가 무엇을 노리는지 말하지 않음")
        return 0
    if not said.names([threat.haul], AIMS, TAKES):
        notes.append("아이디어: 실제로 노리는 것과 다름")
        return 0
    actors = {uci[:2] for uci in threat.haul.line[::2]} - set(threat.haul.prizes) | {facts.mistake.theirs[2:4]}
    board = chess.Board(facts.mistake.fen)
    board.push_uci(facts.mistake.theirs)
    movers = {p.symbol().upper() for s in actors if (p := board.piece_at(chess.parse_square(s)))}
    means = bool(said.squares & actors) or bool(said.kinds & movers)
    takes = said.names([threat.haul], TAKES)
    if means and takes:
        return FULL
    notes.append("아이디어: " + ("무엇을 얻으려는지" if means else "무엇으로 노리는지") + " 빠짐")
    return HALF


def _mine(facts: Facts, said: Passage, notes: list[str]) -> int:
    hauls = [facts.punish, *([facts.threat.haul] if facts.threat else [])]
    result, named = said.names(hauls, TAKES), said.names(hauls)
    if facts.fate is Fate.OWN:
        board = chess.Board(facts.mistake.fen)
        board.push_uci(facts.mistake.theirs)
        moved = board.piece_at(chess.parse_square(facts.mistake.mine[:2]))
        linked = bool(said.squares & {facts.mistake.mine[:2], facts.mistake.mine[2:4]})
        linked |= moved is not None and moved.symbol().upper() in said.kinds
        linked &= bool(MY_MOVE.search(said.text))  # 내가 무엇을 해서 그렇게 됐는지 말해야 까닭이다
    else:
        linked = bool(LEFT.search(said.text)) or facts.fate is Fate.HELPED and bool(HELPED.search(said.text))
    if result and linked:
        return FULL
    if named or linked and facts.fate is not Fate.OWN:
        link = "내 수 때문이라고 말하지 않음" if facts.fate is Fate.OWN else "아이디어와 이어 말하지 않음"
        notes.append("내 수: " + (link if result else "그래서 무엇을 잃는지 빠짐"))
        return HALF
    notes.append("내 수: 왜 나빴는지 말하지 않음")
    return 0


def _answer(
    facts: Facts, said: Passage, reply: Reply | None, review_best: str, known: bool, notes: list[str]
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
        if said.names(others, KEEPS, TAKES, AIMS):
            return FULL
        notes.append("대응: 왜 나은 수인지 빠짐")
        return HALF
    deeds = " ".join(t for t in SENTENCE.split(said.text) if not IF_IDLE.search(t))  # 상대의 계획을 말한 문장은 뺀다
    told = {way for way, words in WAYS.items() if words.search(PUT.sub(" ", deeds))}
    threat = facts.threat.haul
    if Way.TAKE in told and Way.TAKE not in reply.ways and reply.move[2:4] in {uci[:2] for uci in threat.line[::2]}:
        told = told - {Way.TAKE} | {Way.BLOCK}  # 노리던 기물을 잡아서 없앤다고 말했다
    if reply.move[:2] in threat.prizes and SPARED.search(said.text):
        told.add(Way.MOVE)  # 노리던 기물을 옮겨서 안 잡힌다고 말했다
    tied = said.names([threat]) or bool(said.squares & {threat.line[0][:2], threat.line[0][2:4]}) or known and bool(TIES.search(said.text))
    if Way.TRADE in told and Way.TRADE not in reply.ways or is_guessing(told, set(reply.ways)):
        told = set()
    if told & set(reply.ways) and tied:
        return FULL
    notes.append("대응: " + ("노림과 이어 말하지 않음" if told & set(reply.ways) else "어떤 방식으로 대응하는지 빠지거나 틀림"))
    return HALF


def _gain(facts: Facts, said: Passage, reply: Reply | None, best: str, notes: list[str]) -> int:
    if not said or reply is None and best not in facts.fair:
        notes.append("얻는 것: 말하지 않음" if not said else "얻는 것: 추천 수가 좋은 수가 아님")
        return 0
    given = reply is not None and reply.ways == (Way.TRADE,)  # 노리던 것을 내주는 수다. 지킨다고 하면 안 된다
    if given and EVEN.search(said.text):
        return FULL
    saved = [] if given else [facts.punish, *([facts.threat.haul] if facts.threat else [])]
    wins = [h for h in (reply.haul, reply.menace) if h] if reply is not None else []
    if said.names(saved, KEEPS) or said.names(wins, TAKES, AIMS):
        return FULL
    if SIZE.search(said.text):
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
    played = walk(before, [facts.mistake.theirs])[1] | walk(now, [facts.mistake.mine])[1]
    threat = [(passed(now), facts.threat.haul)] if facts.threat else []
    bad = [*threat, (later, facts.punish)]
    good = [(now, h) for h in ([reply.haul] if reply else []) if h]
    if reply is not None and reply.menace is not None:
        good.append((passed(after(now, reply.move)), reply.menace))
    plan = [(now, reply.line)] if reply else []
    bad_lines = [(b, h.line) for b, h in bad]
    good_lines = [*plan, *((b, h.line) for b, h in good)]
    checks = reply is not None and after(now, reply.move).is_check()
    scenes = {
        "idea": (review.idea, passed(now), bad_lines, [h for _, h in bad]),
        "mistake": (review.mistake, later, bad_lines, [h for _, h in bad]),
        "answer": (review.answer, now, bad_lines + good_lines, [h for _, h in bad + good]),
        "gain": (review.gain, now, bad_lines + good_lines, [h for _, h in bad + good]),
    }
    for name, (cell, start, lines, hauls) in scenes.items():
        if cell is None:
            continue
        shown = along(start, cell.line)
        boards = [before, now, later, *shown]
        # 답이 보여 준 수순에서 잡히는 기물도 없는 일은 아니다. 정답과 다르면 점수는 어차피 없다
        taken = played | walk(start, cell.line[: len(shown)])[1]
        for board, line in lines:
            seen, lost = walk(board, line)
            boards += seen
            taken |= lost
        for text in SENTENCE.split(cell.text.strip()):
            claims = untrue(text, boards)
            if claims == ["없는 포크"] and any(forks(b) for b in boards):
                claims = []  # 기물을 적지 않고 "그 포크"라고만 했다. 수순에 정말 포크가 있다
            found += [f"{name}: {what}" for what in claims]
            named = {NAMES[w] for pair in LOST.findall(text) for w in pair if w}
            if named - taken and not any(can_take(text, b) for b in (before, now)):
                found.append(f"{name}: 잡히지 않는 기물을 잡힌다고 함")
        if MATE.search(cell.text) and not is_crushing(facts) and not any(h.mate for h in hauls):
            found.append(f"{name}: 없는 메이트")
        if name == "answer" and reply is not None and not checks:
            about = [t for t in SENTENCE.split(cell.text) if reply.move[2:4] in SQUARE.findall(t)]
            if any(CHECK_FIRST.search(t) for t in about):
                found.append("answer: 체크가 아님")
        found += check_shown(name, cell, start, review.best, played)
    if review.answer is not None and reply is None and review.best not in facts.fair:
        found.append("answer: 더 좋은 수가 있는 수를 추천")
    return list(dict.fromkeys(found))


def questions(items: Iterable[Facts]) -> list[Mistake]:
    return [f.mistake for f in items]
