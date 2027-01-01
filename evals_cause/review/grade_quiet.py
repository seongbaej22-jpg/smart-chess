"""기물을 바로 잃지 않는 실수(quiet.py)의 복기를 채점한다. 칸, 배점, 깎는 규칙은 grade.py와 같다.

"무엇을 얻으려 하나"는 잡는 기물이 아니라 그 수가 하는 일(Effect)로 본다. 정답에 적힌 일 가운데 하나를, 당하는 기물이나
칸과 함께 한 문장에 말해야 한다. "자리를 좋게 하려고 해요"처럼 어느 판에나 맞는 말은 읽지 않는다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import chess

from evals_cause.review.contract import Cell, Review
from evals_cause.review.facts import Fate, Way, passed
from evals_cause.review.grade import (
    BLIND_CAP,
    FALSE,
    FLOOR,
    FULL,
    HALF,
    INVENTED,
    JUDGED,
    LONG,
    ROSTER,
    WORDY,
    Graded,
    own_idea,
)
from evals_cause.review.quiet import Answer, Does, Effect, Quiet, presses
from evals_cause.review.words import (
    ADVICE,
    AIMS,
    CHECK_FIRST,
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
    PUT,
    SENTENCE,
    SIZE,
    SQUARE,
    TIES,
    WAYS,
    WORD,
    after,
    along,
    can_take,
    check_shown,
    is_guessing,
    untrue,
    walk,
)

SAYS: dict[Does, re.Pattern[str]] = {
    Does.CHASE: re.compile(r"공격|노[리려린]|겨[누눠눈]|위협|쫓|몰아|옮겨야|피해야|비켜야|도망|물러|잡[으히힐혀]|위험|건드"),
    Does.PIN: re.compile(r"묶|핀|꿰|못 움직|비키면|비킬|움직이면|스큐어"),
    Does.CRAMP: re.compile(r"갇|가[두둬]|갈 (?:곳|칸|데)|못 나|못 움직|나갈|움직일 (?:곳|칸)|막[아혀히]|좁"),
    Does.STOP: re.compile(r"못(?: |하게)|막[아으는고히혀]|빼앗|차지|뺏|없[게어]"),
    Does.FILE: re.compile(r"파일|열린 줄|줄을"),
    Does.OPEN: re.compile(r"열[어려리린]|길|트[여이]|닿|힘|살아"),
    Does.KING: re.compile(r"공격|겨[누눠]|노[리려]|위협|위험|몰[려아]|드러|체크|약[해한]|압박"),
    Does.STAY: re.compile(r"못 |막[아는히혀]|없[게어]|가운데"),
    Does.PAWN: re.compile(r"고립|홀로|외톨이|겹|약[해한점]|지켜 줄|지켜줄|망가|약하|뒤처|무너|갈라"),
    Does.PASS: re.compile(r"통과|승진|퀸이|막을 폰|앞으로|밀"),
    Does.POST: re.compile(r"쫓(?:을|아낼|기지) ?(?:수 ?)?(?:없|않)|못 쫓|안 쫓|자리를? ?(?:잡|차지|굳)|버[티텨]|박[히혀]|깊|눌러|전초"),
}
_GOES = re.compile(r"보내|옮[기겨]|밀|[두놓가오]려|놓|들어|뛰|올려|내려|나[가와]")
_ON_KING = re.compile(r"(?<![a-h][1-8] )킹[을이의]? ?(?:쪽을 |둘레를 |주변을 )?(?:공격|겨[누눠]|위협|압박|노[리려]|위험)")
_HUNTS = re.compile(r"쫓(?![을기]? ?(?:수|지) ?(?:없|않))|공격|노[리려]|겨[누눠]|위협|압박")
_ADVANCES = re.compile(r"나아가|전진|앞으로|밀[고지려어]")
_MATES_ON = re.compile(r"([a-h][1-8])(?:에서|에|로) (?:바로 )?메이트")
_WEAKENED = re.compile(r"([a-h][1-8]) 폰(?:을|[이은도] (?:고립|홀로|외톨이|겹|약|뒤처))")
_FREE = re.compile(r"(?:둘|갈|쓸|나올|움직일) 수 있|남[아습는]|자유|그대로|편하|풀[려리]|안 묶|안 쫓")


class _Line:
    def __init__(self, text: str, board: chess.Board) -> None:
        self.text, self._board = text, board
        self.squares = set(SQUARE.findall(text))
        self.kinds = {NAMES[word] for word in WORD.findall(NAMED.sub(" ", text))}

    def tells(self, effect: Effect) -> bool:
        """그 일을 당하는 기물이나 칸과 함께 말했나."""
        return bool(SAYS[effect.does].search(self.text)) and self.touches(effect)

    def touches(self, effect: Effect) -> bool:
        if effect.does is Does.STAY:
            return "캐슬링" in self.text
        if effect.does is Does.KING:
            return "킹" in self.text
        if effect.does is Does.FILE and re.search(rf"(?<![a-z0-9]){effect.squares[0][0]} ?(?:파일|줄)", self.text):
            return True
        if effect.does is Does.PAWN and (weak := set(_WEAKENED.findall(self.text))):
            return bool(weak & set(effect.squares))  # 이미 약하던 다른 폰을 약하게 한다고 하면 틀리다
        if effect.does is Does.STOP and not _ADVANCES.search(self.text):
            return effect.squares[0] in self.squares  # 내 기물이 막힌다고 하려면 가려던 칸이나 나아간다는 말이 있어야 한다
        targets = (effect.squares[0], *effect.squares[2:]) if effect.does is Does.PIN else effect.squares
        if self.squares & set(targets):
            return True
        pieces = {p.symbol().upper() for s in targets if (p := self._board.piece_at(chess.parse_square(s)))}
        return effect.does is not Does.STOP and bool(self.kinds & (pieces - {"P"}))

    def is_list(self, known: set[str]) -> bool:
        """정답과 상관없는 기물을 여럿 늘어놓았나."""
        others = {s for s in self.squares - known if self._board.piece_at(chess.parse_square(s))}
        return len(others) > 2 or len(self.kinds) > ROSTER


class _Passage:
    def __init__(self, cell: Cell | None, board: chess.Board, known: set[str]) -> None:
        self.text = cell.text.strip() if cell is not None else ""
        lines = [_Line(t, board) for t in SENTENCE.split(self.text) if t]
        self._lines = [line for line in lines if not line.is_list(known)]
        self.squares = {s for line in self._lines for s in line.squares}
        self.kinds = {k for line in self._lines for k in line.kinds}

    def tells(self, effects: Iterable[Effect], words: re.Pattern[str] | None = None) -> bool:
        """일 하나를 말했나. words를 주면 그 일의 말 대신 words와 함께 당하는 쪽을 말했는지 본다."""
        return any(
            line.tells(e) if words is None else line.touches(e) and bool(words.search(line.text))
            for e in effects
            for line in self._lines
        )


def grade_quiet(facts: Quiet, review: Review) -> Graded:
    now = chess.Board(facts.mistake.fen)
    now.push_uci(facts.mistake.theirs)
    reply = next((r for r in facts.replies if r.move == review.best), None)
    facts = _by_old_name(facts)
    known = _known(facts, reply, review.best)
    later = after(now, facts.mistake.mine)
    idea, mine = _Passage(own_idea(facts.mistake, review.idea), now, known), _Passage(review.mistake, later, known)
    answer, gain = (_Passage(c, now, known) for c in (review.answer, review.gain))
    notes: list[str] = []
    wrong = _falsehoods(facts, review, reply, now)
    nothing = bool(NOTHING.search(idea.text))
    invented = not facts.has_idea and bool(AIMS.search(idea.text)) and not nothing
    if facts.has_idea and nothing:
        wrong.append("있는 노림을 없다고 함")
    lied = any(w.startswith("idea:") for w in wrong)  # 틀린 말이 섞인 아이디어는 바르게 말한 것이 아니다
    cells = {"idea": 0 if invented or lied else _idea(facts, idea, now, notes), "mistake": _mine(facts, mine, now, notes)}
    cells["answer"] = _answer(facts, answer, reply, review.best or "", cells["idea"] > 0, notes)
    cells["gain"] = _gain(facts, gain, reply, review.best or "", notes)
    earned = sum(cells.values())
    if facts.has_idea and not cells["idea"]:
        earned = min(earned, BLIND_CAP)
    total = earned - min(2 * FALSE, FALSE * len(wrong)) - INVENTED * invented
    if invented:
        notes.append("없는 아이디어를 지어냄")
    if sum(map(len, {c.text.strip() for c in (review.idea, review.mistake, review.answer, review.gain) if c})) > LONG:
        notes.append("너무 김")
        total -= WORDY
    if review.idea is not None and ADVICE.search(review.idea.text):
        notes.append("아이디어: 상대 수의 뜻 대신 잘 뒀는지를 평가함")
        total -= JUDGED
    return Graded(
        id=facts.mistake.id, total=max(FLOOR, total), **cells, wrong=tuple(wrong), invented=invented, notes=tuple(notes)
    )


def _by_old_name(facts: Quiet) -> Quiet:
    """일이 벌어지는 칸 대신 그리로 가는 기물의 지금 자리로 불러도 맞다.

    내 수로 옮겨 간 기물, 막힌 수를 두려던 내 기물("d3 폰이 나아가지 못하게"), 밀려는 통과한 폰이 그렇다.
    """
    mine, plan = facts.mistake.mine, facts.plan.move

    def named(effect: Effect) -> Effect:
        moves = [mine] if effect.does is not Does.STOP else [r.move for r in facts.replies]
        moves += [plan] if effect.does is Does.PASS else []
        starts = [m[:2] for m in moves if m[2:4] in effect.squares and m[:2] not in effect.squares]
        return effect.model_copy(update={"squares": (*effect.squares, *starts)})

    effects = tuple(named(e) for e in facts.plan.effects)
    return facts.model_copy(update={"plan": facts.plan.model_copy(update={"effects": effects})})


def _known(facts: Quiet, reply: Answer | None, best: str | None) -> set[str]:
    moves = [facts.mistake.theirs, facts.mistake.mine, *facts.plan.line, *((best,) if best else ())]
    effects = (*facts.plan.effects, *(reply.effects if reply else ()))
    return {m[i : i + 2] for m in moves for i in (0, 2)} | {s for e in effects for s in e.squares}


# --- 칸별 점수 ------------------------------------------------------------------


def _idea(facts: Quiet, said: _Passage, now: chess.Board, notes: list[str]) -> int:
    if not facts.has_idea:
        if not said.text or NOTHING.search(said.text):
            return FULL
        notes.append("아이디어: 상대 수의 뜻과 상관없는 말")
        return HALF
    if not said.text or NOTHING.search(said.text):
        notes.append("아이디어: 상대가 무엇을 노리는지 말하지 않음")
        return 0
    start, goal = facts.plan.move[:2], facts.plan.move[2:4]
    actor = now.piece_at(chess.parse_square(start))
    planned = goal in said.squares and bool(_GOES.search(said.text) or SAYS[Does.CHASE].search(said.text))
    means = planned or start in said.squares or actor is not None and actor.symbol().upper() in said.kinds - {"P"}
    does = said.tells(facts.plan.effects)
    if means and does:
        return FULL
    if planned or does:
        notes.append("아이디어: " + ("그래서 무엇이 좋은지" if planned else "무엇으로 노리는지") + " 빠짐")
        return HALF
    notes.append("아이디어: 실제로 노리는 것과 다름")
    return 0


def _mine(facts: Quiet, said: _Passage, now: chess.Board, notes: list[str]) -> int:
    result = said.tells(facts.plan.effects) or facts.plan.move[2:4] in said.squares
    if facts.fate is Fate.OWN:
        moved = now.piece_at(chess.parse_square(facts.mistake.mine[:2]))
        named = said.squares & {facts.mistake.mine[:2], facts.mistake.mine[2:4]}
        linked = bool(named or moved and moved.symbol().upper() in said.kinds) and bool(MY_MOVE.search(said.text))
    else:
        linked = bool(LEFT.search(said.text)) or facts.fate is Fate.HELPED and bool(HELPED.search(said.text))
    if result and linked:
        return FULL
    if result or linked and facts.fate is not Fate.OWN:
        link = "내 수 때문이라고 말하지 않음" if facts.fate is Fate.OWN else "아이디어와 이어 말하지 않음"
        notes.append("내 수: " + (link if result else "그래서 무엇이 나빠지는지 빠짐"))
        return HALF
    notes.append("내 수: 왜 나빴는지 말하지 않음")
    return 0


def _answer(facts: Quiet, said: _Passage, reply: Answer | None, best: str, known: bool, notes: list[str]) -> int:
    if reply is None or not said.text:
        decent = bool(said.text) and best in facts.fair and best[2:4] in said.squares
        notes.append("대응: " + ("더 좋은 수가 있음" if decent else "추천 수가 없거나 좋은 수가 아님"))
        return HALF if decent else 0
    if reply.move[2:4] not in said.squares and "캐슬링" not in said.text:
        notes.append("대응: 어떤 수인지 말하지 않음")
        return 0
    spares = said.tells(facts.plan.effects, KEEPS) or said.tells(facts.plan.effects, _FREE)
    if said.tells(reply.effects) or facts.fate is Fate.OWN and spares:
        return FULL
    deeds = " ".join(t for t in SENTENCE.split(said.text) if not IF_IDLE.search(t))
    told = {way for way, words in WAYS.items() if words.search(PUT.sub(" ", deeds))}
    tied = bool(said.squares & {facts.plan.move[:2], facts.plan.move[2:4]}) or said.tells(facts.plan.effects, re.compile(""))
    tied |= known and bool(TIES.search(said.text))
    right = told & set(reply.ways) and not is_guessing(told, set(reply.ways))
    if right and tied:
        return FULL
    notes.append("대응: " + ("노림과 이어 말하지 않음" if right else "어떤 방식으로 대응하는지 빠지거나 틀림"))
    return HALF


def _gain(facts: Quiet, said: _Passage, reply: Answer | None, best: str, notes: list[str]) -> int:
    if not said.text or reply is None and best not in facts.fair:
        notes.append("얻는 것: 말하지 않음" if not said.text else "얻는 것: 추천 수가 좋은 수가 아님")
        return 0
    kept = said.tells(facts.plan.effects, KEEPS) or said.tells(facts.plan.effects, _FREE)
    if kept or reply is not None and said.tells(reply.effects):
        return FULL
    if SIZE.search(said.text):
        notes.append("얻는 것: 크기만 말하고 무엇인지는 빠짐")
        return HALF
    notes.append("얻는 것: 실제로 얻거나 지키는 것과 다름")
    return 0


# --- 없는 일 --------------------------------------------------------------------


def _falsehoods(facts: Quiet, review: Review, reply: Answer | None, now: chess.Board) -> list[str]:
    before, later, idle = chess.Board(facts.mistake.fen), after(now, facts.mistake.mine), passed(now)
    theirs: list[tuple[chess.Board, Sequence[str]]] = [(later, facts.plan.line)]
    if chess.Move.from_uci(facts.plan.move) in idle.legal_moves:
        theirs.append((idle, (facts.plan.move,)))
    ours: list[tuple[chess.Board, Sequence[str]]] = [(now, reply.line)] if reply else []
    hunted, hunting = _chased(facts.plan.effects, (now, later)), _chased(reply.effects if reply else (), (now,))
    scenes = {
        "idea": (review.idea, idle, theirs),
        "mistake": (review.mistake, later, theirs),
        "answer": (review.answer, now, theirs + ours),
        "gain": (review.gain, now, theirs + ours),
    }
    found: list[str] = []
    for name, (cell, start, scripts) in scenes.items():
        if cell is None:
            continue
        shown = along(start, cell.line)
        boards, taken = [before, now, later, *shown], walk(start, cell.line[: len(shown)])[1]
        near = hunted | hunting if name in ("answer", "gain") else hunted  # 쫓겨서 잡힐 수 있는 기물
        mover = review.best[:2] if review.best and name in ("answer", "gain") else ""
        for board, line in scripts:
            seen, lost = walk(board, line)
            boards += seen
            taken |= lost
        for text in SENTENCE.split(cell.text.strip()):
            if name == "idea" and can_take(text, before):
                continue  # 상대 수가 무엇을 피했는지 바르게 말했다
            found += [f"{name}: {what}" for what in untrue(text, boards) or _unaimed(text, boards[1:], now.turn if name in ("idea", "mistake") else None, mover)]
            sure = name == "mistake" and re.search(r"잃(?!을 수)", text)  # 쫓기는 것과 잃는 것은 다르다
            if {NAMES[w] for pair in LOST.findall(text) for w in pair if w} - (taken if sure else taken | near):
                found.append(f"{name}: 잡히지 않는 기물을 잡힌다고 함")
        if name in ("idea", "mistake") and _ON_KING.search(cell.text) and not any(presses(b, now.turn) for b in boards):
            found.append(f"{name}: 킹을 겨누지 않음")
        sides = (not now.turn,) if name in ("idea", "mistake") else chess.COLORS
        near_mate = [b for board, line in scripts for b in walk(board, line[:1])[0]]
        if any(MATE.search(t) and not any(threatens_mate(b, t, sides) for b in near_mate) for t in SENTENCE.split(cell.text)):
            found.append(f"{name}: 없는 메이트")
        if name == "answer" and reply is not None and not after(now, reply.move).is_check():
            if any(CHECK_FIRST.search(t) for t in SENTENCE.split(cell.text) if reply.move[2:4] in SQUARE.findall(t)):
                found.append("answer: 체크가 아님")
        found += check_shown(name, cell, start, review.best, set())
    if review.answer is not None and reply is None and review.best not in facts.fair:
        found.append("answer: 더 좋은 수가 있는 수를 추천")
    return list(dict.fromkeys(found))


def threatens_mate(board: chess.Board, text: str, sides: Sequence[chess.Color]) -> bool:
    """sides 가운데 한쪽이 지금, 또는 상대가 한 수 쉬면 바로 메이트인 위협이 있나. 칸을 적었으면 메이트하는 기물이나 칸이어야 한다."""
    squares, spots = set(SQUARE.findall(text)), set(_MATES_ON.findall(text))
    for view in (board, passed(board)) if not board.is_check() else (board,):
        if view.turn not in sides:
            continue
        for move in view.legal_moves:
            if after(view, move.uci()).is_checkmate():
                start, goal = chess.square_name(move.from_square), chess.square_name(move.to_square)
                if goal in spots if spots else not squares or squares & {start, goal}:
                    return True
    return False


def _chased(effects: Iterable[Effect], boards: Sequence[chess.Board]) -> set[str]:
    """쫓기거나 묶여서 잡힐 수 있는 기물의 종류."""
    return {
        p.symbol().upper()
        for effect in effects
        if effect.does in (Does.CHASE, Does.PIN)
        for s in effect.squares
        for board in boards
        if (p := board.piece_at(chess.parse_square(s)))
    }


def _unaimed(text: str, boards: Iterable[chess.Board], side: chess.Color | None, mover: str) -> list[str]:
    """공격한다고 말한 기물이 어느 장면에서도 공격받지 않는다. side는 당하는 쪽이고, 어느 쪽인지 모르면 None.

    mover는 추천 수로 옮기는 기물의 칸이다. 그 기물은 공격하는 쪽이라 세지 않는다.
    """
    if not _HUNTS.search(text) or NOTHING.search(text) or KEEPS.search(text):
        return []
    told = False
    for board in boards:
        for name, kind in NAMED.findall(text):
            piece = board.piece_at(square := chess.parse_square(name))
            if piece is None or piece.symbol().upper() != NAMES[kind] or name == mover:
                continue
            if side is not None and piece.color != side:
                continue
            if _is_hit(board, square, piece):
                return []
            told = True
    return ["공격받지 않는 기물을 공격한다고 함"] if told else []


def _is_hit(board: chess.Board, square: chess.Square, piece: chess.Piece) -> bool:
    spots = [square, *chess.SquareSet(chess.BB_KING_ATTACKS[square])] if piece.piece_type == chess.KING else [square]
    return any(board.attackers(not piece.color, spot) for spot in spots)
