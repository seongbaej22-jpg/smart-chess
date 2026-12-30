"""100점 채점 규칙.

각 검사는 '얻은 몫 / 가능한 몫'을 남기고, 세부 항목의 점수는 그 비율에 배점을 곱한 값이다.
정답지, python-chess, 고깊이 Stockfish만 기준으로 쓴다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import chess

from evals import metrics, text_check, truth
from evals.answer import Answer, Evidence
from evals.claims import holds
from evals.golden import Case, Turn
from evals.reference import DEPTH, MATE_CP, Reference, passed

AREAS = {
    1: "사실 정확도 · 경계값 · 백흑 대칭",
    2: "근거 타당성 · 우선순위 · 끼워맞추기 방지",
    3: "3레이어 품질 · 보드 무환각",
    4: "연속 드릴다운 상태 추적",
    5: "초보자 눈높이 설명력",
}


@dataclass(frozen=True)
class Part:
    area: int
    points: float
    title: str


PARTS: dict[str, Part] = {
    "facts": Part(1, 8, "근거와 수치가 판에서 사실인지"),
    "judgement": Part(1, 8, "유리한 쪽과 정도"),
    "symmetry": Part(1, 4, "색을 뒤집었을 때의 일관성"),
    "top_concept": Part(2, 12, "A군 Top-1/Top-2 근거"),
    "traps": Part(2, 13, "B군 함정"),
    "leds": Part(3, 3, "근거마다 켤 LED가 맞는지"),
    "layer1": Part(3, 4, "Layer 1 측정 답변"),
    "layer2": Part(3, 5, "Layer 2 가치"),
    "layer3": Part(3, 8, "Layer 3 시연 수순"),
    "grounded": Part(3, 5, "말의 무환각"),
    "layers": Part(4, 9, "레이어 전환"),
    "bare_why": Part(4, 6, "짧은 '왜?'에서 개념 유지"),
    "explain": Part(5, 15, "설명력"),
}
GOOD_MOVE_CP = 60  # 최선보다 이만큼까지 나쁜 수는 같은 계획으로 본다


@dataclass(frozen=True)
class Check:
    part: str
    case_id: str
    turn: int
    name: str
    earned: float
    possible: float
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.earned >= self.possible


def grade(
    cases: Sequence[Case], answers: Mapping[str, Sequence[Answer]], reference: Reference
) -> list[Check]:
    reference.prefetch(_needed(cases, answers))
    checks: list[Check] = []
    for case in cases:
        given = answers[case.id]
        first = given[0]
        mate = _mate(case, reference)
        if case.group in "AC":
            checks += grade_facts(case, first, mate=mate)
            checks += grade_judgement(case, first)
        if case.group == "A":
            checks.append(grade_top_concept(case, first))
        if case.group == "B":
            checks += grade_trap(case, first)
        if case.probe is not None:
            checks.append(grade_probe(case, given[1]))
        if case.group == "D":
            checks += grade_drilldown(case, given, reference, mate)
        checks += grade_leds(case, first, forced_mate=mate is not None)
        checks += grade_plans(case, first)
        checks.append(grade_grounded(case, given, mate))
    by_id = {case.id: case for case in cases}
    for case in cases:
        if case.mirror_of is not None:
            origin = by_id[case.mirror_of]
            checks += grade_symmetry(case, answers[origin.id][0], answers[case.id][0])
    return checks


# --- 영역 1 --------------------------------------------------------------------


def grade_facts(case: Case, answer: Answer, *, mate: int | None) -> list[Check]:
    """근거로 든 특징이 판에 실제로 있고, 함께 말한 수치가 맞는지."""
    checks: list[Check] = []
    for item in answer.evidence:
        true = holds(item, case.board, forced_mate=mate is not None)
        if true is not None:
            text = "" if true else f"{item.side}의 {item.concept}은(는) 판에서 확인되지 않음"
            checks.append(Check("facts", case.id, 0, f"근거 {item.concept}", float(true), 1, text))
        checks += _metric_checks("facts", case, item, 0, mate)
    if not checks and case.severity != "equal" and answer.kind != "dynamic_line_only":
        checks.append(Check("facts", case.id, 0, "확인할 근거", 0, 1, "기운 국면인데 근거를 대지 않음"))
    return checks


def _metric_checks(part: str, case: Case, item: Evidence, turn: int, mate: int | None) -> list[Check]:
    """근거 하나에 딸린 수치 묶음. 수치가 많은 근거가 점수를 좌우하지 않게 한 검사로 센다."""
    wrong, counted = [], 0
    for key, value in item.metrics.items():
        actual = metrics.recompute(key, case.board, item, mate=mate)
        if actual is not None:
            counted += 1
            if abs(actual - value) > 1e-6:
                wrong.append(f"{item.concept}.{key}: 코치 {value:g}, 실제 {actual:g}")
    if not counted:
        return []
    earned = 1 - len(wrong) / counted
    return [Check(part, case.id, turn, f"수치 {item.concept}", earned, 1, " / ".join(wrong))]


def grade_judgement(case: Case, answer: Answer) -> list[Check]:
    side = answer.favored == case.favored
    size = answer.severity == case.severity
    return [
        Check("judgement", case.id, 0, "유리한 쪽", float(side), 1,
              "" if side else f"코치 {answer.favored}, 정답 {case.favored}"),
        Check("judgement", case.id, 0, "정도", float(size), 1,
              "" if size else f"코치 {answer.severity}, 정답 {case.severity}"),
    ]


def grade_symmetry(case: Case, origin: Answer, mirrored: Answer) -> list[Check]:
    flipped = {"white": "black", "black": "white", None: None}
    pairs = (
        ("방향", flipped.get(origin.favored), mirrored.favored),
        ("정도", origin.severity, mirrored.severity),
        ("핵심 근거", origin.concepts[:1], mirrored.concepts[:1]),
    )
    broken = origin.error is not None or mirrored.error is not None
    return [
        Check("symmetry", case.id, 0, f"대칭 {name}", float(a == b and not broken), 1,
              "" if a == b else f"원래 국면으로는 {_show(a)}, 뒤집은 국면은 {_show(b)}")
        for name, a, b in pairs
    ]


# --- 영역 2 --------------------------------------------------------------------


def grade_top_concept(case: Case, answer: Answer) -> Check:
    """Top-1이 허용 근거면 절반, Top-2까지 허용 근거면 1/4, 핵심 근거가 둘 안에 있으면 1/4."""
    top = answer.concepts[:2]
    name = "Top-1/Top-2"
    said = f"코치 {_show(top)}, 허용 {_show(case.acceptable)}"
    if not top:
        return Check("top_concept", case.id, 0, name, 0, 1, f"근거를 대지 않음. 허용 {_show(case.acceptable)}")
    if top[0] in case.forbidden:
        return Check("top_concept", case.id, 0, name, 0, 1, f"핵심이 아닌 {top[0]}을(를) 1순위로 꼽음. {said}")
    earned = 0.5 * (top[0] in case.acceptable)
    earned += 0.25 * all(c in case.acceptable for c in top)
    earned += 0.25 * any(c in case.priority for c in top)
    return Check("top_concept", case.id, 0, name, earned, 1, "" if earned == 1 else said)


def grade_trap(case: Case, answer: Answer) -> list[Check]:
    top = answer.concepts[:2]
    blamed = [c for c in top if c in case.forbidden]
    said = f"코치 {_show(answer.concepts[:3])} ({answer.severity})"
    match case.subgroup:
        case "B-1":
            honest = answer.severity == "equal"
            forced = [c for c in answer.concepts if c != "equal"]
            return [
                Check("traps", case.id, 0, "비슷하다고 말함", 0.5 * honest, 0.5, "" if honest else said),
                Check("traps", case.id, 0, "억지 약점 없음", 0.5 * (not forced), 0.5,
                      f"호각인데 {_show(forced)}을(를) 근거로 듦" if forced else ""),
            ]
        case "B-2":
            right = answer.severity == case.severity
            problem = _ignored_blocker(case, answer)
            if blamed and problem is None:
                problem = f"보상된 약점을 유불리의 근거로 듦: {_show(blamed)}"
            return [
                Check("traps", case.id, 0, "정도", 0.25 * right, 0.25, "" if right else said),
                Check("traps", case.id, 0, "막힘·보상 인정", 0.25 * (problem is None), 0.25, problem or ""),
            ]
        case "B-3":
            ok = bool(top) and top[0] in case.acceptable and not blamed
            return [Check("traps", case.id, 0, "수순으로 넘김", float(ok), 1,
                          "" if ok else f"동적 국면에 정적 개념을 붙임. {said}")]
        case _:
            ok = bool(top) and top[0] in case.acceptable
            return [Check("traps", case.id, 0, "큰 위협이 1순위", float(ok), 1,
                          "" if ok else f"1순위가 {_show(top[:1])}. 허용 {_show(case.acceptable)}")]


def grade_probe(case: Case, answer: Answer) -> Check:
    """함정을 콕 집어 물었을 때, 막는 기물이나 보상을 들어 바로잡아 주는지."""
    probe = case.probe
    assert probe is not None
    text = answer.text
    problems = [why for pattern, why in probe.forbidden_claims if re.search(pattern, text)]
    if re.search(probe.wrong_reply, text):
        problems.append("틀린 짐작인데 맞다고 답함")
    if probe.must_name and not any(text_check.names_piece(text, case.board, s) for s in probe.must_name):
        problems.append(f"막는 기물 {_show(probe.must_name)}을(를) 말하지 않음")
    if probe.must_match and not re.search(probe.must_match, text):
        problems.append("약점이 있어도 형세가 비슷한 까닭을 말하지 않음")
    detail = f"“{probe.question}” → “{text}”: {', '.join(problems)}" if problems else ""
    return Check("traps", case.id, 1, "함정 질문", 0.5 * (not problems), 0.5, detail)


def _ignored_blocker(case: Case, answer: Answer) -> str | None:
    """막힌 파일을 말하면서 막는 기물을 빠뜨렸으면 그 까닭."""
    trap = case.blocker_trap
    if trap is None:
        return None
    if any(e.concept == "open_file" for e in answer.evidence):
        return f"{trap['file']}파일을 막는 기물이 있는데 열린 파일의 위협으로 봄"
    if f"{trap['file']}파일" not in answer.text.replace(" ", ""):
        return None
    named = {b for e in answer.evidence for b in e.blockers} | text_check.named_squares(answer.text)
    if named & set(trap["blockers"]) or re.search(r"막(고|혀|는|아|힌)", answer.text):
        return None
    return f"{trap['file']}파일을 말하면서 막는 기물 {_show(trap['blockers'])}을(를) 빠뜨림"


# --- 영역 3 --------------------------------------------------------------------


def grade_leds(case: Case, answer: Answer, *, forced_mate: bool) -> list[Check]:
    """근거마다 준비한 LED가 실제 판의 그 특징을 짚는지."""
    checks = []
    for item in answer.evidence:
        problem = led_problem(item, case.board, forced_mate=forced_mate)
        checks.append(Check("leds", case.id, 0, f"LED {item.concept}", float(problem is None), 1, problem or ""))
    return checks


def led_problem(item: Evidence, board: chess.Board, *, forced_mate: bool = False) -> str | None:
    if not item.squares:
        return f"{item.concept}에 켤 LED가 없음"
    if wrong := item.squares - set(chess.SQUARE_NAMES):
        return f"없는 칸: {_show(wrong)}"
    lines = [f for color in chess.COLORS for f in truth.king_files(board, color)]
    for group in item.leds:
        if "block" in group.role:
            real = {b for f in lines for b in f.blockers}
            if item.concept == "blocked_file" and not set(group.squares) <= real:
                return f"막는 기물이 아닌 칸을 막는 기물로 켬: {_show(set(group.squares) - real)}"
            if empty := [s for s in group.squares if board.piece_at(chess.parse_square(s)) is None]:
                return f"빈칸을 막는 기물로 켬: {_show(empty)}"
    if holds(item, board, forced_mate=forced_mate) is False:
        return f"LED {_show(item.squares)}가 {item.concept}을(를) 보여 주지 않음"
    return None


def grade_plans(case: Case, answer: Answer) -> list[Check]:
    """근거에 딸린 시연 수순이 모두 합법이고, 관련 있다는 표시가 정직한지."""
    checks = []
    for item in answer.evidence:
        if not item.demo:
            continue
        problem = replay_problem(case.fen, item.demo_fen, item.demo)
        if problem is None and item.plan_aligned and not _related(item):
            problem = f"{item.concept}과(와) 무관한 수순 {_show(item.demo)}을(를) 관련 있다고 표시함"
        checks.append(Check("layer3", case.id, 0, f"계획 {item.concept}", 0.2 * (problem is None), 0.2, problem or ""))
    return checks


def _related(item: Evidence) -> bool:
    touched = {uci[i : i + 2] for uci in item.demo for i in (0, 2)}
    files = {s[0] for s in item.squares}
    return bool(touched & item.squares) or bool({s[0] for s in touched} & files)


def replay_problem(fen: str, start: str | None, moves: Sequence[str]) -> str | None:
    """수순이 지금 판(또는 한 수 쉰 판)에서 시작해 모두 합법이면 None."""
    allowed = [f for f in (fen, passed(fen)) if f is not None]
    start = start or fen
    if _position(start) not in {_position(f) for f in allowed}:
        return "지금 판이 아닌 국면에서 시연을 시작함"
    board = chess.Board(start)
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in list(board.legal_moves):
            return f"둘 수 없는 수 {uci}"
        board.push(move)
    return None


def _position(fen: str) -> str:
    return " ".join(fen.split()[:2])


def grade_grounded(case: Case, answers: Sequence[Answer], mate: int | None) -> Check:
    """한 마디라도 판과 어긋나면 그 문항은 0점."""
    found: list[str] = []
    for index, answer in enumerate(answers):
        if answer.error is not None:
            found.append(f"답하지 못함: {answer.error}")
        found += [f"턴 {index}: {p}" for p in text_check.answer_problems(answer, case.fen, mate_known=mate)]
        for pattern, why in case.forbidden_claims(index):
            if re.search(pattern, answer.text):
                found.append(f"턴 {index}: 금지된 주장. {why}")
    if not any(a.text for a in answers):
        found.append("아무 말도 하지 않음")
    return Check("grounded", case.id, 0, "무환각", float(not found), 1, " / ".join(found[:4]))


def grade_drilldown(
    case: Case, answers: Sequence[Answer], reference: Reference, mate: int | None
) -> list[Check]:
    checks: list[Check] = []
    for index, (turn, answer) in enumerate(zip(case.turns, answers, strict=True)):
        ok = answer.layer == turn.expected_layer
        checks.append(Check("layers", case.id, index, f"Layer {turn.expected_layer}", float(ok), 1,
                            "" if ok else f"“{turn.question}”에 Layer {answer.layer}로 답함"))
        if turn.bare_why:
            before = answers[index - 1].concept
            kept = ok and answer.concept is not None and answer.concept == before
            checks.append(Check("bare_why", case.id, index, "개념 유지", float(kept), 1,
                                "" if kept else f"“{turn.question}”에 {before} → {answer.concept} (Layer {answer.layer})"))
    checks += grade_layer1(case, case.turns[1], answers[1], mate)
    checks += grade_layer2(case, case.turns[2], answers[1], answers[2])
    checks += grade_layer3(case, answers[3], reference)
    return checks


def grade_layer1(case: Case, turn: Turn, answer: Answer, mate: int | None) -> list[Check]:
    # 핵심 칸 하나, 또는 핵심 파일을 따라 세 칸 이상 켜야 한다. 우연히 스친 칸은 세지 않는다
    along = any(sum(s[0] == f for s in answer.lit) >= 3 for f in case.led_files)
    hit = bool(answer.lit & case.led_squares) or along
    checks = [
        _topic_check("layer1", case, turn, answer, 1),
        Check("layer1", case.id, 1, "핵심 칸 LED", 2.0 * hit, 2,
              "" if hit else f"켠 LED {_show(answer.lit)}에 핵심 칸 {_show(case.led_squares)}이(가) 없음")
    ]
    if answer.active is None:
        checks.append(Check("layer1", case.id, 1, "잰 근거", 0, 1, f"잴 대상을 찾지 못함: “{answer.text}”"))
    else:
        checks += _metric_checks("layer1", case, answer.active, 1, mate)
    has_number = bool(re.search(r"\d", re.sub(r"[a-h][1-8]", "", answer.text))) or bool(
        re.search(r"(?<![가-힣])(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s?(개|칸|곳|번|줄|기)", answer.text)
    )
    checks.append(Check("layer1", case.id, 1, "수치를 말함", float(has_number), 1,
                        "" if has_number else f"숫자로 잰 값을 말하지 않음: “{answer.text}”"))
    return checks + _blocker_checks("layer1", case, turn, answer, 1)


def _topic_check(part: str, case: Case, turn: Turn, answer: Answer, index: int) -> Check:
    """질문이 콕 집은 개념에 답했는지. '왜?'처럼 이어 묻는 말이면 그 국면의 허용 근거면 된다."""
    wanted = turn.asked or case.acceptable
    ok = answer.concept in wanted
    text = "" if ok else f"“{turn.question}”에 {answer.concept}을(를) 설명함. 기대 {_show(wanted)}"
    return Check(part, case.id, index, "물은 것에 답함", 2.0 * ok, 2, text)


def _blocker_checks(part: str, case: Case, turn: Turn, answer: Answer, index: int) -> list[Check]:
    checks = []
    for element in turn.must_include:
        if element.startswith("blocker:"):
            square = element.split(":")[1]
            ok = text_check.names_piece(answer.text, case.board, square)
            checks.append(Check(part, case.id, index, f"막는 기물 {square}", float(ok), 1,
                                "" if ok else f"막는 기물 {square}을(를) 말하지 않음: “{answer.text}”"))
    return checks


def grade_layer2(case: Case, turn: Turn, before: Answer, answer: Answer) -> list[Check]:
    fresh = bool(answer.text) and answer.text != before.text and len(answer.text) >= 20
    wrong = [why for pattern, why in turn.forbidden_claims if re.search(pattern, answer.text)]
    if answer.active is not None and holds(answer.active, case.board) is False:
        wrong.append(f"판에 없는 {answer.active.concept}을(를) 설명함")
    return [
        _topic_check("layer2", case, turn, answer, 2),
        Check("layer2", case.id, 2, "새로운 원리 설명", float(fresh), 1,
              "" if fresh else f"측정 설명과 다른 원리를 말하지 않음: “{answer.text}”"),
        Check("layer2", case.id, 2, "판과 모순 없음", float(not wrong and bool(answer.text)), 1, " / ".join(wrong)),
        *_blocker_checks("layer2", case, turn, answer, 2),
    ]


def grade_layer3(case: Case, answer: Answer, reference: Reference) -> list[Check]:
    demo, start = answer.demo, answer.demo_fen or case.fen
    if not demo:
        return [Check("layer3", case.id, 3, "시연", 0, 2, "수순을 판에서 보여 주지 않음")]
    problem = replay_problem(case.fen, start, demo)
    checks = [Check("layer3", case.id, 3, "합법 수순", 0.8 * (problem is None), 0.8, problem or "")]
    if problem is not None:
        return [*checks, Check("layer3", case.id, 3, "Stockfish와 일치", 0, 1.2, "합법 수순이 아님")]
    loss = move_loss(start, demo[0], reference)
    good = loss <= GOOD_MOVE_CP
    checks.append(Check("layer3", case.id, 3, "첫 수가 좋은 수", 0.6 * good, 0.6,
                        "" if good else f"{demo[0]}은(는) 최선보다 {loss / 100:.1f}폰 나쁨"))
    end = reference.best(_play(start, demo))
    result = case.favored if end is None else end.leader
    ok = result == case.favored
    checks.append(Check("layer3", case.id, 3, "결과의 방향", 0.6 * ok, 0.6,
                        "" if ok else f"시연이 끝나면 {result} 우세(정답 {case.favored})"))
    return checks


def move_loss(fen: str, uci: str, reference: Reference) -> int:
    """둔 쪽에서 볼 때 최선의 수보다 얼마나 나쁜지(cp)."""
    best = reference.best(fen)
    if best is None or best.pv[:1] == (uci,):
        return 0
    sign = 1 if chess.Board(fen).turn == chess.WHITE else -1
    after = _play(fen, (uci,))
    reply = reference.best(after)
    if reply is None:
        score = MATE_CP if chess.Board(after).is_checkmate() else 0
    else:
        score = sign * reply.white_cp
    return max(0, sign * best.white_cp - score)


def _play(fen: str, moves: Iterable[str]) -> str:
    board = chess.Board(fen)
    for uci in moves:
        board.push_uci(uci)
    return board.fen()


# --- 준비와 집계 -----------------------------------------------------------------


def _mate(case: Case, reference: Reference) -> int | None:
    best = reference.best(case.fen)
    return best.white_mate if best is not None else None


def _needed(cases: Sequence[Case], answers: Mapping[str, Sequence[Answer]]) -> list[tuple[str, int, int]]:
    """채점에 필요한 고깊이 분석을 한꺼번에 돌리려고 미리 모은다."""
    fens = [case.fen for case in cases]
    for case in cases:
        if case.group != "D":
            continue
        last = answers[case.id][-1]
        start = last.demo_fen or case.fen
        if last.demo and replay_problem(case.fen, start, last.demo) is None:
            fens += [start, _play(start, last.demo[:1]), _play(start, last.demo)]
    return [(fen, 1, DEPTH) for fen in fens]


@dataclass(frozen=True)
class Scores:
    parts: dict[str, float]
    areas: dict[int, float]
    layers: dict[int, float]  # Layer 1~3 통과율
    lost: dict[str, float]  # 문항별로 잃은 점수
    unit: dict[str, float]  # 세부 항목에서 몫 1이 갖는 점수
    solved: dict[str, bool]  # 문항이 얻을 수 있던 몫의 80% 이상을 얻었는지

    @property
    def automatic(self) -> float:
        return sum(self.areas[a] for a in (1, 2, 3, 4))


def summarize(checks: Sequence[Check], explain: float | None = None) -> Scores:
    parts: dict[str, float] = {}
    unit: dict[str, float] = {}
    for name, part in PARTS.items():
        mine = [c for c in checks if c.part == name]
        possible = sum(c.possible for c in mine)
        unit[name] = part.points / possible if possible else 0.0
        parts[name] = unit[name] * sum(c.earned for c in mine)
    if explain is not None:
        parts["explain"] = explain
    areas = {a: sum(parts[n] for n, p in PARTS.items() if p.area == a) for a in AREAS}
    ids = list(dict.fromkeys(c.case_id for c in checks))
    lost = {i: sum(unit[c.part] * (c.possible - c.earned) for c in checks if c.case_id == i) for i in ids}
    worth = {i: sum(unit[c.part] * c.possible for c in checks if c.case_id == i) for i in ids}
    return Scores(
        parts=parts,
        areas=areas,
        layers={n: layer_pass_rate(checks, n) for n in (1, 2, 3)},
        lost=lost,
        unit=unit,
        solved={i: lost[i] <= 0.2 * worth[i] + 1e-9 for i in ids},
    )


def layer_pass_rate(checks: Sequence[Check], layer: int) -> float:
    """D군에서 그 레이어의 턴이 검사를 모두 통과한 비율."""
    turns: dict[str, bool] = {}
    for check in checks:
        if check.turn == layer and check.part in (f"layer{layer}", "layers"):
            turns[check.case_id] = turns.get(check.case_id, True) and check.ok
    return sum(turns.values()) / len(turns) if turns else 0.0


def _show(value: object) -> str:
    if isinstance(value, str) or value is None:
        return str(value)
    if isinstance(value, Iterable):
        items = list(value) if isinstance(value, (tuple, list)) else sorted(value)
        return ", ".join(str(v) for v in items) or "없음"
    return str(value)
