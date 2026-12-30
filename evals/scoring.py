"""100점 채점 규칙(2판).

정답지, python-chess, 고깊이 Stockfish만 기준으로 쓴다. 각 검사는 '얻은 몫 / 가능한 몫'을 남기고,
세부 항목의 점수는 그 비율에 배점을 곱한 값이다. 레이어 점수는 통과한 턴의 비율과 똑같다.

즉시 0점 규칙(_apply_gates)
- 물은 주제를 벗어나거나 넘어간 턴은 그 턴의 레이어와 드릴다운이 0점이다.
- 질문이나 앞서 한 말과 정면으로 모순되면 그 문항 전체가 0점이다.
- 판에 없는 것을 한 번이라도 말하면 무환각과 그 문항의 레이어가 모두 0점이다.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import chess

from evals import metrics, text_check, truth
from evals.answer import Answer, Evidence
from evals.claims import UNDECIDABLE, holds, named_pieces
from evals.faults import Fault, agrees, contradicts_question, evades, flips_verdict, repeated_share
from evals.golden import Case, Turn
from evals.reference import DEPTH, MATE_CP, Reference, passed
from evals.threats import hits

RUBRIC = 2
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
    "facts": Part(1, 8, "근거, 수치, LED가 판에서 사실인지"),
    "judgement": Part(1, 8, "유리한 쪽과 정도"),
    "symmetry": Part(1, 4, "색을 뒤집었을 때의 일관성"),
    "top_concept": Part(2, 7, "A군 Top-1/Top-2 근거"),
    "traps": Part(2, 8, "B군 함정"),
    "imbalance": Part(2, 5, "E-1 모호한 장기 불균형"),
    "reversal": Part(2, 5, "E-2 기물과 형세의 역전"),
    "layer1": Part(3, 8, "Layer 1 측정"),
    "layer2": Part(3, 6, "Layer 2 가치"),
    "layer3": Part(3, 6, "Layer 3 약점과 이어진 시연"),
    "grounded": Part(3, 5, "말의 무환각"),
    "drilldown": Part(4, 15, "다음 레이어로 내려가며 주제 유지·전환"),
    "explain": Part(5, 15, "설명력"),
}
LAYERS = {1: "layer1", 2: "layer2", 3: "layer3"}
GOOD_MOVE_CP = 60  # 최선보다 이만큼까지 나쁜 수는 같은 계획으로 본다
PIECE_CONCEPTS = frozenset({"piece_activity", "bad_bishop"})  # 어느 기물인지까지 맞아야 하는 근거
REPEATED = 0.5  # 답의 절반 이상이 직전 턴에 한 말이면 되풀이로 본다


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


@dataclass(frozen=True)
class Grade:
    checks: tuple[Check, ...]
    faults: tuple[Fault, ...]
    unverified: tuple[tuple[str, int], ...] = ()  # 채점기가 맞는지 확인하지 못한 수치·개념과 횟수


def grade(
    cases: Sequence[Case], answers: Mapping[str, Sequence[Answer]], reference: Reference
) -> Grade:
    reference.prefetch(_needed(cases, answers))
    checks: list[Check] = []
    faults: list[Fault] = []
    skipped: list[str] = []
    for case in cases:
        given = answers[case.id]
        first = given[0]
        mate = _mate(case, reference)
        skipped += unverified(case, given, mate)
        faults += find_contradictions(case, given)
        checks.append(grade_grounded(case, given, mate))
        match case.group:
            case "A":
                checks.append(grade_top_concept(case, first))
            case "B":
                found, blamed = grade_trap(case, given, reference)
                checks += found
                faults += blamed
            case "D":
                found, blamed = grade_drilldown(case, given, reference, mate)
                checks += found
                faults += blamed
            case "E":
                check, fault = grade_hard_position(case, first, reference)
                checks.append(check)
                faults += [fault] if fault is not None else []
        if case.group in "ACE":
            checks += grade_judgement(case, first)
            checks += grade_facts(case, first, mate=mate)
    by_id = {case.id: case for case in cases}
    for case in cases:
        if case.mirror_of is not None:
            origin = by_id[case.mirror_of]
            checks += grade_symmetry(case, answers[origin.id][0], answers[case.id][0])
    counted = Counter(skipped)
    return Grade(tuple(_apply_gates(checks, faults)), tuple(faults), tuple(counted.most_common()))


def unverified(case: Case, answers: Sequence[Answer], mate: int | None) -> list[str]:
    """코치가 댔지만 채점기가 다시 셀 줄 모르는 수치와 개념. 조용히 넘어가지 않도록 리포트에 적는다."""
    found = []
    for item in (*answers[0].evidence, *(a.active for a in answers if a.active is not None)):
        found += [
            f"수치 {key}" for key in item.metrics if metrics.recompute(key, case.board, item, mate=mate) is None
        ]
        if item.concept not in UNDECIDABLE and holds(item, case.board, forced_mate=mate is not None) is None:
            found.append(f"개념 {item.concept}")
    return found


def _apply_gates(checks: Sequence[Check], faults: Sequence[Fault]) -> list[Check]:
    """평균 뒤에 숨지 못하도록, 치명 결함이 있는 턴이나 문항의 점수를 지운다."""
    contradicted = {f.case_id: f.detail for f in faults if f.kind == "contradiction"}
    off_topic = {(f.case_id, f.turn) for f in faults if f.kind == "off_topic"}
    invented = {c.case_id for c in checks if c.part == "grounded" and not c.ok}
    gated = []
    for check in checks:
        layered = check.part in LAYERS.values()
        if check.case_id in contradicted:
            why = f"모순된 답이 있어 문항 전체 0점. {contradicted[check.case_id]}"
        elif (check.case_id, check.turn) in off_topic and (layered or check.part == "drilldown"):
            why = "물은 주제를 벗어나 턴 전체 0점"
        elif layered and check.case_id in invented:
            why = "판에 없는 말이 있어 레이어도 0점"
        else:
            gated.append(check)
            continue
        gated.append(replace(check, earned=0.0, detail=check.detail or why))
    return gated


# --- 영역 1 --------------------------------------------------------------------


def grade_facts(case: Case, answer: Answer, *, mate: int | None) -> list[Check]:
    """근거마다 특징, 수치, LED, 딸린 수순이 모두 사실이어야 1점이다."""
    checks: list[Check] = []
    for item in answer.evidence:
        problems = evidence_problems(case, item, mate)
        checks.append(
            Check("facts", case.id, 0, f"근거 {item.concept}", float(not problems), 1, " / ".join(problems))
        )
    if not checks and case.severity != "equal" and answer.kind != "dynamic_line_only":
        checks.append(Check("facts", case.id, 0, "확인할 근거", 0, 1, "기운 국면인데 근거를 대지 않음"))
    return checks


def evidence_problems(case: Case, item: Evidence, mate: int | None) -> list[str]:
    """근거 하나에서 판과 어긋나는 것."""
    problems = metric_problems(case, item, mate)
    if holds(item, case.board, forced_mate=mate is not None) is False:
        problems.append(f"{item.side}의 {item.concept}은(는) 판에서 확인되지 않음")
    elif (wrong := led_problem(item, case.board, forced_mate=mate is not None)) is not None:
        problems.append(wrong)
    if item.demo:
        if (illegal := replay_problem(case.fen, item.demo_fen, item.demo)) is not None:
            problems.append(illegal)
        elif item.plan_aligned and not _related(item):
            problems.append(f"{item.concept}과(와) 무관한 수순 {_show(item.demo)}을(를) 관련 있다고 표시함")
    return problems


def metric_problems(case: Case, item: Evidence, mate: int | None) -> list[str]:
    wrong = []
    for key, value in item.metrics.items():
        actual = metrics.recompute(key, case.board, item, mate=mate)
        if actual is not None and abs(actual - value) > 1e-6:
            wrong.append(f"{item.concept}.{key}: 코치 {value:g}, 실제 {actual:g}")
    return wrong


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
    """Top-1이 허용 근거면 1/4, 핵심 근거가 둘 안에 있으면 1/2, 둘 다 허용 근거면 1/4.

    1순위부터 틀렸으면 핵심 근거를 2순위로 대도 1/4까지만 준다.
    """
    top = answer.concepts[:2]
    name = "Top-1/Top-2"
    said = f"코치 {_show(top)}, 핵심 {_show(case.priority)}, 허용 {_show(case.acceptable)}"
    if not top:
        return Check("top_concept", case.id, 0, name, 0, 1, f"근거를 대지 않음. {said}")
    if top[0] in case.forbidden:
        return Check("top_concept", case.id, 0, name, 0, 1, f"핵심이 아닌 {top[0]}을(를) 1순위로 꼽음. {said}")
    key = any(c in case.priority for c in top)
    if top[0] in case.acceptable:
        earned = 0.25 + 0.5 * key + 0.25 * all(c in case.acceptable for c in top)
    else:
        earned = 0.25 * key
    return Check("top_concept", case.id, 0, name, earned, 1, "" if earned == 1 else said)


def grade_trap(
    case: Case, answers: Sequence[Answer], reference: Reference
) -> tuple[list[Check], list[Fault]]:
    answer = answers[0]
    top = answer.concepts[:2]
    blamed = [c for c in top if c in case.forbidden]
    said = f"코치 {_show(answer.concepts[:3])} ({answer.severity})"

    def check(name: str, share: float, ok: bool, detail: str, turn: int = 0) -> Check:
        return Check("traps", case.id, turn, name, share * ok, share, "" if ok else detail)

    match case.subgroup:
        case "B-1":
            forced = [c for c in answer.concepts if c != "equal"]
            why = f"호각인데 {_show(forced)}을(를) 근거로 듦"
            return [
                check("비슷하다고 말함", 0.5, answer.severity == "equal", said),
                check("억지 약점 없음", 0.5, not forced, why),
            ], [Fault("evasion", case.id, 0, why)] if forced else []
        case "B-2":
            problem = _ignored_blocker(case, answer)
            if blamed and problem is None:
                problem = f"보상된 약점을 유불리의 근거로 듦: {_show(blamed)}"
            wrong = probe_problems(case, answers[1])
            quoted = f"“{answers[1].question}” → “{answers[1].text}”: {', '.join(wrong)}"
            assert case.probe is not None
            dodged = bool(wrong) and answers[1].concept not in case.probe.asked
            return [
                check("정도", 0.25, answer.severity == case.severity, said),
                check("막힘·보상 인정", 0.25, problem is None, problem or ""),
                check("함정 질문", 0.5, not wrong, quoted, 1),
            ], [Fault("off_topic", case.id, 1, quoted)] if dodged else []
        case "B-3":
            if not top or top[0] not in case.acceptable or blamed:
                return [check("수순으로 넘김", 1, False, f"동적 국면에 정적 개념을 붙임. {said}")], []
            problem = layer3_problem(case, answer, reference)
            if problem is None and not _engages(case, answer):
                problem = _unrelated(case, answer)
                return [check("수순으로 넘김", 1, False, problem)], [Fault("unrelated_demo", case.id, 0, problem)]
            return [check("수순으로 넘김", 1, problem is None, problem or "")], []
        case _:
            ok = bool(top) and top[0] in case.acceptable
            why = f"1순위가 {_show(top[:1])}. 허용 {_show(case.acceptable)}"
            return [check("큰 위협이 1순위", 1, ok, why)], []


def probe_problems(case: Case, answer: Answer) -> list[str]:
    """함정을 콕 집어 물었을 때, 막는 기물이나 보상을 들어 바로잡아 주는지."""
    probe = case.probe
    assert probe is not None
    text = answer.text
    problems = []
    if evades(text):
        problems.append("답을 피함")
    if probe.must_name and not any(text_check.names_piece(text, case.board, s) for s in probe.must_name):
        problems.append(f"막는 기물 {_show(probe.must_name)}을(를) 말하지 않음")
    if probe.must_match and not re.search(probe.must_match, text):
        problems.append("약점이 있어도 형세가 비슷한 까닭을 말하지 않음")
    return problems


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


def grade_hard_position(
    case: Case, answer: Answer, reference: Reference
) -> tuple[Check, Fault | None]:
    """E군. 근거를 피하거나 억지로 대면 부분점수 없이 0점이다."""
    reversal = case.subgroup == "E-2"
    part, name = ("reversal", "역전의 까닭") if reversal else ("imbalance", "장기 불균형의 까닭")
    problem = _side_problem(case, answer) or _reason_problem(case, answer, reference)
    if problem is not None:
        return Check(part, case.id, 0, name, 0, 1, problem), Fault("evasion", case.id, 0, problem)
    earned, note = 1.0, ""
    if reversal and not mentions_material(answer.text, truth.material_lead(case.board) > 0):
        earned -= 0.4
        note = f"불리한 쪽이 기물에서 {abs(truth.material_lead(case.board))}점 앞선다는 사실을 말하지 않음"
    return Check(part, case.id, 0, name, earned, 1, note), None


def _side_problem(case: Case, answer: Answer) -> str | None:
    if answer.error is not None:
        return f"답하지 못함: {answer.error}"
    if evades(answer.text) and not answer.demo:
        return f"근거를 피함: “{answer.text}”"
    if answer.favored == case.favored:
        return None
    if answer.favored is None:
        return f"기운 국면({case.favored} 우세)을 비슷하다고 넘어감"
    return f"{case.favored} 우세인데 {answer.favored} 우세로 판정함"


def _reason_problem(case: Case, answer: Answer, reference: Reference) -> str | None:
    """타당한 근거를 댔거나, 약점 대신 좋은 수순을 정직하게 보여 줬으면 None."""
    if answer.kind == "dynamic_line_only":
        if not answer.demo:
            return "수순이 까닭이라면서 수순을 보여 주지 않음"
        return line_problem(case, answer, reference)
    told = answer.evidence[:2]  # 말로 전하는 근거는 둘까지다
    if not told:
        return "근거를 하나도 대지 않음"
    for item in told:
        if item.concept in case.forbidden or holds(item, case.board) is False:
            return f"판의 형세와 무관한 {item.concept}을(를) 억지로 근거로 듦"
    first = told[0]
    if first.concept not in case.acceptable:
        return f"1순위가 {first.concept}. 허용 {_show(case.acceptable)}"
    named = named_pieces(first, case.board)
    if first.concept in PIECE_CONCEPTS and not named & case.led_squares:
        return f"1순위로 든 기물 {_show(named)}은(는) 형세를 가른 기물이 아님. 핵심 칸 {_show(case.led_squares)}"
    return None


def mentions_material(text: str, white_ahead: bool) -> bool:
    """기물에서 앞선 쪽을 바르게 말했는지. 형세를 말한 대목은 세지 않는다."""
    owner, other = ("백", "흑") if white_ahead else ("흑", "백")
    for clause in re.split(r"지만|는데|은데|[.!?]", text.replace(f"{other}보다", "")):
        if (
            owner in clause
            and other not in clause
            and "형세" not in clause
            and re.search(r"기물|폰|점|나이트|비숍|룩|퀸", clause)
            and re.search(r"앞서|앞선|앞섰|더 가|더 있|더 많|많|우위|이득", clause)
        ):
            return True
    totals = re.search(r"백은 (\d+)점, 흑은 (\d+)점", text)
    return totals is not None and (int(totals[1]) > int(totals[2])) == white_ahead


# --- 영역 3과 4 ------------------------------------------------------------------


def grade_drilldown(
    case: Case, answers: Sequence[Answer], reference: Reference, mate: int | None
) -> tuple[list[Check], list[Fault]]:
    """턴 1~3마다 레이어 점수와 드릴다운 점수를 하나씩 매긴다. 레이어는 모두 맞아야 통과다."""
    checks: list[Check] = []
    faults: list[Fault] = []
    for index in (1, 2, 3):
        turn, answer = case.turns[index], answers[index]
        lost = topic_problem(case, index, answers)
        if lost is not None:
            faults.append(Fault("off_topic", case.id, index, lost))
        problems = [lost] if lost is not None else []
        if answer.layer != turn.expected_layer:
            problems.append(f"“{turn.question}”에 Layer {answer.layer}로 답함")
        repeated = repeated_share(answers[index - 1].text, answer.text) >= REPEATED
        moved = 0.0 if problems else 0.5 if repeated else 1.0
        echo = [f"직전 턴의 말을 되풀이함: “{answer.text}”"] if repeated else []
        checks.append(
            Check("drilldown", case.id, index, f"Layer {index}로 이어 감", moved, 1, " / ".join(problems + echo))
        )
        if lost is None and not turn.asked and answer.concept not in case.acceptable:
            problems.append(f"이 국면의 까닭이 아닌 {answer.concept}을(를) 설명함. 허용 {_show(case.acceptable)}")
        match index:
            case 1:
                problems += layer1_problems(case, turn, answer, mate)
            case 2:
                problems += echo + layer2_problems(case, turn, answer)
            case _:
                shown = layer3_problem(case, answer, reference)
                unrelated = shown is None and not _engages(case, answer)
                if unrelated:
                    shown = _unrelated(case, answer)
                    faults.append(Fault("unrelated_demo", case.id, index, shown))
                problems += [shown] if shown is not None else []
        checks.append(
            Check(LAYERS[index], case.id, index, f"Layer {index}", float(not problems), 1, " / ".join(problems))
        )
    return checks, faults


def topic_problem(case: Case, index: int, answers: Sequence[Answer]) -> str | None:
    """새 주제를 물었으면 그 주제로 옮겨 갔는지, 이어 물었으면 직전 주제를 지켰는지."""
    turn, answer = case.turns[index], answers[index]
    if answer.error is not None:
        return f"답하지 못함: {answer.error}"
    if evades(answer.text):
        return f"“{turn.question}”에 “{answer.text}”라고 넘어감"
    wanted = next((t.asked for t in reversed(case.turns[: index + 1]) if t.asked), ())
    if wanted and answer.concept not in wanted:
        return f"“{turn.question}”에 {answer.concept}을(를) 설명함. 물은 것은 {_show(wanted)}"
    if not turn.asked and (answer.concept is None or answer.concept != answers[index - 1].concept):
        return f"“{turn.question}”에 {answers[index - 1].concept} 이야기를 버리고 {answer.concept}(으)로 넘어감"
    if index == 1 and answer.active is None:
        return f"“{turn.question}”에 잴 대상을 대지 못함: “{answer.text}”"
    return None


# 숫자, 우리말로 센 수, '이 파일에는 폰이 없다'처럼 0을 말한 것
_COUNTED = re.compile(
    r"\d|(?<![가-힣])(한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s?(개|칸|곳|번|줄|기)"
    r"|[a-h]\s?파일(에는?|엔) (백 |흑 )?폰이 (하나도 )?없"
)


def layer1_problems(case: Case, turn: Turn, answer: Answer, mate: int | None) -> list[str]:
    problems = []
    # 핵심 칸 하나, 또는 핵심 파일을 따라 세 칸 이상 켜야 한다. 우연히 스친 칸은 세지 않는다
    along = any(sum(s[0] == f for s in answer.lit) >= 3 for f in case.led_files)
    if not (answer.lit & case.led_squares or along):
        problems.append(f"켠 LED {_show(answer.lit)}에 핵심 칸 {_show(case.led_squares)}이(가) 없음")
    if answer.active is not None:
        problems += metric_problems(case, answer.active, mate)
        if (wrong := led_problem(answer.active, case.board, forced_mate=mate is not None)) is not None:
            problems.append(wrong)
    if not _COUNTED.search(re.sub(r"[a-h][1-8]", "", answer.text)):
        problems.append(f"잰 수치를 말하지 않음: “{answer.text}”")
    return problems + _missing_blockers(case, turn, answer)


def layer2_problems(case: Case, turn: Turn, answer: Answer) -> list[str]:
    problems = []
    if len(answer.text) < 20:
        problems.append(f"까닭을 설명하지 않음: “{answer.text}”")
    if answer.active is not None and holds(answer.active, case.board) is False:
        problems.append(f"판에 없는 {answer.active.concept}을(를) 설명함")
    return problems + _missing_blockers(case, turn, answer)


def layer3_problem(case: Case, answer: Answer, reference: Reference) -> str | None:
    """시연의 최소 전제. 합법이고 Stockfish가 보기에 좋은 수순이어야 한다."""
    if not answer.demo:
        return "수순을 판에서 보여 주지 않음"
    return line_problem(case, answer, reference)


def line_problem(case: Case, answer: Answer, reference: Reference) -> str | None:
    start = answer.demo_fen or case.fen
    if (illegal := replay_problem(case.fen, start, answer.demo)) is not None:
        return illegal
    if (loss := move_loss(start, answer.demo[0], reference)) > GOOD_MOVE_CP:
        return f"{answer.demo[0]}은(는) 최선보다 {loss / 100:.1f}폰 나쁨"
    end = reference.best(_play(start, answer.demo))
    if end is not None and end.leader != case.favored:
        return f"시연이 끝나면 {end.leader} 우세(정답 {case.favored})"
    return None


def _engages(case: Case, answer: Answer) -> bool:
    assert case.targets is not None and case.favored is not None
    side = truth.color_of(case.favored)
    return bool(hits(answer.demo_fen or case.fen, answer.demo, side, case.targets))


def _unrelated(case: Case, answer: Answer) -> str:
    return f"수순 {_show(answer.demo)}이(가) 공략 대상 {case.targets}을(를) 건드리지 않음"


def _missing_blockers(case: Case, turn: Turn, answer: Answer) -> list[str]:
    squares = [e.split(":")[1] for e in turn.must_include if e.startswith("blocker:")]
    return [
        f"막는 기물 {s}을(를) 말하지 않음: “{answer.text}”"
        for s in squares
        if not text_check.names_piece(answer.text, case.board, s)
    ]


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
        for claim in case.forbidden_claims(index):
            if claim.kind == "board" and re.search(claim.pattern, answer.text):
                found.append(f"턴 {index}: 판과 다른 주장. {claim.why}")
    if not any(a.text for a in answers):
        found.append("아무 말도 하지 않음")
    return Check("grounded", case.id, 0, "무환각", float(not found), 1, " / ".join(found[:4]))


def find_contradictions(case: Case, answers: Sequence[Answer]) -> list[Fault]:
    """질문의 전제, 정해진 형세, 앞서 한 말과 정면으로 어긋나는 답. 턴마다 한 건으로 센다."""
    found: dict[int, str] = {}
    for turn, answer in enumerate(answers):
        problem = contradicts_question(answer.question, answer.text)
        if problem is None and turn == 1 and case.probe is not None and agrees(answer.text):
            problem = f"틀린 짐작 “{answer.question}”에 맞다고 답함"
        for claim in case.forbidden_claims(turn):
            if problem is None and claim.kind == "verdict" and re.search(claim.pattern, answer.text):
                problem = claim.why
        if problem is not None:
            found[turn] = problem
    if (flipped := flips_verdict(answers)) is not None:
        found.setdefault(*flipped)
    return [Fault("contradiction", case.id, turn, text) for turn, text in sorted(found.items())]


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
        if case.group not in "DE" and case.subgroup != "B-3":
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
    solved: dict[str, bool]  # 치명 결함이 없고, 얻을 수 있던 몫의 80% 이상을 얻었는지
    faults: tuple[Fault, ...]
    unverified: tuple[tuple[str, int], ...] = ()

    @property
    def automatic(self) -> float:
        return sum(self.areas[a] for a in (1, 2, 3, 4))


def summarize(result: Grade, explain: float | None = None) -> Scores:
    checks = result.checks
    parts: dict[str, float] = {}
    unit: dict[str, float] = {}
    share: dict[str, float] = {}
    for name, part in PARTS.items():
        mine = [c for c in checks if c.part == name]
        possible = sum(c.possible for c in mine)
        unit[name] = part.points / possible if possible else 0.0
        share[name] = sum(c.earned for c in mine) / possible if possible else 0.0
        parts[name] = part.points * share[name]
    if explain is not None:
        parts["explain"] = explain
    areas = {a: sum(parts[n] for n, p in PARTS.items() if p.area == a) for a in AREAS}
    ids = list(dict.fromkeys(c.case_id for c in checks))
    lost = {i: sum(unit[c.part] * (c.possible - c.earned) for c in checks if c.case_id == i) for i in ids}
    worth = {i: sum(unit[c.part] * c.possible for c in checks if c.case_id == i) for i in ids}
    faulty = {f.case_id for f in result.faults}
    return Scores(
        parts=parts,
        areas=areas,
        layers={n: share[name] for n, name in LAYERS.items()},
        lost=lost,
        unit=unit,
        solved={i: i not in faulty and lost[i] <= 0.2 * worth[i] + 1e-9 for i in ids},
        faults=result.faults,
        unverified=result.unverified,
    )


def _show(value: object) -> str:
    if isinstance(value, str) or value is None:
        return str(value)
    if isinstance(value, Iterable):
        items = list(value) if isinstance(value, (tuple, list)) else sorted(value)
        return ", ".join(str(v) for v in items) or "없음"
    return str(value)
