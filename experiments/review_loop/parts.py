"""복기의 칸마다 쓸 수 있는 부품. 구조는 칸마다 부품 하나씩을 고른 것이다.

부품을 고칠 때는 있던 것을 바꾸지 않고 새 이름으로 더한다. 그래야 앞서 잰 점수와 견줄 수 있다.
만드는 순서는 아이디어, 추천 수, 내 수, 대응, 얻는 것이다. 뒤의 부품은 앞에서 찾은 것(Draft)을 본다.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import chess

from app.analyzer.move_advice import AdviceConfig
from app.analyzer.move_reasons import After, ContrastConfig, MoveReason, MoveReasons, ReasonForm
from app.analyzer.position_factors import side_of
from app.coach.korean import josa
from app.coach.move_why import reason_beats
from evals_cause.review.contract import Cell
from experiments.review_loop.evidence import Evidence, Haul, Prize, Reply, after, haul, same_prize, skip, win
from experiments.review_loop.words import aim, can, done, piece, sent, worth

Params = Mapping[str, Any]
Range = tuple[float, float, float]  # 아래, 위, 간격. 셋 다 정수면 정수로 찾는다


class Slot(StrEnum):
    IDEA = "idea"
    BEST = "best"
    MISTAKE = "mistake"
    ANSWER = "answer"
    GAIN = "gain"


@dataclass(frozen=True)
class Plan:
    """상대가 하려는 일. 수순은 내가 한 수 쉰 국면에서 시작한다."""

    move: str
    line: tuple[str, ...]
    prize: Haul | None = None


@dataclass
class Draft:
    best: str
    plan: Plan | None = None
    cells: dict[Slot, Cell | None] = field(default_factory=dict)


Work = Callable[[Evidence, Draft, Params], Awaitable[Cell | None]]


@dataclass(frozen=True)
class Part:
    slot: Slot
    name: str
    work: Work
    space: Mapping[str, Range]
    start: Mapping[str, float]
    about: str
    family: str  # 수치를 부르는 앞머리. 같은 계산을 나눠 쓰는 부품들은 수치도 함께 쓴다


PARTS: dict[Slot, dict[str, Part]] = {slot: {} for slot in Slot}


def part(
    slot: Slot, name: str, about: str, family: str | None = None, /, **knobs: tuple[float, float, float, float]
) -> Callable[[Work], Work]:
    """knobs는 수치마다 (처음 값, 아래, 위, 간격)."""

    def add(work: Work) -> Work:
        PARTS[slot][name] = Part(
            slot, name, work, {k: v[1:] for k, v in knobs.items()}, {k: v[0] for k, v in knobs.items()}, about, family or slot.value
        )
        return work

    return add


# --- 기존 구조: 두 수의 미래 견주기(PR 7의 MoveReasoner) ----------------------------------

_CONTRAST: dict[str, tuple[float, float, float, float]] = {
    "fan_depth": (8, 6, 10, 1),
    "window_cp": (60, 30, 120, 15),
    "max_plies": (9, 7, 13, 2),
    "min_split": (0.9, 0.55, 0.95, 0.05),
    "min_split_lasting": (0.75, 0.5, 0.9, 0.05),
}


async def _why(e: Evidence, d: Draft, p: Params) -> MoveReasons | None:
    if d.best == e.mistake.mine:
        return None
    config = ContrastConfig(
        root_depth=e.depth, fan_depth=int(p["fan_depth"]), window_cp=int(p["window_cp"]), max_plies=int(p["max_plies"]),
        min_split=p["min_split"], min_split_lasting=p["min_split_lasting"],
    )  # fmt: skip
    return await e.why(config, d.best)


def _ours(reason: MoveReason, e: Evidence) -> bool:
    """나에게 이로운 일인가."""
    return (reason.side is side_of(e.me)) == reason.good


async def _spoken(e: Evidence, d: Draft, p: Params, wanted: Callable[[MoveReason], bool]) -> str | None:
    """MoveReasoner가 찾은 까닭 가운데 첫째를, 코치가 지금 쓰는 문장 그대로 말한다."""
    why = await _why(e, d, p)
    found = [r for r in why.reasons if wanted(r)] if why is not None else []
    if why is None or not found:
        return None
    beats = reason_beats(why.model_copy(update={"reasons": (found[0],)}))
    return beats[0].speak if beats else None


@part(Slot.IDEA, "contrast", "내 수 뒤에만 되풀이해 나오는 상대의 수를 아이디어로 본다", "contrast", **_CONTRAST)
async def idea_contrast(e: Evidence, d: Draft, p: Params) -> Cell | None:
    passed = skip(e.board)
    why = await _why(e, d, p)
    for r in why.reasons if why is not None else ():
        if r.form is not ReasonForm.PLAN or r.after is not After.AGAINST or _ours(r, e) or r.piece is None or r.to is None:
            continue
        move = r.piece.square + r.to
        if passed is None or chess.Move.from_uci(move) not in passed.legal_moves:
            continue
        d.plan = Plan(move, (move,), haul(passed, (move,), not e.me))
        goal = "그 자리를 쓰려고" if r.takes is None else "기물을 바꾸거나 벌려고"
        return Cell(text=f"상대는 {sent(passed, move)} {goal} 해요.", line=(move,))
    return None


@part(Slot.BEST, "engine", "엔진의 첫째 수를 추천한다")
async def best_engine(e: Evidence, d: Draft, p: Params) -> Cell | None:
    # 둔 수가 나쁜 수라는 것은 문제로 주어졌다. 얕게 본 엔진이 그 수를 첫째로 꼽아도 추천하지 않는다
    d.best = next((line.move for line in await e.root() if line.move != e.mistake.mine), d.best)
    return None


@part(
    Slot.BEST,
    "purposeful",
    "비슷하게 좋은 수가 있으면 목적이 뚜렷한 쪽을 추천한다(PR 7의 MoveAdvisor)",
    similar=(3.0, 1.0, 5.0, 0.5),
)
async def best_purposeful(e: Evidence, d: Draft, p: Params) -> Cell | None:
    await best_engine(e, d, p)
    found = await e.recommended(AdviceConfig(depth=e.depth, similar=p["similar"]))
    if found is not None and found != e.mistake.mine:
        d.best = found
    return None


@part(
    Slot.BEST,
    "responding",
    "비슷하게 좋은 수 가운데, 상대의 계획에 어떻게 대응하는지 말할 수 있는 첫 수를 추천한다",
    similar=(3.0, 1.0, 5.0, 0.5),
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(40, 20, 120, 10),
)
async def best_responding(e: Evidence, d: Draft, p: Params) -> Cell | None:
    await best_engine(e, d, p)
    lines, first = [line for line in await e.root() if line.move != e.mistake.mine], d.best
    for line in lines if d.plan is not None else ():
        if win(lines[0].score_cp) - win(line.score_cp) > p["similar"]:
            break
        d.best = line.move
        if await respond(e, d, p) is not None:
            return None
    d.best = first
    return None


@part(Slot.MISTAKE, "contrast", "내 수 뒤에만 되풀이해 나오는 나쁜 일을 말한다", "contrast", **_CONTRAST)
async def mistake_contrast(e: Evidence, d: Draft, p: Params) -> Cell | None:
    text = await _spoken(e, d, p, lambda r: r.after is After.AGAINST and not _ours(r, e))
    if text is None:
        return None
    found = await e.reply(after(e.board, e.mistake.mine))
    return Cell(text=text, line=found.line[:6] if found else ())


@part(Slot.ANSWER, "contrast", "추천 수가 막거나 만드는 첫째 까닭을 말한다", "contrast", **_CONTRAST)
async def answer_contrast(e: Evidence, d: Draft, p: Params) -> Cell | None:
    text = await _spoken(e, d, p, lambda r: True)
    return None if text is None else Cell(text=text, line=await _best_line(e, d))


@part(Slot.GAIN, "contrast", "추천 수 뒤에만 되풀이해 나오는 좋은 일을 말한다", "contrast", **_CONTRAST)
async def gain_contrast(e: Evidence, d: Draft, p: Params) -> Cell | None:
    text = await _spoken(e, d, p, lambda r: r.after is After.MOVE and _ours(r, e))
    return None if text is None else Cell(text=text, line=await _best_line(e, d))


async def _best_line(e: Evidence, d: Draft) -> tuple[str, ...]:
    found = await e.reply(e.board, d.best)
    return (d.best,) if found is None else found.line[:7]


# --- 한 수 쉬어 보기 -----------------------------------------------------------------

_THREAT: dict[str, tuple[float, float, float, float]] = {
    "min_threat": (8, 2, 25, 1),  # 내가 쉬면 이길 가망이 이만큼(%p)은 떨어져야 아이디어라고 부른다
    "max_plies": (7, 3, 11, 2),
    "min_factor": (40, 20, 120, 10),
}


async def _threat(e: Evidence, p: Params) -> Plan | None:
    """내가 한 수 쉬면 상대가 하는 일과 얻는 것. 쉬어도 나빠지지 않거나 얻는 것이 없으면 아이디어가 아니다."""
    found = await e.threat()
    if found is None:
        return None
    root = (await e.root())[0]
    if found.win - (100 - Reply(e.board, root.move, root.pv, root.score_cp).win) < p["min_threat"]:
        return None
    prize = haul(found.board, found.line, not e.me, int(p["max_plies"]), min_factor=int(p["min_factor"]))
    return None if prize is None else Plan(found.move, found.line[: max(prize.at, 1)], prize)


def _say_plan(e: Evidence, plan: Plan) -> Cell | None:
    passed = skip(e.board)
    assert passed is not None and plan.prize is not None
    step = chess.Move.from_uci(plan.move)
    prize = plan.prize
    if prize.prize is Prize.MATERIAL and prize.at == 1:
        text = f"상대는 {sent(passed, plan.move)} {josa(worth(prize), '을/를')} 벌려고 해요."
        return Cell(text=text, line=plan.line)
    goal = aim(passed, prize)
    if goal is None:
        return None
    if prize.fork and prize.hunter == step.from_square:
        text = f"상대는 {sent(passed, plan.move)} 포크를 걸고, {goal} 해요."
    else:
        text = f"상대는 {sent(passed, plan.move)} {goal} 해요."
    return Cell(text=text, line=plan.line)


@part(Slot.IDEA, "pass", "내가 한 수 쉬면 상대가 하는 일을 아이디어로 본다", **_THREAT)
async def idea_pass(e: Evidence, d: Draft, p: Params) -> Cell | None:
    plan = await _threat(e, p)
    cell = None if plan is None else _say_plan(e, plan)
    d.plan = plan if cell is not None else None
    return cell


@part(
    Slot.IDEA,
    "pass_linked",
    "한 수 쉬어 본 것 가운데, 내 수 뒤에 통하고 추천 수 뒤에는 통하지 않는 것만 말한다",
    **_THREAT,
    margin=(5, 2, 15, 1),
)
async def idea_linked(e: Evidence, d: Draft, p: Params) -> Cell | None:
    plan = await _threat(e, p)
    if plan is None:
        return None
    top = (await e.root())[0].move
    if await _works(e, plan, e.mistake.mine, p) is None or await _works(e, plan, top, p) is not None:
        return None
    d.plan = plan
    cell = _say_plan(e, plan)
    d.plan = plan if cell is not None else None
    return cell


async def _works(e: Evidence, plan: Plan, move: str, p: Params) -> Haul | None:
    """move를 둔 뒤에도 상대의 계획이 통하면, 그때 얻는 것. 상대에게 더 나은 수가 있으면 통한다고 보지 않는다."""
    board = after(e.board, move)
    tried, best = await e.reply(board, plan.move), await e.reply(board)
    if tried is None or best is None or best.win - tried.win > p["margin"]:
        return None
    got = haul(board, tried.line, not e.me, int(p.get("max_plies", 7)), min_factor=int(p.get("min_factor", 40)))
    return got if same_prize(plan.prize, got) else None


# --- 내 수가 한 일 -------------------------------------------------------------------


@part(
    Slot.MISTAKE,
    "replay",
    "내 수 뒤에 상대의 계획을 그대로 두어 보고, 그대로 뒀는지 도왔는지 가린다",
    margin=(5, 2, 15, 1),
    helped=(8, 3, 20, 1),
)
async def mistake_replay(e: Evidence, d: Draft, p: Params) -> Cell | None:
    if d.plan is None:
        return None
    got = await _works(e, d.plan, e.mistake.mine, p)
    if got is None:
        return None
    board = after(e.board, e.mistake.mine)
    tried, passed = await e.reply(board, d.plan.move), await e.threat()
    assert tried is not None and passed is not None
    mine, step = done(e.board, e.mistake.mine), sent(board, d.plan.move)
    result = _result(board, got)
    if result is None:
        return None
    if tried.win - passed.win >= p["helped"]:
        text = f"{josa(mine, '은/는')} 그 계획을 오히려 도왔어요. {step} {result}."
    else:
        text = f"{josa(mine, '은/는')} 그 계획을 그대로 뒀어요. {step} {result}."
    return Cell(text=text, line=tried.line[: max(got.at, 1)])


def _result(board: chess.Board, got: Haul) -> str | None:
    """상대가 실제로 얻는 것을 끝맺는 말로."""
    if got.prize is Prize.MATE:
        return "메이트예요"
    if got.prize is Prize.MATERIAL:
        return f"{josa(worth(got), '을/를')} 벌어요"
    goal = aim(board, got)
    return None if goal is None else can(goal)


@part(
    Slot.MISTAKE,
    "replay_or_refuted",
    "계획이 통하면 그것을, 아니면 내 수 때문에 새로 생긴 손해를 말한다",
    margin=(5, 2, 15, 1),
    helped=(8, 3, 20, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
)
async def mistake_refuted(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await mistake_replay(e, d, p)
    if cell is not None:
        return cell
    board = after(e.board, e.mistake.mine)
    found = await e.reply(board)
    if found is None:
        return None
    got = haul(board, found.line, not e.me, int(p["max_plies"]), min_factor=int(p["min_factor"]), since=await e.since())
    result = None if got is None else _result(board, got)
    if got is None or result is None:
        return None
    text = f"{done(e.board, e.mistake.mine)} 뒤에는 상대가 {sent(board, found.move)} {result}."
    return Cell(text=text, line=found.line[: max(got.at, 1)])


@part(
    Slot.MISTAKE,
    "replay_any",
    "계획이 다른 수순으로 통한 것, 막았지만 다른 손해가 난 것, 내 기회를 놓친 것까지 나눠 말한다",
    margin=(5, 2, 15, 1),
    helped=(8, 3, 20, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
    missed=(8, 3, 20, 1),
)
async def mistake_any(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await mistake_replay(e, d, p)
    if cell is not None:
        return cell
    board, mine = after(e.board, e.mistake.mine), done(e.board, e.mistake.mine)
    found = await e.reply(board)
    if found is None:
        return None
    spans = {"max_plies": int(p["max_plies"]), "min_factor": int(p["min_factor"]), "since": await e.since()}
    got = haul(board, found.line, not e.me, **spans)
    result = None if got is None else _result(board, got)
    if got is not None and result is not None:
        line, how = found.line[: max(got.at, 1)], f"상대가 {sent(board, found.move)} {result}"
        if d.plan is None or d.plan.prize is None:
            return Cell(text=f"{mine} 뒤에는 {how}.", line=line)
        # 표적이 내가 방금 옮긴 기물이면 옮겨 간 칸에 있다
        step = chess.Move.from_uci(e.mistake.mine)
        target = step.to_square if d.plan.prize.target == step.from_square else d.plan.prize.target
        taken = target is not None and any(uci[2:4] == chess.square_name(target) for uci in line[::2])
        if got.prize is not Prize.FACTOR and (taken or got.target == target):
            return Cell(text=f"{josa(mine, '은/는')} 그 계획을 막지 못했어요. {how}.", line=line)
        return Cell(text=f"{josa(mine, '은/는')} 그 계획은 막았지만 다른 손해가 났어요. {how}.", line=line)
    best = await e.reply(e.board, d.best)
    chance = None if best is None else haul(e.board, best.line, e.me, **spans)
    if best is None or chance is None or chance.prize is Prize.FACTOR or chance.target is None:
        return None
    if best.win - (100 - found.win) < p["missed"]:
        return None
    prey = piece(e.board, chance.target)
    verb = "메이트할" if chance.prize is Prize.MATE else "잡을"
    return Cell(text=f"{josa(mine, '은/는')} 상대의 {josa(prey, '을/를')} {verb} 기회를 놓쳤어요.", line=found.line[:4])


# --- 추천 수의 대응 -------------------------------------------------------------------


class Response(StrEnum):
    CHECK = "강제 수"
    TAKE = "공격하는 기물 잡기"
    DODGE = "표적 치우기"
    BLOCK = "길 막기"
    GUARD = "지키기"
    COUNTER = "더 큰 위협"
    TRADE = "내주고 대가 얻기"


async def respond(e: Evidence, d: Draft, p: Params) -> tuple[Response, Haul | None] | None:
    """추천 수를 둔 뒤 상대의 계획이 어떻게 되는지로 대응의 종류를 가린다. 가리지 못하면 None."""
    plan = d.plan
    if plan is None or plan.prize is None:
        return None
    best, step = chess.Move.from_uci(d.best), chess.Move.from_uci(plan.move)
    board = after(e.board, d.best)
    got = await _works(e, plan, d.best, p)
    ours = await e.reply(e.board, d.best)
    spans = {"max_plies": int(p["max_plies"]), "min_factor": int(p["min_factor"]), "since": await e.since()}
    mine = None if ours is None else haul(e.board, ours.line, e.me, **spans)
    if got is not None:  # 계획은 그대로 통한다. 대신 얻는 것이 있어야 대응이라고 부른다
        return (Response.TRADE, mine) if mine is not None else None
    if board.is_check():
        return Response.CHECK, mine
    if best.to_square in (step.from_square, plan.prize.hunter) and e.board.is_capture(best):
        return Response.TAKE, mine
    if best.from_square == plan.prize.target or (plan.prize.prize is Prize.MATE and best.from_square == e.board.king(e.me)):
        return Response.DODGE, mine
    if step not in board.legal_moves:
        return Response.BLOCK, mine
    target = plan.prize.target
    for square in (step.to_square, target):
        if square is not None and len(board.attackers(e.me, square)) > len(e.board.attackers(e.me, square)):
            return Response.GUARD, mine
    tried = await e.reply(board, plan.move)
    if tried is not None:
        # 상대가 계획대로 얻더라도, 그 수 다음부터 내가 그만큼을 다른 데서 되찾으면 맞선 것이다
        then = after(board, plan.move)
        back = haul(then, tried.line[1:], e.me, int(p["max_plies"]), min_factor=int(p["min_factor"]))
        if back is not None and back.prize is not Prize.FACTOR and back.target != step.to_square:
            return Response.COUNTER, back
    return None


@part(
    Slot.ANSWER,
    "classify",
    "추천 수 뒤에 상대의 계획을 다시 두어 보고, 막는 방식을 가려 말한다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(40, 20, 120, 10),
)
async def answer_classify(e: Evidence, d: Draft, p: Params) -> Cell | None:
    found = await respond(e, d, p)
    if found is None:
        return None
    assert d.plan is not None and d.plan.prize is not None
    kind, got = found
    how, target = sent(e.board, d.best), d.plan.prize.target
    there = chess.square_name(chess.Move.from_uci(d.plan.move).to_square)
    goal = piece(e.board, target) if target is not None and e.board.piece_at(target) else there
    match kind:
        case Response.CHECK:
            text = f"{how} 체크부터 걸어요. 상대는 계획을 이어 갈 시간이 없어요."
        case Response.TAKE:
            text = f"{how} 공격하려던 기물을 없애요."
        case Response.DODGE:
            text = f"상대가 노리던 {josa(goal, '을/를')} 먼저 {chess.square_name(chess.Move.from_uci(d.best).to_square)}로 옮겨 피해요."
        case Response.BLOCK:
            text = f"{how} 상대가 {josa(there, '으로/로')} 오는 길을 막아요."
        case Response.GUARD:
            text = f"{how} {josa(goal, '을/를')} 지켜요."
        case Response.COUNTER:
            assert got is not None
            threat = piece(after(after(e.board, d.best), d.plan.move), got.target)
            text = f"{how} 막는 대신 {josa(threat, '을/를')} 노려요. 상대가 계획대로 두면 나도 그것을 잡아요."
        case Response.TRADE:
            text = f"{how} 상대의 계획은 내주고, 대신 {josa(worth(got), '을/를')} 얻어요." if (
                got is not None and got.prize is Prize.MATERIAL) else ""  # fmt: skip
    return Cell(text=text, line=await _best_line(e, d)) if text else None


@part(
    Slot.ANSWER,
    "classify_or_own",
    "막는 방식에 미리 대비하기를 더하고, 상대의 계획이 없으면 추천 수가 노리는 것을 말한다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(40, 20, 120, 10),
)
async def answer_own(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await answer_classify(e, d, p)
    if cell is not None:
        return cell
    how, line = sent(e.board, d.best), await _best_line(e, d)
    if d.plan is not None and d.plan.prize is not None:
        target = d.plan.prize.target
        if d.plan.prize.prize is Prize.FACTOR or target is None or await _works(e, d.plan, d.best, p) is not None:
            return None
        there = chess.square_name(chess.Move.from_uci(d.plan.move).to_square)
        return Cell(text=f"{how} 미리 대비해요. 상대가 {josa(there, '으로/로')} 와도 {josa(piece(e.board, target), '을/를')} 벌지 못해요.",
                    line=line)  # fmt: skip
    got = haul(e.board, line, e.me, int(p["max_plies"]), min_factor=int(p["min_factor"]), since=await e.since())
    if got is None:
        return None
    if got.prize is Prize.FACTOR:
        goal = aim(e.board, got, "상대")
        return None if goal is None else Cell(text=f"{how} {goal} 해요.", line=line)
    if got.target is None:
        return None
    return Cell(text=f"{how} 상대의 {josa(piece(e.board, got.target), '을/를')} 노려요.", line=line)


async def _avoided(e: Evidence, d: Draft, p: Params) -> tuple[Haul, str] | None:
    """내 수 뒤에는 잃지만 추천 수 뒤에는 잃지 않는 것과, 그것을 지금 판에서 부르는 이름."""
    spans = {"max_plies": int(p["max_plies"]), "since": await e.since()}
    mine, best = after(e.board, e.mistake.mine), after(e.board, d.best)
    bad, good = await e.reply(mine), await e.reply(best)
    lost = None if bad is None else haul(mine, bad.line, not e.me, **spans)
    if lost is None or lost.prize is Prize.FACTOR or lost.target is None:
        return None
    still = None if good is None else haul(best, good.line, not e.me, **spans)
    if still is not None and still.prize is not Prize.FACTOR:
        return None  # 추천 수를 두어도 무언가를 잃는다
    if lost.prize is Prize.MATE:
        return lost, "메이트"
    step = chess.Move.from_uci(e.mistake.mine)
    square = step.from_square if lost.target == step.to_square else lost.target
    return (lost, piece(e.board, square)) if e.board.color_at(square) == e.me else None


@part(
    Slot.ANSWER,
    "classify_or_avoid",
    "상대의 계획도 내 목적도 없으면, 내 수와 달리 무엇을 잃지 않는지 말한다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(40, 20, 120, 10),
)
async def answer_avoid(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await answer_own(e, d, p)
    if cell is not None or d.plan is not None:
        return cell
    found = await _avoided(e, d, p)
    if found is None:
        return None
    lost, name = found
    how = sent(e.board, d.best)
    text = f"{how} 메이트를 피해요." if lost.prize is Prize.MATE else f"{how} {josa(name, '을/를')} 잃지 않게 해요."
    return Cell(text=text, line=await _best_line(e, d))


# --- 얻는 것 ------------------------------------------------------------------------


@part(
    Slot.GAIN,
    "line",
    "추천 수의 수순 끝에 내가 얻는 것을 말한다",
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
)
async def gain_line(e: Evidence, d: Draft, p: Params) -> Cell | None:
    line = (await e.reply(e.board, d.best))
    if line is None:
        return None
    got = haul(e.board, line.line, e.me, int(p["max_plies"]), min_factor=int(p["min_factor"]), since=await e.since())
    if got is None:
        return None
    if got.prize is Prize.MATERIAL and got.target is not None:
        text = f"그러면 내가 상대의 {josa(piece(e.board, got.target), '을/를')} 잡아 {josa(worth(got), '을/를')} 벌어요."
    elif got.prize is Prize.MATE:
        text = f"그러면 내가 상대의 {josa(piece(e.board, got.target), '을/를')} 메이트해요."
    else:
        goal = aim(e.board, got, "상대")
        if goal is None:
            return None
        text = f"그러면 나는 {can(goal)}."
    return Cell(text=text, line=line.line[: max(got.at, 1)])


@part(
    Slot.GAIN,
    "line_or_kept",
    "내가 얻는 것이 없으면, 상대의 계획에서 지켜 낸 것을 말한다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
)
async def gain_kept(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await gain_line(e, d, p)
    if cell is not None or d.plan is None or d.plan.prize is None or d.plan.prize.prize is Prize.FACTOR:
        return cell
    if await _works(e, d.plan, d.best, p) is not None:
        return None
    target = d.plan.prize.target
    if target is None or not e.board.piece_at(target):
        return None
    name = piece(e.board, target)
    text = f"그래서 나는 {josa(name, '을/를')} 잃지 않아요." if d.plan.prize.prize is Prize.MATERIAL else f"그래서 {josa(name, '이/가')} 안전해요."
    return Cell(text=text, line=await _best_line(e, d))


@part(
    Slot.GAIN,
    "line_kept_or_avoid",
    "얻는 것도 계획에서 지켜 낸 것도 없으면, 내 수를 뒀을 때 잃었을 것을 말한다. 메이트는 메이트라고 부른다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
)
async def gain_avoid(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await gain_kept(e, d, p)
    mated = d.plan is not None and d.plan.prize is not None and d.plan.prize.prize is Prize.MATE
    if cell is not None and not (mated and "안전" in cell.text):
        return cell
    line = await _best_line(e, d)
    if cell is not None:
        return Cell(text="그래서 나는 메이트를 당하지 않아요.", line=line)
    found = await _avoided(e, d, p)
    if found is None:
        return None
    lost, name = found
    if lost.prize is Prize.MATE:
        return Cell(text="그래서 나는 메이트를 당하지 않아요.", line=line)
    return Cell(text=f"그래서 나는 {josa(name, '을/를')} 잃지 않아요.", line=line)
