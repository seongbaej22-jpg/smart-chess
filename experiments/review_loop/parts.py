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

from app.analyzer.fact_extractor import PIECE_VALUES, fork_targets
from app.analyzer.move_advice import AdviceConfig
from app.analyzer.move_reasons import After, ContrastConfig, MoveReason, MoveReasons, ReasonForm
from app.analyzer.position_factors import side_of
from app.coach.korean import josa
from app.coach.move_why import reason_beats
from evals_cause.review.contract import Cell
from experiments.review_loop.deeds import Deed
from experiments.review_loop.evidence import Evidence, Haul, Prize, Reply, after, haul, same_prize, skip, win
from experiments.review_loop.words import acts, aim, can, done, given, hit_together, kind_name, loses, piece, role, sent, shut_in, spoils, told, worth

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
    reach: int = 0  # 얻는 것을 몇 번째 수까지 보고 찾았나
    far: bool = False
    deeds: tuple[Deed, ...] = ()  # 기물을 얻지 않는 계획이면, 그 수가 판에서 하는 일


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
    lines = [line for line in await e.root(int(p.get("extra", 0))) if line.move != e.mistake.mine]
    d.best = first = lines[0].move if lines else d.best
    for line in lines if d.plan is not None else ():
        if win(lines[0].score_cp) - win(line.score_cp) > p["similar"]:
            break
        d.best = line.move
        if await respond(e, d, p) is not None:
            return None
    d.best = first
    return None


@part(
    Slot.BEST,
    "responding_deep",
    "responding과 같되, 추천 수를 고르는 국면만 더 깊이 본다",
    extra=(4, 2, 6, 2),
    similar=(3.0, 1.0, 5.0, 0.5),
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(40, 20, 120, 10),
)
async def best_responding_deep(e: Evidence, d: Draft, p: Params) -> Cell | None:
    return await best_responding(e, d, p)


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


async def _threat(e: Evidence, p: Params, far: bool = False) -> Plan | None:
    """내가 한 수 쉬면 상대가 하는 일과 얻는 것. 쉬어도 나빠지지 않거나 얻는 것이 없으면 아이디어가 아니다."""
    found = await e.threat()
    if found is None:
        return None
    root = (await e.root())[0]
    if found.win - (100 - Reply(e.board, root.move, root.pv, root.score_cp).win) < p["min_threat"]:
        return None
    reach = int(p["max_plies"])
    prize = haul(found.board, found.line, not e.me, reach, min_factor=int(p["min_factor"]), far=far)
    return None if prize is None else Plan(found.move, _shown(found.line, prize), prize, reach, far)


def _shown(line: tuple[str, ...], got: Haul) -> tuple[str, ...]:
    """보여 줄 수순. 되잡는 수가 있으면 그것까지 보여 준다."""
    return line[: max(got.at, got.until, 1)]


def _say_plan(e: Evidence, plan: Plan) -> Cell | None:
    passed = skip(e.board)
    assert passed is not None and plan.prize is not None
    step = chess.Move.from_uci(plan.move)
    prize = plan.prize
    came = chess.Move.from_uci(e.mistake.theirs)
    fresh = "방금 옮긴 " if came.to_square == step.from_square and not e.before.is_castling(came) else ""
    if prize.prize is Prize.MATERIAL and prize.at == 1:
        names = spoils(passed, prize)
        rest = f" 이어서 {names[1]}까지 잡으려고" if len(names) == 2 else ""
        first = sent(passed, plan.move).removesuffix("잡아") + ("잡고" if rest else "잡으려고")
        return Cell(text=f"상대는 {fresh}{first}{rest} 해요.{_sacrifice(passed, plan)}", line=plan.line)
    goal = aim(passed, prize)
    if goal is None:
        return None
    if prize.fork and prize.hunter == step.from_square:
        text = f"상대는 {fresh}{sent(passed, plan.move)} 포크를 걸고, {goal} 해요."
    else:
        text = f"상대는 {fresh}{sent(passed, plan.move)} {goal} 해요."
    return Cell(text=text, line=plan.line)


def _sacrifice(board: chess.Board, plan: Plan) -> str:
    """더 비싼 기물로 잡는 계획이면, 내가 그 기물을 되잡았을 때 상대가 이어서 하는 일."""
    line, step = plan.line, chess.Move.from_uci(plan.move)
    hunter, prey = board.piece_type_at(step.from_square), board.piece_type_at(step.to_square)
    if len(line) < 3 or line[1][2:4] != line[0][2:4] or not hunter or not prey or PIECE_VALUES[hunter] <= PIECE_VALUES[prey]:
        return ""
    then = after(after(board, line[0]), line[1])
    fork = not then.is_capture(chess.Move.from_uci(line[2])) and fork_targets(after(then, line[2]), chess.parse_square(line[2][2:4]))
    return f" 내가 되잡으면 {sent(then, line[2])} 포크를 걸어요." if fork else f" 내가 되잡으면 {acts(then, line[2])}."


@part(Slot.IDEA, "pass", "내가 한 수 쉬면 상대가 하는 일을 아이디어로 본다", **_THREAT)
async def idea_pass(e: Evidence, d: Draft, p: Params) -> Cell | None:
    plan = await _threat(e, p)
    cell = None if plan is None else _say_plan(e, plan)
    d.plan = plan if cell is not None else None
    return cell


@part(
    Slot.IDEA,
    "pass_far",
    "한 수 쉬어 보되 더 멀리 보고, 수순 중간에 조용해지지 않아도 끝에서 앞서면 얻은 것으로 본다",
    **{**_THREAT, "max_plies": (11, 7, 13, 2)},
)
async def idea_far(e: Evidence, d: Draft, p: Params) -> Cell | None:
    plan = await _threat(e, p, far=True)
    cell = None if plan is None else _say_plan(e, plan)
    d.plan = plan if cell is not None else None
    return cell


async def _trap(e: Evidence, plan: Plan) -> tuple[chess.Board, str] | None:
    """계획의 첫 수가 내 기물의 갈 곳을 없애고, 내가 또 쉬면 정말 그 기물을 잡을 때, 그것을 부르는 말."""
    passed = skip(e.board)
    if passed is None or not (shut := shut_in(passed, plan.move)):
        return None
    again = skip(after(passed, plan.move))
    found = None if again is None else await e.reply(again)
    if again is None or found is None:
        return None
    for square, text in shut:
        # 방금 옮긴 기물이 바로 잡는 것은 가둔 것이 아니라 그냥 노리는 것이다
        takes = [uci for uci in found.line[:5:2] if uci[2:4] == chess.square_name(square)]
        if takes and found.move[:2] != plan.move[2:4]:
            return passed, text
    return None


@part(
    Slot.IDEA,
    "pass_told",
    "pass_far와 같되, 기물을 가두는 계획이면 그것을 말하고, 노리는 것이 없고 상대가 방금 잡았으면 잡았다고만 말한다",
    **{**_THREAT, "max_plies": (11, 7, 13, 2)},
)
async def idea_told(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await idea_far(e, d, p)
    move = chess.Move.from_uci(e.mistake.theirs)
    if cell is not None and d.plan is not None:
        shut = await _trap(e, d.plan)
        if shut is not None and cell.text.count(way := sent(shut[0], d.plan.move)) == 1:
            return Cell(text=cell.text.replace(way, f"{way} 내 {shut[1]}"), line=cell.line)
    if cell is not None or not e.before.is_capture(move) or e.board.is_check():
        return cell
    return Cell(text=f"상대는 {told(e.before, e.mistake.theirs)}.")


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
    reach = max(plan.reach, int(p.get("max_plies", 7)))
    got = haul(board, tried.line, not e.me, reach, min_factor=int(p.get("min_factor", 40)), far=plan.far)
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
    mine = done(e.board, e.mistake.mine)
    result = _result(board, d.plan.move, got, bool(p.get("named")))
    if result is None:
        return None
    did = "오히려 도왔어요" if tried.win - passed.win >= p["helped"] else "그대로 뒀어요"
    return Cell(text=f"{josa(mine, '은/는')} 그 계획을 {did}. 그래서 {result}.", line=_shown(tried.line, got))


def _result(board: chess.Board, move: str, got: Haul, named: bool = False) -> str | None:
    """상대가 move로 시작해 얻는 것을 내 쪽에서 본 말로. 첫 수에 잡히면 누구에게 잡히는지, 아니면 어떤 수부터인지 댄다."""
    if got.prize is Prize.MATE:
        return f"상대가 {given(board, move)} 메이트예요"
    if got.prize is Prize.MATERIAL:
        who = piece(board, chess.Move.from_uci(move).from_square)
        if got.at == 1 and got.target is not None and got.alone and not got.swapped:
            return f"{who}에게 {loses(board, got)}"
        both = hit_together(board, move, got) if named else None
        return f"상대가 {given(board, move)} {'' if both is None else both + ' '}{loses(board, got)}"
    goal = aim(board, got)
    return None if goal is None else f"상대가 {sent(board, move)} {can(goal)}"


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
    result = None if got is None else _result(board, found.move, got)
    if got is None or result is None:
        return None
    return Cell(text=f"{done(e.board, e.mistake.mine)} 때문에 {result}.", line=_shown(found.line, got))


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
    spans: dict[str, Any] = {"max_plies": int(p["max_plies"]), "min_factor": int(p["min_factor"]), "since": await e.since()}
    got = haul(board, found.line, not e.me, **spans)
    if got is not None and (left := await _left_behind(e, got)) is not None:
        return Cell(text=left, line=found.line[:3])
    how = None if got is None else _result(board, found.move, got, bool(p.get("named")))
    if got is not None and how is not None:
        line = _shown(found.line, got)
        if d.plan is None or d.plan.prize is None:
            return Cell(text=f"{mine} 때문에 {how}.", line=line)
        # 표적이 내가 방금 옮긴 기물이면 옮겨 간 칸에 있다
        step = chess.Move.from_uci(e.mistake.mine)
        target = step.to_square if d.plan.prize.target == step.from_square else d.plan.prize.target
        taken = target is not None and any(uci[2:4] == chess.square_name(target) for uci in line[::2])
        if got.prize is not Prize.FACTOR and (taken or got.target == target):
            return Cell(text=f"{josa(mine, '은/는')} 그 계획을 막지 못했어요. 그래서 {how}.", line=line)
        return Cell(text=f"{josa(mine, '은/는')} 그 계획은 막았지만 다른 손해가 났어요. {how}.", line=line)
    best = await e.reply(e.board, d.best)
    chance = None if best is None else haul(e.board, best.line, e.me, **spans)
    if best is None or chance is None or chance.prize is Prize.FACTOR or chance.target is None:
        return None
    if best.win - (100 - found.win) < p["missed"]:
        return None
    step = chess.Move.from_uci(e.mistake.mine)
    if step.to_square == chance.target:  # 그 기물을 잡기는 잡았는데 더 나쁘게 잡았다
        return _only_traded(e, mine, step, found.line)
    prey = piece(e.board, chance.target)
    verb = "메이트할" if chance.prize is Prize.MATE else "잡을"
    return Cell(text=f"{josa(mine, '은/는')} 상대의 {josa(prey, '을/를')} {verb} 기회를 놓쳤어요.", line=found.line[:4])


async def _left_behind(e: Evidence, got: Haul) -> str | None:
    """방금 잡힌 기물을 되잡을 차례였는데 되잡지 않아, 상대가 더 잡는 것 없이도 그만큼 앞선다는 말."""
    lost = await e.owed()
    if lost is None or got.prize is not Prize.MATERIAL or got.target is not None or e.mistake.mine[2:4] == e.mistake.theirs[2:4]:
        return None
    return f"{done(e.board, e.mistake.mine)} 때문에 방금 잡힌 {josa(kind_name(lost), '을/를')} 되찾지 못해요."


@part(
    Slot.MISTAKE,
    "replay_why",
    "replay_any에 더해, 되잡을 수 있어 보이면 왜 안 되는지와 이중 공격, 포크의 이름까지 말한다",
    margin=(5, 2, 15, 1),
    helped=(8, 3, 20, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
    missed=(8, 3, 20, 1),
)
async def mistake_why(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await mistake_any(e, d, {**p, "named": 1})
    if cell is None or not cell.line:
        return cell
    found = await _no_way_back(e, cell.line, p)
    return cell if found is None else Cell(text=f"{cell.text} {found[0]}", line=found[1])


async def _no_way_back(e: Evidence, line: tuple[str, ...], p: Params) -> tuple[str, tuple[str, ...]] | None:
    """상대가 첫 수에 잡은 기물을 내가 되잡을 수 있는데도 되잡으면 안 될 때, 되잡은 뒤에 생기는 일."""
    board = after(e.board, e.mistake.mine)
    spot = chess.parse_square(line[0][2:4])
    takes, now = [], board.copy(stack=False)
    for uci in line:
        takes.append(now.is_capture(chess.Move.from_uci(uci)))
        now.push_uci(uci)
    if not takes[0] or sum(takes) > 1:  # 기물이 더 오가면 그 말만으로도 길고, 수순도 그것을 보여 줘야 한다
        return None
    taken = after(board, line[0])
    backs = [m for m in taken.legal_moves if m.to_square == spot and m.promotion is None]
    if not backs:
        return None
    # 가장 싼 기물로 되잡는 것이 사람이 먼저 떠올리는 수다
    back = min(backs, key=lambda m: (PIECE_VALUES[taken.piece_type_at(m.from_square) or chess.KING] or 10_000, m.uci()))
    tried = await e.reply(taken, back.uci())
    if tried is None or len(tried.line) < 2:
        return None
    then = after(taken, back.uci())
    got = haul(then, tried.line[1:], not e.me, max(7, int(p["max_plies"])))
    if got is None or got.prize is Prize.FACTOR or got.target is None:
        return None
    who = josa(piece(taken, back.from_square), "으로/로")
    if got.at == 1 and got.target == spot:
        again = piece(then, chess.Move.from_uci(tried.line[1]).from_square)
        return f"{who} 되잡아도 상대가 {josa(again, '으로/로')} 다시 잡아요.", (line[0], *tried.line[:2])
    told = "메이트를 당해요" if got.prize is Prize.MATE else loses(then, got)
    return f"{who} 되잡으면 {told}.", (line[0], *tried.line[: 1 + max(got.at, got.until)])


def _only_traded(e: Evidence, mine: str, step: chess.Move, line: tuple[str, ...]) -> Cell | None:
    """내가 잡은 기물과 값이 같은 기물을 바로 되잡혔다는 말."""
    hunter, prey = e.board.piece_type_at(step.from_square), e.board.piece_type_at(step.to_square)
    if hunter is None or prey is None or line[0][2:4] != chess.square_name(step.to_square) or PIECE_VALUES[hunter] != PIECE_VALUES[prey]:
        return None
    back = josa(piece(after(e.board, e.mistake.mine), chess.Move.from_uci(line[0]).from_square), "으로/로")
    return Cell(text=f"{josa(mine, '은/는')} 맞바꾸기만 해요. 상대가 {back} 바로 되잡아요.", line=line[:1])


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
    spans: dict[str, Any] = {"max_plies": int(p["max_plies"]), "min_factor": int(p["min_factor"]), "since": await e.since()}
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
            chance = "메이트할" if d.plan.prize.prize is Prize.MATE else f"{josa(goal, '을/를')} 잡을"
            text = f"{how} 체크부터 걸어요. 상대는 {chance} 틈이 없어요.{await _follow_up(e, d)}"
        case Response.TAKE:
            text = f"{how} 공격하려던 기물을 없애요."
        case Response.DODGE:
            text = f"상대가 노리던 {josa(goal, '을/를')} 먼저 {josa(chess.square_name(chess.Move.from_uci(d.best).to_square), '으로/로')} 옮겨 피해요."
        case Response.BLOCK:
            text = f"{how} 상대가 {josa(there, '으로/로')} 오는 길을 막아요."
        case Response.GUARD:
            mate = d.plan.prize.prize is Prize.MATE
            text = f"{how} 상대가 {josa(there, '으로/로')} 와도 메이트가 되지 않게 해요." if mate else f"{how} {josa(goal, '을/를')} 지켜요."
        case Response.COUNTER:
            assert got is not None
            board = after(e.board, d.best)
            threat = piece(after(board, d.plan.move), got.target)
            prey = board.piece_type_at(chess.Move.from_uci(d.plan.move).to_square)
            ahead = got.amount - (PIECE_VALUES[prey] if prey else 0)  # 상대가 먼저 잡은 것을 빼고도 남나
            end = "잡아 더 크게 얻어요" if ahead >= 100 else "잡아 되찾아요"
            text = f"{how} 맞서요. 상대가 {given(board, d.plan.move)} 나는 {josa(threat, '을/를')} {end}."
            tried = await e.reply(board, d.plan.move)
            assert tried is not None
            return Cell(text=text, line=(d.best, *tried.line[: 1 + max(got.at, got.until)]))  # 말한 대로 잡는 것까지 보여 준다
        case Response.TRADE:
            text = f"{how} 상대의 계획은 내주고, 대신 {josa(piece(e.board, got.target), '을/를')} 잡아요." if (
                got is not None and got.prize is Prize.MATERIAL and got.target is not None) else ""  # fmt: skip
    return Cell(text=text, line=await _best_line(e, d)) if text else None


async def _follow_up(e: Evidence, d: Draft) -> str:
    """체크 다음 이야기. 상대가 체크를 피하고 나서 내가 둘 수까지 말한다."""
    line = await _best_line(e, d)
    if len(line) < 3:
        return ""
    checked = after(e.board, line[0])
    return f" 상대가 {given(checked, line[1])} {acts(after(checked, line[1]), line[2])}."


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
        step = chess.Move.from_uci(d.plan.move)
        if step.to_square == target:  # 그 기물을 바로 잡는 계획이다. 잡히기는 하니 되잡을 수 있을 때만 대비라고 말한다
            back = await _back(e, d)
            if back is None:
                return None
            best = after(e.board, d.best)
            return Cell(text=f"{how} 미리 대비해요. 상대가 {given(best, d.plan.move)} {acts(after(best, d.plan.move), back[2])}.", line=back)
        there = chess.square_name(step.to_square)
        return Cell(text=f"{how} 미리 대비해요. 상대가 {josa(there, '으로/로')} 와도 {josa(piece(e.board, target), '을/를')} 잃지 않아요.",
                    line=line)  # fmt: skip
    got = haul(e.board, line, e.me, int(p["max_plies"]), min_factor=int(p["min_factor"]), since=await e.since())
    if got is None:
        return None
    if got.prize is Prize.FACTOR:
        goal = aim(e.board, got, "상대")
        return None if goal is None else Cell(text=f"{how} {goal} 해요.", line=line)
    if got.target is None:
        return None
    if got.at == 1:  # 노리는 것이 아니라 바로 잡는다
        again = len(line) > 2 and line[1][2:4] == line[0][2:4] and after(after(e.board, line[0]), line[1]).is_capture(chess.Move.from_uci(line[2]))
        then = f" 상대가 되잡으면 {acts(after(after(e.board, line[0]), line[1]), line[2])}." if again else ""
        return Cell(text=f"{acts(e.board, d.best)}.{then}", line=line)
    return Cell(text=f"{how} 상대의 {josa(piece(e.board, got.target), '을/를')} 노려요.", line=line)


async def _back(e: Evidence, d: Draft) -> tuple[str, ...] | None:
    """추천 수 뒤에 상대가 계획대로 잡으면 내가 바로 되잡는 수순. 추천 수부터 되잡는 수까지 적는다. 되잡지 않으면 None."""
    if d.plan is None:
        return None
    tried = await e.reply(after(e.board, d.best), d.plan.move)
    if tried is None or len(tried.line) < 2 or tried.line[1][2:4] != d.plan.move[2:4]:
        return None
    return d.best, *tried.line[:2]


async def _avoided(e: Evidence, d: Draft, p: Params) -> tuple[Haul, str] | None:
    """내 수 뒤에는 잃지만 추천 수 뒤에는 잃지 않는 것과, 그것을 지금 판에서 부르는 이름."""
    spans: dict[str, Any] = {"max_plies": int(p["max_plies"]), "since": await e.since()}
    mine, best = after(e.board, e.mistake.mine), after(e.board, d.best)
    bad, good = await e.reply(mine), await e.reply(best)
    lost = None if bad is None else haul(mine, bad.line, not e.me, **spans)
    if lost is None or lost.prize is Prize.FACTOR or lost.target is None:
        return None
    still = None if good is None else haul(best, good.line, not e.me, **spans)
    step, back = chess.Move.from_uci(e.mistake.mine), chess.Move.from_uci(d.best)
    square = step.from_square if lost.target == step.to_square else lost.target
    if still is not None and still.prize is not Prize.FACTOR:
        # 추천 수를 두어도 무언가를 잃는다. 그래도 이 기물은 지키고 훨씬 적게 잃을 때만 말한다
        here = back.to_square if square == back.from_square else square
        if still.prize is Prize.MATE or here in (still.target, *still.prey) or lost.amount - still.amount < 150:
            return None
    if lost.prize is Prize.MATE:
        return lost, "메이트"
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
    how, step = sent(e.board, d.best), chess.Move.from_uci(d.best)
    here = e.mistake.mine[:2]
    if lost.prize is Prize.MATE:
        text = f"{how} 메이트를 피해요."
    elif name.startswith(here) and name.startswith(chess.square_name(step.from_square)):  # 같은 기물을 더 나은 칸으로
        wrong, right = e.mistake.mine[2:4], chess.square_name(step.to_square)
        text = f"{josa(name, '을/를')} {wrong} 대신 {josa(right, '으로/로')} 보내요. 거기서는 잡히지 않아요."
    elif name.startswith(chess.square_name(step.from_square)):
        text = f"{josa(name, '을/를')} {josa(chess.square_name(step.to_square), '으로/로')} 옮겨 잡히지 않게 피해요."
    elif name.startswith(here):  # 내가 옮기는 바람에 잃은 기물이다. 그대로 두면 잃지 않는다
        text = f"{josa(name, '은/는')} 안전한 {here}에 그대로 두고, {acts(e.board, d.best)}."
    else:
        text = f"{how} {josa(name, '을/를')} 잃지 않게 해요."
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
    owed = await e.owed()
    if owed is not None and d.best[2:4] == e.mistake.theirs[2:4] and got.prize is not Prize.MATE:
        text = f"그래서 나는 방금 잡힌 {josa(kind_name(owed), '을/를')} 되찾아요."
    elif got.prize is Prize.MATERIAL and got.target is not None and got.at == 1:
        text = f"그래서 나는 {josa(piece(e.board, got.target), '을/를')} 얻어요."
    elif got.prize is Prize.MATERIAL and got.target is not None:
        text = f"그러면 내가 상대의 {josa(piece(e.board, got.target), '을/를')} 잡아요."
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
    if d.plan.prize.prize is Prize.MATE:
        return Cell(text=f"그래서 {josa(piece(e.board, target), '이/가')} 안전해요.", line=await _best_line(e, d))
    return await _kept(e, d, target)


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


@part(
    Slot.GAIN,
    "kept_with_role",
    "지켜 낸 것부터 말하고, 그 기물이 거기서 하는 일을 덧붙인다. 지킨 것이 없을 때만 얻는 것을 말한다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
)
async def gain_role(e: Evidence, d: Draft, p: Params) -> Cell | None:
    line = await _best_line(e, d)
    prize = None if d.plan is None else d.plan.prize
    square: chess.Square | None = None
    if d.plan is not None and prize is not None and prize.prize is not Prize.FACTOR:
        if await _works(e, d.plan, d.best, p) is None:
            if prize.prize is Prize.MATE:
                return Cell(text="그래서 나는 메이트를 당하지 않아요.", line=line)
            square = prize.target
    elif (found := await _avoided(e, d, p)) is not None:
        lost, _ = found
        if lost.prize is Prize.MATE:
            return Cell(text="그래서 나는 메이트를 당하지 않아요.", line=line)
        step = chess.Move.from_uci(e.mistake.mine)
        square = step.from_square if lost.target == step.to_square else lost.target
    if square is None or e.board.color_at(square) != e.me:
        return await gain_line(e, d, p)
    return await _kept(e, d, square, with_role=True)


@part(
    Slot.GAIN,
    "kept_both",
    "kept_with_role과 같되, 내 수도 계획을 막았으면 추천 수만 지켜 내는 다른 기물까지 말한다",
    margin=(5, 2, 15, 1),
    max_plies=(7, 3, 11, 2),
    min_factor=(60, 20, 120, 10),
)
async def gain_both(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await gain_role(e, d, p)
    prize = None if d.plan is None else d.plan.prize
    if cell is None or d.plan is None or prize is None or prize.prize is not Prize.MATERIAL or prize.target is None:
        return cell
    if await _works(e, d.plan, d.best, p) is not None or await _works(e, d.plan, e.mistake.mine, p) is not None:
        return cell
    found = await _avoided(e, d, p)
    if found is None or found[0].prize is Prize.MATE or e.board.color_at(prize.target) != e.me:
        return cell
    lost, name = found
    kept = piece(e.board, prize.target)
    if name == kept or lost.hunter is None:
        return cell
    text = f"그래서 나는 {kept}도 {name}도 잃지 않아요."
    best, square = after(e.board, d.best), chess.parse_square(name[:2])
    hunt = chess.Move(lost.hunter, square)
    tried = await e.reply(best, hunt.uci()) if best.color_at(square) == e.me else None
    if tried is None or len(tried.line) < 2 or tried.line[1][2:4] != name[:2]:
        return Cell(text=text, line=cell.line)
    back = piece(after(best, hunt.uci()), chess.Move.from_uci(tried.line[1]).from_square)
    return Cell(text=f"{text} 상대가 {josa(name, '을/를')} 잡으면 {josa(back, '으로/로')} 되잡아요.", line=(d.best, *tried.line[:2]))


async def _kept(e: Evidence, d: Draft, square: chess.Square, with_role: bool = False) -> Cell:
    """내 기물을 지켰다는 말. 상대가 그래도 잡을 수 있으면 그다음에 어떻게 되는지까지 말한다."""
    step, name = chess.Move.from_uci(d.best), piece(e.board, square)
    if d.plan is not None and chess.Move.from_uci(d.plan.move).to_square == square and step.from_square != square:
        taken = await _if_taken(e, d, square)
        if taken is not None:
            return Cell(text=f"그래서 나는 {josa(name, '을/를')} 그냥 잃지 않아요. 상대가 잡으면 {taken[0]}.", line=taken[1])
    text, line = f"그래서 나는 {josa(name, '을/를')} 잃지 않아요.", await _best_line(e, d)
    moved = step.from_square == square
    job = role(after(e.board, d.best), step.to_square if moved else square, moved) if with_role else None
    return Cell(text=text if job is None else f"{text} {job}.", line=line)


async def _if_taken(e: Evidence, d: Draft, square: chess.Square) -> tuple[str, tuple[str, ...]] | None:
    """추천 수를 뒀는데도 상대가 계획대로 잡으면 내가 하는 일과, 그것을 보여 주는 수순."""
    assert d.plan is not None
    best = after(e.board, d.best)
    tried = await e.reply(best, d.plan.move)
    if tried is None:
        return None
    start = after(best, d.plan.move)
    if (back := await _back(e, d)) is not None:
        hunter, prey = best.piece_type_at(chess.parse_square(d.plan.move[:2])), best.piece_type_at(square)
        assert hunter is not None and prey is not None
        if PIECE_VALUES[hunter] > PIECE_VALUES[prey]:
            return f"{josa(kind_name(hunter), '을/를')} 내주게 돼요", back
        return f"{josa(piece(start, chess.Move.from_uci(back[2]).from_square), '으로/로')} 되잡아요", back
    mine = haul(start, tried.line[1:], e.me, 7)
    if mine is None or mine.prize is Prize.FACTOR or mine.target is None:
        return None
    verb = "메이트해요" if mine.prize is Prize.MATE else "잡아요"
    return f"나도 {josa(piece(start, mine.target), '을/를')} {verb}", (d.best, *tried.line[: 1 + max(1, mine.at, mine.until)])
