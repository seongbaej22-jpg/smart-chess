"""자리의 아이디어를 말하는 부품. 기물을 바로 얻지 않아도, 상대의 수 하나 때문에 나빠지는 판을 설명한다.

상대의 아이디어로 부르려면 셋이 맞아야 한다. 내 수 뒤에 그 수만 못 두게 하면 손해가 많이 사라지고, 내가 한 수 쉬어도
그 수가 아프고, 그 수가 판에서 하는 일(deeds)을 하나라도 댈 수 있어야 한다. 아니면 앞선 부품의 답을 그대로 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import best_exchange
from app.coach.korean import josa
from evals_cause.review.contract import Cell
from experiments.review_loop.deeds import Deed, Does, deeds as all_deeds
from experiments.review_loop.evidence import Evidence, Prize, after, skip, win
from experiments.review_loop.parts import (
    Draft, Params, Plan, Slot, _best_line, _works, answer_avoid, gain_both, mistake_why, part, PARTS,
)  # fmt: skip
from experiments.review_loop.words import acts, done, piece, role, sent

_KEY = {
    "share": (0.5, 0.2, 0.9, 0.05),  # 그 수만 못 두게 하면 손해의 이만큼이 사라져야 그 수가 까닭이다
    "hurts": (4.0, 0.0, 12.0, 1.0),  # 내가 한 수 쉬었을 때도 이길 가망이 이만큼(%p)은 떨어져야 상대의 계획이다
}


def deeds(board: chess.Board, move: str, whose: str = "내", wanted: tuple[str, ...] = (), line: tuple[str, ...] = ()) -> list[Deed]:
    """맞바꾼다는 말만으로는 그래서 왜 좋은지가 남는다. 그것 말고 할 말이 있을 때만 말한다."""
    return [x for x in all_deeds(board, move, whose, wanted, line if whose == "내" else ()) if x.does is not Does.TRADE]


@dataclass(frozen=True)
class Key:
    """내 수 뒤의 손해가 몰려 있는 상대의 수."""

    move: str
    line: tuple[str, ...]  # 내 수 뒤의 수순
    does: tuple[Deed, ...]
    planned: bool  # 내가 쉬어도 아픈가


async def key_move(e: Evidence, p: Params) -> Key | None:
    board = after(e.board, e.mistake.mine)
    hit = await e.reply(board)
    if hit is None:
        return None
    other = await e.reply_without(board, hit.move)
    lines = await e.root()
    best = max(win(line.score_cp) for line in lines)
    lost = best - (100 - hit.win)
    if other is not None and (lost <= 0 or (hit.win - other.win) / lost < p["share"]):
        return None
    wanted = tuple(line.move for line in lines if line.move != e.mistake.mine)[:3]
    does = tuple(deeds(board, hit.move, wanted=wanted, line=hit.line))
    if not does:
        return None
    passed = skip(e.board)
    idle = None if passed is None else await e.reply(passed, hit.move)
    planned = idle is not None and best - (100 - idle.win) >= p["hurts"]
    return Key(hit.move, hit.line, does, planned)


def _wanted(e: Evidence, lines: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(m for m in lines if m != e.mistake.mine)[:3]


@part(
    Slot.IDEA,
    "told_or_place",
    "기물을 노리는 계획이 없으면, 내 수 뒤의 손해가 몰린 상대의 수 하나가 판에서 하는 일을 아이디어로 말한다",
    **{**{k: (v, *PARTS[Slot.IDEA]["pass_told"].space[k]) for k, v in PARTS[Slot.IDEA]["pass_told"].start.items()}, **_KEY},
)
async def idea_place(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await PARTS[Slot.IDEA]["pass_told"].work(e, d, p)
    if d.plan is not None:
        return cell
    return await _place(e, d, p) or cell


@part(
    Slot.IDEA,
    "place_if_stopped",
    "told_or_place와 같되, 기물을 노리는 계획을 내 수가 이미 막았으면 손해가 몰린 수를 먼저 본다",
    **{**{k: (v, *PARTS[Slot.IDEA]["pass_told"].space[k]) for k, v in PARTS[Slot.IDEA]["pass_told"].start.items()}, **_KEY},
)
async def idea_stopped(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await PARTS[Slot.IDEA]["pass_told"].work(e, d, p)
    if d.plan is not None and d.plan.prize is not None:
        still = await _works(e, d.plan, e.mistake.mine, {"margin": 5, "max_plies": p["max_plies"], "min_factor": p["min_factor"]})
        if still is not None:
            return cell
    old = d.plan
    found = await _place(e, d, p)
    if found is None:
        d.plan = old
    return found or cell


@part(
    Slot.IDEA,
    "taken_or_place",
    "place_if_stopped와 같되, 먼 수순 끝에 나오는 판의 모양은 아이디어로 부르지 않는다",
    **{**{k: (v, *PARTS[Slot.IDEA]["pass_told"].space[k]) for k, v in PARTS[Slot.IDEA]["pass_told"].start.items()}, **_KEY},
)
async def idea_taken(e: Evidence, d: Draft, p: Params) -> Cell | None:
    cell = await idea_stopped(e, d, p)
    if d.plan is not None and d.plan.prize is not None and d.plan.prize.prize is Prize.FACTOR:
        d.plan = None
        return await _place(e, d, p)
    return cell


async def _place(e: Evidence, d: Draft, p: Params) -> Cell | None:
    key = await key_move(e, p)
    passed = skip(e.board)
    if key is None or not key.planned or passed is None:
        return None
    wanted = _wanted(e, tuple(line.move for line in await e.root()))
    idle = await e.reply(passed, key.move)
    assert idle is not None
    does = tuple(x for x in deeds(passed, key.move, wanted=wanted, line=idle.line) if not x.faint and any(x.same(y) for y in key.does))
    if not does:
        return None
    d.plan = Plan(key.move, idle.line[:3], deeds=does)
    return Cell(text=f"상대는 {sent(passed, key.move)} {does[0].goal} 해요.", line=idle.line[:1])


@part(
    Slot.MISTAKE,
    "why_or_place",
    "잃는 기물이 없으면, 내 수 뒤에 상대의 수 하나가 판에서 무엇을 하는지 말한다",
    **{**{k: (v, *PARTS[Slot.MISTAKE]["replay_why"].space[k]) for k, v in PARTS[Slot.MISTAKE]["replay_why"].start.items()}, "share": _KEY["share"]},
)
async def mistake_place(e: Evidence, d: Draft, p: Params) -> Cell | None:
    planned = d.plan is not None and bool(d.plan.deeds)
    cell = None if planned else await mistake_why(e, d, p)
    if cell is not None:
        return cell
    key = await key_move(e, {**p, "hurts": 0.0})
    if key is None:
        return await mistake_why(e, d, p)
    board, mine = after(e.board, e.mistake.mine), done(e.board, e.mistake.mine)
    told, moved = key.does[0], chess.parse_square(e.mistake.mine[2:4])
    helped = planned and d.plan is not None and moved in told.squares and not any(told.same(x) for x in d.plan.deeds)
    if planned and not helped and d.plan is not None:  # 아이디어에서 한 말을 이어서 한다
        told = next((x for x in key.does if x.same(d.plan.deeds[0])), told)
    lead = "내가 " if told.does is Does.LURE else "그러면 "
    what = f"상대가 {acts(board, key.move)}. {lead}{told.hurt}."
    spot = chess.Move.from_uci(key.move).to_square
    if d.plan is not None and d.plan.prize is not None and d.plan.move == key.move and spot == d.plan.prize.target and best_exchange(after(e.board, e.mistake.mine), spot) > 0:
        lost = piece(board, spot)  # 상대가 노리던 그 기물을 그대로 잡는다
        return Cell(text=f"{josa(mine, '은/는')} 그 계획을 막지 못했어요. 상대가 {josa(lost, '을/를')} 잡아요.", line=key.line[:3])
    if helped:
        return Cell(text=f"{josa(mine, '은/는')} 그 계획을 막지 않고 오히려 도와줬어요. {what}", line=key.line[:3])
    if d.plan is not None and (planned or d.plan.move == key.move):
        return Cell(text=f"{josa(mine, '은/는')} 그 계획을 막지 못했어요. {what}", line=key.line[:3])
    return Cell(text=f"{josa(mine, '은/는')} 약점을 남겨요. {what}", line=key.line[:3])


async def _handled(e: Evidence, d: Draft, p: Params, move: str, hurt: tuple[Deed, ...]) -> tuple[str, tuple[str, ...]] | None:
    """추천 수 뒤에는 상대의 그 수가 왜 아프지 않은지."""
    best, step = after(e.board, d.best), chess.Move.from_uci(move)
    mine = chess.Move.from_uci(d.best)
    how, there = sent(e.board, d.best), chess.square_name(step.to_square)
    line = await _best_line(e, d)
    main = hurt[0]
    if mine.to_square == step.from_square:
        return f"{how} 그 일을 할 기물부터 없애요.", line
    if mine.from_square in main.squares:
        name, to = piece(e.board, mine.from_square), chess.square_name(mine.to_square)
        if main.does in (Does.STOP, Does.BLOCKADE) and best.is_check():
            return f"막히기 전에 {josa(name, '을/를')} 먼저 {josa(to, '으로/로')} 보내며 체크를 걸어요.", line
        if main.does in (Does.STOP, Does.BLOCKADE):
            return f"막히기 전에 먼저 {acts(e.board, d.best)}.", line
        if e.board.is_capture(mine):
            return f"상대가 노리던 {josa(name, '으로/로')} 먼저 {josa(piece(e.board, mine.to_square), '을/를')} 잡으며 피해요.", line
        return f"상대가 노리던 {josa(name, '을/를')} 먼저 {josa(to, '으로/로')} 옮겨 피해요.", line
    if step not in best.legal_moves:
        if best.is_check():
            return f"{how} 체크부터 걸어요. 상대는 계획을 이어 갈 틈이 없어요.", line
        return f"{how} 상대가 {josa(there, '으로/로')} 오는 길을 막아요.", line
    tried = await e.reply(best, move)
    then = after(best, move)
    if tried is None:
        return None
    top, idle = max(win(x.score_cp) for x in await e.root()), None if (passed := skip(e.board)) is None else await e.reply(passed, move)
    hurts = 0.0 if idle is None else top - (100 - idle.win)
    if top - (100 - tried.win) > max(p["margin"], hurts / 2):  # 추천 수 뒤에도 거의 그대로 아프다
        return None
    if len(tried.line) > 1 and tried.line[1][2:4] == there:
        return f"{how} 미리 막아요. 상대가 {josa(there, '으로/로')} 오면 {acts(then, tried.line[1])}.", (d.best, *tried.line[:2])
    left = deeds(best, move)
    if not any(main.same(x) for x in left):
        return f"{how} 미리 막아요. 상대가 {josa(there, '으로/로')} 와도 {main.spared}.", (d.best, *tried.line[:2])
    for back in sorted((m for m in then.legal_moves if m.to_square == step.to_square), key=lambda m: m.uci()):
        taken = await e.reply(then, back.uci())  # 엔진의 첫째 수가 아니어도, 잡아서 괜찮으면 그것이 막는 까닭이다
        if taken is not None and taken.win >= 100 - tried.win - p["margin"]:
            return f"{how} 미리 막아요. 상대가 {josa(there, '으로/로')} 오면 {acts(then, back.uci())}.", (d.best, move, back.uci())
    if len(tried.line) > 1 and chess.Move.from_uci(tried.line[1]).from_square in main.squares:
        return f"{how} 미리 대비해요. 상대가 {josa(there, '으로/로')} 오면 {acts(then, tried.line[1])}.", (d.best, *tried.line[:2])
    return None


@part(
    Slot.ANSWER,
    "avoid_or_place",
    "자리를 노리는 계획이면 추천 수 뒤에 그 수를 다시 두어 보고 왜 아프지 않은지 말한다. 그렇지 않으면 추천 수가 하는 일을 말한다",
    **{**{k: (v, *PARTS[Slot.ANSWER]["classify_or_avoid"].space[k]) for k, v in PARTS[Slot.ANSWER]["classify_or_avoid"].start.items()}, "share": _KEY["share"]},
)
async def answer_place(e: Evidence, d: Draft, p: Params) -> Cell | None:
    planned = d.plan is not None and bool(d.plan.deeds)
    cell = None if planned else await answer_avoid(e, d, p)
    if cell is not None:
        return cell
    own = deeds(e.board, d.best, whose="상대의")
    if planned:
        assert d.plan is not None
        found = await _handled(e, d, p, d.plan.move, d.plan.deeds)
        if found is not None:
            return Cell(text=found[0], line=found[1])
    elif d.plan is not None:
        return None
    if own:
        lead = "맞서서 " if planned else ""
        return Cell(text=f"{sent(e.board, d.best)} {lead}{own[0].goal} 해요.", line=await _best_line(e, d))
    return None


@part(
    Slot.GAIN,
    "both_or_place",
    "지킨 기물도 얻는 기물도 없으면, 상대의 그 수에서 피한 일과 추천 수가 하는 일을 말한다",
    **{**{k: (v, *PARTS[Slot.GAIN]["kept_both"].space[k]) for k, v in PARTS[Slot.GAIN]["kept_both"].start.items()}, "share": _KEY["share"]},
)
async def gain_place(e: Evidence, d: Draft, p: Params) -> Cell | None:
    planned = d.plan is not None and bool(d.plan.deeds)
    cell = None if planned else await gain_both(e, d, p)
    if cell is not None:
        return cell
    hurt: tuple[Deed, ...] = ()
    move = None
    if planned:
        assert d.plan is not None
        move, hurt = d.plan.move, d.plan.deeds
    elif (key := await key_move(e, {**p, "hurts": 0.0})) is not None:
        move, hurt = key.move, key.does
    line, step = await _best_line(e, d), chess.Move.from_uci(d.best)
    best = after(e.board, d.best)
    left = deeds(best, move) if move is not None and chess.Move.from_uci(move) in best.legal_moves else []
    gone = [x for x in hurt[:1] if not any(x.same(y) for y in left)]
    if gone and gone[0].does in (Does.GUARD, Does.STOP) and step.from_square in gone[0].squares:  # 그 기물은 자리를 떠났다
        gone = []
    if planned and hurt and not gone and hurt[0].does in (Does.CHASE, Does.PIN) and step.from_square not in hurt[0].squares:
        found = await _handled(e, d, p, move or "", hurt)
        gone = [hurt[0]] if found is not None and len(found[1]) > 2 and found[1][2][2:4] == (move or "")[2:4] else []  # 쫓으러 온 기물을 잡는다
    stays = gone and gone[0].does in (Does.CHASE, Does.PIN) and step.from_square not in gone[0].squares
    if stays and (said := role(e.board, gone[0].squares[-1])) is not None:
        return Cell(text=f"그래서 {josa(f'내 {piece(e.board, gone[0].squares[-1])}', '이/가')} 그대로 남아요. {said}.", line=line)
    own = deeds(e.board, d.best, whose="상대의", line=line)
    strong = [x for x in own if x.does not in (Does.TRADE, Does.LURE)]
    if strong and not (gone and gone[0].does in (Does.FORK, Does.RUN, Does.BLOCKADE)):
        return Cell(text=f"그래서 {strong[0].hurt}.", line=line)
    if gone:
        return Cell(text=f"그래서 {gone[0].spared}.", line=line)
    if own:
        return Cell(text=f"그래서 {own[0].hurt}.", line=line)
    job = role(best, step.to_square, moved=True) if planned else None
    return Cell(text=f"{job}.", line=line) if job is not None else None
