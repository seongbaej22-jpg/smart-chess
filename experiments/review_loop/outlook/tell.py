"""잰 것과 판의 사실을 이어 사람의 말로 옮긴다.

차례는 까닭(바꾸면 우세가 사라지는 조건과 왜 그런지), 판의 사실, 앞으로 할 일이다. 까닭을 대지 못하면 말하지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import chess

from app.coach.korean import josa
from evals_cause.outlook.contract import Outlook
from experiments.review_loop.deeds import Does, deeds
from experiments.review_loop.outlook.measure import Change, Scene, Test, settled
from experiments.review_loop.outlook.see import (
    About,
    Fact,
    cramped,
    facts,
    names,
    side_name,
)
from experiments.review_loop.words import acts, done, piece, role, sent

Params = Mapping[str, float]

# 사람의 대국에서 고른 다른 판 39개에서, 조건마다 흔히 사라지는 우세의 몫(중앙값). 연습 문항으로 정하지 않았다
USUAL = {
    Change.MOVE: 0.66, Change.QUEENS: 0.52, Change.ROOKS: 0.70, Change.HEAVY: 0.85, Change.MINORS: 0.84,
    Change.PAWN: 0.35, Change.MINE: 0.58, Change.THEIRS: 0.76,
}  # fmt: skip


@dataclass(frozen=True)
class Reason:
    test: Test
    score: float


_MAJOR = {Change.QUEENS, Change.ROOKS, Change.HEAVY}


def reasons(scene: Scene, p: Params) -> list[Reason]:
    """이 판의 까닭. 많이 사라질수록, 다른 판보다 유난할수록 앞에 온다. 뚜렷한 것이 없으면 가장 큰 것 하나만 댄다."""
    every = []
    tempo = max((t.share for t in scene.tests if t.change is Change.MOVE), default=0.0)
    for test in scene.tests:
        if test.change not in _KINDS and test.share > p["tactic"]:
            continue  # 기물 하나나 한 수로 이만큼 달라지면 구도가 아니라 당장의 위협이다
        if test.change is Change.THEIRS and test.share <= tempo:
            continue  # 상대 기물을 옮겨 주는 것은 한 수를 거저 주는 것이기도 하다
        if test.change is Change.HEAVY and any(t.change in _MAJOR and t.share < p["single"] for t in scene.tests):
            continue  # 한쪽은 바꿔도 괜찮으니 둘 다 지키라고 하면 틀린 조언이다
        over = test.share - USUAL[test.change]
        both = p["both"] if test.change is Change.HEAVY else p["spot"] if test.square is not None else 0.0  # 퀸이나 룩 한쪽으로 말할 수 있으면 그쪽이 분명하다
        every.append((over, Reason(test, min(test.share, 1.2) + p["rare"] * min(over, 1.0) - both)))
    every.sort(key=lambda r: -r[1].score)
    found = [r for over, r in every if r.test.share >= p["share"] and over >= p["over"]] or [r for _, r in every[:1] if r.test.share >= p["least"]]
    kept: list[Reason] = []
    for one in found:
        if one.test.change in _MAJOR and any(k.test.change in _MAJOR for k in kept):
            continue
        if {one.test.change, *(k.test.change for k in kept)} >= {Change.HEAVY, Change.MINORS}:
            continue  # 아무것도 바꾸지 말라는 말은 까닭을 고르지 않은 것이다
        if one.test.square is not None and any(k.test.change is one.test.change for k in kept):
            continue
        if kept and one.score < kept[0].score - p["near"]:
            break
        kept.append(one)
    return kept[: int(p["reasons"])]


def _falls(share: float, good: str) -> str:
    if share >= 1.3:
        return f"{good}의 우세가 사라지고 오히려 나빠져요"
    if share >= 0.8:
        return f"{good}의 우세가 거의 사라져요"
    return f"{good}의 우세가 크게 줄어요"


def _whose(side: str) -> str:
    return f"{side}의"


def _does(board: chess.Board, move: str, line: tuple[str, ...]) -> str | None:
    """그 수가 하려는 일: '백의 f4 룩을 쫓으려고'."""
    found = [d for d in deeds(board, move, _whose(side_name(not board.turn)), line=line) if d.does not in (Does.TRADE, Does.LURE, Does.BREAK)]
    return found[0].goal if found else None


def _backing(scene: Scene, seen: list[Fact], about: tuple[About, ...], squares: set[chess.Square] | None = None) -> Fact | None:
    for kind in about:
        for fact in seen:
            if fact.about is kind and (squares is None or squares & fact.squares):
                return fact
    return None


_KINDS = {
    Change.QUEENS: ("퀸", {chess.QUEEN}),
    Change.ROOKS: ("룩", {chess.ROOK}),
    Change.HEAVY: ("퀸과 룩", {chess.QUEEN, chess.ROOK}),
    Change.MINORS: ("나이트와 비숍", {chess.KNIGHT, chess.BISHOP}),
}


def _trade(scene: Scene, test: Test, seen: list[Fact], before: list[str]) -> tuple[list[str], Fact | None]:
    """같은 기물을 모두 바꾸면 안 되는 까닭. 사실을 먼저 대고, 그래서 무엇을 피할지로 잇는다."""
    board, good, bad = scene.board, side_name(scene.good), side_name(not scene.good)
    (what, kinds), falls = _KINDS[test.change], _falls(test.share, good)
    mine = {s for s in chess.SquareSet(board.occupied_co[scene.good]) if board.piece_type_at(s) in kinds}
    keep = f"{good}은 {josa(what, '을/를')} 바꾸지 않는 편이 좋아요"
    gone = falls.removesuffix("요") + "서" if not falls.endswith("나빠져요") else falls.removesuffix("져요") + "지니까"
    fact = _backing(scene, seen, (About.KING, About.TIED, About.FILE, About.POST, About.WEAK), mine)
    if fact is not None:
        who = piece(board, min(mine & fact.squares))
        why = f"{josa(names([fact.prey]), '을/를')} 노리는 기물이 {who}이라서" if fact.prey is not None else f"{josa(who, '이/가')} 이 일을 하고 있어서"
        return [fact.text, f"{why} {keep}", f"모두 바꾸면 {falls}"], fact
    if test.freed is not None:
        then = chess.Board(test.freed[0])
        goal = _does(then, test.freed[1][0], test.freed[1]) or _aim(then, test.freed[1])
        step = f"{sent(then, test.freed[1][0])} {goal.removesuffix('고')}는 수를 둘" if goal else done(then, test.freed[1][0]).removesuffix("옮긴 수") + "보낼"
        if goal or (not cramped(board, scene.good) and "캐슬링" not in step):
            return [
                f"{josa(what, '이/가')} 모두 없어지면 {bad}이 {step} 수 있어서, {keep}",
                f"지금은 그 수를 두면 {bad}이 손해를 봐요",
                f"{josa(what, '을/를')} 모두 바꾸면 {falls}",
            ], None
    fact = _backing(scene, seen, (About.ROOM,)) if cramped(board, scene.good) else None
    if fact is not None:
        if any("자리가 모자라서" in s for s in before):
            return [f"{what}도 모두 바꾸면 {falls}"], None
        return [fact.text, f"{bad}은 기물이 움직일 자리가 모자라서 {josa(what, '을/를')} 바꿀수록 편하고, 모두 바꾸면 {gone}, {keep}"], fact
    if any("모두 바꾸면" in s for s in before):
        return [f"{what}도 모두 바꾸면 {falls}"], None
    return [f"{josa(what, '을/를')} 모두 바꾸면 {gone}, {keep}"], None


def _cause(scene: Scene, test: Test, seen: list[Fact], before: list[str]) -> tuple[list[str], Fact | None]:
    """까닭을 말하는 문장들과, 그것을 뒷받침하는 사실."""
    board, good, bad = scene.board, side_name(scene.good), side_name(not scene.good)
    falls = _falls(test.share, good)
    if test.change is Change.MOVE:
        idle = settled(board, scene.good, scene.lines[0].pv)
        text = f"지금은 {good}이 서둘러야 해요. {bad}에게 한 수의 여유를 주면 "
        if idle is None or not test.line:
            return [text + falls], None
        goal = _does(idle, test.line[0], test.line) or _aim(idle, test.line)
        do = f"{sent(idle, test.line[0])} {goal} 해요" if goal else acts(idle, test.line[0])
        return [f"{text}{do}", f"그러면 {falls}"], None
    if test.change in _KINDS:
        return _trade(scene, test, seen, before)
    assert test.square is not None and test.to is not None
    name, to = piece(board, test.square), chess.square_name(test.to)
    if test.change is Change.THEIRS:
        then = board.copy(stack=False)
        then.set_piece_at(test.to, then.remove_piece_at(test.square))
        said = [f"{bad}의 {josa(name, '이/가')} 나쁜 자리에 있어요. {to}에 있었다면 {falls}"]
        if job := _job(then, test.to):
            said.append(f"{to}에서는 {job} 수 있는데, 지금 자리에서는 그 일을 못 해요")
        return said, _backing(scene, seen, (About.ROOM, About.TIED), {test.square})
    fact = _backing(scene, seen, tuple(About), {test.square})
    if test.change is Change.PAWN:
        return [f"{good}의 {josa(name, '이/가')} 여기까지 나와 있는 것이 커요. {to}에 머물러 있었다면 {falls}"], fact
    return [f"{good}의 {josa(name, '이/가')} 이 자리에 있는 것이 커요. {josa(to, '으로/로')} 물러나면 {falls}"], fact


_JOBS = (("겨누고 있어요", "겨눌"), ("지키고 있어요", "지킬"), ("막아 주고 있어요", "막아 줄"), ("잡고 있어요", "차지할"))


def _job(board: chess.Board, square: chess.Square) -> str | None:
    """그 칸의 기물이 하는 일을 '중앙의 d4를 지킬' 꼴로."""
    job = role(board, square)
    if job is None:
        return None
    what = job.split(" ", 2)[2].replace("혼자 ", "")
    if what.endswith("겨누고 있어요"):
        what = f"{side_name(board.color_at(square) != chess.WHITE)}의 {what}"
    if "파일을 잡고" in what:
        file, side = chess.BB_FILES[chess.square_file(square)], board.color_at(square)
        ahead = [s for s in board.attacks(square) & chess.SquareSet(file) if (s > square) == bool(side)]
        far = max(ahead, key=lambda s: abs(s - square), default=None)
        return None if far is None else f"{josa(chess.square_name(far), '을/를')} 겨눌"
    return next((what.removesuffix(a) + b for a, b in _JOBS if what.endswith(a)), None)


_TO = (("겨눌", "겨누려고"), ("지킬", "지키려고"), ("막아 줄", "막으려고"), ("차지할", "차지하려고"))


def _aim(board: chess.Board, line: tuple[str, ...]) -> str | None:
    """deeds가 이름 붙이지 못한 조용한 수가 하려는 일. 폰은 막는 칸, 기물은 새 칸에서 하는 일."""
    step = chess.Move.from_uci(line[0])
    side, kind = board.turn, board.piece_type_at(step.from_square)
    if board.is_capture(step):
        return None
    then = board.copy(stack=False)
    then.push(step)
    if kind == chess.PAWN:
        for spot in then.attacks(step.to_square):
            if then.piece_at(spot) is not None or board.attackers(side, spot) & board.pawns:
                continue
            who = [s for s in then.attackers(not side, spot) if then.piece_type_at(s) in (chess.KNIGHT, chess.BISHOP)]
            if who:
                return f"{side_name(not side)}의 {josa(piece(then, who[0]), '이/가')} {josa(chess.square_name(spot), '으로/로')} 못 오게 하려고"
        return None
    if kind == chess.KING or board.is_castling(step):
        return None
    job = _job(then, step.to_square)
    return None if job is None else next(job.removesuffix(a) + b for a, b in _TO if job.endswith(a))


def _route(board: chess.Board, line: tuple[str, ...]) -> str | None:
    """같은 기물이 이어서 가는 칸: 'f3 나이트를 h4를 거쳐 f5로 보내'."""
    first = chess.Move.from_uci(line[0])
    if board.piece_type_at(first.from_square) in (chess.KING, chess.PAWN) or board.is_capture(first) or len(line) < 3:
        return None
    then = board.copy(stack=False)
    then.push(first)
    then.push_uci(line[1])
    second = chess.Move.from_uci(line[2])
    if second.from_square != first.to_square or second.to_square == first.from_square or then.is_capture(second):
        return None
    via, to = chess.square_name(first.to_square), chess.square_name(second.to_square)
    return f"{josa(piece(board, first.from_square), '을/를')} {josa(via, '을/를')} 거쳐 {josa(to, '으로/로')} 보내"


def _plan(scene: Scene, p: Params) -> tuple[str, tuple[str, ...]] | None:
    """좋은 수순에서 나은 쪽이 두는 수들. 하려는 일이 있는 수를 먼저 고른다."""
    good, board, line = (side_name(scene.good), scene.board.copy(stack=False), scene.lines[0].pv)
    told: list[tuple[bool, str, int]] = []
    for n, uci in enumerate(line[: int(p["ahead"])]):
        if board.turn == scene.good and not (told and told[-1][2] > n):
            route = _route(board, line[n:])
            goal = None if route else _does(board, uci, line[n:]) or _aim(board, line[n:])
            if route:
                then = board.copy(stack=False)
                for move in line[n : n + 2]:
                    then.push_uci(move)
                aim = _does(then, line[n + 2], line[n + 2 :]) or _aim(then, line[n + 2 :])
                told.append((True, f"{route} {aim} 해요" if aim else f"{route}요", n + 3))
            else:
                told.append((goal is not None, f"{sent(board, uci)} {goal} 해요" if goal else acts(board, uci), n + 1))
        board.push_uci(uci)
    if not told:
        return None
    best = [t for t in told if t[0]][: int(p["plans"])] or told[:1]
    text = f"앞으로 {good}은 {best[0][1]}"
    if len(best) > 1:
        text += f". 이어서 {best[1][1]}"
    return text, line[: best[-1][2]]


def tell(scene: Scene, p: Params) -> Outlook:
    seen = facts(scene.board, scene.good)
    found = reasons(scene, p)
    if not found and not seen:
        return Outlook()  # 까닭도 사실도 없으면 지어내지 않는다
    said: list[str] = []
    told: list[Fact] = []
    for one in found:
        sentences, fact = _cause(scene, one.test, [f for f in seen if f not in told], said)
        said += sentences
        if fact is not None:
            if fact.text not in sentences:
                said.append(fact.text)
            told.append(fact)
    for shared in (1, 2):  # 같은 칸을 두고 한 말을 되풀이하지 않는 사실부터
        for fact in seen:
            if len(told) >= int(p["facts"]) or fact.weight < p["worth"]:
                break
            if fact not in told and not any(len(fact.squares & t.squares) > shared or (fact.who is not None and fact.who == t.who) for t in told):
                said.append(fact.text)
                told.append(fact)
    plan = _plan(scene, p)
    if plan is not None:
        said.append(plan[0])
    return Outlook(text=". ".join(said) + ".", line=plan[1] if plan else ())
