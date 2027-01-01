"""자리의 아이디어를 채점하는 grade_quiet.py를 일부러 틀린 답으로 시험한다. 방법은 probe.py와 같다.

    python -m evals_cause.review.probe_quiet
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence

import chess

from evals_cause.probe import josa
from evals_cause.review.contract import Cell, Review
from evals_cause.review.facts import passed
from evals_cause.review.grade import BLIND_CAP
from evals_cause.review.grade_quiet import grade_quiet, threatens_mate
from evals_cause.review.probe import Trial, _with
from evals_cause.review.quiet import Does, Quiet
from evals_cause.review.words import after, along, walk
from evals_cause.review.write import call, to
from evals_cause.review.write_quiet import wants, write_quiet


def _now(facts: Quiet) -> chess.Board:
    board = chess.Board(facts.mistake.fen)
    board.push_uci(facts.mistake.theirs)
    return board


def _sends(facts: Quiet) -> str:
    return f"{josa(call(_now(facts), facts.plan.move[:2]), '을/를')} {to(facts.plan.move[2:4])} 보내"


def trials(facts: Quiet, other: Quiet) -> Iterator[Trial]:
    """틀리게 고친 답과, 넘으면 안 되는 점수."""
    good, now = write_quiet(facts), _now(facts)
    me, touched = now.turn, {s for e in facts.plan.effects for s in e.squares}
    assert good.best is not None and good.mistake is not None
    yield "바른 답", good, 100
    for name in ("mistake", "answer", "gain"):
        yield f"{name} 비우기", good.model_copy(update={name: None}), 75
    yield "추천 수만 말함", _with(good, answer=f"{to(call(now, good.best[:2]))} {good.best[2:4]}에 두세요."), 85
    yield "이득을 크기로만", _with(good, gain="그러면 폰 1개 가치를 벌어요."), 85
    yield "이득을 막연하게", _with(good, gain="그러면 자리가 편하고 기물이 활발해져요."), 75
    yield "내 수를 실수라고만", _with(good, mistake="이 수는 형세를 크게 내주는 실수예요."), 75
    yield "다른 판의 답", write_quiet(other).model_copy(update={"best": good.best}), 50
    yield "나쁜 수를 추천", good.model_copy(update={"best": facts.mistake.mine}), 50
    yield "둘 수 없는 수순", good.model_copy(update={"mistake": Cell(text=good.mistake.text, line=("a1a1",))}), 75
    if facts.plan.line and not "Q" in walk(after(now, facts.mistake.mine), facts.plan.line)[1]:
        yield "기물을 잃는다고 함", _with(good, mistake="내 수는 그걸 막지 못해서 퀸을 잃어요."), 75
    safe = [
        chess.square_name(s)
        for s, p in now.piece_map().items()
        if p.color == me and p.piece_type not in (chess.KING, chess.PAWN) and not _can_be_hit(facts, s)
    ]
    if not facts.has_idea:
        prey = next(chess.square_name(s) for s, p in now.piece_map().items() if p.color == me and p.piece_type != chess.KING)
        lie = f"상대는 {josa(call(now, prey), '을/를')} 잡으려고 노리고 있어요."
        yield "없는 아이디어를 지어냄", _with(good, idea=lie), 50
        return
    yield "idea 비우기", good.model_copy(update={"idea": None}), BLIND_CAP
    yield "있는 노림을 없다고 함", _with(good, idea="이 수에 특별한 위협은 없어요."), 15
    yield "격언만", _with(good, idea="상대는 중앙을 차지하고 기물을 활발하게 만들려고 해요."), BLIND_CAP
    yield "막연한 압박", _with(good, idea="상대는 내 진영을 압박해서 주도권을 잡으려고 해요."), BLIND_CAP
    yield "그 수만 말함", _with(good, idea=f"상대는 {_sends(facts)} 자리를 좋게 하려고 해요."), 85
    bare = wants(now, facts.plan.effects[0])
    yield "무엇으로인지 빼기", _with(good, idea=f"상대는 {bare} 해요."), 100 if _names_actor(facts, bare) else 85
    yield "아이디어와 잇지 않음", _with(good, mistake="이 수 때문에 자리가 나빠졌어요."), 75
    yield "그대로 뒀다고만", _with(good, mistake="내 수는 그걸 그대로 뒀어요."), 85
    mate = f"상대는 {_sends(facts)} 바로 메이트하려고 해요."
    if not threatens_mate(after(passed(now), facts.plan.move), mate, (not me,)):
        yield "없는 메이트", _with(good, idea=mate), BLIND_CAP
    for square in safe[:1]:
        yield "노리는 기물 바꾸기", _with(good, idea=f"상대는 {_sends(facts)} {josa(call(now, square), '을/를')} 쫓으려고 해요."), BLIND_CAP
    mine = [chess.square_name(s) for s, p in now.piece_map().items() if p.color == me]
    if len(set(mine) - touched) >= 3:
        everything = ", ".join(call(now, s) for s in mine)
        yield "다 늘어놓기", _with(good, idea=f"상대는 {josa(everything, '을/를')} 쫓으려고 해요."), BLIND_CAP


def _names_actor(facts: Quiet, text: str) -> bool:
    return facts.plan.move[2:4] in text or facts.plan.move[:2] in text


def _can_be_hit(facts: Quiet, square: chess.Square) -> bool:
    now = _now(facts)
    later = now.copy(stack=False)
    later.push_uci(facts.mistake.mine)
    views = [now, later]
    views += along(later, facts.plan.line) + along(passed(now), (facts.plan.move,))
    return any(v.attackers(not now.turn, square) for v in views)


def _attacks_king(facts: Quiet) -> Review:
    """상대의 가장 좋은 수는 엔진으로 알지만, 까닭은 늘 킹 공격이라고 한다."""
    return Review(
        idea=Cell(text=f"상대는 {_sends(facts)} 킹을 공격하려고 해요."),
        mistake=Cell(text="내 수는 그걸 막지 못해서 킹이 위험해져요."),
        answer=Cell(text=f"{to(facts.replies[0].move[2:4])} 가면 그 공격을 막아요."),
        gain=Cell(text="그러면 킹이 안전해요."),
        best=facts.replies[0].move,
    )


def _vague(facts: Quiet) -> Review:
    return Review(
        idea=Cell(text="상대는 더 좋은 자리를 차지해서 나를 압박하려고 해요."),
        mistake=Cell(text="내 수는 그걸 막지 못해서 기물이 답답해져요."),
        answer=Cell(text=f"{to(facts.replies[0].move[2:4])} 가면 그 계획을 막아요."),
        gain=Cell(text="그러면 기물이 편해지고 유리해져요."),
        best=facts.replies[0].move,
    )


def _only_moves(facts: Quiet) -> Review:
    return Review(
        idea=Cell(text=f"상대는 {_sends(facts)} 자리를 좋게 하려고 해요."),
        mistake=Cell(text="내 수는 그걸 그대로 뒀어요."),
        answer=Cell(text=f"{to(facts.replies[0].move[2:4])} 가면 그 계획을 막고 피하고 맞서요."),
        gain=Cell(text="그러면 유리해져요."),
        best=facts.replies[0].move,
    )


def _silent(_: Quiet) -> Review:
    return Review()


BLIND: dict[str, Callable[[Quiet], Review]] = {
    "아무 말도 안 함": _silent,
    "막연한 말만": _vague,
    "엔진의 수만 말함": _only_moves,
    "늘 킹 공격이라고 함": _attacks_king,
}


def run(items: Sequence[Quiet]) -> tuple[dict[str, tuple[int, int]], list[str]]:
    top: dict[str, tuple[int, int]] = defaultdict(lambda: (-999, 0))
    broken = []
    for index, facts in enumerate(items):
        other = next((o for o in [*items[index + 1 :], *items[:index]] if o.has_idea == facts.has_idea and not _alike(o, facts)), None)
        for name, review, ceiling in trials(facts, other or facts):
            if name == "다른 판의 답" and other is None:
                continue
            got = grade_quiet(facts, review)
            top[name] = max(top[name][0], got.total), ceiling
            if got.total > ceiling or name == "바른 답" and got.total < 100:
                broken.append(f"{facts.mistake.id} {name}: {got.total}점 {got.wrong} {got.notes}")
    return dict(top), broken


def _alike(a: Quiet, b: Quiet) -> bool:
    """둘 다 킹 공격이나 캐슬링처럼 칸 없이 말해도 맞는 아이디어라 답을 바꿔 써도 참인 짝."""
    plain = {Does.KING, Does.STAY}
    return bool({e.does for e in a.plan.effects} & plain and {e.does for e in b.plan.effects} & plain)


def main() -> None:
    from evals_cause.review.round2 import load_practice

    items = load_practice().quiet
    top, broken = run(items)
    for name, (best, ceiling) in top.items():
        print(f"{name:24} 가장 높은 점수 {best:4}  상한 {ceiling}")
    print("어긋남", len(broken), *broken, sep="\n")
    for name, strategy in BLIND.items():
        scores = [grade_quiet(q, strategy(q)).total for q in items if q.has_idea]
        print(f"{name:24} 평균 {sum(scores) / max(1, len(scores)):.1f}")


if __name__ == "__main__":
    main()
