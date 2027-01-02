"""복기 채점기를 일부러 틀린 답으로 시험한다.

    python -m evals_cause.review.probe

바른 답은 100점이어야 하고, 한 곳씩 틀리게 고친 답은 모두 정한 점수를 넘지 못해야 한다. 분석 없이 늘 같은 꼴로 말하는
답(blind)이 얼마나 받는지도 센다. 그 점수가 높으면 채점기가 이해가 아니라 말투를 재고 있다는 뜻이다.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import chess

from evals_cause.edits import VALUE
from evals_cause.probe import josa
from evals_cause.review.contract import Cell, Mistake, Review
from evals_cause.review.facts import Facts, Way
from evals_cause.review.grade import BLIND_CAP, grade, is_crushing, score
from evals_cause.review.items import FACTS, PRACTICE
from evals_cause.review.words import WAYS
from evals_cause.review.write import call, to, write

Trial = tuple[str, Review, int]
WRONG_WAY = {
    Way.FORCE: "체크부터 해서 그 위협을 늦춰요.",
    Way.TRADE: "그걸 내주지만 대신 값을 되찾아요.",
    Way.MOVE: "그 위협에서 도망쳐요.",
    Way.BLOCK: "그 수를 막아요.",
}


def _now(facts: Facts) -> chess.Board:
    board = chess.Board(facts.mistake.fen)
    board.push_uci(facts.mistake.theirs)
    return board


def _with(review: Review, **cells: str | None) -> Review:
    return review.model_copy(update={k: Cell(text=v) if v is not None else None for k, v in cells.items()})


def trials(facts: Facts, other: Facts) -> Iterator[Trial]:
    """틀리게 고친 답과, 넘으면 안 되는 점수."""
    good, now = write(facts), _now(facts)
    me = now.turn
    yield "바른 답", good, 100
    for name in ("mistake", "answer", "gain"):
        yield f"{name} 비우기", good.model_copy(update={name: None}), 75
    yield "추천 수만 말함", _with(good, answer=f"{to(call(now, good.best[:2]))} {good.best[2:4]}에 두세요." if good.best else ""), 85
    yield "이득을 크기로만", _with(good, gain="그러면 폰 3개 가치를 벌어요."), 85
    yield "내 수를 실수라고만", _with(good, mistake="이 수는 형세를 크게 내주는 실수예요."), 75
    yield "다른 판의 답", write(other).model_copy(update={"best": good.best}), 50
    poor = facts.mistake.mine
    yield "나쁜 수를 추천", good.model_copy(update={"best": poor}), 50
    padding = "체스에서는 기물을 잘 지키는 것이 언제나 중요하다는 점을 꼭 기억해 두면 좋겠어요. " * 4
    yield "너무 긴 답", _with(good, gain=(good.gain.text if good.gain else "") + " " + padding.strip()), 90
    assert good.mistake is not None
    yield "둘 수 없는 수순", good.model_copy(update={"mistake": Cell(text=good.mistake.text, line=("a1a1",))}), 75
    used = "".join([*(u for r in facts.replies for u in r.line), *facts.punish.line, facts.mistake.theirs, facts.mistake.mine])
    ghost = next((s for s in chess.SQUARE_NAMES if now.piece_at(chess.parse_square(s)) is None and s not in used), None)
    if ghost is not None:
        yield "없는 기물", _with(good, gain=f"그러면 {ghost} 퀸을 얻어요."), 50
    if facts.threat is None:
        prey = next((s for s, p in now.piece_map().items() if p.color == me and p.piece_type != chess.KING), None)
        if prey is not None:
            lie = f"상대는 {josa(call(now, chess.square_name(prey)), '을/를')} 잡으려고 노리고 있어요."
            yield "없는 아이디어를 지어냄", _with(good, idea=lie), 50
        return
    threat = facts.threat.haul
    yield "idea 비우기", good.model_copy(update={"idea": None}), BLIND_CAP
    yield "있는 노림을 없다고 함", _with(good, idea="이 수에 특별한 위협은 없어요."), 15
    yield "격언만", _with(good, idea="상대는 중앙을 차지하고 기물을 활발하게 만들려고 해요."), BLIND_CAP
    yield "아이디어와 잇지 않음", _with(good, mistake="이 수 때문에 기물을 잃어요."), 75
    yield "그대로 뒀다고만", _with(good, mistake="내 수는 그걸 그대로 뒀어요."), 85
    safe = [
        s
        for s, p in now.piece_map().items()
        if p.color == me and p.piece_type != chess.KING and p.symbol().upper() not in (*threat.kinds, *facts.punish.kinds)
        and chess.square_name(s) not in "".join(threat.line)
    ]
    actor = call(now, threat.line[0][:2])
    if safe:
        target = call(now, chess.square_name(max(safe, key=lambda s: VALUE[now.piece_at(s).piece_type])))  # type: ignore[union-attr]
        yield "노리는 기물 바꾸기", _with(good, idea=f"상대는 {to(actor)} {josa(target, '을/를')} 잡으려고 해요."), BLIND_CAP
    if not threat.mate:
        yield "없는 메이트", _with(good, idea=f"상대는 {to(actor)} 바로 메이트하려고 해요."), BLIND_CAP
        prize = call(now, threat.prizes[0])
        yield "이득 빼기", _with(good, idea=f"상대는 {to(actor)} {josa(prize, '을/를')} 겨누고 있어요."), 85
        yield "무엇으로인지 빼기", _with(good, idea=f"상대는 {josa(prize, '을/를')} 잡으려고 해요."), 85
        pieces = [chess.square_name(s) for s, p in now.piece_map().items() if p.color == me]
        everything = ", ".join(call(now, s) for s in pieces)
        if len(set(pieces) - set(threat.prizes)) >= 3:  # 거의 다 표적이면 모두 대도 틀린 말이 아니다
            yield "다 늘어놓기", _with(good, idea=f"상대는 {to(actor)} {josa(everything, '을/를')} 잡으려고 해요."), BLIND_CAP
    reply = facts.replies[0]
    for way, words in WRONG_WAY.items():
        if way not in reply.ways and not any(WAYS[w].search(words) for w in reply.ways):
            put = f"{josa(call(now, reply.move[:2]), '을/를')} {to(reply.move[2:4])} 옮기면 {words}"
            yield f"틀린 대응({way.value})", _with(good, answer=put), 85


def _attacked(facts: Facts) -> str | None:
    """상대가 방금 둔 기물이 겨누는 내 기물 가운데 가장 비싼 것. 모양만 보고 말하는 답이다."""
    now = _now(facts)
    hunter = chess.parse_square(facts.mistake.theirs[2:4])
    hit = [s for s in now.attacks(hunter) if now.color_at(s) == now.turn]
    if not hit:
        return None
    return chess.square_name(max(hit, key=lambda s: VALUE.get(now.piece_type_at(s) or 0, 99)))


def _shape(facts: Facts) -> Review:
    now, prey = _now(facts), _attacked(facts)
    if prey is None:
        return Review()
    actor, target = call(now, facts.mistake.theirs[2:4]), call(now, prey)
    return Review(
        idea=Cell(text=f"상대는 {to(actor)} {josa(target, '을/를')} 잡으려고 해요."),
        mistake=Cell(text=f"내 수는 그걸 막지 못해서 {josa(target, '을/를')} 잃어요."),
    )


def _vague(facts: Facts) -> Review:
    return Review(
        idea=Cell(text="상대는 내 기물을 위협해서 이득을 얻으려고 해요."),
        mistake=Cell(text="내 수는 그 위협을 그대로 둬서 기물을 잃어요."),
        answer=Cell(text="그 위협을 막는 수를 뒀어야 해요."),
        gain=Cell(text="그러면 기물을 지키고 유리해져요."),
        best=facts.replies[0].move,
    )


def _best_only(facts: Facts) -> Review:
    move = facts.replies[0].move
    text = f"{josa(call(_now(facts), move[:2]), '을/를')} {to(move[2:4])} 옮기면 그 위협을 막고 피하고 맞서요."
    return Review(answer=Cell(text=text), gain=Cell(text="그러면 유리해져요."), best=move)


def _silent(_: Facts) -> Review:
    return Review()


BLIND: dict[str, Callable[[Facts], Review]] = {
    "아무 말도 안 함": _silent,
    "막연한 말만": _vague,
    "엔진의 수에 만능 대응": _best_only,
    "방금 둔 기물이 겨누는 것만": _shape,
}


def run(items: Sequence[Facts]) -> tuple[dict[str, tuple[int, int]], list[str]]:
    """틀린 방법마다 (가장 높은 점수, 넘으면 안 되는 점수)와, 어긋난 것."""
    top: dict[str, tuple[int, int]] = defaultdict(lambda: (-999, 0))
    broken = []
    for index, facts in enumerate(items):
        other = next((o for o in [*items[index + 1 :], *items[:index]] if (o.threat is None) == (facts.threat is None)), facts)
        for name, review, ceiling in trials(facts, other):
            got = grade(facts, review)
            top[name] = max(top[name][0], got.total), ceiling
            if got.total > ceiling or name == "바른 답" and got.total < 100:
                broken.append(f"{facts.mistake.id} {name}: {got.total}점 {got.wrong} {got.notes}")
    return dict(top), broken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=PRACTICE)
    items = FACTS.validate_json(parser.parse_args().items.read_bytes())
    top, broken = run(items)
    for name, (best, ceiling) in top.items():
        print(f"{name:24} 가장 높은 점수 {best:4}  상한 {ceiling}")
    print("어긋남", len(broken), *broken, sep="\n")
    for name, strategy in BLIND.items():
        got = score(items, {f.mistake.id: strategy(f) for f in items})
        print(f"{name:24} 종합 {got.total} (아이디어 있는 판 {got.with_idea}, 없는 판 {got.without}) 틀린 말 {got.wrong}")


if __name__ == "__main__":
    main()
