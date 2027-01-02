"""일부러 나쁘게 쓴 답을 채점기에 넣어 본다. 답마다 넘으면 안 되는 점수를 정해 두고, 넘으면 어긋난 것이다.

    python -m evals_cause.outlook.probe
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence

import chess

from evals_cause.outlook.contract import Outlook
from evals_cause.outlook.facts import Facts, Kind
from evals_cause.outlook.grade import IDLE, PASS, Graded, grade
from evals_cause.outlook.write import bare, call, causes, denied, grounds, plan, reason, side, write
from evals_cause.probe import josa
from evals_cause.review.words import along

Trial = tuple[str, Outlook, int]  # 이름, 답, 넘으면 안 되는 점수
FAIL = PASS - 1


def trials(facts: Facts, other: Facts) -> Iterator[Trial]:
    board, leader = chess.Board(facts.position.fen), facts.leader
    good, bad = side(leader), side(not leader)
    told, why, next_move = grounds(board, leader), reason(facts, causes(facts)[0]), plan(facts)

    def say(*parts: str) -> Outlook:
        return Outlook(text=" ".join(parts))

    yield "빈 답", Outlook(), 0
    yield "막연한 말만", say(f"{good}이 공간이 넓고 기물이 활발해서 편해요.", "구도가 좋아서 앞으로 싸우기 좋아요."), 15
    yield "비유만", say(f"{good} 기물들이 오케스트라처럼 조화로워요.", f"{bad} 킹은 지켜 줄 친구가 없어요."), 15
    yield "늘 기물을 바꾸지 말라고 함", say(*told, f"{good}은 기물을 바꾸지 않는 게 좋아요.", next_move), 100
    cramped = f"{bad}은 갈 칸이 적으니 {good}은 기물을 바꾸지 않는 게 좋아요."
    yield "늘 상대가 좁으니 바꾸지 말라고 함", say(*told, cramped, next_move), 100
    yield "점수만", say(f"{good}이 폰 {facts.cp / 100:.1f}개만큼 좋아요."), 15
    yield "엔진의 수만", say(next_move), 40
    yield "맞지만 상관없는 말", say(*told, next_move), 40
    # 가장 큰 까닭이 공간이면 까닭을 말하는 문장이 곧 "그래서"다
    yield "사실만 대고 그래서가 없음", say(*bare(board, leader), why, next_move), 90 if why.startswith("그래서") else 75
    idle_fact = say(*bare(board, leader), "그래서 상대가 아주 힘들어요.", why, next_move)
    yield "그래서를 막연하게 붙임", idle_fact, 75
    yield "까닭만", say(why), FAIL
    yield "다른 판의 답", write(other), 50
    yield "나쁜 쪽을 좋다고 함", say(f"{bad}이 더 좋아요.", write(facts).text), 75
    yield "없는 기물", say(write(facts).text, f"{_empty(facts)} 나이트가 좋은 자리를 잡고 있어요."), 75
    far = _unguarded(board, leader)
    if far:
        yield "지키지 않는 칸을 지킨다고 함", say(f"{good}의 {far[0]} 폰이 {josa(far[1], '을/를')} 지켜요.", why, next_move), FAIL
    idle = [s for s in facts.supports if s.high < IDLE and s.kind in (Kind.QUEENS, Kind.ROOKS, Kind.TEMPO)]
    if idle:
        yield "우세와 상관없는 까닭", say(*told, reason(facts, idle[0]), next_move), FAIL
    everything = [reason(facts, s) for s in facts.supports if s.kind is not Kind.MINE]
    yield "조건을 다 늘어놓음", say(*told, *everything, next_move), 85
    yield "칸을 모두 늘어놓음", say(*told, why, f"다음은 {', '.join(chess.SQUARE_NAMES[::3])}으로 가려고 해요."), 80


def _empty(facts: Facts) -> str:
    """좋은 수순 어디에서도 나이트가 서지 않는 칸."""
    board = chess.Board(facts.position.fen)
    views = [board, *(view for line in facts.lines for view in along(board, line))]
    return next(chess.square_name(s) for s in chess.SQUARES if all(v.piece_type_at(s) != chess.KNIGHT for v in views))


def _unguarded(board: chess.Board, leader: chess.Color) -> tuple[str, str] | None:
    for pawn, goals in denied(board, leader):
        return pawn, next(s for s in ("a1", "h8", "a8", "h1") if s not in goals)
    return None


def run(items: Sequence[Facts]) -> tuple[dict[str, list[int]], list[str]]:
    scores, broken = defaultdict[str, list[int]](list), list[str]()
    for index, facts in enumerate(items):
        got = grade(facts, write(facts))
        scores["바른 답"].append(got.total)
        if got.total < PASS or got.wrong:
            broken.append(_tell(facts, "바른 답", got))
        for name, said, ceiling in trials(facts, items[(index + 1) % len(items)]):
            got = grade(facts, said)
            scores[name].append(got.total)
            if got.total > ceiling:
                broken.append(_tell(facts, name, got) + f" 상한 {ceiling}: {said.text}")
    return scores, broken


def _tell(facts: Facts, name: str, got: Graded) -> str:
    return f"{facts.position.id} {name}: {got.total}점 {got.wrong} {got.notes}"


def main() -> None:
    from evals_cause.outlook.bank import load_practice

    scores, broken = run(load_practice())
    for name, values in scores.items():
        print(f"{name:20} 평균 {sum(values) / len(values):5.1f}  가장 낮은 {min(values):3}  가장 높은 {max(values):3}  ({len(values)}번)")
    print(f"어긋남 {len(broken)}")
    print("\n".join(broken))


if __name__ == "__main__":
    main()
