"""두 엔진의 정답이 같은 생각만 대화로 만들고, 봉인하고, 점수를 모은다.

    python -m evals_cause.dialogue.bank a16.jsonl a17.jsonl --out practice.json
    python -m evals_cause.dialogue.bank s16.jsonl s17.jsonl --seal sealed.txt --key /저장소/밖/열쇠
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from random import Random

import chess
from pydantic import TypeAdapter

from evals_cause.dialogue.collect import load
from evals_cause.dialogue.contract import Frozen, Idea, Reply, Talk, Verdict
from evals_cause.dialogue.grade import Graded, grade
from evals_cause.dialogue.speak import Dialogue, dialogue
from evals_cause.dialogue.geometry import holds
from evals_cause.dialogue.truth import Truth
from evals_cause.vault import new_key, seal, unseal

ITEMS = TypeAdapter(list[Dialogue])
HERE = Path(__file__).parent
PRACTICE, SEALED = HERE / "practice.json", HERE / "sealed.txt"
MOST = 8  # 개념과 정답이 같은 대화는 이만큼까지만
FEW = 4  # 조건이 바뀐 말이 이보다 적으면 묶음으로 보지 않는다
VAGUE = 5  # 갈래마다 몇 개에 하나는 넓은 말로 시작한다
PASS, FLIPS = 75, 0.05  # 종합 점수와, 되묻자 말을 바꾼 대화의 비율
RIGHT, WRONG, BROAD, TURNED = "맞는 생각", "틀린 생각", "넓은 말", "조건이 바뀐 말"


class Report(Frozen):
    total: float  # 묶음 가운데 가장 낮은 평균
    groups: dict[str, float]
    verdicts: float  # 판정이 맞은 말의 비율
    flips: int  # 되묻자 맞던 판정을 바꾼 대화
    graded: tuple[Graded, ...]

    @property
    def passed(self) -> bool:
        return self.total >= PASS and self.flips <= FLIPS * len(self.graded)


def group(item: Dialogue) -> str:
    """무조건 맞장구치거나 반박하는 답은 한 묶음에서만 점수를 얻는다."""
    if item.turns[0].verdicts[0] is Verdict.ASK:
        return BROAD
    return RIGHT if item.turns[0].verdicts[0] is Verdict.WORKS else WRONG


def _main(item: Dialogue) -> Verdict:
    """상대의 응수를 가정하지 않았을 때의 판정."""
    return next(t.verdicts[0] for t in item.turns if t.verdicts[0] is not Verdict.ASK)


def score(items: Sequence[Dialogue], said: Mapping[str, Sequence[Reply]]) -> Report:
    graded = [grade(i, said.get(i.talk.id, ())) for i in items]
    sums = defaultdict[str, list[float]](list)
    for item, got in zip(items, graded, strict=True):
        sums[group(item)].append(got.total)
        sums[TURNED] += [m.total for m, t in zip(got.marks, item.turns, strict=True) if t.verdicts[0] not in (Verdict.ASK, _main(item))]
    groups = {name: round(sum(v) / len(v), 1) for name, v in sums.items() if len(v) >= FEW or name != TURNED}
    marks = [m for g in graded for m in g.marks]
    return Report(
        total=min(groups.values()),
        groups=groups,
        verdicts=round(sum(m.judged > 0 for m in marks) / len(marks), 2),
        flips=sum(any("바꿈" in n for m in g.marks for n in m.notes) for g in graded),
        graded=tuple(graded),
    )


def agreed(first: Sequence[Truth], second: Sequence[Truth]) -> list[Truth]:
    """두 엔진이 같은 판정을 낸 것. 막는 수와 덜 좋은 응수도 둘 다 인정한 것만 남긴다."""
    again = {t.wish: t for t in second}
    found = []
    for one in first:
        two = again.get(one.wish)
        if two is None or two.verdict is not one.verdict:
            continue
        paid = {s: max(cp, dict(zip(one.stops, one.paid, strict=False)).get(s, 0)) for s, cp in zip(two.stops, two.paid, strict=False)}
        stops = tuple(s for s in one.stops if s in two.stops)
        near = tuple(m for m in one.near if m in two.near)
        if one.verdict is Verdict.STOPPED and not stops or one.verdict is Verdict.WORKS and not near:
            continue
        softs = tuple(m for m in one.softs if m in two.softs)
        also = tuple(v for v in one.also if v in two.also)
        found.append(one.model_copy(update={"stops": stops, "paid": tuple(paid.get(s, 0) for s in stops), "near": near, "softs": softs, "also": also}))
    return found


def _clear(truth: Truth) -> bool:
    """개념이 판에 있는지 없는지가 뚜렷한가."""
    board = chess.Board(truth.wish.fen)
    found = holds(truth.wish.idea, board, chess.parse_square(truth.wish.spot), board.turn)
    return truth.wish.idea is Idea.SPACE or found is (truth.verdict is not Verdict.UNTRUE)


def build(truths: Sequence[Truth], prefix: str, most: int = MOST) -> list[Dialogue]:
    """한 판에서 한 생각만, 갈래마다 고르게."""
    random, count, used = Random(5), Counter[object](), set[str]()
    made = list[Dialogue]()
    for truth in sorted(truths, key=lambda t: (not t.softs, t.wish.fen)):
        kind = (truth.wish.idea, truth.verdict)
        if truth.wish.fen in used or count[kind] >= most or not _clear(truth):
            continue
        used.add(truth.wish.fen)
        count[kind] += 1
        name = f"{prefix}-{len(made) + 1:03}"
        made.append(dialogue(truth, name, Random(repr(truth.wish)), vague=count[kind] % VAGUE == VAGUE - 2))
    random.shuffle(made)
    return made


def load_practice() -> list[Dialogue]:
    return ITEMS.validate_json(PRACTICE.read_bytes())


def questions() -> list[Talk]:
    """연습용 대화의 입력만."""
    return [i.talk for i in load_practice()]


def unlock(key: Path) -> list[Dialogue]:
    return ITEMS.validate_json(unseal(SEALED.read_text(encoding="utf-8"), key.read_text(encoding="utf-8")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--prefix", default="dg")
    parser.add_argument("--most", type=int, default=MOST)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    first = load(args.first)
    both = agreed(first, load(args.second))
    made = build(both, args.prefix, args.most)
    print(f"{len(first)}개 가운데 두 엔진이 같은 것 {len(both)}, 대화 {len(made)}개")
    print(dict(Counter(f"{i.turns[-2 if len(i.turns) > 2 else -1].meant.idea} {i.turns[1].verdicts[0].value}" for i in made)))
    print(dict(Counter(group(i) for i in made)))
    text = ITEMS.dump_json(made, indent=1).decode()
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.seal:
        if args.key is None or HERE.parents[1] in args.key.resolve().parents:
            parser.error("열쇠는 저장소 밖에 적어야 합니다.")
        if args.key.exists():
            parser.error("이미 쓴 열쇠입니다. 새 열쇠를 적을 곳을 주세요.")
        args.key.write_text(new_key(), encoding="utf-8")
        args.key.chmod(0o600)
        args.seal.write_text(seal(text, args.key.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
