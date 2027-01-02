"""둘째 라운드의 문항과 점수. 기물을 얻는 아이디어(facts.py)와 자리의 아이디어(quiet.py)를 한 벌로 묶는다.

    python -m evals_cause.review.round2 --facts a16.jsonl a17.jsonl --quiet q16.jsonl q17.jsonl --out practice2.json
    python -m evals_cause.review.round2 --facts ... --quiet ... --seal sealed2.txt --key /저장소/밖/열쇠

첫 라운드의 문항과 점수는 그대로 둔다. 종합은 세 묶음(기물을 얻는 아이디어, 자리의 아이디어, 아이디어 없음)의 평균 가운데
가장 낮은 것이다. 한 묶음만 잘해서는 합격할 수 없다.

첫 라운드의 기준에 하나를 더한다. 잃는 기물을 내가 되잡을 수 있으면, 그래도 왜 손해인지까지 말해야 내 수 칸이 만점이다.
"되잡으면 되지 않나"는 사용자가 설명을 읽고 남긴 물음이다.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.review.collect import load, load_quiet
from evals_cause.review.contract import Mistake, Review
from evals_cause.review.facts import Facts
from evals_cause.review.grade import FULL, HALF, PASS, PASS_WRONG, Graded, grade
from evals_cause.review.grade_quiet import grade_quiet
from evals_cause.review.items import HERE, merge, practice
from evals_cause.review.quiet import Answer, Effect, Quiet
from evals_cause.review.words import after
from evals_cause.review.write import write
from evals_cause.vault import new_key, seal, unseal

PRACTICE, SEALED = HERE / "practice2.json", HERE / "sealed2.txt"
GAIN, PLACE, NONE = "기물을 얻는 아이디어", "자리의 아이디어", "아이디어 없음"
_RETAKES = re.compile(r"되잡|다시 잡|도로 잡|되찾|맞바[꿔꾸]|맞교환|만 (?:얻|받|돌려|되)|대신 .*(?:얻|받)")
CELLS = tuple(name for name in Review.model_fields if name != "best")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Bank(_Frozen):
    facts: tuple[Facts, ...]
    quiet: tuple[Quiet, ...]

    @property
    def mistakes(self) -> list[Mistake]:
        return [*(f.mistake for f in self.facts), *(q.mistake for q in self.quiet)]


class Group(_Frozen):
    items: int
    score: float
    cells: dict[str, float]  # 칸별 평균(25점 만점)
    wrong: int  # 틀린 말이 있는 문항
    invented: int


class Report(_Frozen):
    total: float  # 묶음 가운데 가장 낮은 것
    passed: bool
    groups: dict[str, Group]
    graded: tuple[Graded, ...]


def can_retake(facts: Facts) -> bool:
    """상대가 먼저 잡는 기물을 내가 바로 되잡을 수 있나."""
    if facts.punish.mate:
        return False
    now = after(chess.Board(facts.mistake.fen), facts.mistake.theirs)
    later, first = after(now, facts.mistake.mine), chess.Move.from_uci(facts.punish.line[0])
    if not later.is_capture(first):
        return False
    later.push(first)
    return any(m.to_square == first.to_square and later.is_capture(m) for m in later.legal_moves)


def grade_facts(facts: Facts, review: Review) -> Graded:
    got = grade(facts, review)
    told = review.mistake is not None and _RETAKES.search(review.mistake.text)
    if got.mistake < FULL or told or not can_retake(facts):
        return got
    notes = (*got.notes, "내 수: 되잡을 수 있는데 그래도 왜 손해인지 말하지 않음")
    return got.model_copy(update={"mistake": HALF, "total": got.total - FULL + HALF, "notes": notes})


def write_facts(facts: Facts) -> Review:
    """정답을 옮겨 쓴 복기. 되잡을 수 있으면 그 말까지 한다."""
    good = write(facts)
    if not can_retake(facts) or good.mistake is None:
        return good
    return good.model_copy(update={"mistake": good.mistake.model_copy(update={"text": good.mistake.text + " 되잡아도 손해가 남아요."})})


def score(bank: Bank, reviews: Mapping[str, Review]) -> Report:
    groups: dict[str, list[Graded]] = {GAIN: [], PLACE: [], NONE: []}
    for facts in bank.facts:
        groups[GAIN if facts.threat else NONE].append(grade_facts(facts, reviews.get(facts.mistake.id, Review())))
    for quiet in bank.quiet:
        groups[PLACE if quiet.has_idea else NONE].append(grade_quiet(quiet, reviews.get(quiet.mistake.id, Review())))
    everything = [g for graded in groups.values() for g in graded]
    means = [sum(g.total for g in graded) / len(graded) for graded in groups.values() if graded]
    bad = sum(bool(g.wrong) + g.invented for g in everything)
    return Report(
        total=round(min(means), 1),
        passed=min(means) >= PASS and bad / len(everything) <= PASS_WRONG,
        groups={name: _group(graded) for name, graded in groups.items() if graded},
        graded=tuple(everything),
    )


def _group(graded: Sequence[Graded]) -> Group:
    return Group(
        items=len(graded),
        score=round(sum(g.total for g in graded) / len(graded), 1),
        cells={name: round(sum(getattr(g, name) for g in graded) / len(graded), 1) for name in CELLS},
        wrong=sum(bool(g.wrong) for g in graded),
        invented=sum(g.invented for g in graded),
    )


def show(got: Report) -> str:
    rows = [f"종합 {got.total} (가장 낮은 묶음), {'합격' if got.passed else '합격 기준에 못 미침'}"]
    for name, group in got.groups.items():
        cells = ", ".join(f"{cell} {value}" for cell, value in group.cells.items())
        rows.append(f"  {name} {group.score} ({group.items}문항, {cells}, 틀린 말 {group.wrong}, 지어냄 {group.invented})")
    notes = Counter(note for g in got.graded for note in g.notes)
    return "\n".join([*rows, *(f"  {n:3} {note}" for note, n in notes.most_common())])


# --- 문항 묶기 ------------------------------------------------------------------


def merge_quiet(first: Quiet, second: Quiet) -> Quiet | None:
    """두 엔진이 같은 수를 까닭으로 꼽고 같은 수를 권할 때만 남긴다. 일(Effect)은 둘 다 센 것만 정답이다."""
    if first.fate != second.fate or first.plan.move != second.plan.move:
        return None
    mine, theirs = {r.move: r for r in first.replies}, {r.move: r for r in second.replies}
    effects = tuple(e for e in first.plan.effects if e in second.plan.effects)
    both = [_join(r, theirs[r.move]) for r in first.replies if r.move in theirs]
    if not effects or not both:
        return None
    replies = [*both, *(r for r in (*first.replies, *second.replies) if r.move not in {b.move for b in both})]
    known = {r.move for r in replies}
    fair = [m for m in dict.fromkeys((*first.fair, *second.fair, *mine, *theirs)) if m not in known]
    plan = first.plan.model_copy(update={"effects": effects})
    return first.model_copy(update={"plan": plan, "replies": tuple(replies), "fair": tuple(fair)})


def _join(a: Answer, b: Answer | None) -> Answer:
    if b is None:
        return a
    ways = (*a.ways, *(w for w in b.ways if w not in a.ways))
    effects: tuple[Effect, ...] = (*a.effects, *(e for e in b.effects if e not in a.effects))
    return a.model_copy(update={"ways": ways, "effects": effects})


def load_practice() -> Bank:
    return Bank.model_validate_json(PRACTICE.read_bytes())


def questions() -> list[Mistake]:
    """연습용 문항의 입력만."""
    return load_practice().mistakes


def unlock(key: Path) -> Bank:
    return Bank.model_validate_json(unseal(SEALED.read_text(encoding="utf-8"), key.read_text(encoding="utf-8")))


def describe(bank: Bank) -> str:
    count = Counter([GAIN if f.threat else NONE for f in bank.facts] + [PLACE if q.has_idea else NONE for q in bank.quiet])
    return f"{count.total()}문항: " + ", ".join(f"{name} {n}" for name, n in count.most_common())


def build(facts: Sequence[Path], quiet: Sequence[Path], taken: set[str]) -> Bank:
    """두 엔진으로 잰 파일의 짝에서 답이 같은 문항만 묶는다. taken은 이미 쓴 문항."""
    again, calm_again = {f.mistake.id: f for f in load(facts[1])}, {q.mistake.id: q for q in load_quiet(quiet[1])}
    both = [m for f in load(facts[0]) if (g := again.get(f.mistake.id)) and (m := merge(f, g))]
    calm = [k for q in load_quiet(quiet[0]) if (r := calm_again.get(q.mistake.id)) and (k := merge_quiet(q, r))]
    both = [f for f in both if f.mistake.id not in taken]
    taken = taken | {f.mistake.id for f in both}
    return Bank(facts=tuple(both), quiet=tuple(q for q in calm if q.mistake.id not in taken))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--facts", type=Path, nargs=2, required=True)
    parser.add_argument("--quiet", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    old = practice()
    bank = build(args.facts, args.quiet, {f.mistake.id for f in old})
    if args.out:
        bank = bank.model_copy(update={"facts": (*old, *bank.facts)})  # 첫 라운드의 연습용은 계속 쓴다
        args.out.write_text(bank.model_dump_json(indent=1) + "\n", encoding="utf-8")
    print(describe(bank))
    if args.seal:
        if args.key is None or HERE.parents[1] in args.key.resolve().parents:
            parser.error("열쇠는 저장소 밖에 적어야 합니다.")
        if args.key.exists():
            parser.error("이미 쓴 열쇠입니다. 새 열쇠를 적을 곳을 주세요.")
        args.key.write_text(new_key(), encoding="utf-8")
        args.key.chmod(0o600)
        args.seal.write_text(seal(bank.model_dump_json(), args.key.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
