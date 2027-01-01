"""두 엔진의 정답이 같은 구도 판만 문항으로 묶고, 봉인하고, 점수를 모은다.

    python -m evals_cause.outlook.bank a16.jsonl a17.jsonl --out practice.json
    python -m evals_cause.outlook.bank s16.jsonl s17.jsonl --seal sealed.txt --key /저장소/밖/열쇠
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import TypeAdapter

from evals_cause.outlook.collect import load
from evals_cause.outlook.contract import Frozen, Outlook, Position
from evals_cause.outlook.facts import Facts, Kind, merge
from evals_cause.outlook.grade import Graded, grade
from evals_cause.outlook.write import causes
from evals_cause.vault import new_key, seal, unseal

FACTS = TypeAdapter(list[Facts])
HERE = Path(__file__).parent
PRACTICE, SEALED = HERE / "practice.json", HERE / "sealed.txt"
PASS_WRONG = 0.05
PASS_MEAN = 75  # 분석 없이 늘 "상대가 좁으니 바꾸지 말라"고 해도 72점쯤 나와, 그보다 높게 둔다
CELLS = ("cause", "ground", "plan", "apart")


class Report(Frozen):
    total: float
    passed: bool
    cells: dict[str, float]
    wrong: int  # 틀린 말이 있는 문항
    graded: tuple[Graded, ...]


def score(items: Sequence[Facts], said: Mapping[str, Outlook]) -> Report:
    graded = [grade(f, said.get(f.position.id, Outlook())) for f in items]
    total, wrong = sum(g.total for g in graded) / len(graded), sum(bool(g.wrong) for g in graded)
    return Report(
        total=round(total, 1),
        passed=total >= PASS_MEAN and wrong / len(graded) <= PASS_WRONG,
        cells={c: round(sum(getattr(g, c) for g in graded) / len(graded), 1) for c in CELLS},
        wrong=wrong,
        graded=tuple(graded),
    )


def load_practice() -> list[Facts]:
    return FACTS.validate_json(PRACTICE.read_bytes())


def questions() -> list[Position]:
    """연습용 문항의 입력만."""
    return [f.position for f in load_practice()]


def unlock(key: Path) -> list[Facts]:
    return FACTS.validate_json(unseal(SEALED.read_text(encoding="utf-8"), key.read_text(encoding="utf-8")))


def describe(items: Iterable[Facts]) -> str:
    tops = Counter(causes(f)[0].kind.value for f in items)
    return f"{tops.total()}문항, 가장 큰 까닭: " + ", ".join(f"{name} {n}" for name, n in tops.most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    again = {f.position.id: f for f in load(args.second)}
    first = load(args.first)
    kept = [m for f in first if (g := again.get(f.position.id)) and (m := merge(f, g))]
    print(f"{len(first)}개 가운데 {describe(kept)}")
    text = FACTS.dump_json(kept, indent=1).decode()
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
