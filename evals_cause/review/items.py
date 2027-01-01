"""두 엔진의 정답이 같은 실수만 문항으로 묶는다.

    python -m evals_cause.review.items sf16.jsonl sf19.jsonl --out practice.json
    python -m evals_cause.review.items sf16.jsonl sf19.jsonl --seal sealed.txt --key /저장소/밖/열쇠

봉인용은 개수만 알려 준다.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import chess
from pydantic import TypeAdapter

from evals_cause.review.collect import load
from evals_cause.review.contract import Mistake
from evals_cause.review.facts import Facts, Haul, Reply, Way, shields
from evals_cause.vault import new_key, seal, unseal

FACTS = TypeAdapter(list[Facts])
HERE = Path(__file__).parent
PRACTICE, SEALED = HERE / "practice.json", HERE / "sealed.txt"


def merge(first: Facts, second: Facts) -> Facts | None:
    """노림과 결과, 가장 좋은 수까지 두 엔진이 같이 보았을 때만 남긴다. 추천할 수 있는 수와 대응 방식은 합친다."""
    if first.fate != second.fate or not _same(first.punish, second.punish):
        return None
    if (first.threat is None) != (second.threat is None):
        return None
    if first.threat and second.threat and not _same(first.threat.haul, second.threat.haul):
        return None
    mine, theirs = {r.move: r for r in first.replies}, {r.move: r for r in second.replies}
    if first.replies[0].move not in theirs or second.replies[0].move not in mine:
        return None
    replies = [_join(r, theirs.get(r.move)) for r in first.replies]
    replies += [r for r in second.replies if r.move not in mine]
    if first.threat is not None:
        now = chess.Board(first.mistake.fen)
        now.push_uci(first.mistake.theirs)
        haul = first.threat.haul
        replies = [
            r.model_copy(update={"ways": (*r.ways, Way.BLOCK)})
            if Way.BLOCK not in r.ways and Way.TRADE not in r.ways and shields(now, chess.Move.from_uci(r.move), haul)
            else r
            for r in replies
            if r.ways
        ]
    known = {r.move for r in replies}
    fair = [m for m in dict.fromkeys((*first.fair, *second.fair, *mine, *theirs)) if m not in known]
    return first.model_copy(update={"replies": tuple(replies), "fair": tuple(fair)})


def _same(a: Haul, b: Haul) -> bool:
    return a.mate == b.mate and bool(set(a.prizes) & set(b.prizes))


def _join(a: Reply, b: Reply | None) -> Reply:
    if b is None:
        return a
    ways = (*a.ways, *(w for w in b.ways if w not in a.ways))
    return a.model_copy(update={"ways": ways, "haul": a.haul or b.haul, "menace": a.menace or b.menace})


def practice() -> list[Facts]:
    return FACTS.validate_json(PRACTICE.read_bytes())


def questions() -> list[Mistake]:
    """연습용 문항의 입력만."""
    return [f.mistake for f in practice()]


def unlock(key: Path) -> list[Facts]:
    return FACTS.validate_json(unseal(SEALED.read_text(encoding="utf-8"), key.read_text(encoding="utf-8")))


def describe(items: Sequence[Facts]) -> str:
    fates = Counter(f.fate.value for f in items)
    return f"{len(items)}문항: " + ", ".join(f"{name} {n}" for name, n in fates.most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    again = {f.mistake.id: f for f in load(args.second)}
    first = load(args.first)
    kept = [m for f in first if f.mistake.id in again and (m := merge(f, again[f.mistake.id]))]
    print(f"{len(first)}개 가운데 {describe(kept)}")
    text = FACTS.dump_json(kept, indent=1).decode()
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.seal:
        if args.key is None or HERE.parents[1] in args.key.resolve().parents:
            parser.error("열쇠는 저장소 밖에 적어야 합니다.")
        if not args.key.exists():
            args.key.write_text(new_key(), encoding="utf-8")
            args.key.chmod(0o600)
        args.seal.write_text(seal(text, args.key.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
