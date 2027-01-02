"""채점 실행. python -m evals_cause.positional.run 모듈:함수 [--data 파일] [--out 파일] [--workers N]

함수는 evals_cause.worth의 explain과 같다. explain(board) -> {"text": 글, "reasons": [{"kind": ..., "squares": [...]}]}
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

from evals_cause.positional.grade import Item, report
from evals_cause.worth.changes import Reason
from evals_cause.worth.run import load, spoken

PRACTICE = Path(__file__).with_name("practice.json")


def _told(job: tuple[str, str]) -> tuple[str, str, list[Reason]]:
    name, fen = job
    told = load(name)(chess.Board(fen))
    return fen, told["text"], spoken(told["text"], [Reason(kind=r["kind"], squares=tuple(r.get("squares", ()))) for r in told["reasons"]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--data", type=Path, default=PRACTICE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = [Item(**x) for x in json.loads(args.data.read_text(encoding="utf-8"))]
    boards = sorted({f for i in items for f in (i.fen, i.twin) if f})
    with ProcessPoolExecutor(args.workers) as pool:
        said = list(pool.map(_told, [(args.name, fen) for fen in boards]))
    graded = report(items, {fen: reasons for fen, _, reasons in said})
    print("점수", graded.total, "통과", graded.passed, "판", graded.items)
    for theme, (points, passed, count) in graded.themes.items():
        print(f"  {theme}: {points} ({passed}/{count})")
    print("출처별 통과", graded.sources, "덫에 걸림", graded.trapped, "쌍둥이에서도 같은 말", graded.same_on_twin)
    if args.out:
        texts = {fen: {"text": text, "reasons": [r.model_dump() for r in reasons]} for fen, text, reasons in said}
        args.out.write_text(json.dumps({**graded.model_dump(), "said": texts}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
