"""채점 실행. python -m evals_cause.worth.run inner 모듈:함수 / outer 모듈:함수 [--out 파일]

inner의 함수는 value(board) -> float(백이 볼 때의 폰 단위 점수),
outer의 함수는 explain(board) -> {"text": 글, "reasons": [{"kind": ..., "squares": [...]}]}이다.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median
from typing import Any

import chess

from evals_cause.engine import Engine
from evals_cause.worth import inner
from evals_cause.worth.changes import WHOLE, Reason
from evals_cause.worth.outer import Judge

PRACTICE = Path(__file__).with_name("practice.json")
WORKERS = 4


def load(name: str) -> Callable[[chess.Board], Any]:
    module, _, function = name.partition(":")
    found: Callable[[chess.Board], Any] = getattr(importlib.import_module(module), function)
    return found


def spoken(text: str, reasons: list[Reason]) -> list[Reason]:
    """글에 나오지 않은 칸을 댄 까닭은 뺀다. 채점기에만 몰래 알려 주는 것을 막는다."""
    told = set(re.findall(r"(?<![a-zA-Z0-9])[a-h][1-8](?!\d)", text))
    return [r for r in reasons if r.kind in WHOLE or r.kind == "file" or set(r.squares) <= told]


def _one(job: tuple[str, str]) -> dict[str, Any]:
    name, fen = job
    told = load(name)(chess.Board(fen))
    reasons = [Reason(kind=r["kind"], squares=tuple(r.get("squares", ()))) for r in told["reasons"]]
    kept = spoken(told["text"], reasons)
    with Engine() as engine:
        graded = Judge(engine, fen).grade(kept)
    return {"fen": fen, "text": told["text"], "hidden": len(reasons) - len(kept), **graded.model_dump(), "score": graded.score, "passes": graded.passes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("inner", "outer"))
    parser.add_argument("name")
    parser.add_argument("--data", type=Path, default=PRACTICE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.part == "inner":
        graded = inner.grade(
            load(args.name),
            [inner.Level(**x) for x in data["levels"]],
            [inner.Change(**x) for x in data["changes"]],
            [inner.Pick(**x) for x in data["picks"]],
        )
        result: dict[str, Any] = {"total": graded.total, **graded.model_dump()}
        print(json.dumps(result, ensure_ascii=False))
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            rows = list(pool.map(_one, [(args.name, fen) for fen in data["boards"]]))
        print("점수", round(mean(r["score"] for r in rows), 1), "통과", sum(r["passes"] for r in rows), "판", len(rows))
        print("담은 몫(가운데 값)", median(r["cover"] for r in rows), "숨긴 까닭", sum(r["hidden"] for r in rows))
        print("통과는 바꾸면 우세가 줄어든다는 뜻이지, 맞는 까닭이라는 뜻이 아닙니다(README의 첫머리).")
        result = {"rows": rows}
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
