"""수의 까닭을 설명하는 코드를 바깥 문제로 채점한다.

    python -m experiments.search_lab.external.run_eval --explainer <module:Class> --out result.json

- practice(기본): 문항마다 주제를 맞혔는지까지 모두 돌려준다. 몇 번이든 돌린다.
- sealed: 자료별 합계만. SEARCH_LAB_EXTERNAL_KEY와 --allow-sealed가 있어야 하고, 봉인한 문항 한 벌에 한 번만 실행한다.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from experiments.search_lab.external import bank, futures
from experiments.search_lab.external.bank import Question, Source, Split
from experiments.search_lab.external.grade import TOP, Claim, Metrics, Row, names, relates, summarize
from experiments.search_lab.external.themes import THEMES
from experiments.search_lab.harness.resources import Engine, engine_path
from experiments.search_lab.harness_v2 import vault

LEDGER = Path(__file__).parent / "runs.jsonl"
TIMEOUT_S = 120.0
JUDGE_FILES = ("bank.py", "futures.py", "grade.py", "run_eval.py", "sources.py", "themes.py")


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    split: Split = args.split
    sealed = split == "sealed"
    if sealed and not args.allow_sealed:
        return _refuse("봉인된 문항은 한 번만 실행합니다. 정말 실행하려면 --allow-sealed를 함께 넘겨 주세요.")
    try:
        questions = bank.load(split, bank.take_key() if sealed else None)
    except vault.WrongKey as error:
        return _refuse(str(error))
    sha = bank.digest(questions)
    if sealed and sha in _runs():
        return _refuse("이 봉인 문항은 이미 실행했습니다. 새 문항이 필요합니다.")
    if sealed and (args.source or args.limit):
        return _refuse("봉인된 문항은 나누어 실행할 수 없습니다.")
    chosen = [q for q in questions if args.source in (None, q.source)]
    chosen = chosen[:: max(1, len(chosen) // args.limit)][: args.limit] if args.limit else chosen
    rows = run(args.explainer, chosen, args.workers, recheck=not args.no_recheck)
    parts: dict[str, Metrics] = {
        source: summarize(part) for source in get_args(Source) if (part := [r for r in rows if r.source == source])
    }
    report: dict[str, Any] = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "explainer": args.explainer,
        "split": split,
        "questions_sha256": sha,
        "judge_sha256": judge_digest(),
        "metrics": {name: m.model_dump(mode="json") for name, m in parts.items()},
        "themes": None if sealed else by_theme(rows),
        "rows": None if sealed else [_shown(r) for r in rows],
    }
    if sealed:
        with LEDGER.open("a", encoding="utf-8", newline="\n") as out:
            kept = {k: v for k, v in report.items() if k not in ("themes", "rows")}
            out.write(json.dumps(kept, ensure_ascii=False) + "\n")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n".join(table(name, m) for name, m in parts.items()))
    return 0


def run(spec: str, questions: Sequence[Question], workers: int = 1, *, recheck: bool = True) -> list[Row]:
    load_explainer(spec)  # 이름이 틀렸으면 여기서 바로 멈춘다
    parts = [list(questions[i::workers]) for i in range(workers)]
    if workers == 1:
        found = [_part(spec, parts[0], recheck)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(_part, [spec] * workers, parts, [recheck] * workers))
    by_id = {row.id: row for rows in found for row in rows}
    return [by_id[q.id] for q in questions]


def _part(spec: str, questions: Sequence[Question], recheck: bool) -> list[Row]:
    return asyncio.run(_answer_all(spec, questions, recheck))


async def _answer_all(spec: str, questions: Sequence[Question], recheck: bool) -> list[Row]:
    rows = []
    with Engine(hash_mb=futures.HASH_MB) as judge:
        async with StockfishEngine(engine_path()) as engine:
            explainer = load_explainer(spec)(engine)
            for question in questions:
                rows.append(await _answer(explainer, question, judge if recheck else None))
    return rows


async def _answer(explainer: Any, q: Question, judge: Engine | None) -> Row:
    mover = "white" if chess.Board(q.fen).turn else "black"
    base = {"id": q.id, "source": q.source, "theme": q.theme, "mover": mover}
    started = time.perf_counter()
    try:
        async with asyncio.timeout(TIMEOUT_S):
            answer = await explainer.explain(q.fen, q.move)
        spent = time.perf_counter() - started
        status, against, claims = read(answer, q)
    except Exception as error:  # 어떤 예외든 그 문항만 못 푼 것으로 세고 이어 간다
        spent = time.perf_counter() - started
        return Row.model_validate({**base, "status": "broken", "seconds": spent, "detail": repr(error)[:300]})
    if judge is not None and claims and against is not None:
        verdicts = futures.confirm(judge, q.fen, q.move, against, claims, f"judge:{q.id}")
        claims = [c.model_copy(update={"confirmed": v}) for c, v in zip(claims, verdicts, strict=True)]
    return Row.model_validate({**base, "status": status, "claims": claims, "seconds": spent, "detail": against or ""})


def read(answer: Any, q: Question) -> tuple[str, str | None, list[Claim]]:
    """답을 읽는다. 약속과 다르면 ValueError."""
    status = str(answer.verdict)
    if status not in ("explained", "unclear", "close"):
        raise ValueError(f"모르는 verdict: {status}")
    if status != "explained":
        return status, None, []
    board, against = chess.Board(q.fen), str(answer.against)
    if chess.Move.from_uci(against) not in board.legal_moves or against == q.move:
        raise ValueError(f"견줄 수 없는 수: {against}")
    claims = [_claim(reason, board) for reason in answer.reasons[:TOP]]
    if not claims:
        raise ValueError("explained인데 까닭이 없습니다")
    return status, against, claims


def _claim(reason: Any, board: chess.Board) -> Claim:
    plan = str(getattr(reason, "form", "")) == "plan"
    piece = getattr(reason, "piece", None)
    square = None if piece is None else str(piece.square)
    if square is not None and board.piece_at(chess.parse_square(square)) is None:
        raise ValueError(f"{square}에 기물이 없습니다")
    if plan and (square is None or reason.to is None):
        raise ValueError("plan에는 piece와 to가 있어야 합니다")
    return Claim.model_validate(
        {
            "form": "plan" if plan else "feature",
            "kind": None if plan else str(reason.kind),
            "side": str(reason.side),
            "good": True if plan else bool(reason.good),
            "after": str(reason.after),
            "piece": square,
            "to": str(reason.to) if plan else None,
        }
    )


def load_explainer(spec: str) -> Any:
    module, _, name = spec.partition(":")
    if not module or not name:
        raise ValueError(f"module:Class로 적어야 합니다: {spec!r}")
    return getattr(importlib.import_module(module), name)


def by_theme(rows: Sequence[Row]) -> dict[str, dict[str, object]]:
    found: dict[str, dict[str, object]] = {}
    for theme in dict.fromkeys(r.theme for r in rows):
        part = [r for r in rows if r.theme == theme]
        named = sum(names(r, theme) for r in part) if THEMES[theme].named else None
        found[theme] = {
            "title": THEMES[theme].title,
            "questions": len(part),
            "explained": sum(r.status == "explained" for r in part),
            "named": named,  # None이면 지금의 kind로는 이름을 말할 수 없는 주제
            "related": sum(relates(r, theme) for r in part),
        }
    return found


def _shown(row: Row) -> dict[str, object]:
    return row.model_dump(mode="json") | {
        "seconds": round(row.seconds, 2),
        "named": names(row, row.theme) if THEMES[row.theme].named else None,
        "related": relates(row, row.theme),
    }


def table(name: str, m: Metrics) -> str:
    def line(title: str, found: Any) -> str:
        return f"  {title} {found.rate:.1%} (바꾸어 끼우면 {found.shuffled:.1%}, 차이 {found.lift:+.1%} ± {found.error:.1%})"

    return "\n".join(
        (
            f"[{name}] {m.questions}문항: 설명 {m.explained}, 까닭 불분명 {m.unclear}, 차이 없음 {m.close}, 오류 {m.broken}",
            line("첫째 까닭이 주제의 이름:", m.named_first),
            line("셋 가운데 주제의 이름: ", m.named_any),
            line("이름이나 결과까지 넓게:  ", m.related_any),
            f"  (이름을 말할 수 있는 주제 {m.nameable}문항 기준. 넓게 본 값만 모든 문항)",
            f"  까닭 {m.claims}개(계획 {m.plans}개), 방향이 거꾸로 {m.backwards}개, "
            f"처음 보는 미래에서 확인 {m.confirmed_rate:.1%}({m.checked}개 가운데)",
            f"  시간 중앙값 {m.median_seconds:.1f}초, 가장 긴 것 {m.slowest_seconds:.1f}초",
        )
    )


def judge_digest() -> str:
    found = hashlib.sha256()
    for name in JUDGE_FILES:
        found.update((Path(__file__).parent / name).read_text(encoding="utf-8").encode())
    return found.hexdigest()


def _runs() -> set[str]:
    if not LEDGER.exists():
        return set()
    lines = LEDGER.read_text(encoding="utf-8").splitlines()
    return {str(json.loads(line)["questions_sha256"]) for line in lines if line.strip()}


def _refuse(why: str) -> int:
    print(why, file=sys.stderr)
    return 2


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="수의 까닭 설명을 바깥 문제로 채점")
    parser.add_argument("--explainer", required=True, help="module:Class")
    parser.add_argument("--split", choices=get_args(Split), default="practice")
    parser.add_argument("--allow-sealed", action="store_true", help="봉인된 문항을 한 번 실행한다")
    parser.add_argument("--source", choices=get_args(Source), help="한 자료만")
    parser.add_argument("--limit", type=int, default=0, help="고르게 이만큼만(빠른 확인용)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-recheck", action="store_true", help="처음 보는 미래에서 다시 확인하지 않는다")
    parser.add_argument("--out", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
