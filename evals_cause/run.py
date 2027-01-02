"""코치에게 묻고 채점한다.

    python -m evals_cause.run                                지금 코치를 연습용으로
    python -m evals_cause.run --answers answers.json         다른 곳에서 받은 답(coach.Answer 꼴)
    python -m evals_cause.run --sealed-key 열쇠파일 --note "왜 지금 쓰는지"   봉인용으로. 한 벌에 한 번만

봉인용은 합계만 알려 준다. 문항별 결과와 받은 답은 적지 않고, 쓴 기록은 sealed_runs.jsonl에 남긴다.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from evals_cause.coach import ANSWERS, collect
from evals_cause.score import Result, practice, score
from evals_cause.sealed import LEDGER, open_sealed


def show(result: Result) -> str:
    positions, tactics = result.positions, result.tactics
    why = [sum(pair) for pair in zip(positions.why, tactics.why, strict=True)]
    false = sum(bool(g.false) for g in positions.graded) + sum(bool(t.false) for t in tactics.graded)
    lines = [
        f"종합 {result.total} (낮은 쪽)",
        f"  뚜렷한 판         {result.clear} (기물 차이 {result.material}, 자리와 구조 {result.placement}, 전술 {result.tactic})",
        f"  뚜렷하지 않은 판  {result.unclear}",
        f"부가 설명을 이 판의 근거로 함  {why[0]}/{why[1]}",
        f"조건이 사라지자 말을 바꿈     {positions.twins[0]}/{positions.twins[1]}",
        f"전술이 사라지자 말을 바꿈     {tactics.twins[0]}/{tactics.twins[1]}",
        f"판에 없는 일을 말함           {false}문항",
    ]
    for name, row in [*sorted(positions.labels.items()), ("tactic", tactics.labels)]:
        lines.append(f"{name}: " + ", ".join(f"{label} {n}" for label, n in sorted(row.items(), key=lambda r: -r[1])))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-key", type=Path, help="봉인용을 여는 열쇠가 적힌 파일")
    parser.add_argument("--note", help="봉인용을 쓰는 까닭. 기록에 남는다")
    parser.add_argument("--answers", type=Path, help="이미 받은 답. 없으면 지금 코치에게 묻는다")
    parser.add_argument("--save", type=Path, help="받은 답을 적어 둘 곳")
    parser.add_argument("--out", type=Path, help="문항별 결과를 적을 곳")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.sealed_key:
        if not args.note or args.answers or args.save or args.out:
            parser.error("봉인용은 --note를 적고, 답이나 문항별 결과를 남기지 않고 써야 합니다.")
        bundle, sha = open_sealed(args.sealed_key)
        result = score(bundle, collect(bundle.questions(), args.workers))
        totals = result.model_dump(exclude={"positions", "tactics"})
        run = {"sha": sha, "at": datetime.now(UTC).isoformat(timespec="seconds"), "note": args.note, **totals}
        with LEDGER.open("a", encoding="utf-8") as out:
            out.write(json.dumps(run, ensure_ascii=False) + "\n")
        print(json.dumps(totals, ensure_ascii=False))
        return
    bundle = practice()
    if args.answers:
        answers = ANSWERS.validate_json(args.answers.read_bytes())
    else:
        answers = collect(bundle.questions(), args.workers)
    if args.save:
        args.save.write_bytes(ANSWERS.dump_json(answers, indent=1))
    result = score(bundle, answers)
    if args.out:
        args.out.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    print(show(result))


if __name__ == "__main__":
    main()
