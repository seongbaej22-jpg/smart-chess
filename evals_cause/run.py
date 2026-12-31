"""코치에게 묻고 채점한다.

    python -m evals_cause.run                          지금 코치
    python -m evals_cause.run --answers answers.json   다른 곳에서 받은 답(coach.Answer 꼴)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evals_cause.coach import ANSWERS, collect
from evals_cause.grade import Report, report
from evals_cause.items import read

HERE = Path(__file__).parent


def show(result: Report) -> str:
    lines = [
        f"종합 {result.total} (낮은 쪽)",
        f"  핵심 원인이 뚜렷한 판  {result.clear} (기물 차이 {result.material}, 자리와 구조 {result.placement})",
        f"  뚜렷하지 않은 판       {result.unclear}",
        f"부가 설명을 이 판의 근거로 함  {result.why[0]}/{result.why[1]}",
        f"조건이 사라지자 말을 바꿈     {result.twins[0]}/{result.twins[1]}",
        f"그 칸에 없는 기물을 말함      {sum(bool(g.ghosts) for g in result.graded)}문항",
    ]
    for verdict, row in sorted(result.labels.items()):
        lines.append(f"{verdict}: " + ", ".join(f"{name} {n}" for name, n in sorted(row.items(), key=lambda r: -r[1])))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=HERE / "items.json")
    parser.add_argument("--answers", type=Path, help="이미 받은 답. 없으면 지금 코치에게 묻는다")
    parser.add_argument("--save", type=Path, help="받은 답을 적어 둘 곳")
    parser.add_argument("--out", type=Path, help="문항별 결과를 적을 곳")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = read(args.items)
    if args.answers:
        answers = ANSWERS.validate_json(args.answers.read_bytes())
    else:
        fens = {i.id: i.fen for i in items} | {f"{i.id}~": i.twin for i in items if i.twin}
        answers = collect(fens, args.workers)
    if args.save:
        args.save.write_bytes(ANSWERS.dump_json(answers, indent=1))
    twins = {key[:-1]: answer for key, answer in answers.items() if key.endswith("~")}
    result = report(items, answers, twins)
    if args.out:
        args.out.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    print(show(result))


if __name__ == "__main__":
    main()
