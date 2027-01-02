"""이름난 선수가 해설에서 댄 까닭을 맞히는지 본다.

python -m evals_cause.commentary.run 모듈:함수 [--data 파일] [--out 파일] [--workers N]
함수는 evals_cause.positional.run과 같다. 점수도 같은 방법(첫 까닭 100, 뒤 60, 덫 감점, 운을 뺌)이다.
다른 점은 까닭의 이름은 틀렸지만 해설에 나온 기물을 댄 답(near)을 점수에 넣지 않고 따로 센다는 것이다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evals_cause.positional.grade import ANY, Item, Report, names, report
from evals_cause.positional.run import _told
from evals_cause.worth.changes import Reason

PRACTICE = Path(__file__).with_name("practice.json")  # 1930년 이전의 책
MODERN = Path(__file__).with_name("practice_modern.json")  # 엔진이 나온 뒤의 해설


class Passage(BaseModel):
    """해설의 한 대목. source_line은 book의 공개 텍스트에서 그 대목이 시작하는 줄, after는 어느 수 뒤인지이다."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    theme: str
    annotator: str
    book: str
    url: str
    after: str
    source_line: int | None  # 대국마다 링크가 따로 있는 현대 해설에는 없다
    fen: str
    better: str
    cp: tuple[int, int]
    named: tuple[Reason, ...]
    related: tuple[str, ...]
    decoy: tuple[Reason, ...]

    def item(self) -> Item:
        return Item(id=self.id, theme=self.theme, source=self.annotator, fen=self.fen, truth=self.named, decoy=self.decoy)

    def near(self, told: Sequence[Reason]) -> bool:
        squares = {*self.related, *(s for r in self.named for s in r.squares)}
        return bool(told) and not names(told[0], self.named) and bool(squares) and names(told[0], (Reason(kind=ANY, squares=tuple(squares)),))


def load_passages(path: Path = PRACTICE) -> list[Passage]:
    return [Passage(**x) for x in json.loads(path.read_text(encoding="utf-8"))]


def grade(passages: Sequence[Passage], told: Mapping[str, Sequence[Reason]]) -> tuple[Report, int]:
    return report([p.item() for p in passages], told), sum(p.near(told[p.fen]) for p in passages)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--data", type=Path, default=PRACTICE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    passages = load_passages(args.data)
    with ProcessPoolExecutor(args.workers) as pool:
        said = list(pool.map(_told, [(args.name, p.fen) for p in passages]))
    graded, near = grade(passages, {fen: reasons for fen, _, reasons in said})
    print("점수", graded.total, "| 까닭의 이름까지 맞음", graded.passed, "| 기물만 맞음", near, "| 판", graded.items)
    for theme, (points, passed, count) in graded.themes.items():
        print(f"  {theme}: {points} ({passed}/{count})")
    print("해설자별", graded.sources, "덫에 걸림", graded.trapped)
    if args.out:
        texts = {fen: {"text": text, "reasons": [r.model_dump() for r in reasons]} for fen, text, reasons in said}
        args.out.write_text(json.dumps({**graded.model_dump(), "near": near, "said": texts}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
