"""봉인용을 열기 전에 저장소에 남기는 장부. 내용은 적지 않고, 나중에 바뀌지 않았다는 것을 확인할 지문만 적는다.

    python -m evals_cause.seals add 이름 봉인파일 --items 60 --line "통과 60%" --why "합격선의 근거" --truth "정답의 출처"
    python -m evals_cause.seals use 이름 봉인파일 --what "재는 커밋" --result "44/60"
    python -m evals_cause.seals overlap 봉인파일 연습파일 [연습파일 ...]     겹치는 판의 수만 알려 준다

- 합격선과 정답의 출처는 결과를 보기 전에 적는다. 결과를 본 뒤에 정한 합격선은 합격선이 아니다.
- 한 벌은 한 번만 쓴다. 적지 않은 파일이나 적은 뒤에 바뀐 파일은 쓸 수 없다.
- 봉인파일은 잠근 파일(vault)이어도 되고, 저장소 밖에 둔 원본이어도 된다. 겹침은 열린 파일에서만 센다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import chess
from pydantic import BaseModel, ConfigDict

BOOK = Path(__file__).with_name("seals.jsonl")
NEAR = 8  # 이보다 적은 칸만 다르면 같은 대국의 다른 장면이거나 거의 같은 판으로 본다
_FEN = re.compile(r"(?:[pnbrqkPNBRQK1-8]{1,8}/){7}[pnbrqkPNBRQK1-8]{1,8} [wb] \S+ \S+(?: \d+ \d+)?")


class Seal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    sha: str
    items: int
    line: str  # 합격선
    why: str  # 합격선의 근거
    truth: str  # 정답을 어디서 얻었나
    at: str
    used: str = ""  # 무엇을 쟀나. 비었으면 아직 안 썼다
    result: str = ""


class NotReady(ValueError):
    pass


def read(book: Path = BOOK) -> dict[str, Seal]:
    """이름마다 마지막 줄이 지금 상태다. 앞의 줄은 지우지 않는다."""
    rows = book.read_text(encoding="utf-8").splitlines() if book.exists() else []
    return {s.name: s for s in map(Seal.model_validate_json, rows)}


def add(seal: Seal, book: Path = BOOK) -> None:
    known = read(book)
    if seal.name in known:
        raise NotReady(f"{seal.name}은 이미 적혀 있습니다. 새로 만든 봉인용에는 새 이름을 붙입니다.")
    if any(s.sha == seal.sha for s in known.values()):
        raise NotReady("같은 파일이 다른 이름으로 적혀 있습니다.")
    _write(seal, book)


def use(name: str, sha: str, what: str, result: str, book: Path = BOOK) -> None:
    seal = read(book).get(name)
    if seal is None:
        raise NotReady(f"{name}은 적혀 있지 않습니다. 합격선과 지문을 먼저 적어야 합니다.")
    if seal.used:
        raise NotReady(f"{name}은 이미 썼습니다({seal.used}). 새 판으로 다시 만들어 주세요.")
    if seal.sha != sha:
        raise NotReady(f"{name}은 적은 뒤에 바뀌었습니다.")
    if not what or not result:
        raise NotReady("무엇을 쟀는지와 결과를 함께 적어야 합니다.")
    _write(seal.model_copy(update={"used": what, "result": result, "at": now()}), book)


def boards(text: str) -> list[str]:
    """파일의 모양과 상관없이 적힌 판을 모두 꺼낸다."""
    return list(dict.fromkeys(_FEN.findall(text)))


def overlap(sealed: Iterable[str], practice: Iterable[str]) -> tuple[int, int]:
    """연습용에 거의 같은 판이 있는 봉인용 판의 수, 봉인용 판의 수. 양쪽을 뒤집은 판도 본다."""
    seen = [_cells(chess.Board(f)) for f in practice]
    seen += [_cells(chess.Board(f).mirror()) for f in practice]
    mine = [_cells(chess.Board(f)) for f in sealed]
    return sum(any(_apart(a, b) < NEAR for b in seen) for a in mine), len(mine)


def _cells(board: chess.Board) -> tuple[chess.Piece | None, ...]:
    return tuple(board.piece_at(s) for s in chess.SQUARES)


def _apart(a: Sequence[chess.Piece | None], b: Sequence[chess.Piece | None]) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True))


def print_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write(seal: Seal, book: Path) -> None:
    with book.open("a", encoding="utf-8") as out:
        out.write(json.dumps(seal.model_dump(), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    for kind in ("add", "use", "overlap"):
        one = kinds.add_parser(kind)
        if kind != "overlap":
            one.add_argument("name")
        one.add_argument("sealed", type=Path)
        for option in {"add": ("line", "why", "truth"), "use": ("what", "result"), "overlap": ()}[kind]:
            one.add_argument(f"--{option}", required=True)
        if kind == "add":
            one.add_argument("--items", type=int, required=True)
        if kind == "overlap":
            one.add_argument("practice", type=Path, nargs="+")
    args = parser.parse_args()
    if args.kind == "add":
        add(Seal(name=args.name, sha=print_of(args.sealed), items=args.items, line=args.line, why=args.why, truth=args.truth, at=now()))
    elif args.kind == "use":
        use(args.name, print_of(args.sealed), args.what, args.result)
    else:
        known = [f for p in args.practice for f in boards(p.read_text(encoding="utf-8"))]
        near, total = overlap(boards(args.sealed.read_text(encoding="utf-8")), known)
        print(f"봉인용 판 {total}개 중 {near}개가 연습용과 거의 같습니다.")


if __name__ == "__main__":
    main()
