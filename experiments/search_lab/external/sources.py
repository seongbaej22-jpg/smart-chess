"""바깥 자료를 읽는다. 라이선스는 README.md에 적었다.

- STS: 원저자의 라이선스를 찾지 못해 국면을 저장소에 싣지 않는다. 문항에는 원래의 번호만 적고, 쓸 때 고정한 커밋에서
  받아 해시를 확인한다.
- Lichess 퍼즐: CC0. 고른 국면을 그대로 싣는다.
"""

from __future__ import annotations

import csv
import hashlib
import re
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple, TextIO

import chess

CACHE = Path(__file__).parent / "cache"
STS_COMMIT = "4e36977090c3a93ea57d5f34e13e42df422634d3"
STS_ROOT = f"https://raw.githubusercontent.com/fsmosca/STS-Rating/{STS_COMMIT}/"
STS_FILES = {  # 이름: (경로, SHA-256)
    "points": ("epd/STS1-STS15_LAN_v6.epd", "8638fdf0d0355cd498cb8002ca95feb7e9db0f5f6eb6fc9926be04a6e83673a6"),  # Stockfish 15가 다시 매긴 점수
    "original": ("STS1-STS15_LAN_v3.epd", "d7a33ae6cf2fb5f3f18ef1b904cca07dce2cd0458edcf60644f59d4d9e28c07b"),  # 원래의 정답
}
STS_THEMES = 15

# 묶은 주제: Lichess의 태그. 퍼즐 하나에 한 묶음의 태그만 있는 것을 고른다
LICHESS: dict[str, frozenset[str]] = {
    "fork": frozenset({"fork"}),
    "pin": frozenset({"pin"}),
    "skewer": frozenset({"skewer"}),
    "discovered": frozenset({"discoveredAttack", "discoveredCheck", "doubleCheck"}),
    "hanging": frozenset({"hangingPiece"}),
    "trapped": frozenset({"trappedPiece"}),
    "back_rank": frozenset({"backRankMate"}),
    "king_hunt": frozenset({"exposedKing", "kingsideAttack", "queensideAttack", "attackingF2F7"}),
    "advanced_pawn": frozenset({"advancedPawn", "promotion", "underPromotion"}),
    "deflection": frozenset({"deflection"}),
    "attraction": frozenset({"attraction"}),
    "remove_defender": frozenset({"capturingDefender"}),
    "interference": frozenset({"interference"}),
    "clearance": frozenset({"clearance"}),
    "intermezzo": frozenset({"intermezzo"}),
    "zugzwang": frozenset({"zugzwang"}),
    "x_ray": frozenset({"xRayAttack"}),
}
# 까닭이 아니라 국면이나 길이, 출처를 말하는 태그. 있어도 고르는 데 영향을 주지 않는다
NEUTRAL = frozenset(
    "opening middlegame endgame pawnEndgame knightEndgame bishopEndgame rookEndgame queenEndgame queenRookEndgame "
    "short long veryLong crushing advantage equality mate mateIn2 mateIn3 mateIn4 mateIn5 master masterVsMaster superGM "
    "sacrifice quietMove defensiveMove".split()
)
RATINGS = range(1400, 2401)  # 중급 이상
MIN_POPULARITY, MIN_PLAYS, MAX_DEVIATION = 90, 500, 90


class Found(NamedTuple):
    theme: str
    origin: str  # 원래 자료에서 부르는 이름
    fen: str
    move: str


def fetch_sts(folder: Path = CACHE) -> None:
    for name, (path, sha256) in STS_FILES.items():
        target = folder / f"sts_{name}.epd"
        if target.exists() and _sha256(target.read_bytes()) == sha256:
            continue
        with urllib.request.urlopen(STS_ROOT + path, timeout=60) as reply:
            body = bytes(reply.read())
        if _sha256(body) != sha256:
            raise ValueError(f"{path}의 내용이 고정해 둔 것과 다릅니다.")
        folder.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)


def sts(folder: Path = CACHE) -> dict[str, Found]:
    """원래의 정답과 다시 매긴 점수의 1위가 같은 국면만. 주제는 원래의 정답 수에 붙은 이름이기 때문이다."""
    points, original = (_epd(folder / f"sts_{name}.epd") for name in ("points", "original"))
    return {k: found for k, found in points.items() if original.get(k) == found}


def _epd(path: Path) -> dict[str, Found]:
    if not path.exists():
        raise FileNotFoundError("STS가 없습니다. python -m experiments.search_lab.external.build fetch를 먼저 실행해 주세요.")
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, moves = re.search(r'id "([^"]+)"', line), re.search(r'c9 "([^"]+)"', line)
        suite = name and re.match(r"STS\(v(\d+)\.\d+\)", name[1])
        if name and moves and suite:
            fen = " ".join(line.split()[:4]) + " 0 1"
            found[name[1]] = Found(f"sts{int(suite[1]):02d}", name[1], fen, moves[1].split()[0])
    return found


def lichess(rows: TextIO) -> Iterator[Found]:
    """많은 사람이 풀어 본 퍼즐 가운데, 주제가 하나로 뚜렷한 것."""
    for row in csv.DictReader(rows):
        theme = theme_of(frozenset(row["Themes"].split()))
        if (
            theme is None
            or int(row["Rating"]) not in RATINGS
            or int(row["Popularity"]) < MIN_POPULARITY
            or int(row["NbPlays"]) < MIN_PLAYS
            or int(row["RatingDeviation"]) > MAX_DEVIATION
        ):
            continue
        board, (blunder, answer, *_) = chess.Board(row["FEN"]), row["Moves"].split()
        board.push_uci(blunder)  # 퍼즐은 상대가 실수를 두기 전의 판에서 시작한다
        yield Found(theme, row["PuzzleId"], board.fen(), answer)


def theme_of(tags: frozenset[str]) -> str | None:
    motifs = tags - NEUTRAL
    held = [name for name, group in LICHESS.items() if motifs & group]
    return held[0] if len(held) == 1 and motifs <= LICHESS[held[0]] else None


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()
