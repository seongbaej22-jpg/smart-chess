"""1층의 복기: 실수 하나를 네 칸으로 설명한 글과, 그것을 묻는 말.

글을 쓰는 방법은 ReviewWriter 하나로 갈아 끼운다. 지금은 experiments/review_loop가 찾은 구조를 쓴다.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Protocol, cast

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from app.coach import utterance as speech
from app.coach.questions import is_bare
from app.coach.review_cue import PARTS, ReviewCue, ReviewPart, ReviewStep
from app.core.schemas import AnalysisFactBundle, MoveGrade, Schema, UciMove

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STRUCTURE = ROOT / "experiments/review_loop/reports/round1.json"


class ReviewCell(Schema):
    """수순이 시작되는 국면은 칸마다 다르다.

    IDEA는 내가 한 수 쉰 국면, MISTAKE는 내 수를 둔 뒤, ANSWER와 GAIN은 내가 둘 차례인 국면이다.
    """

    text: str
    line: tuple[UciMove, ...] = ()


class WrittenReview(Schema):
    cells: dict[ReviewPart, ReviewCell]  # 쓰지 못한 칸은 없다
    best: UciMove | None = None


class GameMistake(Schema):
    """대국에서 찾은 내 실수."""

    ply: int  # 내가 둘 차례였던 국면까지 둔 수의 개수
    before: str  # 상대가 수를 두기 직전
    theirs: UciMove
    fen: str  # 상대 수 뒤, 내 차례
    mine: UciMove
    grade: MoveGrade


class PreparedReview(Schema):
    mistake: GameMistake
    review: WrittenReview
    mine: AnalysisFactBundle
    best: AnalysisFactBundle
    elapsed_ms: float

    def cell(self, part: ReviewPart) -> ReviewCell | None:
        return self.review.cells.get(part)


class ReviewWriter(Protocol):
    @property
    def name(self) -> str: ...

    async def write(
        self, engine: StockfishEngine, before: str, theirs: UciMove, mine: UciMove
    ) -> WrittenReview: ...


class LoopWriter:
    """experiments/review_loop의 구조로 쓴다. 다음 라운드의 구조는 JSON 파일만 바꾸면 된다."""

    def __init__(self, structure: Path = DEFAULT_STRUCTURE) -> None:
        # 실험 코드는 서버를 켤 때만 필요하다. 없어도 나머지 코치는 동작해야 한다
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))  # 다른 폴더에서 서버를 켜도 찾을 수 있게
        self._loop: Any = importlib.import_module("experiments.review_loop.structure")
        self._contract: Any = importlib.import_module("evals_cause.review.contract")
        self._structure = self._loop.Structure.model_validate(
            json.loads(structure.read_text(encoding="utf-8"))
        )
        self.name = f"{structure.stem} ({self._structure.key})"

    async def write(
        self, engine: StockfishEngine, before: str, theirs: UciMove, mine: UciMove
    ) -> WrittenReview:
        mistake = self._contract.Mistake(id="live", fen=before, theirs=theirs, mine=mine)
        found = await self._loop.write(self._structure, mistake, engine)
        cells = {
            part: ReviewCell(text=cell.text, line=cell.line)
            for part in PARTS
            if (cell := getattr(found, part.value)) is not None
        }
        return WrittenReview(cells=cells, best=found.best)


def load_writer() -> ReviewWriter | None:
    """REVIEW_WRITER(모듈:만드는 함수)가 있으면 그것을, 없으면 REVIEW_STRUCTURE의 구조를 쓴다."""
    spec = os.environ.get("REVIEW_WRITER")
    try:
        if spec:
            module, _, name = spec.partition(":")
            return cast(ReviewWriter, getattr(importlib.import_module(module), name)())
        return LoopWriter(Path(os.environ.get("REVIEW_STRUCTURE") or DEFAULT_STRUCTURE))
    except (ImportError, AttributeError, OSError, ValueError):
        logger.exception("복기 설명 생성기를 불러오지 못했습니다. 복기는 수의 팩트로만 설명합니다")
        return None


def legal_line(board: chess.Board, line: tuple[UciMove, ...], limit: int) -> tuple[UciMove, ...]:
    """board에서 차례로 둘 수 있는 앞부분."""
    board, kept = board.copy(stack=False), []
    for uci in line[:limit]:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            break
        board.push(move)
        kept.append(uci)
    return tuple(kept)


# --- 복기를 묻는 말 -------------------------------------------------------------------


_START = re.compile(r"복기|(?:내|제)\s?실수|실수.*(?:찾아|짚어|보여|알려|몇)|어디서\s?(?:잘못|실수|졌|망)")
_NEXT = re.compile(r"다음\s?(?:실수|장면|거|것|문제)|(?:다음|그다음)으로|넘어가")
_PREVIOUS = re.compile(r"(?:이전|앞|아까)(?:의)?\s?(?:실수|장면)|앞으로\s?돌아가")
_AGAIN = re.compile(r"다시\s?(?:한\s?번\s?)?(?:설명|보여|말해|알려|복기)|처음부터.*(?:설명|보여|말해)")
_THEIR = re.compile(r"상대|쟤|걔|저쪽|흑|백")
_AIM = re.compile(
    r"왜|의도|아이디어|노리|노려|노린|목적|생각|계획|뭐\s?(?:하|할|한)|뭘\s?(?:하|할|한|노)|무슨\s?수"
)
_MISTAKE = re.compile(
    r"왜\s?(?:실수|안\s?(?:돼|되|좋)|나빠|나쁜|별로|틀)|실수(?:야|인|지|였)|뭐가\s?(?:잘못|문제|나빠|나쁜|안\s?좋)|"
    r"(?:내|제|내가\s?둔)\s?수(?:는|가|를)?.*(?:왜|뭐|어때|나빠|나쁜|문제)"
)
_ANSWER = re.compile(
    r"(?:뭘|뭐를|뭐|무엇을|어떻게|어디에?|어디로)\s?(?:뒀|둬|두|했|해야|막|하면|할)|추천|정답|최선|좋은\s?수"
)
_GAIN = re.compile(
    r"(?:뭐가|뭘|무엇을|어디가)\s?(?:더\s?)?(?:좋|얻|나아|달라)|왜\s?(?:더\s?)?(?:좋|나은|나아|낫)|이득|이점|그래서\s?(?:뭐|좋)"
)


def read_review(text: str, cue: ReviewCue) -> ReviewStep | ReviewPart | None:
    """복기 장면을 옮기거나 네 칸 가운데 하나를 묻는 말. 미리 준비한 답이 있는 말만 읽는다."""
    text = text.strip()
    if cue.total == 0:
        return None
    if not cue.active:
        return ReviewStep.START if _START.search(text) and not speech.squares_in(text) else None
    if _PREVIOUS.search(text):
        return ReviewStep.PREVIOUS
    if _NEXT.search(text):
        return ReviewStep.NEXT
    if _AGAIN.search(text):
        return ReviewStep.AGAIN
    if is_bare(text):
        return _after(cue.last)
    squares = speech.squares_in(text)
    about_theirs = cue.theirs is not None and squares <= _squares(cue.theirs)
    about_mine = cue.mine is not None and squares <= _squares(cue.mine)
    if _THEIR.search(text) and not speech.mentions_me(text) and _AIM.search(text):
        return ReviewPart.IDEA if about_theirs else None
    if _MISTAKE.search(text):
        return ReviewPart.MISTAKE if about_mine else None
    if squares:
        return None  # 다른 칸을 콕 집었으면 그 수를 묻는 말이다
    if _GAIN.search(text) and (cue.last is ReviewPart.ANSWER or "추천" in text):
        return ReviewPart.GAIN
    if _ANSWER.search(text):
        return ReviewPart.ANSWER
    return ReviewStep.START if _START.search(text) else None


def _after(last: ReviewPart | None) -> ReviewPart | None:
    """네 칸을 다 들은 뒤의 '왜?'는 추천 수를 다른 수와 견주는 질문으로 넘긴다."""
    if last is None:
        return ReviewPart.IDEA
    rest = PARTS[PARTS.index(last) + 1 :]
    return rest[0] if rest else None


def _squares(uci: UciMove) -> frozenset[str]:
    return frozenset((uci[:2], uci[2:4]))
