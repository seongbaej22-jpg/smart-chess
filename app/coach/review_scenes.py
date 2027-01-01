"""준비한 복기를 판에서 보여 줄 장면으로 옮긴다: 짚기 → 상대의 아이디어 → 내 수 → 추천 수 → 얻는 것 → 정리."""

from __future__ import annotations

from collections.abc import Sequence

import chess

from app.coach.llm_client import FallbackRuleCoach
from app.coach.moves import as_noun, leds, view_move
from app.coach.review import PreparedReview, legal_line
from app.coach.review_cue import ReviewPart
from app.coach.scenes import Scene, beats_of
from app.coach.schemas import BeatRequest, CoachTool
from app.core.schemas import AnalysisFactBundle, Beat, HighlightTone, UciMove

IDEA_PLIES = 5
REPLY_PLIES = 4
NO_IDEA = "상대의 이 수에서는 바로 노리는 것을 찾지 못했어요."
CLOSING = "여기서 다른 수를 둬 보거나, 궁금한 것을 물어보세요."


def opening(prepared: PreparedReview, number: int, total: int) -> Scene:
    mistake = prepared.mistake
    view = view_move(chess.Board(mistake.before), mistake.theirs)
    count = f"실수 {total}개 중 {number}번째예요. " if total > 1 else ""
    lit = leds(view.squares, HighlightTone.THREAT)
    return Scene((Beat(speak=f"{count}상대가 방금 둔 수는 {as_noun(view, past=True)}예요.", highlight=lit),))


def closing(prepared: PreparedReview) -> Scene:
    best = prepared.best.move
    return Scene((Beat(speak=CLOSING, highlight=leds((best[:2], best[2:4]), HighlightTone.GOOD)),))


def review_scenes(
    prepared: PreparedReview, parts: Sequence[ReviewPart]
) -> list[tuple[ReviewPart, Scene]]:
    """쓰지 못한 칸은 수의 팩트로 대신한다. 하나만 물었는데 대신할 것도 없으면 모른다고 말한다."""
    found = []
    for part in parts:
        after_answer = part is ReviewPart.GAIN and ReviewPart.ANSWER in parts
        if (scene := _scene(prepared, part, after_answer, stay=ReviewPart.GAIN in parts)) is not None:
            found.append((part, scene))
    if not found and ReviewPart.IDEA in parts:
        theirs = prepared.mistake.theirs
        lit = leds((theirs[:2], theirs[2:4]), HighlightTone.THREAT)
        found.append((ReviewPart.IDEA, Scene((Beat(speak=NO_IDEA, highlight=lit),))))
    return found


def _scene(
    prepared: PreparedReview, part: ReviewPart, after_answer: bool, stay: bool
) -> Scene | None:
    board, cell = chess.Board(prepared.mistake.fen), prepared.cell(part)
    user, mine, best = board.turn, prepared.mistake.mine, prepared.best.move
    if part is ReviewPart.IDEA:
        if cell is None:
            return None
        theirs = prepared.mistake.theirs
        lit = leds((theirs[:2], theirs[2:4]), HighlightTone.THREAT)
        if board.is_check():
            return Scene(beats_of(cell.text, board, user=user, focus=lit))
        board.push(chess.Move.null())
        moves = legal_line(board, cell.line, IDEA_PLIES)
        return Scene(beats_of(cell.text, board, moves, user=user, focus=lit), passes=bool(moves))
    if part is ReviewPart.MISTAKE:
        if cell is None:
            return Scene(_from_facts(CoachTool.WHAT_IF_MOVE, prepared.mine))
        moves = _joined(board, mine, cell.line, REPLY_PLIES)
        return Scene(beats_of(cell.text, board, moves, user=user, first=HighlightTone.BAD))
    if part is ReviewPart.ANSWER:
        if cell is None:
            return Scene(_from_facts(CoachTool.SUGGEST_BEST, prepared.best))
        # 얻는 것까지 이어서 말할 때는 추천 수를 둔 판을 그대로 둔다
        return Scene(beats_of(cell.text, board, (best,), user=user), stay=stay and _gains(prepared))
    if cell is None:
        return None
    told = _told_plies(cell.text, cell.line) if cell.line[:1] == (best,) else 0
    moves = legal_line(board, cell.line, max(1, told)) or (best,)
    lit = leds((best[:2], best[2:4]), HighlightTone.GOOD)
    if after_answer and prepared.cell(ReviewPart.ANSWER) is not None:
        board.push_uci(best)
        return Scene(beats_of(cell.text, board, moves[1:], user=user, focus=lit))
    return Scene(beats_of(cell.text, board, moves, user=user, focus=lit))


def _gains(prepared: PreparedReview) -> bool:
    return prepared.cell(ReviewPart.GAIN) is not None


def _joined(
    board: chess.Board, first: UciMove, rest: tuple[UciMove, ...], limit: int
) -> tuple[UciMove, ...]:
    after = board.copy(stack=False)
    after.push_uci(first)
    return first, *legal_line(after, rest, limit)


def _told_plies(text: str, line: tuple[UciMove, ...]) -> int:
    """말에 나온 칸까지만 둔다. 말하지 않은 수까지 이어 두면 무엇을 보라는 것인지 흐려진다."""
    return max((n for n, uci in enumerate(line[:5], start=1) if n > 1 and uci[2:4] in text), default=0)


def _from_facts(tool: CoachTool, facts: AnalysisFactBundle) -> tuple[Beat, ...]:
    return FallbackRuleCoach().script(BeatRequest(tool=tool, facts=facts)).beats
