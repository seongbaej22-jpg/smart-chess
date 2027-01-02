"""수 하나가 판에서 바꾸는 것을 체스 용어로 말한다: 무엇을 하는 수인지, 어떤 모양이 생기고 없어지는지.

이름이 맞아도 형세를 바꾸지 않는 모양은 말하지 않는다.
"""

from __future__ import annotations

from app.coach.korean import josa
from experiments.review_loop.ask.acts import acts, changes, settled
from experiments.review_loop.ask.tell import called, describe
from experiments.review_loop.ask.weigh import Scales, Sheet


async def names(scales: Scales, sheet: Sheet, most: int = 2, least: int = 30) -> list[str]:
    """잰 수순의 첫 수를 부르는 말들. 앞의 것이 더 중요하다."""
    if sheet.mine is None or not sheet.mine.moves:
        return []
    board, line = sheet.claim.board, sheet.mine.moves
    told = [f"{josa(act.name, '이에요/예요')}. {act.text}." for act in acts(board, line[0], line)[:most]]
    new, gone = changes(board, line)
    then, found = settled(board, line), []
    for one, where in [*((n, then) for n in new), *((g, board) for g in gone)]:
        found_one = await scales.measured(where, one.mark)
        size, good = found_one.matters, one.mark.term.good
        if size is None or abs(size) < least or (good is not None and good != (size > 0)):
            continue
        ended = f"이 수로 {josa(called(one, board), '은/는')} {josa(one.mark.term.name, '을/를')} 벗어나요." if good is False else f"이 수로 {josa(called(one, board), '은/는')} 더는 {josa(one.mark.term.name, '이/가')} 아니에요."
        found.append((abs(size), describe(found_one, then) if where is then else ended))
    return told + [text for _, text in sorted(found, key=lambda f: -f[0])[:most]]


__all__ = ["names"]
