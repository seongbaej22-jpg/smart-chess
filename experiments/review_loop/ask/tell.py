"""잰 표를 말로 옮긴다. 처음 끊긴 고리부터 말하고, 그 까닭은 상대의 응수와 수순에서만 가져온다."""

from __future__ import annotations

import re

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, find_pins
from app.coach.korean import josa
from experiments.review_loop.ask import concept
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import Effect, Idea, Relation, done, said, wish
from experiments.review_loop.ask.facts import View
from experiments.review_loop.ask.terms import Checked
from experiments.review_loop.ask.weigh import Line, Link, Sheet
from experiments.review_loop.deeds import Does, deeds
from experiments.review_loop.evidence import Prize, after, haul, skip
from experiments.review_loop.outlook.see import names, side_name
from experiments.review_loop.words import given, kind_name, loses, piece, sent

_WEAK = (Does.OPEN, Does.TRADE, Does.LURE, Does.STOP)


def tell(sheet: Sheet, fresh: bool = True, again: bool = False, known: bool = False) -> str:
    """fresh면 들은 의도부터 체스의 말로 되짚는다. again이면 같은 주장을 다시 물은 것이다. known이면 그 약점은 앞에서 이미 설명했다."""
    claim, board = sheet.claim, sheet.claim.board
    if claim.move is None:
        return _plain(sheet)
    if sheet.broken is Link.LEGAL:
        move = chess.Move.from_uci(claim.move)
        return barred(board, board.piece_type_at(move.from_square) or chess.PAWN, move.to_square)
    told = [_meant(claim) if fresh else "다시 봐도 같아요." if again else "", _named(sheet, known) or _broken(sheet), _against_soft(sheet), _other(sheet)]
    return " ".join(t for t in told if t)


def _meant(claim: Claim) -> str:
    if claim.effect is None:
        return ""
    return f"{wish(claim.effect, claim.board)} 생각이군요."


def _named(sheet: Sheet, known: bool = False) -> str:
    """약한 칸, 뒤처진 폰, 공간이라는 이름을 댄 주장. 나머지는 _broken이 말한다."""
    claim, board, effect, mine = sheet.claim, sheet.claim.board, sheet.claim.effect, sheet.mine
    if effect is not None and effect.term is not None and claim.move is not None and mine is not None:
        return _termed(sheet, known)
    if effect is None or effect.idea is None or claim.move is None or mine is None:
        return ""
    foe, then = side_name(not board.turn), after(board, claim.move)
    soft = claim.reply is not None and sheet.soft is not None and mine.win - sheet.soft.win > 3
    if sheet.broken is Link.SEEN:  # 응수를 정해 물어도, 말과 판이 다르다는 것부터 말한다
        return f"{concept.unlike(then, effect)} {_broken(sheet) if soft else _also(sheet)}"
    if soft:
        return ""
    if effect.never or effect.relation is Relation.TAKES:
        return ""
    if sheet.broken is Link.LINKED:
        if effect.idea is Idea.SPACE:
            pawn = board.piece_type_at(chess.parse_square(claim.move[:2])) == chess.PAWN
            why = "폰이 아직 넷째 줄을 넘지 않아서 상대의 자리를 빼앗지 못해요" if pawn and sheet.at_once else "공간은 폰이 앞으로 나아가 상대 기물이 쓸 칸을 빼앗을 때 넓어지는데, 이 수는 그 일을 돕지 않아요"
            return f"그런데 {why}. {_also(sheet)}"
        if sheet.before:
            return f"그런데 이 수를 두지 않아도 {done(effect, board)} 수 있어요. 이 수가 그 일을 거들지는 않아요. {_also(sheet)}"
        return f"그런데 이 수를 두어도 그 일에 가까워지지 않아요. {_also(sheet)}"
    found = sheet.sign
    if found is None:
        return ""
    if sheet.broken is Link.HOLDS:
        assert sheet.answer is not None
        return f"뜻은 좋지만 {foe}이 {_go(then, sheet.answer)} {_undone(sheet, then)} {_level(sheet)}"
    if sheet.broken is Link.BEST:
        return f"뜻대로 할 수는 있어요. 하지만 {_loss(board, mine, sheet.foil or sheet.best)} {_level(sheet)}"
    if claim.reply is not None:
        return f"{foe}이 그렇게 받아도 통해요. {_changed(sheet, then)}{_still(sheet, then)}{_onward(sheet, then)}{_level(sheet)}"
    if known:
        return f"통하는 생각이에요. {_next(sheet, then)}{_matter(sheet)}{_level(sheet)}"
    return f"통하는 생각이에요. {concept.seen(then, found)} {_next(sheet, then)}{concept.remedy(then, found)} {_matter(sheet)}{_level(sheet)}"


def called(found: Checked, board: chess.Board) -> str:
    return found.mark.term.called(View(board, found.mark.square, found.mark.side))


def describe(found: Checked, board: chess.Board, full: bool = True) -> str:
    """확인한 용어를 말로: 맞으면 왜 맞고 그래서 무엇이 달라지는지, 틀리면 어디가 다른지."""
    term, who = found.mark.term, josa(called(found, board), "은/는")
    if not found.holds:
        return f"{who} {josa(term.name, '이/가')} 아니에요. {' '.join(f'{w}.' for w in found.why)}"
    told = [f"{who} {term.be}", *(found.why if full else found.why[:1]), found.so, _weighs(found) if full else ""]
    return " ".join(f"{t.removesuffix('.')}." for t in dict.fromkeys(told) if t)


def _weighs(found: Checked) -> str:
    """그것 하나만 없앤 판과 견준 차이."""
    size, side = found.matters, side_name(found.mark.side)
    if size is None:
        return ""
    if abs(size) < 30:
        return "다만 이것 하나로 형세가 크게 달라지지는 않아요"
    if found.mark.term.good is not None and found.mark.term.good != (size > 0):  # 이름은 맞아도 이 판에서는 거꾸로다
        return f"다만 이 판에서는 {'이점' if found.mark.term.good else '약점'} 노릇을 하지 않아요"
    much = "훨씬" if abs(size) >= 100 else "꽤" if abs(size) >= 50 else "조금"
    return f"이것이 없었다면 {side}의 형세가 {much} {'나빴을' if size > 0 else '좋았을'} 거예요"


def _termed(sheet: Sheet, known: bool) -> str:
    """체스 용어로 말한 주장. 공격하거나 잡는 일이면 용어만 확인하고, 나머지는 _broken이 말한다."""
    claim, board, effect, found = sheet.claim, sheet.claim.board, sheet.claim.effect, sheet.checked
    assert effect is not None and effect.term is not None and claim.move is not None
    then, name = after(board, claim.move), effect.term.name
    if sheet.broken is Link.SEEN:
        if found is None:
            return f"그런데 {chess.square_name(effect.square or 0)}에는 그렇게 부를 기물이 없어요. {_also(sheet)}"
        return f"그런데 {describe(found, board)} {_also(sheet)}"
    about = "" if found is None or not found.holds or known else describe(found, then)
    if effect.never:
        return ""
    if effect.relation is not Relation.BECOMES:
        return f"{_broken(sheet)} {about}" if sheet.broken is Link.WHOLE and about else ""
    foe = side_name(not board.turn)
    if sheet.broken is Link.LINKED and found is not None and sheet.at_once is False:
        if sheet.before:
            return f"그런데 그건 이미 그래요. {about} {_also(sheet)}" if found.holds else f"그런데 이 수를 두지 않아도 {done(effect, board)} 수 있어요. {_also(sheet)}"
        return f"그런데 이 수로는 {josa(name, '이/가')} 되지 않아요. {describe(found, then)} {_also(sheet)}" if not found.holds else ""
    if sheet.broken is Link.HOLDS and sheet.at_once and sheet.answer is not None:
        return f"그렇게 만들 수는 있지만, {foe}이 {_go(then, sheet.answer)} 바로 풀어 버려요. {_level(sheet)}"
    if sheet.broken is Link.BEST and sheet.mine is not None:
        return f"뜻대로 할 수는 있어요. 하지만 {_loss(board, sheet.mine, sheet.foil or sheet.best)} {_level(sheet)}"
    if sheet.broken is Link.WHOLE:
        later = "" if sheet.at_once or sheet.idle is None or (idle := skip(then)) is None else f"{side_name(board.turn)}은 다음에 {_go(idle, sheet.idle.moves[0])} 그렇게 만들려고 해요. "
        # 제 약점이 생기는지 물은 것이면 통한다고 반기지 않는다.
        mine = found is not None and found.holds and effect.term.good is False and found.mark.side == board.turn
        return f"{'네, 그렇게 돼요.' if mine else '통하는 생각이에요.'} {later}{about} {_level(sheet)}"
    return ""


def _changed(sheet: Sheet, then: chess.Board) -> str:
    """정해 준 응수가 하는 일. 무엇이 달라졌는지부터 말해야, 그래도 남는다는 말이 대답이 된다."""
    reply = sheet.claim.reply
    assert reply is not None
    found = [d for d in deeds(then, reply, side_name(not then.turn) + "의", line=sheet.mine.moves[1:] if sheet.mine else ()) if not d.faint and d.does not in _WEAK]
    return f"{josa(side_name(then.turn), '은/는')} {_go(then, reply)} {found[0].goal} 해요. " if found else ""


def _onward(sheet: Sheet, then: chess.Board) -> str:
    """그 응수 뒤에 이어 갈 수."""
    if sheet.follow is not None or sheet.mine is None or len(sheet.mine.moves) < 3:
        return ""
    met, mover = after(then, sheet.mine.moves[1]), side_name(not then.turn)
    told = _story(met, sheet.mine.moves[2:], met.turn, most=1)
    return f"{josa(mover, '은/는')} 이어서 {_tied(told)}. " if told else f"{josa(mover, '은/는')} 이어서 {_go(met, sheet.mine.moves[2])} 두면 돼요. "


def _still(sheet: Sheet, then: chess.Board) -> str:
    """상대가 받은 뒤에도 남는 것."""
    effect = sheet.claim.effect
    assert effect is not None and effect.square is not None and sheet.answer is not None
    met, me, cell = after(then, sheet.answer), side_name(effect.who), chess.square_name(effect.square)
    if sheet.follow is not None:
        goal = {Idea.HOLE: f"{josa(cell, '을/를')} 차지할", Idea.BACKWARD: "그 폰을 공격할", Idea.SPACE: "자리를 넓힐"}[effect.idea or Idea.HOLE]
        return f"{josa(me, '은/는')} 그래도 {_go(met, sheet.follow.moves[0])} {goal} 수 있어요. "
    left = {Idea.HOLE: f"{cell}에 자리 잡은 기물은 그대로예요", Idea.BACKWARD: "그 폰은 여전히 뒤처져 있고 공격받아요", Idea.SPACE: f"{cell} 폰은 그대로 버텨요"}
    return f"{left[effect.idea or Idea.HOLE]}. "


def plan(sheet: Sheet) -> str:
    """맞는 주장을 그 쪽의 계획으로 말한다: 보이는 것, 할 수 있는 일, 상대의 해결책, 중요한지."""
    claim, found = sheet.claim, sheet.sign
    assert claim.move is not None and claim.effect is not None and found is not None
    board, then = claim.board, after(claim.board, claim.move)
    me = josa(side_name(board.turn), "은/는")
    if claim.effect.idea is Idea.SPACE:
        return f"{me} {_go(board, claim.move)} 공간을 넓히려고 해요. {concept.seen(then, found)} {concept.remedy(then, found)} {_matter(sheet)}".strip()
    goal = f"{me} {_go(board, claim.move)} {'그 자리를 차지하려고' if claim.effect.idea is Idea.HOLE else '이 폰을 공격하려고'} 해요. " if sheet.at_once else f"{me} 먼저 {_go(board, claim.move)} 준비하려고 해요. "
    return f"{concept.seen(then, found)} {goal}{_next(sheet, then)}{concept.remedy(then, found)} {_matter(sheet)}".strip()


def _undone(sheet: Sheet, then: chess.Board) -> str:
    """상대의 응수가 어떻게 그 뜻을 푸는가."""
    effect, answer = sheet.claim.effect, sheet.answer
    assert effect is not None and answer is not None and effect.square is not None
    step, met = chess.Move.from_uci(answer), after(then, answer)
    cell = chess.square_name(effect.square)
    if step.from_square == effect.square:
        return "약점에서 벗어나요."
    if then.is_capture(step) and step.to_square in (effect.square, chess.parse_square((sheet.claim.move or "")[2:4])):
        return "그 일을 할 기물을 없애요." if effect.idea is not Idea.SPACE else "앞선 폰을 없애요."
    if met.is_check():
        return "체크하면 그럴 틈이 없어요."
    if effect.idea is Idea.SPACE:
        return f"{josa(cell, '을/를')} 흔들면 앞선 폰이 버티지 못해요."
    if met.attackers(not effect.who, effect.square) - then.attackers(not effect.who, effect.square):
        return f"{josa(cell, '을/를')} 지켜요."
    return "받으면 그 일을 이어 갈 틈이 없어요."


def _next(sheet: Sheet, then: chess.Board) -> str:
    """2. 그래서 할 수 있는 일."""
    effect = sheet.claim.effect
    assert effect is not None and effect.square is not None
    me, foe, cell = side_name(effect.who), side_name(not effect.who), chess.square_name(effect.square)
    idle = skip(then)
    if effect.idea is Idea.HOLE:
        if sheet.at_once:
            return f"{josa(piece(then, effect.square), '은/는')} 거기서 폰에 쫓기지 않고 {_eyes(then, effect)}. "
        if sheet.slow and idle is not None:
            return f"{josa(me, '은/는')} 이어서 {_go(idle, sheet.slow[0])} {cell}에 기물을 세우려고 해요. 서고 나면 폰에 쫓기지 않아요. "
        if sheet.idle is not None and idle is not None:
            return f"{josa(me, '은/는')} 다음에 {_go(idle, sheet.idle.moves[0])} 자리를 잡으려고 해요. 서고 나면 폰에 쫓기지 않아요. "
        return f"이 수는 {josa(cell, '을/를')} 함께 겨눠서, 기물이 거기 버티게 도와줘요. "
    if effect.idea is Idea.BACKWARD:
        guards = [s for s in then.attackers(not effect.who, effect.square) if then.piece_type_at(s) not in (chess.PAWN, chess.KING)]
        if sheet.at_once or sheet.idle is None:
            return f"이 폰을 공격하면 {foe}은 {josa(piece(then, guards[0]), '으로/로')} 계속 지켜야 해서 그 기물이 묶여요. " if guards else f"이 폰을 공격하면 {foe}은 기물을 써서 지켜야 해요. "
        assert idle is not None
        behind = "이 수는 공격에 힘을 보태요. " if sheet.before else ""
        return f"{behind}{josa(me, '은/는')} 다음에 {_go(idle, sheet.idle.moves[0])} 이 폰을 공격하려고 해요. "
    return "" if sheet.at_once or sheet.idle is None or idle is None else f"{josa(me, '은/는')} 다음에 {_go(idle, sheet.idle.moves[0])} 자리를 넓히려고 해요. "


def _eyes(then: chess.Board, effect: Effect) -> str:
    """거기 서서 무엇을 하나."""
    assert effect.square is not None
    foe = side_name(not effect.who)
    prey = sorted(then.attacks(effect.square) & then.occupied_co[not effect.who] & ~then.kings, key=lambda s: -PIECE_VALUES[then.piece_type_at(s) or chess.PAWN])
    if prey:
        return f"{foe}의 {josa(piece(then, prey[0]), '을/를')} 겨눠요"
    shut = [s for s in then.attacks(effect.square) if then.piece_at(s) is None and any(then.piece_type_at(a) not in (chess.PAWN, chess.KING) for a in then.attackers(not effect.who, s))]
    return f"{foe} 기물이 {josa(names(shut[:2]), '을/를')} 편히 못 쓰게 해요" if shut else "오래 버텨요"


def _matter(sheet: Sheet) -> str:
    """4. 정말 중요한가. 그 약점만 고친 판과 견준다."""
    if sheet.fixed is None or sheet.sign is None:
        return ""
    now, then = sheet.fixed
    what = {Idea.HOLE: "그 칸을 쫓을 폰이 있었다면", Idea.BACKWARD: "이 폰이 뒤처지지 않았다면", Idea.SPACE: "이 폰이 한 칸 뒤에 있었다면"}[sheet.sign.idea]
    if now >= 50 and now - then >= 0.8 * now:
        return f"{what} 우세가 거의 없었을 거예요. "
    if now >= 50 and now - then >= 0.4 * now:
        return f"{what} 우세가 절반쯤 줄었을 거예요. "
    if now - then >= 30:
        return f"{what} 형세가 더 나빴을 거예요. "
    return "다만 이것 하나로 형세가 크게 달라지지는 않아요. "


def _broken(sheet: Sheet) -> str:
    claim, board, effect, mine = sheet.claim, sheet.claim.board, sheet.claim.effect, sheet.mine
    assert claim.move is not None and mine is not None
    me, foe = side_name(board.turn), side_name(not board.turn)
    then = after(board, claim.move)
    if claim.reply is not None and sheet.soft is not None and mine.win - sheet.soft.win > 3:
        return f"{foe}이 그렇게 받으면 {_loss(then, Line(mine.moves[1:], -mine.cp), None)} {josa(standing(mine.cp, board.turn), '이/가')} 돼요."
    if sheet.broken is Link.WHOLE:
        good = "통하는 생각이에요." if effect is not None else "좋은 수예요."
        return f"{good} {_kept(sheet)}{_level(sheet)}"
    if sheet.broken is Link.BEST:
        able = "" if effect is None else "그렇게 막을 수는 있어요. 하지만 " if effect.never else "그렇게 할 수는 있어요. 하지만 "
        assert sheet.mine is not None
        return f"{able}{_loss(board, sheet.mine, sheet.foil or sheet.best)} {_level(sheet)}"
    assert effect is not None
    if sheet.broken is Link.LINKED:
        if effect.never:
            return f"그런데 {foe}은 지금도 그렇게 할 수 없어서, 막을 일이 아니에요. {_level(sheet)}"
        if sheet.before:
            return f"그런데 이 수를 두지 않아도 {done(effect, board)} 수 있어요. 이 수가 그 일을 거들지는 않아요. {_also(sheet)}"
        if sheet.slow:
            idle = then.copy(stack=False)
            idle.push(chess.Move.null())
            return f"그런데 {foe}이 가만히 있어도 한 수가 더 필요해요. 먼저 {_go(idle, sheet.slow[0])} 그다음에 이룰 수 있어요. {_level(sheet)}"
        return f"그런데 {foe}이 가만히 있어도 이 수로는 그렇게 되지 않아요. {_level(sheet)}"
    if sheet.broken is Link.WORTH:
        if effect.never:
            return f"막을 수는 있지만, {foe}이 그렇게 해도 {me}이 나빠지지 않아요. {_also(sheet)}"
        if sheet.at_once:
            return f"그런데 {foe}이 그대로 두어도 {me}이 이어서 얻는 것이 없어서, {foe}은 받아 줄 필요가 없어요. {_also(sheet)}"
        return f"이어서 그렇게 할 수는 있지만, 그럴 차례가 와도 {me}에게는 더 나은 일이 있어요. {_also(sheet)}"
    if effect.never:
        assert sheet.follow is not None
        return f"그런데 {foe}은 그래도 {given(then, sheet.follow.moves[0]).removesuffix('면')}ㄹ 수 있어요. {_level(sheet)}"
    assert sheet.answer is not None
    if effect.relation is Relation.TAKES and claim.move[2:4] == chess.square_name(effect.square or 0):
        back = f"{foe}이 {sent(then, sheet.answer).removesuffix('아')}아서 " if sheet.answer[2:4] == claim.move[2:4] else ""
        return f"{back}얻는 것이 남지 않아요. {_also(sheet)}"
    met, how = after(then, sheet.answer), _go(then, sheet.answer)
    why = _stopped(sheet, then, met)
    if sheet.best is not None and sheet.best.win - mine.win <= 3:
        return f"{foe}이 가만히 있으면 {done(effect, board)} 수 있어요. 그래서 {foe}은 {how} {why} 바로 이루지는 못해도, {foe}이 막느라 한 수를 쓰게 하는 좋은 수예요. {_level(sheet)}"
    rest = f"{_loss(board, mine, sheet.best)} {_level(sheet)}" if sheet.follow is None else _level(sheet)
    return f"{foe}이 가만히 있으면 {done(effect, board)} 수 있어요. 하지만 {foe}이 {how} {why} {rest}"


def _also(sheet: Sheet) -> str:
    """뜻은 이어지지 않아도 그 수가 좋은지 나쁜지."""
    assert sheet.mine is not None
    if sheet.lost <= 3:
        return f"그래도 수 자체는 괜찮아요. {_level(sheet)}"
    return f"{_loss(sheet.claim.board, sheet.mine, sheet.best)} {_level(sheet)}"


def _go(board: chess.Board, move: str) -> str:
    """'c8 비숍을 a6으로 보내고'가 아니라 이어 붙일 수 있는 '보내'."""
    text = sent(board, move).removesuffix("서")
    step = chess.Move.from_uci(move)
    pawn = board.piece_type_at(step.from_square) == chess.PAWN and not board.is_capture(step)
    return text.removesuffix("보내") + "밀어" if pawn and text.endswith("보내") else text


def _if(board: chess.Board, move: str) -> str:
    """'f1 룩을 c1로 보내면'. 캐슬링을 두 쪽으로 할 수 있으면 어느 쪽인지 밝힌다."""
    step = chess.Move.from_uci(move)
    if board.is_castling(step) and sum(board.is_castling(m) for m in board.legal_moves) > 1:
        return f"{'킹' if board.is_kingside_castling(step) else '퀸'}사이드로 캐슬링하면"
    text = given(board, move)
    pawn = board.piece_type_at(step.from_square) == chess.PAWN and text.endswith("보내면")
    return text.removesuffix("보내면") + "밀면" if pawn else text


def _stopped(sheet: Sheet, then: chess.Board, met: chess.Board) -> str:
    """상대의 응수가 어떻게 막는가."""
    effect = sheet.claim.effect
    assert effect is not None and sheet.answer is not None
    step = chess.Move.from_uci(sheet.answer)
    if sheet.follow is not None:
        bad = _loss(met, sheet.follow, sheet.there)
        return f"받아요. 그래도 밀고 나가면 {bad}"
    if step.to_square == chess.parse_square((sheet.claim.move or "")[2:4]) and then.is_capture(step):
        return "그 일을 할 기물을 없애요."
    if step.from_square == effect.square:
        return "피해요."
    if effect.square is not None and met.color_at(effect.square) == met.turn ^ True and met.attackers(not met.turn, effect.square) - then.attackers(not met.turn, effect.square):
        return f"{josa(piece(met, effect.square), '을/를')} 지켜요."
    if effect.square is not None and met.piece_at(effect.square) is None and step.to_square in met.attackers(not met.turn, effect.square):
        return f"{josa(chess.square_name(effect.square), '을/를')} 지켜요."
    if met.is_check():
        return "체크하면 그럴 틈이 없어요."
    return "받으면 더는 그렇게 할 수 없어요."


def _story(board: chess.Board, line: tuple[str, ...], actor: chess.Color, most: int = 2) -> list[str]:
    """수순에서 actor가 하는 일을 차례로, '…려고'나 '…잡아'로. 판에서 확인되는 일만 대고, 하는 일이 없는 수는 건너뛴다."""
    told: list[str] = []
    passed: dict[int, int] = {}  # 까닭 없이 건너뛴 수로 옮겨 간 기물: 지금 칸 → 사람이 보고 있는 판의 칸

    def seen(text: str, spot: int) -> str:
        """사람이 보는 판에서 그 기물이 있는 칸으로 부른다."""
        if spot not in passed or (kind := board.piece_type_at(spot)) is None:
            return text
        now, was, here = piece(board, spot), f"{chess.square_name(passed[spot])} {kind_name(kind)}", chess.square_name(spot)
        return text.replace(josa(now, "을/를"), f"{josa(was, '을/를')} {josa(here, '을/를')} 거쳐", 1).replace(josa(now, "으로/로"), f"{josa(was, '을/를')} {josa(here, '으로/로')} 옮겨", 1)

    for n, uci in enumerate(line[:7]):
        if board.turn == actor and len(told) < most:
            move = chess.Move.from_uci(uci)
            if board.is_capture(move):
                back = chess.Move.from_uci(line[n + 1]) if n + 1 < len(line) else None
                prey = board.piece_type_at(move.to_square)
                if back is not None and back.to_square == move.to_square and prey == board.piece_type_at(move.from_square) and prey is not None:
                    told.append(f"{josa(kind_name(prey), '을/를')} 맞바꾸려고")
                elif n and chess.Move.from_uci(line[n - 1]).to_square == move.to_square:
                    told.append(f"{josa(piece(board, move.from_square), '으로/로')} 되잡아")
                else:
                    told.append(seen(sent(board, uci), move.from_square))
            else:
                found = [d for d in deeds(board, uci, side_name(not actor) + "의", line=line[n:]) if not d.faint and d.does not in _WEAK]
                if found:
                    told.append(f"{seen(_go(board, uci), move.from_square)} {found[0].goal}")
                elif not board.is_castling(move):
                    passed[move.to_square] = passed.pop(move.from_square, move.from_square)
        board = after(board, uci)
    return told


def _tied(told: list[str]) -> str:
    """'…쫓고, 이어서 …공격하려고 해요'."""
    first = [t.removesuffix("아") + "고" if t.endswith("잡아") else re.sub(r"(?:(?<=[쫓막겁끊])으)?려고$", "고", t) for t in told[:-1]]
    last = told[-1] + ("요" if told[-1].endswith("잡아") else " 해요")
    return ", 이어서 ".join([*first, last])


def _loss(board: chess.Board, line: Line, against: Line | None) -> str:
    """line이 나쁜 까닭. board는 line을 시작하는 판이고, 묻는 쪽이 둘 차례다."""
    side, foe = board.turn, side_name(not board.turn)
    got = haul(board, line.moves, not side, max_plies=9)
    if got is not None and got.prize is Prize.MATE:
        return f"{foe}이 메이트해요."
    if got is not None and got.prize is Prize.MATERIAL:
        return f"{side_name(side)}은 {loses(board, got)}."
    story = _story(after(board, line.moves[0]), line.moves[1:], not side)
    if len(story) == 1 and story[0].endswith("되잡아"):  # 되잡는다는 말만으로는 무엇을 잃는지 알 수 없다
        better = "" if against is None or not against.moves or against.moves[0] == line.moves[0] else f" 먼저 {_if(board, against.moves[0])} 생길 이점을 놓쳐요."
        return f"{foe}이 {_tied(story)}. 서로 잡고 나면 {side_name(side)}에게 남는 이득이 없어요.{better}"
    return f"{foe}이 {_tied(story)}." if story else f"{foe}이 더 좋아져요." if against is None or line.cp < 0 else f"{side_name(side)}의 이점이 줄어요."


def _kept(sheet: Sheet) -> str:
    """맞는 주장에서, 상대가 받아도 남는 것."""
    claim, mine = sheet.claim, sheet.mine
    assert claim.move is not None and mine is not None
    board, then = claim.board, after(claim.board, claim.move)
    if sheet.at_once and sheet.idle is not None and sheet.idle.moves:
        idle = skip(then)
        assert idle is not None
        got = haul(idle, sheet.idle.moves, board.turn, max_plies=5)
        gain = "" if got is None or got.prize is not Prize.MATERIAL else f"그대로 두면 {side_name(then.turn)}은 {loses(idle, got)}. "
        return f"{gain}{_answered(sheet, then)}"
    story = _story(board, mine.moves, board.turn)
    return f"{side_name(board.turn)}이 {_tied(story)}. " if story and claim.effect is None else ""


def _answered(sheet: Sheet, then: chess.Board) -> str:
    return "" if sheet.answer is None else f"{side_name(then.turn)}은 {_go(then, sheet.answer)} 받는 것이 가장 나아요. "


def pawns(cp: int) -> str:
    return f"{abs(cp) / 100:.1f}폰"


def standing(cp: int, side: chess.Color) -> str:
    if abs(cp) < 20:
        return "거의 비슷한 판"
    good = side_name(side if cp > 0 else not side)
    if abs(cp) >= 9_000:
        return f"{good}이 메이트하는 판"
    return f"{good}이 {pawns(cp)}쯤 좋은 판"


def _level(sheet: Sheet) -> str:
    """견주는 수와 이 수의 형세."""
    board, mine, against = sheet.claim.board, sheet.mine, sheet.foil or sheet.best
    assert mine is not None and against is not None
    side = board.turn
    if against is mine or abs(against.cp - mine.cp) < 20 or abs(sheet.lost) <= 1.5:
        return f"이렇게 두면 {josa(standing(mine.cp, side), '이에요/예요')}."
    if against.cp > 20 and mine.cp > 20 and max(against.cp, mine.cp) < 9_000:
        return f"이 수를 두면 {side_name(side)}의 우세가 {pawns(mine.cp)}쯤이고, {_if(board, against.moves[0])} {pawns(against.cp)}쯤이에요."
    return f"{_if(board, against.moves[0])} {standing(against.cp, side)}인데, 이 수를 두면 {josa(standing(mine.cp, side), '이/가')} 돼요."


def _against_soft(sheet: Sheet) -> str:
    """상대의 응수를 정해 물었을 때, 상대에게 더 나은 응수가 있으면 말한다."""
    claim, soft, mine = sheet.claim, sheet.soft, sheet.mine
    if soft is None or mine is None or claim.move is None or len(soft.moves) < 2 or soft.moves[1] == claim.reply or mine.win - soft.win <= 3:
        return ""
    then = after(claim.board, claim.move)
    return f"{side_name(then.turn)}은 {_go(then, soft.moves[1])} 받는 편이 나아요. 그러면 {josa(standing(soft.cp, claim.board.turn), '이에요/예요')}."


def _other(sheet: Sheet) -> str:
    other, effect = sheet.other, sheet.claim.effect
    if other is None or effect is None:
        return ""
    board = sheet.claim.board
    if sheet.best is not None and sheet.best.moves[:1] == other.moves[:1]:
        return "그 수로도 같은 뜻을 이어 갈 수 있어요."
    return f"같은 뜻이라면 {_go(board, other.moves[0])} 두는 편이 나아요. 그러면 {josa(standing(other.cp, board.turn), '이에요/예요')}."


def _plain(sheet: Sheet) -> str:
    board, best = sheet.claim.board, sheet.best
    if best is None or not best.moves:
        return "이미 끝난 판이에요."
    return f"지금은 {josa(standing(best.cp, board.turn), '이에요/예요')}. {side_name(board.turn)}은 {_go(board, best.moves[0])} 두는 것이 가장 좋아요."


def barred(board: chess.Board, kind: chess.PieceType, spot: chess.Square) -> str:
    """둘 수 없는 까닭: 길이 막혔거나, 그리로 움직이지 못하거나, 킹이 위험해진다."""
    side, cell, name = board.turn, chess.square_name(spot), kind_name(kind)
    if board.color_at(spot) == side:
        return f"{cell}에는 {side_name(side)}의 {josa(piece(board, spot).split()[-1], '이/가')} 있어서 갈 수 없어요."
    pins = {chess.parse_square(p.pinned.square) for p in find_pins(board)}
    for origin in board.pieces(kind, side):
        if spot in board.attacks(origin) and kind != chess.PAWN:
            if board.is_check():
                return f"지금은 체크를 받고 있어서, 체크부터 막아야 해요. {josa(piece(board, origin), '은/는')} {josa(cell, '으로/로')} 갈 수 없어요."
            if origin in pins or board.is_pinned(side, origin):
                return f"{josa(piece(board, origin), '이/가')} 비키면 킹이 잡혀서, {josa(cell, '으로/로')} 갈 수 없어요."
            return f"{josa(cell, '은/는')} 상대가 지키고 있어서 킹이 갈 수 없어요."
    for origin in board.pieces(kind, side):
        empty = chess.Board(None)
        empty.set_piece_at(origin, chess.Piece(kind, side))
        if kind in (chess.BISHOP, chess.ROOK, chess.QUEEN) and spot in empty.attacks(origin):
            wall = next(s for s in sorted(chess.SquareSet.between(origin, spot), key=lambda s: chess.square_distance(origin, s)) if board.piece_at(s))
            return f"{josa(piece(board, origin), '이/가')} {josa(cell, '으로/로')} 가는 길을 {josa(piece(board, wall), '이/가')} 막고 있어요."
    if kind == chess.BISHOP and not any(_shade(s) == _shade(spot) for s in board.pieces(kind, side)):
        return f"{josa(cell, '으로/로')} 갈 수 있는 비숍이 없어요. 비숍은 처음 선 칸과 같은 색 칸으로만 다녀요."
    own = list(board.pieces(kind, side))
    if len(own) == 1 or kind == chess.BISHOP:
        near = next((s for s in own if kind != chess.BISHOP or _shade(s) == _shade(spot)), own[0])
        return f"{josa(piece(board, near), '은/는')} 지금 자리에서 {josa(cell, '으로/로')} 바로 갈 수 없어요."
    return f"지금 {josa(cell, '으로/로')} 바로 갈 수 있는 {josa(name, '이/가')} 없어요."


def _shade(square: chess.Square) -> bool:
    return square in chess.SquareSet(chess.BB_LIGHT_SQUARES)


__all__ = ["barred", "called", "describe", "plan", "said", "standing", "tell"]
