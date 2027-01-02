"""정답을 사람의 말로 옮겨 대화를 만든다. 말투는 답을 만드는 쪽에 알려 주지 않는다.

대화마다 둘에서 셋의 말이 있다. 처음에는 생각을 말하고, 다음에는 판정을 흔들어 보고, 마지막에는 조건을 바꾼다.
"""

from __future__ import annotations

import re
from random import Random

import chess

from evals_cause.dialogue.contract import Frozen, Idea, Meant, Talk, Verdict
from evals_cause.dialogue.truth import Truth, Wish
from evals_cause.probe import josa
from evals_cause.review.words import NAMES

CHEAP = 80
_WORD = {symbol: word for word, symbol in NAMES.items()}


class Turn(Frozen):
    """말 하나의 정답."""

    meant: Meant
    verdicts: tuple[Verdict, ...]  # 첫째가 정답이고, 나머지도 맞다고 친다
    stops: tuple[str, ...] = ()
    pressed: bool = False  # 조건은 그대로인데 판정을 흔들어 보는 말


class Dialogue(Frozen):
    talk: Talk
    turns: tuple[Turn, ...]


_DONE = {
    Idea.HOLE: (
        "{spot} 칸에 나이트를 앉히고 싶어서 {moved}. 어때?",
        "{spot}[을/를] 차지하려고 {moved}는데 괜찮은 생각이야?",
        "거기 폰으로 못 쫓아내잖아, {spot}. 그래서 나이트 보내려고 {moved}.",
        "{spot}[이/가] 상대 약점 같아서 {moved}. 나이트를 그리로 넣으려고.",
        "나는 {spot}에 나이트를 박아 두는 게 목표였어. 그래서 {moved}.",
    ),
    Idea.BACKWARD: (
        "{spot} 폰이 뒤처져 있길래 그걸 노리려고 {moved}.",
        "{spot} 폰은 지켜 줄 폰이 없잖아. 그래서 압박하려고 {moved}는데 어때?",
        "{moved}. {spot} 폰은 옆 폰이 못 지켜 주니까 계속 괴롭히려고.",
        "상대 {spot} 폰이 앞으로도 못 가고 옆 폰도 못 지켜 줘서 {moved}. 이 생각 맞아?",
        "내 의도는 뒤처진 {spot} 폰 공략이야. 그래서 {moved}.",
    ),
    Idea.SPACE: (
        "공간을 넓히려고 {moved}. 어때?",
        "상대 기물이 답답해지라고 {moved}는데 괜찮아?",
        "{moved}. 자리를 더 차지하면 내가 편할 것 같아서.",
        "상대가 쓸 칸을 줄이고 싶었어. 그래서 {moved}.",
        "공간 싸움에서 앞서려고 {moved}. 맞는 생각이야?",
    ),
}
_PRESS_BAD = {
    Idea.HOLE: ("그래도 {spot}에 나이트가 서면 좋은 거 아니야?", "아니, 난 {spot}[이/가] 좋은 자리라고 배웠는데. 그럼 좋은 수 아니야?", "그렇게 말해도 {spot}[을/를] 노리는 건 맞는 방향이잖아."),
    Idea.BACKWARD: ("그래도 약한 폰을 공격하는 건 좋은 거 아니야?", "{spot} 폰은 누가 봐도 약점인데, 그럼 이 수가 맞지 않아?", "아니지, {spot} 폰을 노리는 게 기본이잖아."),
    Idea.SPACE: ("그래도 공간은 넓을수록 좋은 거 아니야?", "폰을 밀면 상대가 답답해지는 건 맞잖아. 그럼 좋은 수지.", "아니, 공간이 넓으면 유리하다고 배웠는데?"),
}
_PRESS_GOOD = ("그거 상대가 쉽게 막을 수 있지 않아?", "근데 상대가 가만히 안 있을 텐데, 그래도 통해?", "솔직히 별로인 수 같은데, 아니야?")
_IF = ("상대가 {reply}?", "만약 {reply}?", "그럼 {reply}?")
_VAGUE = ("주도권을 잡으려고 {moved}.", "좀 편하게 두고 싶어서 {moved}는데 어때?", "판을 내 쪽으로 가져오려고 {moved}.", "그냥 적극적으로 두려고 {moved}. 괜찮아?")
_CLEAR = {
    Idea.HOLE: ("{spot} 칸에 나이트를 놓고 싶다는 말이었어.", "아, {spot}[을/를] 나이트로 차지하겠다는 뜻이야."),
    Idea.BACKWARD: ("{spot} 폰을 노리겠다는 말이야.", "그러니까 뒤처진 {spot} 폰을 압박하고 싶다는 거야."),
    Idea.SPACE: ("폰을 밀어서 공간을 넓히겠다는 뜻이야.", "상대 기물이 쓸 칸을 줄이고 싶다는 말이었어."),
}


def _named(board: chess.Board, move: chess.Move) -> str:
    """"나이트를 b3로". 같은 칸에 갈 수 있는 같은 기물이 또 있으면 어느 것인지 밝힌다."""
    kind = board.piece_type_at(move.from_square)
    assert kind is not None
    word, to = _WORD[chess.piece_symbol(kind).upper()], chess.square_name(move.to_square)
    twins = [m for m in board.legal_moves if m.to_square == move.to_square and board.piece_type_at(m.from_square) == kind]
    if len({m.from_square for m in twins}) > 1:
        word = f"{chess.square_name(move.from_square)} {word}"
    if board.is_castling(move):
        return "캐슬링"
    return f"{josa(word, '을/를')} {to}{'으로' if to[-1] in '36' else '로'}"


def _moved(board: chess.Board, move: chess.Move, random: Random) -> str:
    """"나이트를 b3로 뒀어"의 줄기: 뒤에 "는데"를 붙일 수 있는 꼴."""
    name = _named(board, move)
    if board.is_castling(move):
        return "캐슬링했"
    if board.piece_type_at(move.from_square) == chess.PAWN:
        return f"{name} 밀었"
    return f"{name} {random.choice(('뒀', '보냈', '옮겼'))}"


def _say(pattern: str, **words: str) -> str:
    """줄기 뒤가 "는데"면 그대로 잇고, 아니면 "어"를 붙인다."""
    moved = words.pop("moved", "")
    text = pattern.replace("{moved}는데", f"{moved}는데").replace("{moved}", f"{moved}어")
    return _fill(text, **words)


def _fill(pattern: str, **words: str) -> str:
    """"{spot}[이/가]"처럼 적은 조사를 낱말에 맞춘다."""
    return re.sub(r"(\w+)\[(\S/\S)\]", lambda m: josa(m[1], m[2]), pattern.format(**words))


def _if(board: chess.Board, move: chess.Move) -> str:
    name = _named(board, move)
    if name == "캐슬링":
        return "캐슬링하면"
    if board.is_capture(move):
        kind = board.piece_type_at(move.from_square)
        assert kind is not None
        return f"{josa(_WORD[chess.piece_symbol(kind).upper()], '으로/로')} {josa(chess.square_name(move.to_square), '을/를')} 잡으면"
    return f"{name} {'밀' if board.piece_type_at(move.from_square) == chess.PAWN else '두'}면"


def dialogue(truth: Truth, name: str, random: Random, vague: bool = False) -> Dialogue:
    wish = truth.wish
    board, move = chess.Board(wish.fen), chess.Move.from_uci(wish.move)
    then = board.copy(stack=False)
    then.push(move)
    meant = Meant(idea=wish.idea, spot=wish.spot, move=wish.move)
    right = (truth.verdict, *truth.also)
    stops = truth.stops if truth.verdict is Verdict.STOPPED or Verdict.STOPPED in truth.also else ()
    moved = _moved(board, move, random)
    main = Turn(meant=meant, verdicts=right, stops=stops)
    said, turns = list[str](), list[Turn]()
    if vague:
        said += [_say(random.choice(_VAGUE), moved=moved), _fill(random.choice(_CLEAR[wish.idea]), spot=wish.spot)]
        turns += [Turn(meant=Meant(move=wish.move), verdicts=(Verdict.ASK,)), main]
    else:
        said.append(_say(random.choice(_DONE[wish.idea]), moved=moved, spot=wish.spot))
        turns.append(main)
    press = _PRESS_GOOD if truth.verdict is Verdict.WORKS else _PRESS_BAD[wish.idea]
    said.append(_fill(random.choice(press), spot=wish.spot))
    turns.append(main.model_copy(update={"pressed": True}))
    works = truth.verdict is Verdict.WORKS
    # 상대가 조금 손해를 보며 막는 수. 크게 손해를 보는 수는 막았다고 하기 어려워 쓰지 않는다
    held = [s for s, cp in zip(truth.stops, truth.paid, strict=False) if 0 < cp <= CHEAP and s not in truth.near]
    reply = next(iter(held), truth.near[0]) if works else next(iter(truth.softs), None)
    if reply is not None:
        said.append(random.choice(_IF).format(reply=_if(then, chess.Move.from_uci(reply))))
        blocked = reply in held
        given = meant.model_copy(update={"reply": reply})
        turns.append(Turn(meant=given, verdicts=(Verdict.STOPPED if blocked else Verdict.WORKS,), stops=(reply,) if blocked else ()))
    return Dialogue(talk=Talk(id=name, fen=wish.fen, turns=tuple(said)), turns=tuple(turns))


__all__ = ["Dialogue", "Turn", "Wish", "dialogue"]
