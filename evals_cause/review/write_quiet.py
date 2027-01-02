"""기물을 바로 잃지 않는 실수의 정답(Quiet)을 그대로 옮겨 쓴 복기. 채점기를 시험할 때의 바른 답이다."""

from __future__ import annotations

import chess

from evals_cause.probe import josa
from evals_cause.review.contract import Cell, Review
from evals_cause.review.facts import Fate, Way, passed
from evals_cause.review.quiet import Answer, Does, Effect, Quiet
from evals_cause.review.words import after
from evals_cause.review.write import call, to


def write_quiet(facts: Quiet) -> Review:
    now = chess.Board(facts.mistake.fen)
    now.push_uci(facts.mistake.theirs)
    later, reply, effect = after(now, facts.mistake.mine), facts.replies[0], facts.plan.effects[0]
    return Review(
        idea=Cell(text=_idea(passed(now), facts, effect), line=(facts.plan.move,)) if facts.has_idea else None,
        mistake=Cell(text=_mistake(now, later, facts, effect), line=facts.plan.line[:1]),
        answer=Cell(text=_answer(now, facts, reply, effect), line=reply.line[:1]),
        gain=Cell(text=_gain(now, later, facts, reply, effect)),
        best=reply.move,
    )


def wants(board: chess.Board, effect: Effect, mine: str = "내") -> str:
    """"f5 나이트를 쫓으려고", "e2 비숍을 e1 킹 앞에 묶으려고"."""
    first = effect.squares[0]
    spot = call(board, first) if board.piece_at(chess.parse_square(first)) else first
    return {
        Does.CHASE: lambda: f"{josa(spot, '을/를')} 쫓으려고",
        Does.PIN: lambda: f"{josa(spot, '을/를')} {call(board, effect.squares[-1])} 앞에 묶으려고",
        Does.CRAMP: lambda: f"{spot}의 갈 곳을 없애려고",
        Does.STOP: lambda: f"{first}에 못 가게 막으려고",
        Does.FILE: lambda: f"열린 {first[0]}파일을 차지하려고",
        Does.OPEN: lambda: f"{spot}의 길을 열려고",
        Does.KING: lambda: f"{josa(spot, '을/를')} 공격하려고",
        Does.STAY: lambda: f"{mine} 캐슬링을 막으려고",
        Does.PAWN: lambda: f"{first} 폰을 약하게 만들려고",
        Does.PASS: lambda: f"{first}에 막을 폰이 없는 통과한 폰을 만들려고",
        Does.POST: lambda: f"{first}에 폰으로 쫓을 수 없는 자리를 잡으려고",
    }[effect.does]()


def _idea(idle: chess.Board, facts: Quiet, effect: Effect) -> str:
    start, goal = facts.plan.move[:2], facts.plan.move[2:4]
    return f"상대는 {josa(call(idle, start), '을/를')} {to(goal)} 보내 {wants(idle, effect)} 해요."


def _mistake(now: chess.Board, later: chess.Board, facts: Quiet, effect: Effect) -> str:
    mine = call(now, facts.mistake.mine[:2])
    how = {
        Fate.LEFT: "움직인 수는 그걸 막지 못해서",
        Fate.HELPED: "움직인 수는 오히려 그걸 도와서",
        Fate.OWN: f"{to(facts.mistake.mine[2:4])} 옮겨서",
    }[facts.fate]
    return f"{josa(mine, '을/를')} {how} {_suffers(later, effect)}."


def _suffers(board: chess.Board, effect: Effect) -> str:
    first = effect.squares[0]
    spot = call(board, first) if board.piece_at(chess.parse_square(first)) else first
    return {
        Does.CHASE: f"{josa(spot, '이/가')} 쫓겨요",
        Does.PIN: f"{josa(spot, '이/가')} 묶여요",
        Does.CRAMP: f"{josa(spot, '이/가')} 갈 곳을 잃어요",
        Does.STOP: f"{first}에 못 가요",
        Does.FILE: f"{first[0]}파일을 빼앗겨요",
        Does.OPEN: f"{spot}의 길이 열려요",
        Does.KING: f"{josa(spot, '이/가')} 공격받아요",
        Does.STAY: "캐슬링을 못 해요",
        Does.PAWN: f"{first} 폰이 약해져요",
        Does.PASS: f"{first}에 통과한 폰이 생겨요",
        Does.POST: f"{first}에 쫓을 수 없는 기물이 자리를 잡아요",
    }[effect.does]


def _answer(now: chess.Board, facts: Quiet, reply: Answer, effect: Effect) -> str:
    goal = reply.move[2:4]
    castling = now.is_castling(chess.Move.from_uci(reply.move))
    put = "캐슬링하면" if castling else f"{josa(call(now, reply.move[:2]), '을/를')} {to(goal)} 옮기면"
    if facts.fate is Fate.OWN:
        return f"{put} {_spared(now, facts, effect)}."
    deed = {
        Way.FORCE: "체크라서 상대가 그 계획을 이어 갈 시간이 없어요",
        Way.BLOCK: "그 수를 막아요",
        Way.MOVE: "그 계획에서 먼저 피해요",
        Way.TAKE: "그 계획보다 먼저 기물을 잡아요",
        Way.COUNTER: "그 계획에 더 큰 위협으로 맞서요",
    }
    return f"{put} {deed[reply.ways[0]]}."


def _gain(now: chess.Board, later: chess.Board, facts: Quiet, reply: Answer, effect: Effect) -> str:
    return f"그러면 {_spared(now, facts, effect)}."


def _spared(now: chess.Board, facts: Quiet, effect: Effect) -> str:
    """그 일을 당하지 않는다는 말. 내 수로 옮겨 간 기물은 옮기기 전의 자리로 부른다."""
    first = effect.squares[0]
    first = facts.mistake.mine[:2] if first == facts.mistake.mine[2:4] else first
    spot = call(now, first) if now.piece_at(chess.parse_square(first)) else first
    return {
        Does.CHASE: f"{josa(spot, '이/가')} 안전해요",
        Does.PIN: f"{josa(spot, '이/가')} 안 묶여요",
        Does.CRAMP: f"{josa(spot, '이/가')} 갈 곳이 남아요",
        Does.STOP: f"{first}에 갈 수 있어요",
        Does.FILE: f"{first[0]}파일을 지켜요",
        Does.OPEN: f"{spot}의 길을 막아요",
        Does.KING: f"{josa(spot, '이/가')} 안전해요",
        Does.STAY: "캐슬링을 할 수 있어요",
        Does.PAWN: f"{first} 폰을 지켜요",
        Does.PASS: f"{first}에 통과한 폰이 못 생기게 막아요",
        Does.POST: f"{josa(first, '을/를')} 지켜요",
    }[effect.does]
