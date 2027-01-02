"""오프닝의 수 하나를 설명한다. 이론에 있는 수인지, 왜 두는지, 꼭 그 수여야 하는지.

오프닝에서는 평가 차이가 작아서 엔진 점수로는 까닭이 드러나지 않는다. 대신 이름 붙은 변화들에서 되풀이되는 다음 수를
계획으로 보고, 지금 둔 수가 판에서 그 계획을 정말 가능하게 하는지 확인한다. 모든 것은 수순이 아니라 판으로 찾으므로,
순서가 달라도 같은 판이면 같은 설명이 나온다.

되풀이되는 비율은 이름 붙은 변화의 수로 센 것이지, 실제 대국에서 얼마나 두는지가 아니다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cache

import chess

from app.analyzer.fact_extractor import best_exchange
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.korean import josa
from experiments.review_loop.lexicon.line import Line
from experiments.review_loop.lexicon.moves import menaces
from experiments.review_loop.lexicon.openings import Game, Named, book
from experiments.review_loop.lexicon.word import (
    OPENINGS,
    Step,
    eul,
    eun,
    iga,
    me,
    piece,
)

CENTER = (chess.D4, chess.E4, chess.D5, chess.E5)
CLOSE, FORCED = 30, 60  # 센티폰. 이만큼 안이면 비슷하게 좋고, 이만큼 넘게 벌어지면 꼭 그 수여야 한다
AHEAD = 4  # 앞으로 몇 수까지를 계획으로 보나
nm = chess.square_name


@dataclass(frozen=True)
class Plan:
    """같은 판을 지나는 이름 붙은 변화들에서 되풀이되는 내 다음 수."""

    san: str
    move: chess.Move
    times: int
    lines: int

    @property
    def share(self) -> float:
        return self.times / self.lines


@cache
def _passing() -> dict[str, list[tuple[Named, int]]]:
    """판 → 그 판을 지나는 변화와, 몇 수째에 지나는지."""
    found: dict[str, list[tuple[Named, int]]] = {}
    for n in book().named.values():
        now = chess.Board()
        for i, uci in enumerate(n.moves):
            now.push_uci(uci)
            found.setdefault(now.epd(), []).append((n, i + 1))
    return found


def plans(after: chess.Board, side: chess.Color) -> list[Plan]:
    """이 판 다음에 side가 몇 수 안에 자주 두는 수."""
    counts: Counter[tuple[str, chess.Move]] = Counter()
    lines = 0
    for n, i in _passing().get(after.epd(), ()):
        rest = n.moves[i:]
        mine = rest[1 if after.turn is not side else 0 : 2 * AHEAD : 2]
        if len(mine) < 2:
            continue  # 짧은 변화는 다음 계획을 알려 주지 않는다
        lines += 1
        now = after.copy(stack=False)
        seen = set()
        for uci in rest[: 2 * AHEAD]:
            m = chess.Move.from_uci(uci)
            if now.turn is side and m not in seen:
                seen.add(m)
                counts[now.san(m).rstrip("+#"), m] += 1
            now.push(m)
    merged: dict[chess.Move, tuple[str, int]] = {}
    for (san, m), k in counts.items():
        was = merged.get(m, (san, 0))
        merged[m] = (was[0] if was[1] >= k else san, was[1] + k)
    return sorted((Plan(san, m, k, lines) for m, (san, k) in merged.items()), key=lambda p: -p.times)


# --- 이 수가 판에서 하는 일 ------------------------------------------------------------------


def _passed(b: chess.Board) -> chess.Board:
    other = b.copy(stack=False)
    other.turn, other.ep_square = not b.turn, None
    return other


def _loses(b: chess.Board, m: chess.Move) -> bool:
    """m을 두면 그 기물을 그냥 잃나."""
    then = b.copy(stack=False)
    then.push(m)
    return best_exchange(then, m.to_square) >= 80


def enables(b: chess.Board, m: chess.Move, plan: chess.Move) -> str | None:
    """m을 두어야 plan을 둘 수 있게 되나. 안 두었을 때와 두었을 때를 판에서 견준다."""
    then = b.copy(stack=False)
    then.push(m)
    later = _passed(then)
    if plan not in later.legal_moves or _loses(later, plan):
        return None
    now = b.copy(stack=False)
    kind = later.piece_type_at(plan.from_square)
    if plan not in now.legal_moves:
        if b.piece_at(plan.from_square) is None:
            return None  # 같은 기물을 한 번 더 움직이는 것뿐이다
        if later.is_castling(plan):
            left = [s for s in chess.SquareSet(chess.between(plan.from_square, chess.square(7 if plan.to_square > plan.from_square else 0, chess.square_rank(plan.from_square)))) if b.piece_at(s)]
            return "캐슬링할 길을 비워 줘요" if left == [m.from_square] else None
        return f"{piece(b, plan.from_square)}의 길을 열어 줘요" if kind in (chess.BISHOP, chess.ROOK, chess.QUEEN) else None
    if _loses(now, plan):
        return f"{eul(nm(plan.to_square))} 받쳐 줘요"
    if kind == chess.PAWN and plan.to_square in CENTER:
        def backed(x: chess.Board) -> bool:
            return bool(x.attackers(b.turn, plan.to_square) & x.pieces(chess.PAWN, b.turn))

        if backed(later) and not backed(now):
            return f"{nm(plan.to_square)}에서 잡혀도 폰으로 되잡을 수 있게 돼요"
    return None


def deeds(b: chess.Board, m: chess.Move) -> list[str]:
    """수가 바로 하는 일. 판에서 확인되는 것만."""
    s, then, side = Step(b, m), b.copy(stack=False), b.turn
    then.push(m)
    found = []
    if b.is_castling(m):
        return ["킹을 가운데에서 피하게 하고 룩을 꺼내요"]
    if b.is_capture(m):
        found.append(f"{eul(nm(m.to_square) + '의 ' + ('폰' if b.is_en_passant(m) else piece(b, m.to_square).split()[-1]))} 잡아요")
    kind = b.piece_type_at(m.from_square)
    hit = [t for t in menaces(s) if t in then.attacks(m.to_square)]
    if then.is_check():
        found.append("체크예요")
    elif hit:
        found.append(f"{eul(piece(then, hit[0]))} 공격해요")
    pinned = [t for t in then.attacks(m.to_square) & then.occupied_co[not side] if kind in (chess.BISHOP, chess.ROOK, chess.QUEEN) and then.is_pinned(not side, t) and not b.is_pinned(not side, t)]
    if pinned:
        sees = [nm(c) for c in CENTER if c in then.attacks(pinned[0])]
        found.append(f"{eul(piece(then, pinned[0]))} 핀으로 묶어요" + (f". 그 기물이 누르던 {iga('와 '.join(sees))} 가벼워져요" if sees else ""))
    saved = [t for t in chess.SquareSet(then.occupied_co[side] & ~then.kings) if t != m.to_square and best_exchange(_passed(b), t) >= 80 and best_exchange(then, t) < 80]
    if saved:
        found.append(f"공격받던 {eul(piece(then, saved[0]))} 지켜요")
    if kind == chess.PAWN and m.to_square in CENTER:
        found.append(f"폰으로 가운데 {eul(nm(m.to_square))} 차지해요")
    guards = [
        (t, x)
        for t in then.attacks(m.to_square) & then.occupied_co[not side] & ~then.pawns & ~then.kings
        for x in then.attacks(t) & then.occupied_co[not side]
        if t not in hit and then.attackers(side, x) and list(then.attackers(not side, x)) == [t]
    ]
    if guards:
        t, x = guards[0]
        found.append(f"{eul(piece(then, x))} 지키는 {eul(piece(then, t))} 노려요")
    fresh = [c for c in CENTER if c in then.attacks(m.to_square) and c not in b.attacks(m.from_square)]
    facing = [c for c in fresh if b.piece_at(c) == chess.Piece(chess.PAWN, not side)]
    if facing and kind == chess.PAWN:
        found.append(f"가운데 {nm(facing[0])} 폰에 맞서요")
    elif fresh and not pinned:
        found.append(f"가운데 {eul(', '.join(nm(c) for c in fresh))} 눌러요")
    if kind == chess.PAWN and not found:
        shut = [(t, q) for t in then.attacks(m.to_square) for q in b.attackers(not side, t) if b.piece_type_at(q) in (chess.KNIGHT, chess.BISHOP) and b.piece_at(t) is None and not b.attackers(side, t) & b.pawns and chess.square_rank(t) in (3, 4) and t not in CENTER]
        if shut:
            who = list(dict.fromkeys(piece(b, q).split()[-1] for t, q in shut if t == shut[0][0]))
            found.append(f"{nm(shut[0][0])}에 {me(not side)}의 {iga('와 '.join(who) if who[0] == '나이트' else '과 '.join(who))} 편하게 오지 못하게 해요")
    return found


# --- 설명 ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    san: str
    cp: int
    name: str | None  # 그 수로 가는 이름
    known: bool


@dataclass(frozen=True)
class Told:
    game: Game
    lines: tuple[str, ...]

    def words(self) -> str:
        return "\n".join(self.lines)


def _title(b: chess.Board, m: chess.Move) -> str | None:
    then = b.copy(stack=False)
    then.push(m)
    n = book().name(then)
    return None if n is None else n.korean


def _place(g: Game) -> str:
    """어디에 이르렀고, 이 수가 이론에 있나."""
    b, m, last = g.boards[-2], g.moves[-1], g.boards[-1]
    san = b.san(m)
    here = book().name(last)
    if here is not None:
        text = f"{eun(san)} 이론에 있는 수예요. 여기서부터 {josa(here.korean, '이에요/예요')}."
    elif book().knows(last):
        text = f"{eun(san)} 이론에 있는 수예요. 지금까지는 {josa(g.name.korean, '이에요/예요')}." if g.name else f"{eun(san)} 이론에 있는 수예요."
    elif g.left is not None and g.left < len(g.moves) - 1:
        gone = g.boards[g.left].san(g.moves[g.left])
        text = f"{g.left // 2 + 1}수째 {gone}부터 이름 붙은 변화를 벗어났어요."
    else:
        text = f"{eun(san)} 이름 붙은 변화에 없는 수예요."
        if book().moves(b):
            text += f" 여기서 이론에 있는 수는 {josa(', '.join(b.san(chess.Move.from_uci(u)) for u, _ in book().moves(b)[:4]), '이에요/예요')}."
    for f in OPENINGS["transposition"].look(g):
        if here is not None:
            text += f" {f.why.split(' (')[0]}."
    return text


async def tell(engine: StockfishEngine, sans: str, depth: int = 16) -> Told:
    """처음부터 둔 수순의 마지막 수를 설명한다."""
    g = Game.of(sans)
    b, m, after = g.boards[-2], g.moves[-1], g.boards[-1]
    side = b.turn
    out = [_place(g)]

    # 왜 두나: 바로 하는 일과, 되풀이되는 계획 가운데 이 수 덕분에 할 수 있게 된 것
    did = deeds(b, m)
    ahead = [p for p in plans(after, side) if p.lines >= 5 and p.share >= 0.25]
    helped = [(p, why) for p in ahead if p.share >= 0.5 and (why := enables(b, m, p.move))]
    idea = [f"{d}." for d in did[:2]]
    if helped:
        p, why = helped[0]
        idea.append(f"{'그리고 다' if did else '다'}음에 {_san(p) + '하려는' if _san(p) == '캐슬링' else eul(_san(p)) + ' 두려는'} 수예요. {why}. 이 판을 지나는 변화 {p.lines}개 가운데 {p.times}개가 {AHEAD}수 안에 그렇게 해요.")
    elif rest := [p for p in ahead if "x" not in p.san][:2]:
        idea.append(f"그다음에는 {eul(', '.join(_san(p) for p in rest))} 많이 둬요(변화 {rest[0].lines}개 가운데 {', '.join(f'{p.times}개' for p in rest)}).")
    if idea:
        out.append("이 수의 아이디어: " + " ".join(idea))

    out.append(await _must(engine, b, m, depth))
    return Told(g, tuple(x for x in out if x))


def _san(p: Plan) -> str:
    return "캐슬링" if p.san.startswith("O-O") else p.san


async def _must(engine: StockfishEngine, b: chess.Board, m: chess.Move, depth: int) -> str:
    """꼭 이 수여야 하나."""
    fen, san = b.fen(), b.san(m)
    top = (await engine.analyze_position(fen, 5, depth=depth)).lines
    known = [u for u, _ in book().moves(b)][:8]
    asked = list(dict.fromkeys([m.uci(), *known]))
    scored = {x.move: x for x in (await engine.analyze_position(fen, len(asked), depth=depth, only=asked)).lines}
    scored |= {x.move: x for x in top if x.move not in scored}
    mine = scored[m.uci()]
    best = max(scored.values(), key=lambda x: x.score_cp)
    others = sorted((x for x in scored.values() if x.move != m.uci()), key=lambda x: -x.score_cp)
    if best.score_cp - mine.score_cp >= FORCED:
        why = Line.of(b, mine.pv[:8])
        lost = f" {eun(san)} {' '.join(_sans(b, mine.pv[:6])[1:])}로 이어져 {abs(why.gain) // 100}점을 잃어요." if why.gain <= -80 else ""
        return f"꼭 이 수여야 하나: 더 나은 수가 있어요. {iga(best.san)} {(best.score_cp - mine.score_cp) / 100:.1f}폰 더 좋아요.{lost}"
    if others and mine.score_cp - others[0].score_cp >= FORCED:
        text = f"꼭 이 수여야 하나: 네. 둘째로 좋은 {eun(others[0].san)} {(mine.score_cp - others[0].score_cp) / 100:.1f}폰 나빠요."
        line = Line.of(b, others[0].pv[:8])
        if line.gain <= -80:
            text += f" {' '.join(_sans(b, others[0].pv[:5]))}로 {abs(line.gain) // 100}점을 잃기 때문이에요."
        return text
    near = [x for x in others if mine.score_cp - x.score_cp <= CLOSE]
    named = [(x, _title(b, chess.Move.from_uci(x.move))) for x in near if x.move in known]
    shown = [f"{x.san}({t})" if t else x.san for x, t in sorted(named, key=lambda z: z[1] is None)[:3]]
    if shown:
        return f"꼭 이 수여야 하나: 아니요. {josa(', '.join(shown), '도/도')} 이론에 있고 평가가 {CLOSE / 100:.1f}폰 안에서 비슷해요."
    return f"꼭 이 수여야 하나: 아니요. {josa(', '.join(x.san for x in near[:3]), '도/도')} 평가가 비슷해요." if near else f"꼭 이 수여야 하나: {iga(san)} 가장 좋지만, 차이는 {(mine.score_cp - others[0].score_cp) / 100:.1f}폰이에요."


def _sans(b: chess.Board, pv: tuple[str, ...]) -> list[str]:
    now = b.copy(stack=False)
    return [now.san_and_push(chess.Move.from_uci(u)) for u in pv]


__all__ = ["Plan", "Told", "deeds", "enables", "me", "plans", "tell"]
