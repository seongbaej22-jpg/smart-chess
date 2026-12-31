"""어떤 수가 다른 수보다 왜 좋은지를, 두 수를 둔 뒤의 미래를 견주어 찾는다.

한 판만 보고 까닭을 대면, 그 수와 상관없이 원래 있던 특징을 까닭이라고 말하기 쉽다. 그래서 두 수를 각각
둔 뒤에 양쪽이 잘 두는 미래를 여러 갈래로 펼치고, 한쪽 미래에만 되풀이해 나타나는 특징만 까닭으로 삼는다.
(Explaining Chess and Go with Discovered Motifs, arXiv 2610.23166의 생각을 우리 탐지기로 옮긴 것이다.)

- 특징: position_factors가 찾는 요소와, 미래에 실제로 두어지는 수(이 수가 준비하거나 막는 계획).
- 방향: 좋은 수를 둔 쪽에 이로운 것이 그 수 뒤에 나타나거나, 해로운 것이 다른 수 뒤에 나타날 때만 센다.
- 뚜렷하지 않으면 기권한다. 두 수의 차이가 작으면 견줄 것이 없다고 답한다.
"""

from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange
from app.analyzer.position_factors import Factor, FactorKind, piece_ref, position_factors, side_of
from app.analyzer.stockfish_engine import StockfishEngine, load_board
from app.core.schemas import PieceKind, PieceRef, Schema, Side, Square, UciMove


# 한번 생기면 쉽게 없어지지 않는 요소
_LASTING = frozenset(
    {
        FactorKind.MATERIAL,
        FactorKind.ISOLATED_PAWN,
        FactorKind.DOUBLED_PAWN,
        FactorKind.BACKWARD_PAWN,
        FactorKind.PASSED_PAWN,
        FactorKind.PAWN_SHIELD,
        FactorKind.KING_CENTER,
        FactorKind.BISHOP_PAIR,
        FactorKind.BAD_BISHOP,
    }
)


@dataclass(frozen=True)
class ContrastConfig:
    root_depth: int = 12
    root_width: int = 6  # 견줄 수를 고를 때 보는 후보 수
    fan_depth: int = 8
    fan_width: int = 6  # 갈림길마다 펼치는 수
    fan_nodes: int = 6  # 수마다 펼치는 갈림길. 엔진을 이만큼 부른다
    step_cost_cp: int = 15  # 갈림길을 고를 때, 한 수 깊어지는 것을 이만큼 못한 수와 같게 친다
    window_cp: int = 60  # 최선보다 이만큼 넘게 나쁜 응수는 미래로 치지 않는다
    min_plies: int = 4
    max_plies: int = 9
    min_futures: int = 5
    min_gap_cp: int = 40  # 두 수의 차이가 이보다 작으면 견주지 않는다
    max_gap_cp: int = 400  # 이보다 훨씬 못한 수는, 견줄 만한 다른 수가 없을 때만 견준다
    # 한쪽 미래에 나타나고 다른 쪽에 나타나지 않는 비율의 작은 쪽. 미래가 적을수록 반반에 가깝게 낮춰 본다.
    # 폰의 모양이나 기물 수는 한번 생기면 오래가므로 문턱을 낮게, 기물의 자리와 계획은 높게 둔다.
    min_split: float = 0.9
    min_split_lasting: float = 0.75
    max_reasons: int = 3
    max_rivals: int = 3  # 까닭을 못 찾으면 그다음으로 나은 수와도 견준다. 하나 늘 때마다 엔진을 fan_nodes번 부른다


class ReasonForm(StrEnum):
    FACTOR = "factor"  # 판에 남는 특징
    PLAN = "plan"  # 미래에 두어지는 수


class After(StrEnum):
    MOVE = "move"  # 설명하는 수를 둔 뒤에 나타난다
    AGAINST = "against"  # 견준 수를 둔 뒤에 나타난다. 설명하는 수는 이것을 피한다


class Verdict(StrEnum):
    EXPLAINED = "explained"
    UNCLEAR = "unclear"  # 차이는 있지만 뚜렷한 까닭을 찾지 못했다
    CLOSE = "close"  # 비슷하게 좋은 수가 여럿이라 견줄 만한 차이가 없다


class MoveReason(Schema):
    form: ReasonForm
    kind: FactorKind | None = None  # form이 FACTOR일 때
    side: Side  # 특징을 가진 쪽, 또는 그 수를 두는 쪽
    good: bool  # side에게 이로우면 True
    after: After
    rate_move: float  # 설명하는 수를 둔 미래 가운데 이 특징이 나타난 비율
    rate_against: float
    piece: PieceRef | None = None  # 주인공 기물이 지금 선 자리
    to: Square | None = None  # form이 PLAN일 때 그 기물이 가는 칸
    takes: PieceKind | None = None  # form이 PLAN이고 거기서 상대 기물을 잡을 때, 그 기물
    squares: tuple[Square, ...] = ()
    factor: Factor | None = None  # 미래의 판에서 본 모습
    future_fen: str | None = None  # factor를 읽은 판
    gain_cp: int = 0  # kind가 MATERIAL일 때, 지금보다 더 얻는 기물 가치


class MoveReasons(Schema):
    fen: str
    move: UciMove
    against: UciMove | None  # 견준 수. 견줄 만한 수가 없으면 None
    gap_cp: int  # move가 against보다 좋은 정도. 음수면 against가 더 좋다
    verdict: Verdict
    reasons: tuple[MoveReason, ...] = ()
    futures: tuple[int, int] = (0, 0)  # 펼친 미래의 수


@dataclass(frozen=True)
class Trait:
    """미래의 판끼리 견줄 수 있게 이름 붙인 특징. 기물은 지금 선 칸으로 부른다."""

    form: ReasonForm
    name: str  # FactorKind 값, 또는 PLAN이면 가는 칸
    side: Side
    good: bool
    origin: Square | None = None

    def helps(self, side: Side) -> bool:
        return (self.side is side) == self.good


@dataclass(frozen=True)
class Future:
    line: tuple[UciMove, ...]  # 견주는 수 다음부터
    board: chess.Board
    traits: dict[Trait, Factor | None]
    takes: dict[Trait, PieceKind]  # PLAN 가운데 상대 기물을 잡는 수와, 그 기물


class MoveReasoner:
    def __init__(self, engine: StockfishEngine, config: ContrastConfig | None = None) -> None:
        self._engine = engine
        self.config = config if config is not None else ContrastConfig()

    async def explain(
        self, fen: str, move: UciMove, against: UciMove | None = None
    ) -> MoveReasons:
        """move가 against보다 왜 좋은지 찾는다. against가 없으면 뚜렷이 못한 수 가운데 가장 나은 것과 견준다."""
        board, config = load_board(fen), self.config
        root = await self._engine.analyze_position(
            fen, config.root_width, depth=config.root_depth
        )
        scores = {line.move: line.score_cp for line in root.lines}
        if move not in scores:
            scores[move] = await self._score(fen, move)
        if against is None:
            rivals = _rivals(scores, move, config)
            if not rivals:
                return MoveReasons(
                    fen=fen, move=move, against=None, gap_cp=0, verdict=Verdict.CLOSE
                )
        else:
            rivals = [against]
            if against not in scores:
                scores[against] = await self._score(fen, against)
        lines = {move: await self._lines(board, move)}
        answers = []
        for rival in rivals:
            gap = scores[move] - scores[rival]
            if abs(gap) < config.min_gap_cp:
                return MoveReasons(
                    fen=fen, move=move, against=rival, gap_cp=gap, verdict=Verdict.CLOSE
                )
            lines[rival] = await self._lines(board, rival)
            answers.append(self._weigh(fen, move, rival, gap, lines))
            if answers[-1].reasons:
                return answers[-1]
        return answers[0]

    def _weigh(
        self,
        fen: str,
        move: UciMove,
        against: UciMove,
        gap: int,
        lines: Mapping[UciMove, Sequence[Sequence[UciMove]]],
    ) -> MoveReasons:
        board = load_board(fen)
        better, worse = (move, against) if gap >= 0 else (against, move)
        ours, theirs = (
            _unfold_all(board, side, lines[side], (move, against), self.config)
            for side in (better, worse)
        )
        found = contrast(ours, theirs, side_of(board.turn), board, self.config)
        if gap < 0:  # 설명하는 수가 더 나쁜 쪽이다. 자리만 바꾸면 '왜 나쁜가'의 답이 된다
            found = [_swapped(reason) for reason in found]
        return MoveReasons(
            fen=fen,
            move=move,
            against=against,
            gap_cp=gap,
            verdict=Verdict.EXPLAINED if found else Verdict.UNCLEAR,
            reasons=tuple(found),
            futures=(len(ours), len(theirs)) if gap >= 0 else (len(theirs), len(ours)),
        )

    async def _score(self, fen: str, move: UciMove) -> int:
        found = await self._engine.analyze_position(
            fen, 1, depth=self.config.root_depth, only=[move]
        )
        return found.lines[0].score_cp

    async def _lines(self, root: chess.Board, move: UciMove) -> list[tuple[UciMove, ...]]:
        """move를 둔 뒤 양쪽이 잘 두는 갈래. 응수마다 엔진의 수순 하나를 갈래 하나로 삼는다."""
        config = self.config
        start = root.copy(stack=False)
        start.push_uci(move)
        lines: dict[tuple[UciMove, ...], None] = {}
        # 양쪽이 최선에 가깝게 두는 갈림길부터 펼친다. (못한 정도, 넣은 순서, 여기까지의 수순)
        waiting: list[tuple[int, int, tuple[UciMove, ...]]] = [(0, 0, ())]
        added = 0
        for _ in range(config.fan_nodes):
            if not waiting:
                break
            cost, _, path = heapq.heappop(waiting)
            board = start.copy(stack=False)
            for uci in path:
                board.push_uci(uci)
            if board.is_game_over():
                continue
            found = await self._engine.analyze_position(
                board.fen(), config.fan_width, depth=config.fan_depth
            )
            best = found.lines[0].score_cp
            for line in found.lines:
                worse = best - line.score_cp
                if worse > config.window_cp:
                    continue
                lines[(*path, *line.pv)] = None
                added += 1
                step = (cost + worse + config.step_cost_cp, added, (*path, line.move))
                if len(path) + 1 < config.min_plies:
                    heapq.heappush(waiting, step)
        return list(lines)


def _unfold_all(
    root: chess.Board,
    move: UciMove,
    lines: Sequence[Sequence[UciMove]],
    skip: Sequence[UciMove],
    config: ContrastConfig,
) -> list[Future]:
    """갈래마다 미래의 판 하나. 순서만 다르고 같은 판에 이른 갈래는 한 번만 센다."""
    futures: dict[str, Future] = {}
    for pv in lines:
        future = unfold(root, move, pv, skip, config)
        if future is not None:
            futures.setdefault(future.board.board_fen(), future)
    return list(futures.values())


def _rivals(scores: dict[UciMove, int], move: UciMove, config: ContrastConfig) -> list[UciMove]:
    """move보다 뚜렷이 못한 수를 나은 것부터. 사람이 고민할 만한 수에 가까운 순서다."""
    gaps = {uci: scores[move] - cp for uci, cp in scores.items() if uci != move}
    worse = sorted((uci for uci in gaps if gaps[uci] >= config.min_gap_cp), key=lambda uci: gaps[uci])
    if worse:  # 한 수만 훨씬 좋은 국면이면, 멀더라도 둘째로 나은 수와 견준다
        near = [uci for uci in worse if gaps[uci] <= config.max_gap_cp]
        return near[: config.max_rivals] or worse[:1]
    # move가 최선이 아니면 최선과 견준다. 답은 '왜 이 수가 덜 좋은가'가 된다
    best = max(scores, key=lambda uci: scores[uci])
    return [best] if scores[best] - scores[move] >= config.min_gap_cp else []


def _swapped(reason: MoveReason) -> MoveReason:
    after = After.AGAINST if reason.after is After.MOVE else After.MOVE
    return reason.model_copy(
        update={
            "after": after,
            "rate_move": reason.rate_against,
            "rate_against": reason.rate_move,
        }
    )


# --- 미래 하나 -------------------------------------------------------------------


def unfold(
    root: chess.Board,
    move: UciMove,
    pv: Sequence[UciMove],
    skip: Sequence[UciMove],
    config: ContrastConfig,
) -> Future | None:
    """수순을 따라가 조용한 판에서 멈춘다. 기물이 오가는 도중의 판은 특징이 곧 사라지므로 쓰지 않는다."""
    board = root.copy(stack=False)
    start = balance(board)
    first = chess.Move.from_uci(move)
    origins = {square: square for square in chess.SquareSet(board.occupied)}
    _advance(board, first, origins)
    plans: dict[Trait, Factor | None] = {}
    takes: dict[Trait, PieceKind] = {}
    seen: Counter[Trait] = Counter()
    calm: Future | None = None
    calms = 0
    # 바로 되잡는 수는 상대의 계획이 아니라, 이 수에 딸린 교환이다
    taken_at = first.to_square if root.is_capture(first) else None
    for ply, uci in enumerate(pv[: config.max_plies], start=1):
        step = chess.Move.from_uci(uci)
        origin, mover = origins.get(step.from_square), side_of(board.turn)
        retake = board.is_capture(step) and step.to_square == taken_at
        answer = retake or board.is_check()  # 두지 않을 수 없던 수는 계획이 아니다
        taken_at = step.to_square if board.is_capture(step) else None
        prey = board.piece_type_at(step.to_square)
        _advance(board, step, origins)
        if origin is not None and not answer and uci not in skip:
            goal = chess.square_name(step.to_square)
            plan = Trait(ReasonForm.PLAN, goal, mover, True, chess.square_name(origin))
            plans[plan] = None
            if prey is not None:
                takes[plan] = PieceKind(chess.piece_name(prey))
        if ply >= config.min_plies and is_calm(board):
            traits = board_traits(board, origins, start)
            seen.update(traits.keys())
            calms += 1
            calm = Future(tuple(pv[:ply]), board.copy(stack=False), traits | plans, dict(takes))
    if calm is None:
        return None
    # 끝에서 잠깐 스친 모습이 아니라, 조용한 판의 절반 이상에서 이어진 것만 남긴다
    lasting = {t: f for t, f in calm.traits.items() if f is None or 2 * seen[t] >= calms}
    return Future(calm.line, calm.board, lasting, calm.takes)


def is_calm(board: chess.Board) -> bool:
    """체크가 아니고, 바로 잡아서 이득을 보는 수가 없는 판."""
    if board.is_check() or board.is_game_over():
        return False
    prey = board.occupied_co[not board.turn] & ~board.kings
    return not any(
        board.is_attacked_by(board.turn, square) and best_exchange(board, square) > 0
        for square in chess.SquareSet(prey)
    )


def _advance(
    board: chess.Board, move: chess.Move, origins: dict[chess.Square, chess.Square]
) -> None:
    """수를 두면서 기물마다 처음 선 칸을 따라간다."""
    if board.is_en_passant(move):
        behind = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        origins.pop(behind, None)
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        short = board.is_kingside_castling(move)
        corner, inside = (7, 5) if short else (0, 3)
        rook = origins.pop(chess.square(corner, rank), None)
        if rook is not None:
            origins[chess.square(inside, rank)] = rook
    origin = origins.pop(move.from_square, None)
    origins.pop(move.to_square, None)
    if origin is not None:
        origins[move.to_square] = origin
    board.push(move)


def track(fen: str, moves: Iterable[UciMove]) -> dict[Square, Square]:
    """fen의 기물이 moves를 두고 난 지금 어느 칸에 있는지. 잡힌 기물은 빠진다."""
    board = load_board(fen)
    origins = {square: square for square in chess.SquareSet(board.occupied)}
    for uci in moves:
        _advance(board, chess.Move.from_uci(uci), origins)
    return {chess.square_name(first): chess.square_name(now) for now, first in origins.items()}


# --- 특징 ------------------------------------------------------------------------


def board_traits(
    board: chess.Board, origins: dict[chess.Square, chess.Square], start_cp: int
) -> dict[Trait, Factor | None]:
    """판의 요소에 이름을 붙인다. 종류만 같은 것과, 주인공 기물까지 같은 것을 함께 적는다.

    origins는 기물이 이 판에서 선 칸에서 지금 판에서 선 칸으로 가는 표다. 기물 차이는 지금 판(start_cp)보다
    얼마나 달라졌는지로 본다. 원래 앞서 있던 것은 이 수의 까닭이 아니다."""
    traits: dict[Trait, Factor | None] = {}
    if gain := balance(board) - start_cp:
        side = side_of(gain > 0)
        won = Factor(
            kind=FactorKind.MATERIAL, side=side, good=True, amount=abs(gain), weight_cp=abs(gain)
        )
        traits[Trait(ReasonForm.FACTOR, FactorKind.MATERIAL, side, True)] = won
    for factor in position_factors(board):
        if factor.kind is FactorKind.MATERIAL:
            continue
        name = factor.kind.value
        traits.setdefault(Trait(ReasonForm.FACTOR, name, factor.side, factor.good), factor)
        for ref in factor.pieces:
            origin = origins.get(chess.parse_square(ref.square))
            if origin is not None:
                key = Trait(
                    ReasonForm.FACTOR, name, factor.side, factor.good, chess.square_name(origin)
                )
                traits.setdefault(key, factor)
    return traits


def balance(board: chess.Board) -> int:
    """백이 더 가진 기물 가치."""
    return sum(
        value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK)))
        for kind, value in PIECE_VALUES.items()
    )


def contrast(
    ours: Sequence[Future],
    theirs: Sequence[Future],
    mover: Side,
    root: chess.Board,
    config: ContrastConfig,
) -> list[MoveReason]:
    """한쪽 미래에만 나타나는 특징을 뚜렷한 순서로 고른다."""
    if min(len(ours), len(theirs)) < config.min_futures:
        return []
    here, there = _counts(ours), _counts(theirs)
    found: list[tuple[float, int, MoveReason]] = []
    for trait in here | there:
        after = After.MOVE if trait.helps(mover) else After.AGAINST
        with_move = _shrunk(here[trait], len(ours))
        without = _shrunk(there[trait], len(theirs))
        split = min(with_move, 1 - without) if after is After.MOVE else min(without, 1 - with_move)
        lasting = trait.form is ReasonForm.FACTOR and FactorKind(trait.name) in _LASTING
        if split < (config.min_split_lasting if lasting else config.min_split):
            continue
        source = ours if after is After.MOVE else theirs
        rates = here[trait] / len(ours), there[trait] / len(theirs)
        reason, weight = _reason(trait, after, rates, source, root)
        found.append((split, weight, reason))
    found.sort(key=lambda item: (-item[0], -item[1], item[2].model_dump_json()))
    return _distinct(reason for _, _, reason in found)[: config.max_reasons]


def _counts(futures: Sequence[Future]) -> Counter[Trait]:
    return Counter(trait for future in futures for trait in future.traits)


def _shrunk(count: int, total: int) -> float:
    return (count + 0.5) / (total + 1)


def _reason(
    trait: Trait,
    after: After,
    rates: tuple[float, float],
    source: Sequence[Future],
    root: chess.Board,
) -> tuple[MoveReason, int]:
    """특징을 답의 모양으로 옮긴다. 모습은 그 특징이 가장 크게 나타난 미래에서 읽는다."""
    factor, board = None, root
    for future in source:
        shown = future.traits.get(trait)
        if shown is not None and (factor is None or shown.weight_cp > factor.weight_cp):
            factor, board = shown, future.board
    plan = trait.form is ReasonForm.PLAN
    squares = (trait.origin, trait.name) if plan and trait.origin else factor.squares if factor else ()
    reason = MoveReason(
        form=trait.form,
        kind=None if plan else FactorKind(trait.name),
        side=trait.side,
        good=trait.good,
        after=after,
        rate_move=round(rates[0], 2),
        rate_against=round(rates[1], 2),
        piece=piece_ref(root, chess.parse_square(trait.origin)) if trait.origin else None,
        to=trait.name if plan else None,
        takes=_usual_prey(trait, source) if plan else None,
        squares=squares,
        factor=factor,
        future_fen=None if factor is None else board.fen(),
        gain_cp=_typical_gain(trait, source) if trait.name == FactorKind.MATERIAL else 0,
    )
    return reason, factor.weight_cp if factor is not None else 0


def _usual_prey(trait: Trait, source: Sequence[Future]) -> PieceKind | None:
    """그 수가 나오는 미래마다 언제나 같은 종류의 기물을 잡을 때만, 잡는 수라고 말한다."""
    prey = {future.takes.get(trait) for future in source if trait in future.traits}
    return prey.pop() if len(prey) == 1 else None


def _typical_gain(trait: Trait, source: Sequence[Future]) -> int:
    """기물을 얻은 미래들에서 얻는 크기의 가운데 값."""
    gains = sorted(f.amount for future in source if (f := future.traits.get(trait)) is not None)
    return gains[(len(gains) - 1) // 2]


def _distinct(reasons: Iterable[MoveReason]) -> list[MoveReason]:
    """종류와 쪽이 같은 것은 하나만 남긴다. 똑같이 뚜렷하면 기물까지 짚은 쪽을 고른다."""
    kept: dict[tuple[object, ...], MoveReason] = {}
    for reason in reasons:
        key = (reason.form, reason.kind, reason.side, reason.to)
        old = kept.get(key)
        same = old is not None and (old.rate_move, old.rate_against) == (
            reason.rate_move,
            reason.rate_against,
        )
        if old is None or (same and old.piece is None):
            kept[key] = reason
    return list(kept.values())
