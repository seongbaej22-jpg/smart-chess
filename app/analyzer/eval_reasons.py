"""왜 유리하고 불리한지의 근거를 Stockfish로 찾는다.

신경망으로 평가하는 Stockfish는 점수만 주고 이유는 말하지 않는다. 그래서 국면을 조금 바꿔
다시 평가하고 점수가 얼마나 달라지는지를 잰다.

- 기물: 하나씩 빼 보고, 같은 급 기물의 평균보다 더(덜) 중요한 기물을 찾는다. 뚜렷한 약점이
  없는 조용한 국면에서도 근거가 나오는 이유다.
- 킹 안전: 양쪽 퀸을 함께 빼 보고, 줄어든 차이만큼을 킹의 위험으로 본다.
- 차례: 한 수 쉰 국면의 점수와 견준다.

요소들은 서로 얽혀 있으므로 이 값은 정확한 분해가 아니라 추정이다. 합이 점수와 같지 않다.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import chess

from app.analyzer.fact_extractor import find_pins
from app.analyzer.position_factors import (
    Factor,
    FactorKind,
    piece_note,
    piece_ref,
    position_factors,
    side_of,
)
from app.analyzer.stockfish_engine import InvalidPositionError, StockfishEngine
from app.core.schemas import (
    AnalysisFactBundle,
    PieceKind,
    PieceRef,
    Schema,
    Side,
    TacticalTag,
    UciMove,
)

PROBE_DEPTH = 12
EVEN_CP = 50  # 이보다 작은 차이는 비슷한 형세로 본다
NOTABLE_CP = 50  # 같은 급 기물의 평균과 이만큼 차이 나야 근거로 쓴다. 탐색 오차가 30 안팎이다
MIN_REASON_CP = 15
DECISIVE_CP = 800  # 승부가 이만큼 기울면 기물을 빼 보아도 점수가 제대로 움직이지 않는다

_KING_KINDS = (FactorKind.KING_FILE, FactorKind.KING_ATTACK, FactorKind.KING_CENTER)
_PIECE_KINDS = (
    FactorKind.OUTPOST,
    FactorKind.BAD_BISHOP,
    FactorKind.PASSIVE_PIECE,
    FactorKind.ROOK_FILE,
    FactorKind.ROOK_SEVENTH,
)
# 한쪽에 여러 개 있을 수 있어 양쪽을 상쇄하지 않는 요소
_PER_PIECE = (FactorKind.STRONG_PIECE, FactorKind.WEAK_PIECE, FactorKind.PIN)
_BY_WORTH = (FactorKind.STRONG_PIECE, FactorKind.WEAK_PIECE)
_GROUPS = ((chess.KNIGHT, chess.BISHOP), (chess.ROOK,), (chess.QUEEN,))


class PieceWorth(Schema):
    """기물 하나를 뺐을 때의 점수 변화가 같은 급 기물의 평균보다 얼마나 큰지."""

    piece: PieceRef
    delta_cp: int


class EvaluationReasons(Schema):
    """형세 점수와 그 근거. 근거는 크기가 큰 순서다."""

    kind: Literal["evaluation_reasons"] = "evaluation_reasons"
    fen: str
    turn: Side
    white_cp: int
    white_mate_in: int | None = None
    leader: Side | None  # 유리한 쪽. 거의 비슷하면 None
    for_white: tuple[Factor, ...]
    for_black: tuple[Factor, ...]
    worth: tuple[PieceWorth, ...] = ()
    best_move: UciMove  # 둘 차례인 쪽의 최선

    def favoring(self, side: Side) -> tuple[Factor, ...]:
        return self.for_white if side is Side.WHITE else self.for_black

    @property
    def causes(self) -> tuple[Factor, ...]:
        """유리한 쪽의 근거. 비슷한 형세면 양쪽의 강점을 번갈아 놓는다."""
        if self.leader is not None:
            return self.favoring(self.leader)
        mixed = sorted((*self.for_white, *self.for_black), key=lambda f: -f.size_cp)
        firsts = [next((f for f in mixed if f.favors is side), None) for side in Side]
        heads = [f for f in firsts if f is not None]
        return (*heads, *(f for f in mixed if f not in heads))

    @property
    def counters(self) -> tuple[Factor, ...]:
        if self.leader is None:
            return ()
        return self.for_black if self.leader is Side.WHITE else self.for_white


class EvaluationReasoner:
    def __init__(self, engine: StockfishEngine, depth: int = PROBE_DEPTH) -> None:
        self._engine = engine
        self._depth = depth

    async def explain(self, facts: AnalysisFactBundle) -> EvaluationReasons:
        """facts는 이 국면에서 엔진의 최선수를 분석한 것이어야 한다."""
        board = chess.Board(facts.fen_before)
        sign = 1 if board.turn == chess.WHITE else -1
        white_cp = sign * facts.eval_before_cp
        mate = sign * facts.mate_in_before if facts.mate_in_before is not None else None
        leader = None
        if mate is not None or abs(white_cp) >= EVEN_CP:
            leader = side_of(mate > 0 if mate is not None else white_cp > 0)

        factors = list(position_factors(board))
        tactic = _tactic(facts)
        worth: tuple[PieceWorth, ...] = ()
        if mate is not None:
            factors.insert(0, _checkmate(board, mate))
        elif abs(white_cp) <= DECISIVE_CP:
            if tactic is None:
                # 기물이 잡히는 중이면 빼 본 점수에 그 득실이 섞여 기물의 활약과 구별되지 않는다.
                worth = await self._piece_worth(board)
                factors = _apply_worth(board, factors, worth)
                factors = await self._measure_kings(board, factors)
            factors += _tempo(facts, leader, tactic)
        if tactic is not None and mate is None:
            factors.append(tactic)
        return EvaluationReasons(
            fen=facts.fen_before,
            turn=facts.side,
            white_cp=white_cp,
            white_mate_in=mate,
            leader=leader,
            for_white=_ranked(factors, Side.WHITE),
            for_black=_ranked(factors, Side.BLACK),
            worth=worth,
            best_move=facts.move,
        )

    async def _piece_worth(self, board: chess.Board) -> tuple[PieceWorth, ...]:
        """기물을 하나씩 빼고 다시 평가한다. 뺀 국면이 성립하지 않는 기물은 건너뛴다."""
        base = await self._probe(board, [])
        if base is None:
            return ()
        found: list[PieceWorth] = []
        for group in _GROUPS:
            shares: list[tuple[PieceRef, int]] = []
            for square, piece in sorted(board.piece_map().items()):
                if piece.piece_type not in group:
                    continue
                score = await self._probe(board, [square])
                if score is not None:
                    lost = base - score if piece.color == chess.WHITE else score - base
                    shares.append((piece_ref(board, square), lost))
            if len({ref.side for ref, _ in shares}) < 2:
                continue  # 견줄 상대 기물이 없다
            mean = sum(lost for _, lost in shares) / len(shares)
            found += [PieceWorth(piece=ref, delta_cp=round(lost - mean)) for ref, lost in shares]
        return tuple(sorted(found, key=lambda w: -w.delta_cp))

    async def _measure_kings(self, board: chess.Board, factors: list[Factor]) -> list[Factor]:
        """퀸이 없을 때 줄어드는 차이를 킹이 위험한 정도로 본다."""
        exposed = [f for f in factors if f.kind in _KING_KINDS]
        if not exposed or not all(board.pieces(chess.QUEEN, c) for c in chess.COLORS):
            return factors
        base = await self._probe(board, [])
        without = await self._probe(board, list(chess.SquareSet(board.queens)))
        if base is None or without is None:
            return factors
        relief = without - base  # 퀸이 없을 때 백이 나아지는 정도
        return [
            f.model_copy(
                update={"engine_cp": max(0, relief if f.side is Side.WHITE else -relief)}
            )
            if f.kind in _KING_KINDS
            else f
            for f in factors
        ]

    async def _probe(self, board: chess.Board, remove: list[chess.Square]) -> int | None:
        """remove의 기물을 뺀 국면의 점수(백 관점). 성립하지 않는 국면이면 None."""
        view = board.copy(stack=False)
        for square in remove:
            view.remove_piece_at(square)
        view.castling_rights = view.clean_castling_rights()
        try:
            lines = (
                await self._engine.analyze_position(view.fen(), 1, depth=self._depth)
            ).lines
        except InvalidPositionError:
            return None
        if not lines or lines[0].mate_in is not None:
            return None  # 메이트 점수는 기물의 몫과 견줄 수 없다
        return lines[0].score_cp if view.turn == chess.WHITE else -lines[0].score_cp


# --- 요소 다듬기 ----------------------------------------------------------------


def _apply_worth(
    board: chess.Board, factors: list[Factor], worth: tuple[PieceWorth, ...]
) -> list[Factor]:
    """모양으로 찾은 요소를 엔진의 측정값과 맞춰 본다.

    엔진이 반대로 보는 요소는 버린다. 예를 들어 길이 막혀 보여도 실제로는 중요한 비숍이면
    '나쁜 비숍'이라고 말하지 않는다. 모양으로 설명되지 않는 기물은 따로 근거로 올린다.
    """
    delta = {w.piece.square: w.delta_cp for w in worth}
    kept: list[Factor] = []
    explained: set[str] = set()
    for factor in factors:
        if factor.kind in _PIECE_KINDS and (square := factor.pieces[0].square) in delta:
            measured = delta[square] if factor.good else -delta[square]
            if measured <= 0:
                continue
            factor = factor.model_copy(update={"engine_cp": measured})
            explained.add(square)
        elif factor.kind is FactorKind.PIN and (square := factor.others[0].square) in delta:
            if delta[square] < 0:
                factor = factor.model_copy(update={"engine_cp": -delta[square]})
                explained.add(square)
        elif factor.kind is FactorKind.DEVELOPMENT:
            explained |= {ref.square for ref in factor.pieces}
        kept.append(factor)
    for entry in worth:
        if abs(entry.delta_cp) < NOTABLE_CP or entry.piece.square in explained:
            continue
        good = entry.delta_cp > 0
        if entry.piece.kind is PieceKind.QUEEN and not good:
            continue  # 퀸은 둘뿐이라 상대 퀸이 활약한다는 말과 같은 측정이다
        kept.append(
            Factor(
                kind=FactorKind.STRONG_PIECE if good else FactorKind.WEAK_PIECE,
                side=entry.piece.side,
                good=good,
                pieces=(entry.piece,),
                note=piece_note(board, chess.parse_square(entry.piece.square), good),
                weight_cp=abs(entry.delta_cp),
                engine_cp=abs(entry.delta_cp),
            )
        )
    return kept


def _ranked(factors: Iterable[Factor], side: Side) -> tuple[Factor, ...]:
    """side에게 유리한 근거. 상대도 똑같이 가진 요소는 근거가 되지 않으므로 뺀다."""
    pool = [f for f in factors if f.size_cp >= MIN_REASON_CP]
    rival = {f.kind: f.size_cp for f in reversed(pool) if f.favors is not side}
    mine = [
        f
        for f in pool
        if f.favors is side
        and (f.kind in _PER_PIECE or f.size_cp >= rival.get(f.kind, 0) + MIN_REASON_CP
             or f.kind not in rival)
    ]
    mine.sort(key=lambda f: -f.size_cp)
    chosen: list[Factor] = []
    for factor in mine:
        same = [f for f in chosen if f.kind is factor.kind]
        # 킹 이야기는 하나로 충분하고, 기물별 근거도 둘이면 충분하다.
        kings = factor.kind in _KING_KINDS and any(f.kind in _KING_KINDS for f in chosen)
        if not kings and len(same) < 2:
            chosen.append(factor)
    # 까닭을 말할 수 없는 기물은 다른 근거가 하나도 없을 때만 쓴다.
    told = [f for f in chosen if f.note is not None or f.kind not in _BY_WORTH]
    return tuple(told or chosen[:1])


# --- 엔진 수순에서 나오는 요소 ------------------------------------------------------


def _checkmate(board: chess.Board, white_mate_in: int) -> Factor:
    winner = white_mate_in > 0
    loser_king = board.king(not winner)
    return Factor(
        kind=FactorKind.CHECKMATE,
        side=side_of(winner),
        good=True,
        pieces=(piece_ref(board, loser_king),) if loser_king is not None else (),
        amount=abs(white_mate_in),
        weight_cp=10_000,
        engine_cp=10_000,
    )


def _tactic(facts: AnalysisFactBundle) -> Factor | None:
    """최선으로 둬도 곧바로 생기는 기물의 득실."""
    if abs(facts.material_delta_cp) < 100:
        return None
    winner = facts.side
    if facts.material_delta_cp < 0:
        winner = Side.BLACK if facts.side is Side.WHITE else Side.WHITE
    won = next(
        (t.targets for t in facts.tactics if t.tag is TacticalTag.CAPTURE_GAIN and t.side is winner),
        (),
    )
    return Factor(
        kind=FactorKind.TACTIC,
        side=winner,
        good=True,
        others=won,
        amount=abs(facts.material_delta_cp),
        weight_cp=abs(facts.material_delta_cp),
        engine_cp=abs(facts.material_delta_cp),
    )


def _tempo(
    facts: AnalysisFactBundle, leader: Side | None, tactic: Factor | None
) -> list[Factor]:
    """차례를 넘기면 앞서던 점수가 사라지는 경우에만 '먼저 둘 차례'를 근거로 쓴다."""
    passed = facts.null_move_threat
    if passed is None or tactic is not None or leader is not facts.side or passed.is_serious:
        return []
    if passed.eval_cp >= facts.eval_before_cp // 3:
        return []
    size = facts.eval_before_cp - max(0, passed.eval_cp)
    return [
        Factor(
            kind=FactorKind.TEMPO, side=facts.side, good=True, weight_cp=size, engine_cp=size
        )
    ]


def pinner_of(board: chess.Board, square: str) -> PieceRef | None:
    """square의 기물을 핀으로 묶은 상대 기물."""
    return next((p.pinner for p in find_pins(board) if p.pinned.square == square), None)
