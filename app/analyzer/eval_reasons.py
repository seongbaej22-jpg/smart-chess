"""왜 유리하고 불리한지의 근거를 Stockfish로 찾는다.

신경망으로 평가하는 Stockfish는 점수만 주고 이유는 말하지 않는다. 그래서 국면을 조금 바꿔
다시 평가하고 점수가 얼마나 달라지는지를 잰다.

- 기물: 하나씩 빼 보고, 같은 급 기물의 평균보다 더(덜) 중요한 기물을 찾는다. 뚜렷한 약점이
  없는 조용한 국면에서도 근거가 나오는 이유다.
- 킹 안전: 양쪽 퀸을 함께 빼 보고, 줄어든 차이만큼을 킹의 위험으로 본다.

요소들은 서로 얽혀 있으므로 이 값은 정확한 분해가 아니라 추정이다. 합이 점수와 같지 않다.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import chess

from app.analyzer.activity import activity_of
from app.analyzer.position_factors import (
    Factor,
    FactorKind,
    piece_note,
    piece_ref,
    position_factors,
)
from app.analyzer.severity import leader_of
from app.analyzer.stockfish_engine import InvalidPositionError, StockfishEngine
from app.analyzer.tactic_motifs import mate_factor, tactic_factor
from app.core.schemas import (
    AnalysisFactBundle,
    PieceKind,
    PieceRef,
    Schema,
    Side,
    UciMove,
)

PROBE_DEPTH = 12
NOTABLE_CP = 50  # 같은 급 기물의 평균과 이만큼 차이 나야 근거로 쓴다. 탐색 오차가 30 안팎이다
MIN_REASON_CP = 15
RIVAL_GAP = 0.5  # 굼뜬 기물이 상대의 같은 기물보다 표준편차로 이만큼은 뒤져야 한다
CP_PER_SPREAD = 40  # 활동성이 평균보다 표준편차 하나만큼 높은 기물의 크기
DECISIVE_CP = 800  # 승부가 이만큼 기울면 기물을 빼 보아도 점수가 제대로 움직이지 않는다

_KING_KINDS = (
    FactorKind.KING_ATTACK,
    FactorKind.KING_FILE,
    FactorKind.KING_CENTER,
    FactorKind.PAWN_SHIELD,
)
_PIECE_KINDS = (
    FactorKind.OUTPOST,
    FactorKind.BAD_BISHOP,
    FactorKind.PASSIVE_PIECE,
    FactorKind.ROOK_FILE,
    FactorKind.ROOK_SEVENTH,
    FactorKind.TRAPPED_PIECE,
)
# 겨누는 타깃이 판에서 확인된 요소. 엔진이 뚜렷이 반대로 볼 때만 버린다
_AIMED = (FactorKind.ROOK_FILE, FactorKind.ROOK_SEVENTH)
# 한쪽에 여러 개 있을 수 있어 양쪽을 상쇄하지 않는 요소
_PER_PIECE = (
    FactorKind.STRONG_PIECE,
    FactorKind.WEAK_PIECE,
    FactorKind.PIN,
    FactorKind.CROSS_FIRE,
    FactorKind.PRESSURE_POINT,
)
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
        leader = leader_of(white_cp, mate)

        factors = list(position_factors(board))
        line = (facts.move, *facts.refutation_pv)
        tactic = _tactic(board, facts, line)
        worth: tuple[PieceWorth, ...] = ()
        if mate is not None:
            factors.insert(0, mate_factor(board, line, mate))
        elif abs(white_cp) <= DECISIVE_CP:
            if tactic is None:
                # 기물이 잡히는 중이면 빼 본 점수에 그 득실이 섞여 기물의 활약과 구별되지 않는다.
                worth = await self._piece_worth(board)
                factors = _join_fires(_join_files(_apply_worth(board, factors, worth)))
                factors = await self._measure_kings(board, factors)
        if tactic is not None and mate is None:
            # 같은 전술을 모양만 보고 찾아 둔 것이 있으면 수순으로 확인한 쪽을 남긴다.
            factors = [f for f in factors if f.kind is not tactic.kind or f.favors is not tactic.favors]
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
        exposed = [f for f in factors if king_in_danger(f)]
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
            if king_in_danger(f)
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


def king_in_danger(factor: Factor) -> bool:
    """킹이 지금 드러나 있는 요소. 막힌 파일은 퀸을 빼고 잰 값의 까닭이라고 할 수 없다."""
    return factor.kind in _KING_KINDS and not factor.blockers


# --- 요소 다듬기 ----------------------------------------------------------------


def _apply_worth(
    board: chess.Board, factors: list[Factor], worth: tuple[PieceWorth, ...]
) -> list[Factor]:
    """모양으로 찾은 요소를 엔진의 측정값과 맞춰 본다.

    엔진이 반대로 보는 요소는 버린다. 예를 들어 길이 막혀 보여도 실제로는 중요한 비숍이면
    '나쁜 비숍'이라고 말하지 않는다. 모양으로 설명되지 않는 기물은 유효 활동성도 같은 쪽을
    가리킬 때만 따로 근거로 올리고, 둘 가운데 작은 값을 크기로 삼는다.
    """
    delta = {w.piece.square: w.delta_cp for w in worth}
    kept: list[Factor] = []
    explained: set[str] = set()
    for factor in factors:
        if factor.kind in _PIECE_KINDS and (square := factor.pieces[0].square) in delta:
            measured = delta[square] if factor.good else -delta[square]
            if measured <= (-NOTABLE_CP if factor.kind in _AIMED else 0):
                continue
            if factor.kind in _AIMED:
                measured = max(measured, factor.weight_cp)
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
        origin = chess.parse_square(entry.piece.square)
        work, rival = activity_of(board, origin).excess, _best_rival(board, origin)
        if (work > 0) is not good:
            continue
        if rival is not None and (work <= rival if good else work > rival - RIVAL_GAP):
            continue  # 상대의 같은 기물도 비슷하게 일하면 차이의 까닭이 아니다
        size = min(abs(entry.delta_cp), round(CP_PER_SPREAD * abs(work)))
        kept.append(
            Factor(
                kind=FactorKind.STRONG_PIECE if good else FactorKind.WEAK_PIECE,
                side=entry.piece.side,
                good=good,
                pieces=(entry.piece,),
                note=piece_note(board, origin, good),
                weight_cp=size,
                engine_cp=size,
            )
        )
    return kept


def _best_rival(board: chess.Board, square: chess.Square) -> float | None:
    """상대의 같은 종류 기물 가운데 가장 활발한 것."""
    piece = board.piece_at(square)
    assert piece is not None
    rivals = board.pieces(piece.piece_type, not piece.color)
    return max((activity_of(board, s).excess for s in rivals), default=None)


def _join_files(factors: list[Factor]) -> list[Factor]:
    """룩이 차지한 파일이 상대 킹 쪽이면 킹 파일 이야기 하나로 합친다.

    길이 막혀 킹에 닿지 않는 파일은 합치지 않는다. 룩이 겨누는 다른 타깃 이야기에 덮이면 안 된다.
    """
    lines = {f.others[0] for f in factors if f.kind is FactorKind.KING_FILE and not f.blockers}
    joined: list[Factor] = []
    for factor in factors:
        if factor.kind is FactorKind.ROOK_FILE and factor.pieces[0] in lines:
            continue
        if factor.kind is FactorKind.KING_FILE and not factor.blockers:
            rook = next(
                (
                    f
                    for f in factors
                    if f.kind is FactorKind.ROOK_FILE and f.pieces[0] == factor.others[0]
                ),
                None,
            )
            if rook is not None and rook.size_cp > factor.size_cp:
                factor = factor.model_copy(update={"engine_cp": rook.engine_cp})
        joined.append(factor)
    return joined


def _join_fires(factors: list[Factor]) -> list[Factor]:
    """협공에 가담한 기물의 활약은 따로 말하지 않고 협공 이야기에 합친다."""
    strong = {f.pieces[0]: f for f in factors if f.kind is FactorKind.STRONG_PIECE}
    joined: list[Factor] = []
    for factor in factors:
        if factor.kind is FactorKind.CROSS_FIRE:
            sizes = [strong.pop(ref).size_cp for ref in factor.others if ref in strong]
            if sizes and max(sizes) > factor.size_cp:
                factor = factor.model_copy(update={"engine_cp": max(sizes)})
        joined.append(factor)
    return [f for f in joined if f.kind is not FactorKind.STRONG_PIECE or f.pieces[0] in strong]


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
        if any(_same_story(first, factor) for first in chosen):
            continue
        same = [f for f in chosen if f.kind is factor.kind]
        # 기물별 근거는 둘이면 충분하다. 킹 이야기를 하나만 남기는 일은 수순과 맞춰 본 뒤에 한다.
        if len(same) < 2 or factor.kind is FactorKind.PRESSURE_POINT:
            chosen.append(factor)
    # 엔진이 중요하다고 봐도 판에서 까닭을 확인할 수 없는 기물은 근거로 내세우지 않는다.
    return tuple(f for f in chosen if f.note is not None or f.kind not in _BY_WORTH)


def _same_story(first: Factor, later: Factor) -> bool:
    """이미 말한 근거와 같은 기물, 같은 칸의 이야기인가."""
    weak_pawns = (FactorKind.ISOLATED_PAWN, FactorKind.BACKWARD_PAWN, FactorKind.DOUBLED_PAWN)
    kinds = {first.kind, later.kind}
    if FactorKind.CROSS_FIRE in kinds and kinds & {*weak_pawns}:
        return bool({p.square for p in first.pieces} & {p.square for p in later.pieces})
    if kinds == {FactorKind.WEAK_SQUARE, FactorKind.OUTPOST}:
        hole, post = (first, later) if first.kind is FactorKind.WEAK_SQUARE else (later, first)
        return hole.key_square == post.pieces[0].square
    if kinds == {FactorKind.KING_FILE, FactorKind.ROOK_SEVENTH}:
        line, rook = (first, later) if first.kind is FactorKind.KING_FILE else (later, first)
        return line.others[0] == rook.pieces[0]
    if first.kind is not FactorKind.KING_FILE or first.blockers:
        return False
    # 킹 쪽 파일을 잡은 룩을 말했다면, 그 룩의 자리나 핀은 같은 이야기다.
    attacker = first.others[0]
    return later.kind in (FactorKind.ROOK_FILE, FactorKind.PIN) and later.pieces[0] == attacker


# --- 엔진 수순에서 나오는 요소 ------------------------------------------------------


def _tactic(
    board: chess.Board, facts: AnalysisFactBundle, line: tuple[UciMove, ...]
) -> Factor | None:
    """최선으로 둬도 곧바로 생기는 기물의 득실."""
    white = (facts.material_delta_cp > 0) == (facts.side is Side.WHITE)
    return tactic_factor(board, line, white, abs(facts.material_delta_cp))
