"""수 하나를 권할 때 붙일 근거를, 그 수 밖에서 찾는다.

두 수의 미래를 견주어도(move_reasons) 까닭이 나오지 않는 수가 많다. 대개는 그 수가 특별하지 않아서이므로
묻는 말을 바꾼다.

- 꼭 이 수여야 하나: 승률이 비슷한 다른 수가 있는지 본다. 있으면 그 가운데 목적이 뚜렷한 수를 권한다.
- 다른 수는 왜 안 되나(반박): 눈에 띄는 다른 수를 엔진의 수순대로 두어 보고, 기물을 잃는지 본다.
- 안 두면 무슨 일이 생기나(한 수 쉬기): 한 수 쉬면 상대가 둘 최선의 수가, 이 수를 둔 뒤에도 통하는지 본다.

앞의 두 답은 그 수가 좋은 까닭으로 말해도 된다. 같은 판의 나쁜 수에 물으면 거의 나오지 않기 때문이다.
목적(MovePurpose)은 나쁜 수에도 있으므로, 수의 아이디어로만 말하고 좋은 까닭이라고 하지 않는다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, win_percent
from app.analyzer.move_reasons import balance, is_calm
from app.analyzer.position_factors import piece_ref
from app.analyzer.stockfish_engine import StockfishEngine, load_board
from app.core.schemas import (
    AnalysisFactBundle,
    EngineLine,
    NullMoveThreat,
    PieceKind,
    PieceRef,
    Schema,
    Square,
    UciMove,
)


@dataclass(frozen=True)
class AdviceConfig:
    """승률은 모두 퍼센트포인트."""

    depth: int = 14
    width: int = 8  # 비슷하게 좋은 수를 찾을 때 보는 후보 수
    similar: float = 3.0  # 승률이 이만큼 안에 있으면 비슷하게 좋다. 팽팽한 판에서 약 0.3폰
    worse: float = 5.0  # 승률이 이만큼 낮으면 뚜렷이 못하다
    urgent: float = 10.0  # 한 수 쉬어서 이만큼 나빠지면 급한 국면이다
    glance_depth: int = 4  # 눈에 띄는 수를 고르는 깊이. 얕게 보아 그럴듯한 수가 사람 눈에도 띈다
    rivals: int = 5
    refuted_share: float = 2 / 3  # 눈에 띄는 다른 수 가운데 이만큼이 손해면 '대부분'이라고 말한다
    loss_cp: int = 100


class PurposeKind(StrEnum):
    """수가 바로 하는 일. 적힌 순서가 먼저 말할 순서다."""

    CASTLE = "castle"
    SAVE = "save"  # 잡힐 기물을 구한다
    DEVELOP = "develop"
    CENTER_PAWN = "center_pawn"
    SEVENTH = "seventh"
    OPEN_FILE = "open_file"  # 룩이 제 폰이 없는 줄로 간다
    PASSED_PAWN = "passed_pawn"  # 앞을 막을 폰이 없는 폰을 민다
    KING_ACTIVE = "king_active"  # 엔드게임에서 킹이 가운데로 간다
    PAWN_BREAK = "pawn_break"  # 폰으로 상대 폰을 건드린다


class MovePurpose(Schema):
    kind: PurposeKind
    piece: PieceRef  # 두기 전의 자리. SAVE면 구하는 기물
    to: Square


class Refutation(Schema):
    """눈에 띄지만 손해를 보는 수."""

    move: UciMove
    loss_cp: int  # 지금보다 잃는 기물 가치
    mated: bool = False


class Stopped(StrEnum):
    """상대의 계획을 어떻게 막는가."""

    EVADED = "evaded"  # 노려진 기물이 먼저 자리를 옮긴다
    CAPTURED = "captured"  # 그 수를 둘 기물을 잡는다
    CHECKED = "checked"  # 체크라서 상대가 그 수를 둘 틈이 없다
    BLOCKED = "blocked"  # 그 수를 둘 수 없게 된다
    HARMLESS = "harmless"  # 둘 수는 있지만 좋은 수가 아니게 된다


class StoppedPlan(Schema):
    """내가 한 수 쉬면 상대가 둘 최선의 수. 설명하는 수를 두면 통하지 않는다."""

    move: UciMove
    piece: PieceRef
    takes: PieceRef | None = None
    gain_cp: int = 0  # 상대가 얻는 기물 가치
    mate_in: int | None = None  # 상대가 메이트하기까지의 수
    purpose: MovePurpose | None = None  # 그 수가 하려는 일
    how: Stopped
    decisive: bool  # 눈에 띄는 못한 수의 절반 이상에는 그 계획이 그대로 통한다


class MoveAdvice(Schema):
    fen: str
    move: UciMove
    lead: float  # 다른 수 가운데 가장 나은 것보다 승률이 높은 정도. 음수면 더 나은 수가 있다
    only_good: bool = False  # 다른 수는 모두 뚜렷이 못하다
    similar: tuple[UciMove, ...] = ()  # 비슷하게 좋은 다른 수. 나은 것부터
    purposes: tuple[MovePurpose, ...] = ()
    rivals: int = 0  # 눈에 띄는 다른 수의 개수
    refuted: tuple[Refutation, ...] = ()  # 대부분이 손해일 때만. 나은 것부터
    stops: StoppedPlan | None = None

    @property
    def explains(self) -> bool:
        """이 수가 좋은 까닭으로 말할 수 있는 답이 있는가."""
        return bool(self.refuted) or (self.stops is not None and self.stops.decisive)


class MoveAdvisor:
    """한 국면의 후보 수 분석을 기억해 두므로, recommend() 다음의 examine()은 그만큼 빠르다."""

    def __init__(self, engine: StockfishEngine, config: AdviceConfig | None = None) -> None:
        self._engine = engine
        self.config = config if config is not None else AdviceConfig()
        self._fen = ""
        self._best: tuple[EngineLine, ...] = ()  # 나은 것부터
        self._lines: dict[UciMove, EngineLine] = {}

    async def recommend(self, fen: str) -> UciMove | None:
        """권할 수. 최선의 수에 뚜렷한 목적이 없고 비슷하게 좋은 수에 있으면, 그 수를 권한다."""
        board = load_board(fen)
        lines = await self._candidates(board)
        if not lines:
            return None
        best = lines[0]
        if best.mate_in is not None or _gain(board, best.pv) >= self.config.loss_cp:
            return best.move  # 메이트하거나 기물을 얻는 것보다 분명한 목적은 없다
        top = win_percent(best.score_cp)
        for line in lines:
            if top - win_percent(line.score_cp) > self.config.similar:
                break
            if move_purposes(board, line.move):
                return line.move
        return best.move

    async def examine(self, facts: AnalysisFactBundle) -> MoveAdvice:
        """facts의 수를 비슷한 수, 눈에 띄는 다른 수, 상대의 계획과 견준다."""
        config, board, move = self.config, load_board(facts.fen_before), facts.move
        lines = await self._candidates(board)
        win = win_percent((await self._line(board, move)).score_cp)
        others = [line for line in lines if line.move != move]
        top = max([win, *(win_percent(line.score_cp) for line in others[:1])])
        similar = tuple(
            line.move
            for line in others
            if top - win_percent(line.score_cp) <= config.similar
            and (facts.mate_in is None or line.mate_in is not None)
        )
        rivals = [line for line in await self._rivals(board) if line.move != move][: config.rivals]
        worse = [r for r in rivals if win - win_percent(r.score_cp) >= config.worse]
        lead = win - win_percent(others[0].score_cp) if others else 100.0
        return MoveAdvice(
            fen=facts.fen_before,
            move=move,
            lead=round(lead, 1),
            only_good=lead >= config.worse,
            similar=similar if top - win <= config.similar else (),
            purposes=move_purposes(board, move),
            rivals=len(rivals),
            refuted=self._refuted(board, move, rivals, worse),
            stops=await self._stopped(board, facts, win, worse),
        )

    # --- 엔진 ---

    async def _candidates(self, board: chess.Board) -> tuple[EngineLine, ...]:
        fen, config = board.fen(), self.config
        if fen != self._fen:
            found = await self._engine.analyze_position(fen, config.width, depth=config.depth)
            self._fen, self._best = fen, found.lines
            self._lines = {line.move: line for line in found.lines}
        return self._best

    async def _line(self, board: chess.Board, move: UciMove) -> EngineLine:
        if move not in self._lines:
            found = await self._engine.analyze_position(
                board.fen(), 1, depth=self.config.depth, only=[move]
            )
            self._lines[move] = found.lines[0]
        return self._lines[move]

    async def _rivals(self, board: chess.Board) -> list[EngineLine]:
        """얕게 보아 그럴듯한 수들. 점수와 수순은 깊이 본 것이다."""
        glance = await self._engine.analyze_position(
            board.fen(), board.legal_moves.count(), depth=self.config.glance_depth
        )
        # 설명하는 수가 끼어 있어도 다른 수가 rivals개 남게 하나 더 본다
        seen = [line.move for line in glance.lines[: self.config.rivals + 1]]
        found = [await self._line(board, move) for move in seen]
        return sorted(found, key=lambda line: -line.score_cp)

    # --- 물음 ---

    def _refuted(
        self,
        board: chess.Board,
        move: UciMove,
        rivals: Sequence[EngineLine],
        worse: Sequence[EngineLine],
    ) -> tuple[Refutation, ...]:
        """눈에 띄는 다른 수의 대부분이 몇 수 안에 기물을 잃을 때만, 그 수들."""
        config = self.config
        mine = _gain(board, self._lines[move].pv)
        found = []
        for line in worse:
            gain = _gain(board, line.pv)
            mated = line.mate_in is not None and line.mate_in < 0
            if mated or (gain <= -config.loss_cp and gain - mine <= -config.loss_cp):
                found.append(Refutation(move=line.move, loss_cp=max(0, -gain), mated=mated))
        return tuple(found) if found and len(found) >= config.refuted_share * len(rivals) else ()

    async def _stopped(
        self,
        board: chess.Board,
        facts: AnalysisFactBundle,
        win: float,
        worse: Sequence[EngineLine],
    ) -> StoppedPlan | None:
        """한 수 쉬면 뚜렷이 나빠지고, 이 수를 두면 상대의 그 수가 통하지 않을 때만."""
        config, threat = self.config, facts.null_move_threat
        if threat is None or facts.game_end is not None:
            return None
        lost = win - win_percent(threat.eval_cp)
        if lost < config.worse:
            return None
        after = chess.Board(facts.fen_after)
        how = _prevented(board, after, facts.move, threat.move)
        if how is None:
            reply = await self._reply(after, threat.move)
            if (100 - win) - reply < config.worse:
                return None
            how = Stopped.HARMLESS
        if threat.move[2:4] == facts.move[:2]:
            how = Stopped.EVADED
        still = 0
        for line in worse:
            other = board.copy(stack=False)
            other.push_uci(line.move)
            if _prevented(board, other, line.move, threat.move) is None:
                best = 100 - win_percent(line.score_cp)
                still += best - await self._reply(other, threat.move) <= config.similar
        decisive = still >= 1 and 2 * still >= len(worse)
        mates = threat.mate_in is not None and threat.mate_in < 0
        wins = mates or threat.material_gain_cp >= config.loss_cp
        if not decisive and not (wins and lost >= config.urgent):
            return None
        return _plan(board, threat, how, decisive)

    async def _reply(self, after: chess.Board, answer: UciMove) -> float:
        """after에서 상대가 answer로 답했을 때 상대의 승률. 수 하나가 이미 두어졌으니 한 수 얕게 본다."""
        found = await self._engine.analyze_position(
            after.fen(), 1, depth=max(1, self.config.depth - 1), only=[answer]
        )
        return win_percent(found.lines[0].score_cp)


def _prevented(
    before: chess.Board, after: chess.Board, move: UciMove, plan: UciMove
) -> Stopped | None:
    """plan이 move를 둔 뒤에는 둘 수 없는 수면 그 까닭, 둘 수 있으면 None."""
    step = chess.Move.from_uci(plan)
    if step in after.legal_moves:
        return None
    if after.color_at(step.from_square) != (not before.turn):
        return Stopped.CAPTURED
    return Stopped.CHECKED if after.is_check() else Stopped.BLOCKED


def _plan(
    board: chess.Board, threat: NullMoveThreat, how: Stopped, decisive: bool
) -> StoppedPlan:
    step = chess.Move.from_uci(threat.move)
    prey = step.to_square if board.color_at(step.to_square) == board.turn else None
    passed = board.copy(stack=False)
    passed.push(chess.Move.null())
    aims = move_purposes(passed, threat.move)
    return StoppedPlan(
        move=threat.move,
        piece=piece_ref(board, step.from_square),
        takes=piece_ref(board, prey) if prey is not None else None,
        gain_cp=max(0, threat.material_gain_cp),
        mate_in=-threat.mate_in if threat.mate_in is not None and threat.mate_in < 0 else None,
        purpose=next((p for p in aims if p.kind is not PurposeKind.SAVE), None),
        how=how,
        decisive=decisive,
    )


def _gain(board: chess.Board, pv: Sequence[UciMove], plies: int = 7) -> int:
    """수순을 따라가다 조용해진 판에서, 둘 차례인 쪽이 지금보다 얻은 기물 가치."""
    end, start, sign = board.copy(stack=False), balance(board), 1 if board.turn else -1
    calm: int | None = None
    for ply, uci in enumerate(pv[: plies + 3], start=1):
        end.push_uci(uci)
        if ply > plies and calm is not None:
            break
        if is_calm(end):
            calm = balance(end) - start
    return sign * (calm if calm is not None else balance(end) - start)


# --- 목적 ------------------------------------------------------------------------

_HOME_RANK = {chess.WHITE: 0, chess.BLACK: 7}
_CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
_ENDGAME_PIECES = 6  # 폰과 킹을 뺀 양쪽 기물이 이보다 많으면 킹을 가운데로 보내지 않는다


def move_purposes(board: chess.Board, move: UciMove) -> tuple[MovePurpose, ...]:
    """수가 바로 하는 일을 먼저 말할 순서로. 판만 보고 정하며, 좋은 수인지는 따지지 않는다."""
    step = chess.Move.from_uci(move)
    after = board.copy(stack=False)
    after.push(step)
    side, kind = board.turn, board.piece_type_at(step.from_square)
    origin, goal = step.from_square, step.to_square
    mover, to = piece_ref(board, origin), chess.square_name(goal)
    found = {
        PurposeKind.CASTLE: board.is_castling(step),
        PurposeKind.DEVELOP: _develops(board, step),
        PurposeKind.CENTER_PAWN: kind == chess.PAWN and goal in _CENTER,
        PurposeKind.SEVENTH: kind == chess.ROOK
        and chess.square_rank(goal) == abs(_HOME_RANK[side] - 6)
        and _bites_on_seventh(board, goal),
        PurposeKind.OPEN_FILE: kind == chess.ROOK
        and not _own_pawns(board, goal)
        and _own_pawns(board, origin),
        PurposeKind.PASSED_PAWN: kind == chess.PAWN and _is_free(board, origin),
        PurposeKind.KING_ACTIVE: kind == chess.KING
        and not board.is_castling(step)
        and chess.popcount(board.occupied & ~board.pawns & ~board.kings) <= _ENDGAME_PIECES
        and _from_middle(goal) < _from_middle(origin),
        PurposeKind.PAWN_BREAK: kind == chess.PAWN
        and not board.is_capture(step)
        and bool(after.attacks_mask(goal) & board.pawns & board.occupied_co[not side]),
    }
    purposes = {k: MovePurpose(kind=k, piece=mover, to=to) for k, true in found.items() if true}
    hanging = _hanging(board, side)
    if hanging and not _hanging(after, side):
        worst = max(hanging, key=lambda sq: PIECE_VALUES[board.piece_type_at(sq) or chess.PAWN])
        saved = piece_ref(board, worst)
        purposes[PurposeKind.SAVE] = MovePurpose(kind=PurposeKind.SAVE, piece=saved, to=to)
    return tuple(purposes[kind] for kind in PurposeKind if kind in purposes)


def _develops(board: chess.Board, step: chess.Move) -> bool:
    """처음 자리의 나이트나 비숍을 꺼낸다."""
    homes = {chess.KNIGHT: (1, 6), chess.BISHOP: (2, 5)}
    files = homes.get(board.piece_type_at(step.from_square) or chess.PAWN, ())
    home = chess.square_rank(step.from_square) == _HOME_RANK[board.turn]
    return home and chess.square_file(step.from_square) in files


def _bites_on_seventh(board: chess.Board, square: chess.Square) -> bool:
    """그 가로줄에 상대 폰이 있거나, 상대 킹이 그 뒤의 끝줄에 있다."""
    enemy, rank = not board.turn, chess.square_rank(square)
    king = board.king(enemy)
    boxed = king is not None and chess.square_rank(king) == _HOME_RANK[enemy]
    return boxed or bool(board.pawns & board.occupied_co[enemy] & chess.BB_RANKS[rank])


def _own_pawns(board: chess.Board, square: chess.Square) -> bool:
    file = chess.BB_FILES[chess.square_file(square)]
    return bool(board.pawns & board.occupied_co[board.turn] & file)


def _is_free(board: chess.Board, square: chess.Square) -> bool:
    """앞을 막거나 잡을 상대 폰이 없는 폰."""
    forward = 1 if board.turn else -1
    return not any(
        abs(chess.square_file(pawn) - chess.square_file(square)) <= 1
        and (chess.square_rank(pawn) - chess.square_rank(square)) * forward > 0
        for pawn in board.pieces(chess.PAWN, not board.turn)
    )


def _from_middle(square: chess.Square) -> int:
    return max(abs(2 * chess.square_file(square) - 7), abs(2 * chess.square_rank(square) - 7))


def _hanging(board: chess.Board, side: chess.Color) -> list[chess.Square]:
    """상대가 지금 잡으면 이득인 side의 기물."""
    now = board.copy(stack=False)
    if now.turn == side:
        if now.is_check():
            return []
        now.push(chess.Move.null())
    return [
        square
        for square in chess.SquareSet(now.occupied_co[side] & ~now.kings)
        if now.is_attacked_by(not side, square)
        and best_exchange(now, square) >= PIECE_VALUES[chess.PAWN]
    ]
