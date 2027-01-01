"""엔진 결과와 체스 규칙을 결합해 해설용 팩트를 만든다.

여기서 나온 값만이 LLM이 말해도 되는 내용이다. 모든 함수는 결정론적이며, 같은 국면과
같은 엔진 결과에는 항상 같은 JSON을 만든다.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import chess

from app.analyzer.stockfish_engine import StockfishEngine, load_board
from app.core.schemas import (
    AnalysisFactBundle,
    CastlingStatus,
    EngineLine,
    GameEnd,
    IllegalMoveFact,
    IllegalReason,
    KingFileLine,
    MoveAnalysis,
    MoveGrade,
    NullMoveThreat,
    PieceKind,
    PieceRef,
    PositionalFact,
    PositionAnalysis,
    Side,
    SidePosition,
    TacticalFact,
    TacticalTag,
)

REFUTATION_PLIES = 4
MIN_GAIN_CP = 100  # 이보다 작은 이득은 전술로 보지 않는다

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_KIND_KO = {
    PieceKind.PAWN: "폰",
    PieceKind.KNIGHT: "나이트",
    PieceKind.BISHOP: "비숍",
    PieceKind.ROOK: "룩",
    PieceKind.QUEEN: "퀸",
    PieceKind.KING: "킹",
}
_SIDE_KO = {Side.WHITE: "백", Side.BLACK: "흑"}


class FactExtractor:
    def __init__(self, engine: StockfishEngine) -> None:
        self._engine = engine

    async def extract(
        self,
        fen: str,
        move_uci: str,
        *,
        depth: int | None = None,
        time_limit: float | None = None,
    ) -> MoveAnalysis:
        """수 하나를 분석한다. 불법 수면 엔진을 부르지 않고 그 이유를 반환한다."""
        board = load_board(fen)
        move = chess.Move.from_uci(move_uci)
        if illegal := explain_illegal_move(board, move):
            return illegal

        evaluation = await self._engine.evaluate_move(
            fen, move_uci, depth=depth, time_limit=time_limit
        )
        best, played = evaluation.before.lines[0], evaluation.played
        passed = await self._engine.analyze_null_move(
            fen, depth=depth, time_limit=time_limit
        )
        after = board.copy()
        after.push(move)
        replay = _replay(after, played.pv[1:])
        refutation = played.pv[1 : 1 + REFUTATION_PLIES]
        delta = _material(replay.final, board.turn) - _material(board, board.turn)

        return AnalysisFactBundle(
            fen_before=board.fen(),
            fen_after=after.fen(),
            side=_side(board.turn),
            move=move_uci,
            san=board.san(move),
            depth=evaluation.before.depth,
            eval_before_cp=best.score_cp,
            eval_after_cp=played.score_cp,
            cp_loss=evaluation.cp_loss,
            mate_in_before=best.mate_in,
            mate_in=played.mate_in,
            grade=grade_move(best, played),
            game_end=_game_end(after),
            best_moves=tuple(
                line.model_copy(update={"pv": line.pv[: 1 + REFUTATION_PLIES]})
                for line in evaluation.before.lines
            ),
            refutation_pv=refutation,
            refutation_san=_to_san(after, refutation),
            material_delta_cp=delta,
            null_move_threat=_threat(passed, best.score_cp) if passed else None,
            tactics=_tactics(board, move, replay, delta, played.mate_in),
            positional=describe_position(after),
            classic_eval_breakdown=evaluation.before.classic_eval_breakdown,
        )


# --- 등급 --------------------------------------------------------------------


def grade_move(best: EngineLine, played: EngineLine) -> MoveGrade:
    """cp 손실을 승률 손실로 바꿔 등급을 매긴다.

    같은 200cp 손실도 팽팽한 국면에서는 치명적이고 이미 이긴 국면에서는 사소하다.
    기준값과 메이트 처리는 Lichess의 분석 방식을 따른다.
    """
    if played.move == best.move or played.score_cp >= best.score_cp:
        return MoveGrade.BEST

    best_mates = best.mate_in is not None and best.mate_in > 0
    best_is_mated = best.mate_in is not None and best.mate_in < 0
    played_mates = played.mate_in is not None and played.mate_in > 0
    played_is_mated = played.mate_in is not None and played.mate_in < 0

    if played_is_mated and not best_is_mated:
        return _grade_mate_swing(-best.score_cp)
    if best_mates and not played_mates:
        return _grade_mate_swing(played.score_cp)

    loss = _win_percent(best.score_cp) - _win_percent(played.score_cp)
    if loss >= 15:
        return MoveGrade.BLUNDER
    if loss >= 10:
        return MoveGrade.MISTAKE
    if loss >= 5:
        return MoveGrade.INACCURACY
    return MoveGrade.GOOD


def _grade_mate_swing(already_decided_cp: int) -> MoveGrade:
    """메이트를 놓치거나 허용한 수. 승부가 이미 기울어 있었다면 덜 나쁘게 본다."""
    if already_decided_cp > 999:
        return MoveGrade.INACCURACY
    if already_decided_cp > 700:
        return MoveGrade.MISTAKE
    return MoveGrade.BLUNDER


def _win_percent(cp: int) -> float:
    clamped = max(-1000, min(1000, cp))
    return 100 / (1 + math.exp(-0.00368208 * clamped))


# --- 기물 교환 계산 ------------------------------------------------------------


def exchange_gain(board: chess.Board, capture: chess.Move) -> int:
    """capture로 시작해 그 칸에서 서로 최선으로 교환할 때 얻는 기물 가치."""
    gain = _captured_value(board, capture)
    if capture.promotion is not None:
        gain += PIECE_VALUES[capture.promotion] - PIECE_VALUES[chess.PAWN]
    board.push(capture)
    gain -= best_exchange(board, capture.to_square)
    board.pop()
    return gain


def best_exchange(board: chess.Board, square: chess.Square) -> int:
    """둘 차례인 쪽이 square의 기물을 잡아 얻을 수 있는 이득. 손해면 0."""
    capture = _cheapest_capture(board, square)
    return max(0, exchange_gain(board, capture)) if capture is not None else 0


def _cheapest_capture(board: chess.Board, square: chess.Square) -> chess.Move | None:
    """가장 싼 기물로 square를 잡는 합법 수. 핀 걸린 기물이나 체크 상태도 올바르게 처리된다.

    교환을 계산할 때마다 부르므로, 모든 합법 수를 만들지 않고 square를 겨누는 기물만 본다. 값이 같은
    기물은 두는 쪽에서 본 자리로 순서를 정해, 색을 뒤집어도 같은 답이 나온다.
    """
    if board.color_at(square) != (not board.turn):
        passing = board.generate_legal_captures(to_mask=chess.BB_SQUARES[square])  # 앙파상
        return min(passing, key=lambda move: move.from_square, default=None)
    last = chess.square_rank(square) in (0, 7)

    def cost(origin: chess.Square) -> tuple[int, int]:
        piece_type = board.piece_type_at(origin) or chess.PAWN
        value = 10_000 if piece_type == chess.KING else PIECE_VALUES[piece_type]
        return value, origin if board.turn == chess.WHITE else chess.square_mirror(origin)

    for origin in sorted(board.attackers(board.turn, square), key=cost):
        promotes = last and board.piece_type_at(origin) == chess.PAWN
        move = chess.Move(origin, square, chess.QUEEN if promotes else None)
        if not board.is_into_check(move):
            return move
    return None


def _captured_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return PIECE_VALUES[chess.PAWN]
    piece_type = board.piece_type_at(move.to_square)
    return PIECE_VALUES[piece_type] if piece_type is not None else 0


def _material(board: chess.Board, color: chess.Color) -> int:
    return sum(
        PIECE_VALUES[piece.piece_type] * (1 if piece.color == color else -1)
        for piece in board.piece_map().values()
    )


# --- 수순 따라 두기 -------------------------------------------------------------


@dataclass(frozen=True)
class _Capture:
    ply: int
    by: chess.Color
    victim: PieceRef


@dataclass
class _Replay:
    """둔 수 직후(boards[0])부터 수순을 따라 둔 기록. boards[n]은 n번째 수 직후."""

    boards: list[chess.Board]
    moves: list[chess.Move] = field(default_factory=list)
    captures: list[_Capture] = field(default_factory=list)

    @property
    def final(self) -> chess.Board:
        return self.boards[-1]

    def is_captured(self, target: PieceRef, by: chess.Color, after_ply: int) -> bool:
        """target이 after_ply 이후 움직이지 않은 채 잡히는지 확인한다."""
        square = chess.parse_square(target.square)
        for ply, move in enumerate(self.moves[after_ply:], start=after_ply + 1):
            if any(
                c.ply == ply and c.by == by and c.victim == target for c in self.captures
            ):
                return True
            if move.from_square == square:
                return False
        return False


def _replay(after: chess.Board, pv: Sequence[str]) -> _Replay:
    """반박 수순을 둔다. 교환 도중에 끊기면 기물 계산이 틀리므로 잡는 수는 이어서 둔다."""
    replay = _Replay(boards=[after.copy()])
    for ply, uci in enumerate(pv, start=1):
        board = replay.final.copy()
        move = chess.Move.from_uci(uci)
        if ply > REFUTATION_PLIES and not board.is_capture(move):
            break
        if board.is_capture(move):
            square = move.to_square
            if board.is_en_passant(move):
                square = chess.square(
                    chess.square_file(move.to_square), chess.square_rank(move.from_square)
                )
            replay.captures.append(_Capture(ply, board.turn, _ref(board, square)))
        board.push(move)
        replay.moves.append(move)
        replay.boards.append(board)
    return replay


def _threat(passed: PositionAnalysis, eval_before_cp: int) -> NullMoveThreat:
    """한 수 쉰 국면의 분석(상대 관점)을 수를 두는 쪽 관점의 위협으로 바꾼다."""
    line = passed.lines[0]
    board = chess.Board(passed.fen)
    opponent = board.turn
    gain = _material(_replay(board, line.pv).final, opponent) - _material(board, opponent)
    mates = line.mate_in is not None and line.mate_in > 0
    return NullMoveThreat(
        move=line.move,
        san=line.san,
        pv=line.pv[:REFUTATION_PLIES],
        eval_cp=-line.score_cp,
        mate_in=-line.mate_in if line.mate_in is not None else None,
        swing_cp=eval_before_cp + line.score_cp,
        material_gain_cp=gain,
        is_serious=mates or gain >= MIN_GAIN_CP,
    )


# --- 전술 --------------------------------------------------------------------


def _tactics(
    before: chess.Board,
    move: chess.Move,
    replay: _Replay,
    material_delta: int,
    mate_in: int | None,
) -> tuple[TacticalFact, ...]:
    mover = before.turn
    facts: list[TacticalFact] = []
    facts += _mate_facts(replay, mover, mate_in, move)
    facts += _material_facts(before, move, replay, mover, material_delta)
    facts += _hanging_facts(before, move, replay, mover)
    facts += _fork_facts(move, replay, mover)
    facts += _pin_facts(replay, mover)
    return tuple(facts)


def _mate_facts(
    replay: _Replay, mover: chess.Color, mate_in: int | None, move: chess.Move
) -> list[TacticalFact]:
    if mate_in is None:
        return []
    winner = mover if mate_in > 0 else not mover
    count = abs(mate_in)
    king = _king_ref(replay.boards[0], not winner)
    if winner == mover:
        ply, actor = 0, _ref(replay.boards[0], move.to_square)
    else:
        ply, actor = 1, _ref(replay.boards[1], replay.moves[0].to_square)
    text = (
        f"{_ko(actor)} 체크메이트"
        if count == 1
        else f"{_SIDE_KO[_side(winner)]}의 {count}수 강제 메이트, 첫 수는 {_ko(actor)}"
    )
    return [
        TacticalFact(
            tag=TacticalTag.MATE_THREAT,
            side=_side(winner),
            ply=ply,
            actor=actor,
            targets=(king,),
            mate_in=count,
            realized=True,
            description=f"{text} (대상: {_ko(king)})",
        )
    ]


def _material_facts(
    before: chess.Board,
    move: chess.Move,
    replay: _Replay,
    mover: chess.Color,
    delta: int,
) -> list[TacticalFact]:
    if abs(delta) < MIN_GAIN_CP:
        return []
    winner = mover if delta > 0 else not mover
    captures = list(replay.captures)
    if before.is_capture(move) and not before.is_en_passant(move):
        captures.insert(0, _Capture(0, mover, _ref(before, move.to_square)))
    won = [c for c in captures if c.by == winner]
    taken = ", ".join(_ko(c.victim) for c in won) or "없음(승격)"
    return [
        TacticalFact(
            tag=TacticalTag.CAPTURE_GAIN,
            side=_side(winner),
            ply=won[0].ply if won else 0,
            targets=tuple(c.victim for c in won),
            material_cp=abs(delta),
            realized=True,
            description=(
                f"{_SIDE_KO[_side(winner)]}의 기물 순이득 {_pawns(abs(delta))}"
                f" (잡는 기물: {taken})"
            ),
        )
    ]


def _hanging_facts(
    before: chess.Board, move: chess.Move, replay: _Replay, mover: chess.Color
) -> list[TacticalFact]:
    """상대가 둘 차례인 국면(0, 2플라이)에서 잡으면 이득인 기물을 찾는다."""
    facts: list[TacticalFact] = []
    seen: set[PieceRef] = set()
    for ply in (0, 2):
        if ply >= len(replay.boards):
            break
        board = replay.boards[ply]
        last = move if ply == 0 else replay.moves[ply - 1]
        previous = before if ply == 0 else replay.boards[ply - 1]
        for square in chess.SquareSet(board.occupied_co[mover]):
            piece = _ref(board, square)
            capture = _cheapest_capture(board, square)
            if capture is None or piece in seen:
                continue
            gain = exchange_gain(board, capture)
            if square == last.to_square:
                # 방금 기물을 잡고 들어간 칸이면 되잡혀도 그만큼은 이미 번 것이다.
                gain -= _captured_value(previous, last)
            if gain < MIN_GAIN_CP:
                continue
            realized = replay.is_captured(piece, not mover, ply)
            # 폰은 모양만으로는 너무 흔하고, 이후 국면은 실제로 잡힐 때만 의미가 있다.
            if not realized and (ply > 0 or piece.kind is PieceKind.PAWN):
                continue
            seen.add(piece)
            attacker = _ref(board, capture.from_square)
            defended = bool(board.attackers(mover, square))
            facts.append(
                TacticalFact(
                    tag=TacticalTag.HANGING_PIECE,
                    side=_side(not mover),
                    ply=ply,
                    actor=attacker,
                    targets=(piece,),
                    material_cp=gain,
                    realized=realized,
                    description=(
                        f"{_ko(piece)} {'수비 부족' if defended else '무방비'},"
                        f" {_ko(attacker)}에게 공격받음"
                    ),
                )
            )
    return facts


def fork_targets(board: chess.Board, square: chess.Square) -> list[PieceRef]:
    """square의 기물이 동시에 노리는 기물. 방금 둔 쪽의 기물이어야 한다.

    잡아서 이득이 되는 기물(폰 제외)과 체크당한 킹만 센다. 공격하는 기물이 그냥
    잡히는 자리라면 포크로 보지 않는다.
    """
    if best_exchange(board, square) > 0:
        return []
    attacking = _with_turn(board, not board.turn)
    targets: list[PieceRef] = []
    for target in board.attacks(square) & board.occupied_co[board.turn]:
        piece_type = board.piece_type_at(target)
        if piece_type == chess.KING:
            targets.append(_ref(board, target))
        elif piece_type != chess.PAWN:
            captures = attacking.generate_legal_captures(
                chess.BB_SQUARES[square], chess.BB_SQUARES[target]
            )
            gains = [exchange_gain(attacking, c) for c in list(captures)]
            if max(gains, default=0) >= MIN_GAIN_CP:
                targets.append(_ref(board, target))
    return targets if len(targets) >= 2 else []


def _fork_facts(
    move: chess.Move, replay: _Replay, mover: chess.Color
) -> list[TacticalFact]:
    """둔 수 자체의 포크와, 수순에서 상대가 거는 포크."""
    facts: list[TacticalFact] = []
    for ply in (0, 1, 3):
        if ply >= len(replay.boards):
            break
        board = replay.boards[ply]
        square = (move if ply == 0 else replay.moves[ply - 1]).to_square
        targets = fork_targets(board, square)
        if not targets:
            continue
        side = mover if ply == 0 else not mover
        actor = _ref(board, square)
        facts.append(
            TacticalFact(
                tag=TacticalTag.FORK,
                side=_side(side),
                ply=ply,
                actor=actor,
                targets=tuple(targets),
                realized=any(replay.is_captured(t, side, ply) for t in targets),
                description=(
                    f"{_ko(actor)} → {', '.join(_ko(t) for t in targets)} 동시 공격"
                ),
            )
        )
    return facts


@dataclass(frozen=True)
class Pin:
    pinner: PieceRef
    pinned: PieceRef
    behind: PieceRef

    @property
    def absolute(self) -> bool:
        return self.behind.kind is PieceKind.KING


def find_pins(board: chess.Board) -> list[Pin]:
    """양측의 핀. 상대 핀은 뒤의 기물을 잡는 것이 실제로 이득일 때만 센다.

    핀을 건 기물을 상대가 지금 바로 이득을 보며 잡을 수 있으면 제외한다.
    """
    pins: list[Pin] = []
    for square in chess.SquareSet(board.bishops | board.rooks | board.queens):
        color = board.color_at(square)
        assert color is not None
        if board.turn != color and best_exchange(board, square) > 0:
            continue
        for front in board.attacks(square) & board.occupied_co[not color]:
            behind = _next_on_ray(board, square, front)
            if behind is None or board.color_at(behind) == color:
                continue
            pin = Pin(_ref(board, square), _ref(board, front), _ref(board, behind))
            if pin.pinned.kind is PieceKind.KING:
                continue
            if pin.absolute or _is_relative_pin(board, square, front, behind):
                pins.append(pin)
    return pins


def _next_on_ray(
    board: chess.Board, origin: chess.Square, front: chess.Square
) -> chess.Square | None:
    """origin에서 front를 지나 처음 만나는 기물의 칸."""
    file_step = _sign(chess.square_file(front) - chess.square_file(origin))
    rank_step = _sign(chess.square_rank(front) - chess.square_rank(origin))
    file = chess.square_file(front) + file_step
    rank = chess.square_rank(front) + rank_step
    while 0 <= file < 8 and 0 <= rank < 8:
        square = chess.square(file, rank)
        if board.piece_at(square) is not None:
            return square
        file, rank = file + file_step, rank + rank_step
    return None


def _is_relative_pin(
    board: chess.Board, pinner: chess.Square, front: chess.Square, behind: chess.Square
) -> bool:
    values = [
        PIECE_VALUES[board.piece_type_at(s) or chess.PAWN]
        for s in (pinner, front, behind)
    ]
    if values[1] == PIECE_VALUES[chess.PAWN] or values[2] <= values[1]:
        return False
    owner = board.color_at(behind)
    assert owner is not None
    defenders = board.attackers(owner, behind)
    defenders.discard(front)
    return values[2] > values[0] or not defenders


def _pin_facts(replay: _Replay, mover: chess.Color) -> list[TacticalFact]:
    """둔 직후의 모든 핀과, 수순에서 상대가 새로 거는 핀."""
    facts: list[TacticalFact] = []
    # 핀을 건 기물이 같은 선에서 움직이기만 한 경우를 새 핀으로 세지 않는다.
    seen: set[tuple[PieceRef, PieceRef]] = set()
    for ply, board in enumerate(replay.boards[: REFUTATION_PLIES + 1]):
        for pin in find_pins(board):
            if (pin.pinned, pin.behind) in seen:
                continue
            seen.add((pin.pinned, pin.behind))
            side = _color(pin.pinner.side)
            if ply > 0 and side == mover:
                continue
            facts.append(
                TacticalFact(
                    tag=TacticalTag.PIN,
                    side=pin.pinner.side,
                    ply=ply,
                    actor=pin.pinner,
                    targets=(pin.pinned,),
                    pinned_to=pin.behind,
                    absolute_pin=pin.absolute,
                    realized=any(
                        replay.is_captured(t, side, ply) for t in (pin.pinned, pin.behind)
                    ),
                    description=(
                        f"{_ko(pin.pinner)} → {_ko(pin.pinned)}"
                        f" {'절대' if pin.absolute else '상대'} 핀"
                        f" (뒤: {_ko(pin.behind)})"
                    ),
                )
            )
    return facts


# --- 포지션 -------------------------------------------------------------------


def describe_position(board: chess.Board) -> PositionalFact:
    white, black = (_describe_side(board, color) for color in (chess.WHITE, chess.BLACK))
    return PositionalFact(
        white=white, black=black, mobility_diff=white.mobility - black.mobility
    )


def _describe_side(board: chess.Board, color: chess.Color) -> SidePosition:
    king = _king(board, color)
    king_file = chess.square_file(king)
    pawns = board.pieces(chess.PAWN, color)
    per_file = [len(pawns & chess.BB_FILES[f]) for f in range(8)]
    heavy = (board.rooks | board.queens) & board.occupied_co[not color]
    lines = [
        _king_file_line(board, king, s)
        for s in chess.SquareSet(heavy)
        if abs(chess.square_file(s) - king_file) <= 1 and not per_file[chess.square_file(s)]
    ]
    # 반열린 파일은 상대 룩이나 퀸의 길이 킹 쪽으로 실제로 트였을 때만 넣는다.
    open_files = [
        f
        for f in range(max(0, king_file - 1), min(7, king_file + 1) + 1)
        if not board.pawns & chess.BB_FILES[f]
        or any(li.immediate and li.file == chess.FILE_NAMES[f] for li in lines)
    ]
    isolated = [
        s
        for s in pawns
        if not any(
            per_file[f]
            for f in (chess.square_file(s) - 1, chess.square_file(s) + 1)
            if 0 <= f < 8
        )
    ]
    status, inferred = _castling(board, color)
    return SidePosition(
        castling=status,
        castling_inferred=inferred,
        kingside_right=board.has_kingside_castling_rights(color),
        queenside_right=board.has_queenside_castling_rights(color),
        king_square=chess.square_name(king),
        in_check=board.is_attacked_by(not color, king),
        king_on_open_file=king_file in open_files,
        open_files_near_king=tuple(chess.FILE_NAMES[f] for f in open_files),
        enemy_heavy_pieces_on_those_files=tuple(
            _ref(board, s)
            for s in chess.SquareSet(heavy)
            if chess.square_file(s) in open_files
        ),
        king_file_lines=tuple(li for li in lines if chess.FILE_NAMES.index(li.file) in open_files),
        mobility=_mobility(board, color),
        isolated_pawn_count=len(isolated),
        isolated_pawns=tuple(chess.square_name(s) for s in isolated),
        doubled_pawn_count=sum(n - 1 for n in per_file if n > 1),
        doubled_pawn_files=tuple(chess.FILE_NAMES[f] for f, n in enumerate(per_file) if n > 1),
    )


def _king_file_line(
    board: chess.Board, king: chess.Square, attacker: chess.Square
) -> KingFileLine:
    """attacker가 파일을 따라 킹(옆 파일이면 킹의 바로 옆 칸)까지 가는 길을 본다.

    킹 바로 옆 칸에 선 기물은 길을 막는 것이 아니라 그 줄이 닿는 곳이므로 막는 기물로 세지 않는다.
    """
    file = chess.square_file(attacker)
    way = chess.SquareSet.between(attacker, chess.square(file, chess.square_rank(king)))
    found = sorted(way & board.occupied, key=lambda s: chess.square_distance(attacker, s))
    return KingFileLine(
        file=chess.FILE_NAMES[file],
        attacker=_ref(board, attacker),
        blockers=tuple(_ref(board, s) for s in found),
        immediate=not found,
        half_open=bool(board.pawns & chess.BB_FILES[file]),
    )


def _castling(board: chess.Board, color: chess.Color) -> tuple[CastlingStatus, bool]:
    """캐슬링 상태와, 그 값이 배치로 추정한 것인지 여부."""
    if board.has_castling_rights(color):
        return CastlingStatus.AVAILABLE, False
    king = _king(board, color)
    home = 0 if color == chess.WHITE else 7
    rook_files = {
        chess.square_file(s)
        for s in board.pieces(chess.ROOK, color)
        if chess.square_rank(s) == home
    }
    if chess.square_rank(king) == home:
        file = chess.square_file(king)
        # 킹 바깥쪽에 룩이 갇혀 있으면 캐슬링이 아니라 킹이 걸어간 것이다.
        if file >= 6 and not any(f > file for f in rook_files):
            return CastlingStatus.CASTLED_KINGSIDE, True
        if file <= 2 and not any(f < file for f in rook_files):
            return CastlingStatus.CASTLED_QUEENSIDE, True
    return CastlingStatus.LOST, False


def _mobility(board: chess.Board, color: chess.Color) -> int:
    """color가 둘 차례라고 가정한 합법 이동 수."""
    view = board if board.turn == color else _with_turn(board, color)
    enemy_king = _king(board, not color)
    return sum(1 for move in view.legal_moves if move.to_square != enemy_king)


# --- 불법 수 -------------------------------------------------------------------


@dataclass(frozen=True)
class _Violation:
    reason: IllegalReason
    text: str
    attackers: tuple[PieceRef, ...] = ()


def explain_illegal_move(
    board: chess.Board, move: chess.Move
) -> IllegalMoveFact | None:
    """합법이면 None, 불법이면 어떤 규칙을 어겼는지 반환한다."""
    # board.is_legal()은 e1h1 같은 체스960식 캐슬링 표기도 받아들이므로 쓰지 않는다.
    if move in list(board.legal_moves):
        return None
    violation = _find_violation(board, move)
    has_piece = board.piece_at(move.from_square) is not None
    return IllegalMoveFact(
        fen=board.fen(),
        move=move.uci(),
        reason=violation.reason,
        piece=_ref(board, move.from_square) if has_piece else None,
        king=_king_ref(board, board.turn),
        attackers=violation.attackers,
        description=violation.text,
    )


def _find_violation(board: chess.Board, move: chess.Move) -> _Violation:
    piece = board.piece_at(move.from_square)
    if piece is None:
        return _Violation(
            IllegalReason.NO_PIECE, f"{chess.square_name(move.from_square)} 칸이 비어 있음"
        )
    name = _ko(_ref(board, move.from_square))
    if piece.color != board.turn:
        turn = _SIDE_KO[_side(board.turn)]
        return _Violation(IllegalReason.NOT_YOUR_TURN, f"{name}: 지금은 {turn} 차례")
    if move.promotion and chess.Move(move.from_square, move.to_square) in list(
        board.legal_moves
    ):
        return _Violation(
            IllegalReason.PROMOTION_NOT_ALLOWED, f"{name}: 승격할 수 없는 수에 승격 기물을 지정함"
        )
    if _is_castling_attempt(board, move):
        return _castling_violation(board, move)
    if board.color_at(move.to_square) == board.turn:
        blocker = _ko(_ref(board, move.to_square))
        return _Violation(
            IllegalReason.OWN_PIECE_ON_TARGET, f"{name}: 도착 칸에 자기 기물 있음({blocker})"
        )
    if not board.is_pseudo_legal(move):
        return _movement_violation(board, move, name)
    return _king_safety_violation(board, move, name)


def _king_safety_violation(
    board: chess.Board, move: chess.Move, name: str
) -> _Violation:
    """움직임 자체는 맞지만 두고 나면 자기 킹이 잡히는 수."""
    moved = board.copy()
    moved.push(move)
    attackers = _king_attackers(moved, board.turn)
    line = f"{_ko(_king_ref(moved, board.turn))} ← {', '.join(map(_ko, attackers))}"
    if board.piece_type_at(move.from_square) == chess.KING:
        reason, text = IllegalReason.KING_INTO_CHECK, "상대가 공격하는 칸으로 킹 이동"
    elif board.is_check():
        reason, text = IllegalReason.CHECK_NOT_RESOLVED, "체크를 막거나 피하지 못함"
    elif board.is_pinned(board.turn, move.from_square):
        reason, text = IllegalReason.PINNED_PIECE, "절대 핀에 걸려 있어 움직이면 킹이 노출됨"
    else:
        reason, text = IllegalReason.EXPOSES_KING, "두고 나면 킹이 노출됨"
    return _Violation(reason, f"{name}: {text} ({line})", attackers)


def _movement_violation(
    board: chess.Board, move: chess.Move, name: str
) -> _Violation:
    dst = chess.square_name(move.to_square)
    if move.promotion is None and board.is_pseudo_legal(
        chess.Move(move.from_square, move.to_square, chess.QUEEN)
    ):
        return _Violation(
            IllegalReason.PROMOTION_REQUIRED, f"{name}: 승격할 기물을 정해야 함"
        )
    blockers = chess.SquareSet.between(move.from_square, move.to_square) & board.occupied
    empty = chess.Board(None)
    empty.set_piece_at(move.from_square, board.piece_at(move.from_square))
    empty.turn = board.turn
    if blockers and empty.is_pseudo_legal(move):
        first = min(
            blockers, key=lambda s: chess.square_distance(move.from_square, s)
        )
        return _Violation(
            IllegalReason.PATH_BLOCKED, f"{name}: 길이 막힘({_ko(_ref(board, first))})"
        )
    return _Violation(
        IllegalReason.PIECE_CANNOT_MOVE_THERE,
        f"{name}: {dst} 칸은 이 기물의 행마로 갈 수 없음",
    )


def _is_castling_attempt(board: chess.Board, move: chess.Move) -> bool:
    home = chess.E1 if board.turn == chess.WHITE else chess.E8
    return (
        move.from_square == home
        and board.piece_type_at(home) == chess.KING
        and move.to_square in (home + 2, home - 2)
    )


def _castling_violation(board: chess.Board, move: chess.Move) -> _Violation:
    color = board.turn
    kingside = move.to_square > move.from_square
    name = f"{_SIDE_KO[_side(color)]} {'킹사이드' if kingside else '퀸사이드'} 캐슬링"
    has_right = (
        board.has_kingside_castling_rights(color)
        if kingside
        else board.has_queenside_castling_rights(color)
    )
    if not has_right:
        return _Violation(
            IllegalReason.CASTLING_RIGHT_LOST, f"{name}: 킹이나 룩이 이미 움직여 권리가 없음"
        )
    corner = move.from_square + (3 if kingside else -4)
    blockers = chess.SquareSet.between(move.from_square, corner) & board.occupied
    if blockers:
        listed = ", ".join(_ko(_ref(board, s)) for s in blockers)
        return _Violation(
            IllegalReason.CASTLING_BLOCKED, f"{name}: 킹과 룩 사이에 기물 있음({listed})"
        )
    if board.is_check():
        attackers = _king_attackers(board, color)
        listed = ", ".join(map(_ko, attackers))
        return _Violation(
            IllegalReason.CASTLING_OUT_OF_CHECK,
            f"{name}: 체크 상태에서는 불가({listed})",
            attackers,
        )
    step = 1 if kingside else -1
    path = (move.from_square + step, move.to_square)
    attackers = tuple(
        dict.fromkeys(_ref(board, a) for s in path for a in board.attackers(not color, s))
    )
    listed = ", ".join(map(_ko, attackers))
    return _Violation(
        IllegalReason.CASTLING_THROUGH_CHECK,
        f"{name}: 킹이 지나거나 도착하는 칸이 공격받음({listed})",
        attackers,
    )


# --- 공용 도우미 ----------------------------------------------------------------


def _game_end(board: chess.Board) -> GameEnd | None:
    if board.is_checkmate():
        return GameEnd.CHECKMATE
    if board.is_stalemate():
        return GameEnd.STALEMATE
    if board.is_insufficient_material():
        return GameEnd.INSUFFICIENT_MATERIAL
    return None


def _with_turn(board: chess.Board, color: chess.Color) -> chess.Board:
    """차례만 바꾼 사본. 앙파상은 직전 수에만 유효하므로 지운다."""
    view = board.copy(stack=False)
    view.turn = color
    view.ep_square = None
    return view


def _to_san(board: chess.Board, pv: Iterable[str]) -> tuple[str, ...]:
    view = board.copy(stack=False)
    return tuple(view.san_and_push(chess.Move.from_uci(uci)) for uci in pv)


def _king(board: chess.Board, color: chess.Color) -> chess.Square:
    square = board.king(color)
    assert square is not None  # load_board()가 킹의 존재를 보장한다
    return square


def _king_ref(board: chess.Board, color: chess.Color) -> PieceRef:
    return _ref(board, _king(board, color))


def _king_attackers(board: chess.Board, color: chess.Color) -> tuple[PieceRef, ...]:
    return tuple(
        _ref(board, s) for s in board.attackers(not color, _king(board, color))
    )


def _ref(board: chess.Board, square: chess.Square) -> PieceRef:
    piece = board.piece_at(square)
    if piece is None:
        raise ValueError(f"{chess.square_name(square)}에 기물이 없습니다")
    return PieceRef(
        side=_side(piece.color),
        kind=PieceKind(chess.piece_name(piece.piece_type)),
        square=chess.square_name(square),
    )


def _side(color: chess.Color) -> Side:
    return Side.WHITE if color == chess.WHITE else Side.BLACK


def _color(side: Side) -> chess.Color:
    return chess.WHITE if side is Side.WHITE else chess.BLACK


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def _ko(piece: PieceRef) -> str:
    return f"{_SIDE_KO[piece.side]} {_KIND_KO[piece.kind]} {piece.square}"


def _pawns(cp: int) -> str:
    return f"폰 {cp // 100}개 가치"
