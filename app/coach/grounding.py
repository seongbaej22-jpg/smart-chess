"""해설 문장이 팩트를 벗어나지 않았는지 검사한다(Zero Hallucination).

프롬프트로 부탁하는 것만으로는 작은 모델의 환각을 막을 수 없다. 여기를 통과하지 못한
LLM 문장은 재생되지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import chess

from app.analyzer.move_advice import MoveAdvice, Stopped
from app.analyzer.move_reasons import MoveReasons, track
from app.coach.korean import KIND_KO, kind_of, other, side_of
from app.coach.narration import lasting_weakness
from app.coach.schemas import MAX_SPEAK_CHARS, MIN_SPEAK_CHARS, BeatRequest
from app.core.schemas import (
    AnalysisFactBundle,
    GameEnd,
    IllegalMoveFact,
    IllegalReason,
    PieceKind,
    PieceRef,
    PositionalFact,
    Side,
    TacticalTag,
)

_KIND_OF = {name: kind for kind, name in KIND_KO.items()}
_SIDE_OF = {"백": Side.WHITE, "흑": Side.BLACK}

_SQUARE = re.compile(r"(?<![A-Za-z0-9])([a-hA-H][1-8])(?![0-9])")
_KINDS = "나이트|비숍|폰|룩|퀸|킹"
_KIND = re.compile(rf"(?<![가-힣])({_KINDS})(?!사이드)")
# '백의 e5 퀸', 'e5에 있는 흑 퀸', '흑 나이트 c6'처럼 기물의 위치를 말하는 표현
_PLACED = re.compile(
    rf"(?:(백|흑)(?:의)?\s?)?([a-h][1-8])(?:의|에\s?있는)?\s?(?:(백|흑)\s?)?({_KINDS})(?!사이드)"
)
_PLACED_AFTER = re.compile(rf"(?:(백|흑)(?:의)?\s?)?(?<![가-힣])({_KINDS})\s([a-h][1-8])")
_MATE_COUNT = re.compile(r"(\d+)\s?수\s?(?:안|만|뒤|후|메이트|내)")
_PAWN_COUNT = re.compile(r"폰\s?(\d+)\s?개")
_AHEAD = re.compile(r"(백|흑)(?:이|은|의)?\s(?:[가-힣]+\s){0,3}(유리|앞서|우세|편한)")
_BEHIND = re.compile(r"(백|흑)(?:이|은|의)?\s(?:[가-힣]+\s){0,3}(불리|밀리|뒤처)")
# 팩트에 없는 개념. 작은 모델이 즐겨 지어내는 전술, 오프닝 이름, 수비 관계다.
_UNSUPPORTED = re.compile(
    r"보호|지켜\s?주|지키고\s?있|스큐어|꼬챙이|디스커버|희생|갬빗|디펜스|오프닝|이탈리안|시실리안|프렌치|카로칸|추크츠방|외통"
)
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\u0400-\u04ff]")
_SIDE_WORD = re.compile(r"(?<![가-힣])(백|흑)(?=의|이|은|만|\s|$)")
_HANGUL = re.compile(r"[가-힣]")
_MID_SENTENCE_END = re.compile(r"[.!?。]\s*\S")


# 초안에 없으면 새로운 주장이 되는 낱말
_CLAIMS = re.compile(
    r"유리|불리|앞서|뒤처|열린|열려|막(?=[고아는은지])|막[혀혔힌히]|고립|통과|겹|전초|묶|핀|포크|스큐어|승격|메이트|체크|캐슬링|"
    r"공간|중앙|전개|활약|부진|안전|위험|불안|희생|교환|약점|보호|지켜|노리|노려|공격|잡|"
    r"겨[누눠]|압박|침투|뚫"
)
# 유불리의 정도. 빠지거나 바뀌면 다른 진단이 된다
_DEGREE = re.compile(r"조금|약간|살짝|확실히|크게|훨씬|많이|비슷")
_POLITE_END = re.compile(r"요[.!?~]*$")
_NEGATIVE = re.compile(r"못|않|없|아니|(?<![가-힣])안\s")
_MIN_OVERLAP = 0.5
_NUMBER = re.compile(r"(?<![a-hA-H\d])\d+")


def unfaithful(text: str, draft: str) -> list[str]:
    """형세 설명은 초안의 뜻을 그대로 옮겨야 한다. 초안에 없는 주장이 끼면 문제로 본다.

    '누가 누구를 막고 있다' 같은 관계는 팩트 목록만으로 참인지 가릴 수 없다. 그래서 국면
    설명은 칸, 편, 기물, 숫자, 주장하는 낱말, 부정 여부가 모두 초안과 맞을 때만 받아들인다.
    """
    found = _malformed(text)
    for pattern, name in (
        (_SQUARE, "칸"),
        (_KIND, "기물"),
        (_NUMBER, "숫자"),
        (_CLAIMS, "주장"),
        (_SIDE_WORD, "편"),
    ):
        extra = _words(pattern, text) - _words(pattern, draft)
        found += [f"초안에 없는 {name} {word}" for word in sorted(extra)]
    lost = set(_SQUARE.findall(draft)) - set(_SQUARE.findall(text.lower()))
    found += [f"빠진 칸 {square}" for square in sorted(lost)]
    if set(_DEGREE.findall(text)) != set(_DEGREE.findall(draft)):
        found.append("초안과 정도가 다름")
    if bool(_NEGATIVE.search(text)) != bool(_NEGATIVE.search(draft)):
        found.append("초안과 긍정·부정이 다름")
    if _overlap(text, draft) < _MIN_OVERLAP:
        found.append("초안의 뜻이 남아 있지 않음")
    return found


def _words(pattern: re.Pattern[str], sentence: str) -> set[str]:
    """찾은 낱말들. '막혀'와 '막혔'은 같은 말이지만 '막다'와 '막히다'는 다른 말로 본다."""
    found: list[str] = pattern.findall(sentence.lower())
    return {re.sub(r"막[혀혔힌]", "막히", word).replace("겨눠", "겨누") for word in found}


def _overlap(text: str, draft: str) -> float:
    """초안의 두 글자 조각 가운데 남아 있는 비율. 비유나 원리를 다른 말로 바꾸면 낮아진다."""

    def pieces(sentence: str) -> set[str]:
        words = re.findall(r"[가-힣]+", sentence)
        return {word[i : i + 2] for word in words for i in range(len(word) - 1)}

    wanted = pieces(draft)
    return len(wanted & pieces(text)) / len(wanted) if wanted else 1.0


def _malformed(text: str) -> list[str]:
    found: list[str] = []
    if not MIN_SPEAK_CHARS <= len(text) <= MAX_SPEAK_CHARS:
        found.append(f"길이 {len(text)}자({MIN_SPEAK_CHARS}~{MAX_SPEAK_CHARS}자여야 함)")
    if _MID_SENTENCE_END.search(text):
        found.append("한 문장이 아님")
    if _FOREIGN.search(text) or not _HANGUL.search(text):
        found.append("한국어가 아닌 글자")
    if not _POLITE_END.search(text):
        found.append("해요체가 아님")
    return found


@dataclass
class FactScope:
    """한 해설에서 말해도 되는 칸, 기물, 용어, 숫자."""

    squares: set[str] = field(default_factory=set)
    kinds: set[PieceKind] = field(default_factory=lambda: {PieceKind.KING})
    pieces: set[tuple[Side, PieceKind, str]] = field(default_factory=set)
    terms: set[str] = field(default_factory=set)
    mate_counts: set[int] = field(default_factory=set)
    pawn_counts: set[int] = field(default_factory=set)
    # 백 관점의 점수들. 유불리를 말하지 않는 해설이면 비어 있다.
    white_cp: set[int] = field(default_factory=set)

    @classmethod
    def of(cls, request: BeatRequest) -> FactScope:
        scope = cls()
        if isinstance(request.facts, AnalysisFactBundle):
            scope._add_analysis(request.facts)
            if request.why is not None:
                scope._add_reasons(request.why, request.facts)
            if request.advice is not None:
                scope._add_advice(request.advice)
        elif isinstance(request.facts, IllegalMoveFact):
            scope._add_illegal(request.facts)
        if request.fen is not None:
            board = chess.Board(request.fen)
            scope._add_board(board)
            for uci in (*request.candidates, *((request.move,) if request.move else ())):
                scope._add_move(board, uci)
            if board.is_checkmate():
                scope.terms |= {"체크메이트", "체크"}
            if board.is_stalemate():
                scope.terms.add("스테일메이트")
        return scope

    def problems(self, text: str) -> list[str]:
        """규칙에 어긋난 점들. 비어 있으면 말해도 되는 문장이다."""
        found = _malformed(text)
        for square in _SQUARE.findall(text):
            if square.lower() not in self.squares:
                found.append(f"팩트에 없는 칸 {square}")
        for name in _KIND.findall(text):
            if _KIND_OF[name] not in self.kinds:
                found.append(f"팩트에 없는 기물 {name}")
        found += self._misplaced(text)
        found += self._unsupported_terms(text)
        for count in _MATE_COUNT.findall(text):
            if int(count) not in self.mate_counts:
                found.append(f"팩트에 없는 메이트 수 {count}")
        for count in _PAWN_COUNT.findall(text):
            if int(count) not in self.pawn_counts:
                found.append(f"팩트에 없는 기물 가치 {count}")
        found += self._wrong_leader(text)
        return found

    # --- 검사 ---

    def _misplaced(self, text: str) -> list[str]:
        mentions = [(a or b, kind, sq) for a, sq, b, kind in _PLACED.findall(text)]
        mentions += _PLACED_AFTER.findall(text)
        found = []
        for side, name, square in mentions:
            sides = [_SIDE_OF[side]] if side else list(Side)
            if not any((s, _KIND_OF[name], square) in self.pieces for s in sides):
                found.append(f"{square}에 없는 기물 {side}{name}")
        return found

    def _unsupported_terms(self, text: str) -> list[str]:
        found = [f"팩트에 없는 개념 {term}" for term in _UNSUPPORTED.findall(text)]
        rest = text
        # 긴 용어부터 지워 '체크메이트' 안의 '체크'를 따로 세지 않는다.
        for term in ("스테일메이트", "체크메이트", "메이트", "체크", "포크", "승격"):
            if term in rest:
                rest = rest.replace(term, "")
                allowed = "체크메이트" if term == "메이트" else term
                if allowed not in self.terms:
                    found.append(f"팩트에 없는 전술 {term}")
        if re.search(r"(?<![가-힣])핀(?![가-힣]*란드)", rest) and "핀" not in self.terms:
            found.append("팩트에 없는 전술 핀")
        return found

    def _wrong_leader(self, text: str) -> list[str]:
        """점수가 반대인데 유리하다고(또는 불리하다고) 말하는지 본다."""
        claims = [(side, 1) for side, _ in _AHEAD.findall(text)]
        claims += [(side, -1) for side, _ in _BEHIND.findall(text)]
        found = []
        for name, direction in claims:
            sign = direction * (1 if name == "백" else -1)
            if not any(cp * sign > 0 for cp in self.white_cp):
                found.append(f"점수와 다른 유불리: {name}")
        return found

    # --- 팩트 수집 ---

    def _add_analysis(self, facts: AnalysisFactBundle) -> None:
        sign = 1 if facts.side is Side.WHITE else -1
        self.white_cp |= {sign * facts.eval_before_cp, sign * facts.eval_after_cp}
        before = chess.Board(facts.fen_before)
        self._add_board(before)
        for line in facts.best_moves:
            self._add_move(before, line.move)
        board = self._add_move(before, facts.move)
        for uci in facts.refutation_pv:
            board = self._add_move(board, uci)
        threat = facts.null_move_threat
        if threat is not None and threat.is_serious and not before.is_check():
            passed = before.copy(stack=False)
            passed.push(chess.Move.null())
            self._add_move(passed, threat.move)
            self._add_mate(threat.mate_in)
        self._add_mate(facts.mate_in)
        self._add_mate(facts.mate_in_before)
        if facts.game_end is GameEnd.CHECKMATE:
            self.terms.add("체크메이트")
        elif facts.game_end is GameEnd.STALEMATE:
            self.terms.add("스테일메이트")
        self.pawn_counts.add(abs(facts.material_delta_cp) // 100)
        for tactic in facts.tactics:
            if not tactic.realized:  # 모양만 있는 전술은 단정할 수 없다
                continue
            for ref in (tactic.actor, tactic.pinned_to, *tactic.targets):
                self._add_ref(ref)
            if tactic.tag is TacticalTag.FORK:
                self.terms.add("포크")
            elif tactic.tag is TacticalTag.PIN:
                self.terms.add("핀")
        self._add_position(facts.positional)
        if (weakness := lasting_weakness(facts)) is not None:
            # 해설이 이 약점과 그것을 겨누는 기물을 말하므로 그 칸들도 말해도 되는 팩트다
            factor, proof = weakness
            self.squares |= {*factor.squares, *proof.target_squares}
            self.squares |= {a.square for a in proof.attackers} | {b.square for b in proof.blockers}
            self.kinds |= {ref.kind for ref in (*factor.pieces, *factor.others)}
            self.kinds |= {a.piece for a in proof.attackers} | {b.piece for b in proof.blockers}

    def _add_reasons(self, why: MoveReasons, facts: AnalysisFactBundle) -> None:
        """두 수를 견준 까닭에 나오는 기물과 칸. 시연하는 동안 옮겨 간 자리로도 부를 수 있다."""
        if why.against is not None:
            self._add_move(chess.Board(why.fen), why.against)
        line = (facts.move, *facts.refutation_pv)
        places = [track(why.fen, line[:count]) for count in range(len(line) + 1)]
        for reason in why.reasons:
            self.pawn_counts.add(max(1, round(reason.gain_cp / 100)))
            if reason.factor is not None:
                self.kinds |= {ref.kind for ref in reason.factor.pieces}
            if reason.to is not None:
                self.squares.add(reason.to)
            if reason.to is not None and reason.takes is not None:
                self._add_ref(
                    PieceRef(side=other(reason.side), kind=reason.takes, square=reason.to)
                )
            if reason.piece is None:
                continue
            for now in {p[reason.piece.square] for p in places if reason.piece.square in p}:
                self._add_ref(reason.piece.model_copy(update={"square": now}))

    def _add_advice(self, advice: MoveAdvice) -> None:
        """막은 계획, 손해 보는 다른 수, 비슷하게 좋은 수에 나오는 기물과 칸."""
        board = chess.Board(advice.fen)
        # 캐슬링은 룩도 함께 꺼내는 수고, 목적의 값을 말할 때 룩, 퀸, 폰이 나온다
        self.kinds |= {PieceKind.ROOK, PieceKind.QUEEN, PieceKind.PAWN}
        for uci in (*advice.similar, *(r.move for r in advice.refuted)):
            self._add_move(board, uci)
        for lost in advice.refuted:
            self.pawn_counts.add(round(lost.loss_cp / 100))
            if lost.mated:
                self.terms.add("체크메이트")
        for purpose in advice.purposes:
            self._add_ref(purpose.piece)
        if (plan := advice.stops) is None:
            return
        passed = board.copy(stack=False)
        passed.push(chess.Move.null())
        self._add_move(passed, plan.move)
        self._add_ref(plan.piece)
        self._add_ref(plan.takes)
        self.pawn_counts.add(round(plan.gain_cp / 100))
        self._add_mate(plan.mate_in)
        if plan.how is Stopped.CHECKED:
            self.terms.add("체크")

    def _add_illegal(self, fact: IllegalMoveFact) -> None:
        self.squares |= {fact.move[:2], fact.move[2:4]}
        for ref in (fact.piece, fact.king, *fact.attackers):
            self._add_ref(ref)
        board = chess.Board(fact.fen)
        self._add_board(board)
        self.kinds.add(PieceKind.ROOK)  # 캐슬링 규칙을 설명할 때 필요하다
        if board.is_check():
            self.terms.add("체크")
        if fact.reason is IllegalReason.PINNED_PIECE:
            self.terms.add("핀")
        if fact.reason in (IllegalReason.PROMOTION_REQUIRED, IllegalReason.PROMOTION_NOT_ALLOWED):
            self.terms.add("승격")

    def _add_position(self, position: PositionalFact) -> None:
        for side in (position.white, position.black):
            self.squares |= {side.king_square, *side.isolated_pawns}
            if side.isolated_pawns or side.doubled_pawn_files:
                self.kinds.add(PieceKind.PAWN)
            if side.in_check:
                self.terms.add("체크")
            for ref in side.enemy_heavy_pieces_on_those_files:
                self._add_ref(ref)

    def _add_move(self, board: chess.Board, uci: str) -> chess.Board:
        """수에 나오는 칸과 기물을 더하고 둔 뒤의 국면을 돌려준다."""
        move = chess.Move.from_uci(uci)
        self.squares |= {uci[:2], uci[2:4]}
        mover = board.piece_type_at(move.from_square)
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        self.kinds |= {kind_of(kind) for kind in (mover, victim, move.promotion) if kind}
        if victim is not None and board.is_en_passant(move):
            self.squares.add(uci[2] + uci[1])
        if move.promotion is not None:
            self.terms.add("승격")
        after = board.copy(stack=False)
        after.push(move)
        self._add_board(after)
        if after.is_checkmate():
            self.terms.add("체크메이트")
            self.mate_counts.add(1)
        return after

    def _add_board(self, board: chess.Board) -> None:
        self.pieces |= {
            (side_of(piece.color), kind_of(piece.piece_type), chess.square_name(square))
            for square, piece in board.piece_map().items()
        }
        if board.is_check():
            self.terms.add("체크")

    def _add_ref(self, ref: PieceRef | None) -> None:
        if ref is not None:
            self.squares.add(ref.square)
            self.kinds.add(ref.kind)
            self.pieces.add((ref.side, ref.kind, ref.square))

    def _add_mate(self, mate_in: int | None) -> None:
        if mate_in:
            self.terms |= {"체크메이트", "체크"}
            self.mate_counts.add(abs(mate_in))
