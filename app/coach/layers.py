"""형세 설명을 레이어별 Beat로 만든다.

- 레이어 0(진단): 원인이 확인됐으면 결론 → 제약 → 돌파 위협 → 도피 차단 3~4문장(causal.py). 확인되지
  않았으면 포지셔널 해설을 하지 않고, 그렇다고 밝힌 뒤 바로 수순을 보여 준다
- 레이어 1(측정): 판에서 센 수치. 근거가 된 칸을 LED 여러 색으로 켠다
- 레이어 2(가치): 말뜻, 판에서 기물이 겪는 일, 그 결과, 지금 판에서 확인되는 모습, 오해에 대한 답
- 레이어 3(결과): Stockfish 수순을 판에서 움직여 보여 주고, 되돌리는 법을 알려 준다

용어의 사전적 정의는 레이어 2에서, 또는 '열린 파일이 뭐야?'처럼 뜻을 되물었을 때만 말한다. 앞 레이어에서
이미 한 말은 되풀이하지 않는다.

각 레이어는 자기 레이어의 카드 필드와 EvidenceItem의 값만 쓴다. 문장 속 칸, 기물, 숫자는 모두
거기서 온다.
"""

from __future__ import annotations

import chess

from app.analyzer.evidence import (
    ConceptCategory,
    ConceptId,
    DemoMode,
    DiagnosisKind,
    EvidenceItem,
    Layer3Plan,
    PlanAnchor,
    PositionDiagnosis,
    compare,
)
from app.analyzer.position_factors import (
    Factor,
    FactorKind,
    PieceNote,
    PieceTrait,
    piece_ref,
)
from app.analyzer.severity import Severity, leader_of, severity_of
from app.coach.concept_cards import CARDS, ConceptCard, card_of
from app.coach.korean import KIND_KO, SIDE_KO, fit, josa, other
from app.coach.moves import as_event, move_beat, view_move
from app.coach.causal import causal_story, counted_beats, lights_of, reason_beats, unique_beats
from app.coach.pressure_lines import claims, headline, name, physics_line, tie_line
from app.coach.questions import asks_meaning, fears_trouble, named_file
from app.coach.schemas import BeatRequest, Layer
from app.core.schemas import Beat, Highlight, HighlightTone, PieceRef, Side

# 원인이 확인되지 않은 국면에서 하는 말. 이 뒤로는 수순만 보여 준다
LINE_ONLY_LINES = (
    "눈에 보이는 구조보다 구체적인 수순 때문에 기우는 국면이에요.",
    "실제 위협 수순을 보드에서 바로 보여드릴게요.",
)
MIN_MEASURED, MAX_MEASURED = 2, 4  # 레이어 1에서 한 번에 말하는 문장의 수
_COUNTED_BY_CARD = (
    FactorKind.ISOLATED_PAWN,
    FactorKind.CROSS_FIRE,
    FactorKind.PRESSURE_POINT,
    FactorKind.HANGING_PIECE,
)
CLOSING_LINE = "알겠어라고 하면 원래 자리로 되돌려 놓을게요."


def explain_layer(request: BeatRequest) -> tuple[Beat, ...]:
    if request.fen is None:
        raise ValueError("형세 설명에는 국면이 필요합니다")
    kind = request.evidence.factor.kind if request.evidence is not None else None
    card = card_of(request.concept, kind) if request.concept is not None else None
    match request.layer:
        case Layer.DIAGNOSIS:
            beats = _diagnosis(request)
        case Layer.MEASURE:
            beats = _measure(request, card)
        case Layer.VALUE:
            beats = _value(request, card)
        case Layer.CONSEQUENCE:
            beats = _consequence(request, card)
    return tuple(unique_beats(_unsaid(request, beats)))


def _unsaid(request: BeatRequest, beats: tuple[Beat, ...]) -> tuple[Beat, ...]:
    """앞 레이어에서 이미 한 말은 뺀다. 남는 것이 없으면 그대로 다시 말한다."""
    if request.layer not in (Layer.MEASURE, Layer.VALUE):
        return beats
    known = {line.text for line in request.said if line.layer < request.layer}
    return tuple(beat for beat in beats if beat.speak not in known) or beats


# --- 레이어 0: 진단 -------------------------------------------------------------


def standing_line(white_cp: int, white_mate_in: int | None, *, losing: bool = False) -> str:
    """유불리의 정도를 한 문장으로 말한다. losing이면 불리한 쪽을 주어로 쓴다."""
    leader = leader_of(white_cp, white_mate_in)
    if leader is None:
        return "지금은 양쪽 형세가 비슷해요."
    if white_mate_in is not None:
        return f"{SIDE_KO[leader]}이 {abs(white_mate_in)}수 안에 체크메이트할 수 있어요."
    side = SIDE_KO[other(leader) if losing else leader]
    state = {
        Severity.SLIGHT: "조금 불리한" if losing else "조금 더 편한",
        Severity.CLEAR: "확실히 불리한" if losing else "확실히 유리한",
        Severity.WINNING: "크게 뒤져 있는" if losing else "크게 앞서 있는",
    }[severity_of(white_cp)]
    return f"지금은 {side}이 {state} 형세예요."


def _diagnosis(request: BeatRequest) -> tuple[Beat, ...]:
    found = request.diagnosis
    if found is None:
        raise ValueError("진단 자료가 필요합니다")
    if request.more:
        return _more(found, request.told)
    losing = asks_as_loser(request.question)
    standing = standing_line(found.white_cp, found.white_mate_in, losing=losing)
    beats = [Beat(speak=standing)]
    match found.kind:
        case DiagnosisKind.EQUAL:
            beats.append(Beat(speak="어느 한쪽이 앞선다고 볼 만한 차이는 없어요."))
        case DiagnosisKind.DYNAMIC_LINE_ONLY:
            beats += [Beat(speak=line) for line in LINE_ONLY_LINES]
            if request.plan is not None:
                demo = _play_plan(request, request.plan, None)
                # 보여 주겠다는 말은 방금 했다. 한 수 쉰다는 가정처럼 꼭 필요한 말만 남긴다
                beats += demo if request.plan.needs_setup else demo[1:]
        case DiagnosisKind.EVIDENCE:
            return causal_story(found, standing, losing=losing)[0]
    return tuple(beats)


def asks_as_loser(question: str) -> bool:
    return "불리" in question and "유리" not in question


def told_at_once(found: PositionDiagnosis, question: str) -> int:
    """레이어 0의 답에서 말한 근거의 수. '다른 이유는?'은 그다음 근거부터 답한다."""
    if found.kind is not DiagnosisKind.EVIDENCE:
        return 0
    losing = asks_as_loser(question)
    standing = standing_line(found.white_cp, found.white_mate_in, losing=losing)
    return causal_story(found, standing, losing=losing)[1]


def _more(found: PositionDiagnosis, told: int) -> tuple[Beat, ...]:
    if told < len(found.evidence):
        return reason_beats(found, found.evidence[told])
    if found.kind is DiagnosisKind.DYNAMIC_LINE_ONLY:
        return (Beat(speak="수순 말고 따로 짚을 만한 구조적인 이유는 없어요."),)
    beats = [Beat(speak="제가 찾은 뚜렷한 이유는 여기까지예요.")]
    if found.counters:
        beat = reason_beats(found, found.counters[0])[0]
        beats.append(beat.model_copy(update={"speak": fit(f"그래도 {beat.speak}", beat.speak)}))
    return tuple(beats)


# --- 레이어 1: 측정 -------------------------------------------------------------


def _measure(request: BeatRequest, card: ConceptCard | None) -> tuple[Beat, ...]:
    item, board = request.evidence, chess.Board(request.fen or "")
    if card is None:
        return _balance(board)
    lights = lights_of(item)
    # 용어의 뜻은 되물었을 때만 말한다. 그러지 않으면 판에서 센 값부터 말한다
    asked = asks_meaning(request.question)
    beats = [Beat(speak=card.layer1_measure.criterion, highlight=lights)] if asked else []
    if item is None:
        return (*beats, *_nothing_here(card, board, request.question))
    slots = _slots(item)
    texts = card.layer1_measure.measured_by.get(item.factor.kind, card.layer1_measure.measured)
    beats += [Beat(speak=text, highlight=lights) for t in texts if (text := fill(t, slots))]
    counted = [] if item.factor.kind is FactorKind.KING_FILE and item.factor.blockers else counted_beats(board, item)
    if item.factor.kind in _COUNTED_BY_CARD:
        counted = counted[1:]  # 공격과 수비의 수는 카드의 틀이 방금 말했다
    beats += counted
    known = {line.text for line in request.said}
    if len(beats) < MIN_MEASURED and item.factor.kind is not FactorKind.MOBILITY:
        # 센 값이 모자랄 때만, 그 값이 어느 타깃에서 나왔는지로 채운다
        beats += [beat for beat in _proven(item, board) if beat.speak not in known]
    beats = beats[:MAX_MEASURED]
    if item.concept_id is ConceptId.BLOCKED_OPEN_FILE:
        beats.append(_guarded(item))
    return tuple(beats)


def _proven(item: EvidenceItem, board: chess.Board) -> list[Beat]:
    """수치가 어느 타깃에서 나왔는지. 누가 겨누는지와, 왜 버티기 어려운지를 말한다."""
    factor, proof, lights = item.factor, item.target_pressure, lights_of(item)
    if factor.kind is FactorKind.KING_FILE and factor.blockers:
        return []  # 아직 닿지 않는 공격이다. 막는 기물 이야기가 따로 이어진다
    if not item.is_aimed:
        note = factor.note
        return [Beat(speak=_note(factor.pieces[0], note), highlight=lights)] if note else []
    lines = claims(board, factor, proof)
    if factor.kind is FactorKind.CROSS_FIRE:
        # 공격과 수비의 수는 방금 말했다
        lines = (lines[0], *filter(None, [tie_line(board, factor, proof)]))
    return [Beat(speak=line, highlight=lights) for line in lines]


def _nothing_here(card: ConceptCard, board: chess.Board, question: str) -> list[Beat]:
    """근거로 볼 만한 모습이 판에 없을 때. 셀 수 있으면 수치를 그대로 말한다."""
    if card.id in _FILES and (file := _open_file(board, named_file(question))) is not None:
        return _quiet_file(board, file, fears_trouble(question))
    numbers = _numbers(compare(board, card.id))
    beats = [
        Beat(speak=text) for t in card.layer1_measure.measured if (text := fill(t, numbers))
    ]
    if beats:
        return [*beats, Beat(speak="그래서 형세를 가를 만한 차이는 아니에요.")]
    label = josa(card.name_ko, "이/가")
    return [
        Beat(
            speak=fit(
                f"지금 판에는 눈에 띄는 {label} 보이지 않아요.", f"눈에 띄는 {label} 보이지 않아요."
            )
        )
    ]


_FILES = (ConceptId.OPEN_FILE, ConceptId.BLOCKED_OPEN_FILE, ConceptId.ROOK_OPEN_FILE)


def _open_file(board: chess.Board, named: str | None) -> str | None:
    """폰이 하나도 없는 파일. 콕 집어 물은 파일이 열려 있으면 그것을 고른다."""
    files = [
        letter
        for letter, mask in zip(chess.FILE_NAMES, chess.BB_FILES, strict=True)
        if not board.pawns & mask
    ]
    if named is not None:
        return named if named in files else None
    return files[0] if files else None


def _quiet_file(board: chess.Board, file: str, fears: bool | None) -> list[Beat]:
    """열려 있지만 아직 근거가 될 만큼 위험하지 않은 파일. 누가 서 있고 무엇이 막는지를 말한다."""
    line = chess.SquareSet(chess.BB_FILES[chess.FILE_NAMES.index(file)])
    heavy = line & (board.rooks | board.queens)
    white = [s for s in heavy if board.color_at(s) == chess.WHITE]
    black = [s for s in heavy if board.color_at(s) == chess.BLACK]
    lead = {True: "아직은 아니에요, ", False: "맞아요, ", None: ""}[fears]
    if not heavy:
        return [
            Beat(
                speak=fit(
                    f"{lead}{file}파일은 열려 있지만 룩도 퀸도 없어요.",
                    f"{lead}{file}파일에는 룩도 퀸도 없어요.",
                )
            )
        ]
    if not (white and black):
        owner = name(piece_ref(board, (white or black)[0]))
        return [Beat(speak=f"{file}파일은 열려 있고 {josa(owner, '이/가')} 그 줄에 서 있어요.")]
    # 서로 가장 가까이 마주 선 두 기물과 그 사이
    ours, theirs = min(
        ((w, b) for w in white for b in black), key=lambda pair: chess.square_distance(*pair)
    )
    first, second = name(piece_ref(board, ours)), name(piece_ref(board, theirs))
    walls = [
        name(piece_ref(board, s)) for s in chess.SquareSet.between(ours, theirs) & board.occupied
    ]
    beats = [
        Beat(
            speak=fit(
                f"{lead}{josa(first, '과/와')} {josa(second, '이/가')} 서로 맞서고 있어요.",
                f"{lead}{josa(first, '과/와')} {josa(second, '이/가')} 맞서요.",
            )
        )
    ]
    if walls:
        crowd = f"그 사이를 기물 {len(walls)}개가"
        named = josa(josa(walls[0], "과/와") + " " + walls[-1] if len(walls) == 2 else walls[0], "이/가")
        text = f"{crowd if len(walls) > 2 else named} 막고 있어서 당장은 괜찮아요."
        beats.append(Beat(speak=text))
    return beats


def _balance(board: chess.Board) -> tuple[Beat, ...]:
    """비슷한 형세의 근거. 억지로 약점을 찾지 않고 양쪽을 견준 수치만 말한다."""
    beats = []
    for concept in (ConceptId.MATERIAL, ConceptId.CENTRAL_SPACE):
        text = fill(CARDS[concept].layer1_measure.measured[0], _numbers(compare(board, concept)))
        if text:
            beats.append(Beat(speak=text))
    return (*beats, Beat(speak="엔진 점수도 폰 반 개보다 작은 차이로 나와요."))


class _Word(str):
    """틀에서 '{piece:이/가}'처럼 쓰면 받침에 맞는 조사를 붙인다."""

    def __format__(self, pair: str) -> str:
        return josa(str(self), pair) if pair else str(self)


def fill(template: str, slots: dict[str, _Word | int]) -> str | None:
    """빈칸을 채운다. 지금 판에 없는 값이 필요하면 그 문장은 쓰지 않는다."""
    try:
        return template.format_map(slots)
    except KeyError:
        return None


def _numbers(metrics: dict[str, int]) -> dict[str, _Word | int]:
    """'white_…', 'black_…'으로 짝지은 첫 지표."""
    slots: dict[str, _Word | int] = {}
    for side in ("white", "black"):
        if (value := next((v for k, v in metrics.items() if k.startswith(side)), None)) is not None:
            slots[side] = value
    return slots


def _slots(item: EvidenceItem) -> dict[str, _Word | int]:
    factor, metrics = item.factor, item.layer1_evidence.metrics
    slots = _numbers(metrics)
    mine, theirs = item.side.value, other(item.side).value
    if mine in slots:
        slots["own"] = slots[mine]
    if theirs in slots:
        slots["theirs"] = slots[theirs]
    words = {
        "side": SIDE_KO[item.side],
        "rival": SIDE_KO[other(item.side)],
        "gainer": SIDE_KO[item.favors],
        "king": f"{SIDE_KO[item.side]} 킹",
        "file": factor.file,
        "key": factor.key_square,
        "stuck": _stuck(factor) if factor.kind is FactorKind.KING_CENTER else None,
        "depth": str(factor.amount) if factor.kind is FactorKind.ROOK_SEVENTH else None,
    }
    named = {
        "piece": factor.pieces[:1],
        "opener": factor.pieces[1:2],
        "target": factor.others[:1],
        "behind": factor.others[1:2],
        "blocker": factor.blockers[:1],
        "officer": factor.others[:1] if factor.kind is FactorKind.KING_FILE else factor.pieces[:1],
    }
    if factor.kind is FactorKind.FORK and factor.pieces:
        # 포크를 거는 칸으로 가야 하는지, 이미 그 칸에 서 있는지에 따라 문장이 다르다
        seated = factor.key_square == factor.pieces[0].square
        words["forking" if seated else "fork_from"] = (
            name(factor.pieces[0]) if seated else factor.key_square
        )
    slots |= {key: _Word(word) for key, word in words.items() if word is not None}
    slots |= {key: _Word(name(refs[0])) for key, refs in named.items() if refs}
    if factor.pieces:
        slots["kind"] = _Word(KIND_KO[factor.pieces[0].kind])
    direct = {
        "escape_squares": "escapes",
        "king_escape_squares": "king_escapes",
        "mate_in": "mate_in",
        "squares_to_promotion": "to_go",
        "pawn_supporters": "supporters",
        "same_color_pawns": "pawns",
        "shield_gaps": "gaps",
        "targets": "targets",
        "pawn_attackers": "attackers",
        "pawn_defenders": "defenders",
        "piece_attackers": "attackers",
        "piece_defenders": "defenders",
        f"{mine}_king_attackers": "attackers",
    }
    return slots | {slot: metrics[key] for key, slot in direct.items() if key in metrics}


def _stuck(factor: Factor) -> str:
    square = factor.pieces[0].square
    return "가운데" if square[0] in "de" else f"{square}에 걸려"


def _note(piece: PieceRef, note: PieceNote) -> str:
    """기물이 활약하거나 부진한 까닭."""
    subject = f"그 {josa(KIND_KO[piece.kind], '은/는')}"
    match note.trait:
        case PieceTrait.PINS:
            pinned, behind = note.refs
            return fit(
                f"{subject} {josa(name(pinned), '을/를')} {KIND_KO[behind.kind]} 앞에 묶어 뒀어요."
            )
        case PieceTrait.AIMS_AT_KING:
            king = SIDE_KO[note.refs[0].side]
            return f"{subject} {king} 킹 바로 옆의 {note.squares[0]} 칸을 노려요."
        case PieceTrait.OPEN_LINE:
            return f"{subject} 자기 폰이 없는 {piece.square[0]}파일에 서 있어요."
        case PieceTrait.FORWARD:
            ahead = ", ".join(note.squares[:2])
            return f"{subject} 앞쪽 {ahead} 칸을 안전하게 누르고 있어요."
        case PieceTrait.CENTRAL:
            return f"{subject} 중앙의 {', '.join(note.squares[:2])} 칸을 지켜보고 있어요."
        case PieceTrait.ATTACKS:
            return f"{subject} {josa(name(note.refs[0]), '을/를')} 노리고 있어요."
        case PieceTrait.AT_HOME:
            return f"{subject} 아직 시작 칸에서 나오지 못했어요."
        case PieceTrait.PINNED:
            return f"{subject} {name(note.refs[0])}에게 묶여 비키기 어려워요."
        case PieceTrait.CRAMPED if note.amount == 0:
            return f"{subject} 안전하게 갈 수 있는 칸이 없어요."
        case PieceTrait.CRAMPED:
            return f"{subject} 안전하게 갈 칸이 {note.amount}개밖에 없어요."
        case PieceTrait.ON_RIM:
            return f"{subject} 가장자리에 있어 갈 수 있는 칸이 적어요."


# --- 레이어 2: 가치 -------------------------------------------------------------


def _value(request: BeatRequest, card: ConceptCard | None) -> tuple[Beat, ...]:
    if card is None:
        return (
            Beat(speak="작은 차이는 실수 한 번이면 바로 뒤집혀요."),
            Beat(speak="그래서 지금은 다음 수를 잘 고르는 쪽이 앞서요."),
        )
    value, item = card.layer2_value, request.evidence
    lights = lights_of(item)

    def say(text: str) -> Beat:
        return Beat(speak=text, highlight=lights)

    if request.challenge:
        board = chess.Board(request.fen or "")
        now = (
            _challenged(item, board, request.question)
            if item is not None
            else _nothing_here(card, board, request.question)
        )
        return (*now, say(value.misconception), say(value.principle))
    # 말뜻을 먼저 짚고 원리로 들어간다
    beats = [say(card.layer1_measure.criterion), say(value.mechanism), say(value.principle)]
    board = chess.Board(request.fen or "")
    if item is not None and (seen := physics_line(board, item, value.physics)):
        beats.append(say(seen))
    if item is not None and item.concept_id is ConceptId.BLOCKED_OPEN_FILE:
        beats += _barrier(item)
    return (*beats, say(value.misconception))


def _challenged(item: EvidenceItem, board: chess.Board, question: str) -> list[Beat]:
    """'괜찮은 거 아니야?', '위험한 거 아니야?'에 지금 판을 보고 맞는지 틀린지 먼저 답한다."""
    factor, fears = item.factor, fears_trouble(question)
    if factor.kind is FactorKind.KING_FILE:
        if factor.blockers:
            return [*_barrier(item, fears=fears), _guarded(item)]
        attacker = josa(name(factor.others[0]), "이/가")
        lead = {True: "맞아요, ", False: "아니에요, ", None: "지금은 "}[fears]
        text = fit(
            f"{lead}막는 기물이 없어서 {attacker} 바로 노려요.",
            f"{lead}막는 기물이 없어 {attacker} 노려요.",
        )
        return [Beat(speak=text, highlight=lights_of(item))]
    slots = _slots(item)
    card = card_of(item.concept_id, factor.kind).layer1_measure
    text_ = next(
        (t for raw in card.measured_by.get(factor.kind, card.measured) if (t := fill(raw, slots))),
        headline(board, factor, item.target_pressure),
    )
    return [Beat(speak=text_, highlight=lights_of(item))]


def _barrier(item: EvidenceItem, *, fears: bool | None = None) -> list[Beat]:
    """막힌 열린 파일의 지금 상태. 막는 기물이 누구 것인지, 비킬 수 있는지에 따라 다르다.

    fears는 반문한 사람의 짐작이다. 지금은 괜찮은 상태이므로, 위험하다는 짐작에는 아니라고 답한다.
    """
    factor, lights = item.factor, lights_of(item)
    lead = {True: "아직은 아니에요, ", False: "맞아요, ", None: ""}[fears]
    if len(factor.blockers) > 1:
        count = len(factor.blockers)
        text = fit(
            f"{lead}사이에 기물이 {count}개라 당장은 괜찮아요.",
            f"{lead}기물 {count}개가 막아 괜찮아요.",
        )
        return [Beat(speak=text, highlight=lights)]
    wall = josa(name(factor.blockers[0]), "이/가")
    beats = [
        Beat(
            speak=fit(
                f"{lead}지금은 {wall} 막아서 당장은 괜찮아요.",
                f"{lead}{wall} 막아서 당장은 괜찮아요.",
                f"{lead}{wall} 막아 지금은 괜찮아요.",
            ),
            highlight=lights,
        )
    ]
    if factor.blockers[0].side is not factor.side:
        beats.append(
            Beat(speak="하지만 상대 기물이라 언제든 비키며 공격할 수 있어요.", highlight=lights)
        )
    return beats


def _guarded(item: EvidenceItem) -> Beat:
    """막는 기물을 노리는 수와 지키는 수를 세어 준다."""
    metrics = item.layer1_evidence.metrics
    kind = KIND_KO[item.factor.blockers[0].kind]
    attackers, guards = metrics["blocker_attackers"], metrics["blocker_defenders"]
    if attackers:
        text = f"그 {josa(kind, '은/는')} 공격 {attackers}개를 받고 수비 {guards}개로 버텨요."
    else:
        text = f"지금 그 {josa(kind, '을/를')} 노리는 상대 기물은 없어요."
    return Beat(speak=text, highlight=lights_of(item))


# --- 레이어 3: 결과 -------------------------------------------------------------


def _consequence(request: BeatRequest, card: ConceptCard | None) -> tuple[Beat, ...]:
    plan = request.plan
    if plan is None or not plan.demo_moves_uci:
        text = card.layer3_consequence.template if card is not None else "지금은 바로 보여 줄 만한 수순이 없어요."
        return (Beat(speak=text, highlight=lights_of(request.evidence)),)
    return tuple(_play_plan(request, plan, card))


def _play_plan(
    request: BeatRequest, plan: Layer3Plan, card: ConceptCard | None
) -> list[Beat]:
    """수순을 한 수씩 두며 말한다. 마지막에는 무엇을 잃는지와 되돌리는 법을 말한다."""
    board = chess.Board(plan.start_fen)
    found = request.diagnosis
    if found is not None and found.kind is DiagnosisKind.EQUAL and request.evidence is None:
        beats = [Beat(speak="서로 가장 좋은 수를 두면 이렇게 이어져요.")]
    else:
        beats = [_opening(plan, card, request.evidence)]
    for uci in plan.demo_moves_uci:
        view = view_move(board, uci)
        threat = view.side is plan.side and (view.captured is not None or view.gives_check)
        tone = HighlightTone.THREAT if threat else HighlightTone.INFO
        beats.append(move_beat(view, as_event(view), tone, demonstrate=request.demonstrate))
        board = view.after
    beats.append(Beat(speak=_outcome(request, plan, card)))
    if request.demonstrate:
        beats.append(Beat(speak=CLOSING_LINE))
    return beats


def _opening(plan: Layer3Plan, card: ConceptCard | None, item: EvidenceItem | None) -> Beat:
    side, rival = SIDE_KO[plan.side], SIDE_KO[other(plan.side)]
    if plan.demo is DemoMode.BLOCKER_REMOVAL and item is not None:
        blocker = name(item.factor.blockers[0])
        text = fit(
            f"{side}이 막고 있는 {josa(blocker, '을/를')} 노리는 수순이에요.",
            f"{side}이 {josa(blocker, '을/를')} 노리는 수순을 볼게요.",
        )
        return Beat(speak=text, highlight=lights_of(item))
    if plan.assumes_pass:
        text = f"{rival}이 한 수 쉰다면 {side}이 무엇을 할지 볼게요."
    elif card is not None and not plan.plan_aligned:
        text = f"{side}의 가장 좋은 계획은 다른 곳에 있어요."
    elif plan.needs_setup:
        text = f"{rival}이 최선으로 버텨도 이렇게 이어져요."
    else:
        text = f"이제 {side}이 어떻게 이용하는지 보여 줄게요."
    return Beat(speak=text, highlight=lights_of(item))


def _outcome(request: BeatRequest, plan: Layer3Plan, card: ConceptCard | None) -> str:
    side = SIDE_KO[plan.side]
    if plan.mates:
        return "체크메이트라서 여기서 승부가 끝나요."
    if plan.gain_cp >= 100:
        return f"이 수순이면 {side}이 폰 {plan.gain_cp // 100}개 가치를 벌어요."
    if card is not None and plan.plan_aligned:
        return card.layer3_consequence.template
    if card is None:
        return "여기까지가 엔진이 가장 좋다고 본 수순이에요."
    found = request.diagnosis
    if found is not None:
        return standing_line(found.white_cp, found.white_mate_in)
    return "당장 잃는 것은 없지만 압박은 계속 남아요."
