"""제품을 사용자처럼 다루고, 나온 답을 채점 형식(Answer)으로 옮긴다.

제품 코드를 부르는 곳은 이 파일뿐이다. 질문은 SessionManager에 말로 넣고, 답은 실제로 재생한
대본과 세션이 남긴 설명 상태에서 읽는다. 여기서 옳고 그름은 판단하지 않는다.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import chess
import httpx

from app.analyzer.evidence import ConceptId, EvidenceItem, PositionDiagnosis
from app.analyzer.position_factors import FactorKind
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.llm_client import LlmClient, LlmConfig
from app.coach.schemas import ExplanationContext, SessionMode
from app.core.schemas import (
    BeatStarted,
    Event,
    Location,
    MotionFinished,
    MoveAction,
    PieceSymbol,
    Side,
)
from app.hardware.hand_board import HandBoard
from app.hardware.virtual_board import VirtualBoard
from app.orchestrator.session_manager import SessionConfig, SessionManager
from app.plugins.voice_tts import MockSpeech
from evals.answer import Answer, Evidence, LedGroup, Spoken
from evals.golden import Case
from evals.reference import passed

TURN_TIMEOUT_S = 180.0

# 제품의 개념 이름 -> 정답지의 개념 이름. 여기 없는 이름은 두 쪽이 같거나, 정답지에 없는 개념이다.
CONCEPTS = {
    "blocked_open_file": "blocked_file",
    "uncastled_king": "king_center",
    "central_space": "space",
    "seventh_rank": "rook_seventh",
    "checkmate": "mate_threat",
}


async def collect(
    cases: Sequence[Case], *, llm_mode: str, model: str | None, workers: int
) -> dict[str, list[Answer]]:
    """모든 문항을 새 세션에서 풀게 한다."""
    asyncio.get_running_loop().set_exception_handler(_quiet)
    gate = asyncio.Semaphore(workers)

    async def solve(case: Case) -> tuple[str, list[Answer]]:
        async with gate:
            return case.id, await _solve(case, _llm_config(llm_mode, model))

    return dict(await asyncio.gather(*(solve(case) for case in cases)))


def _quiet(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """세션이 배경 분석을 취소할 때 python-chess가 남기는 무해한 오류만 화면에서 뺀다."""
    if not isinstance(context.get("exception"), asyncio.InvalidStateError):
        loop.default_exception_handler(context)


async def check_llm(model: str | None) -> None:
    """ollama 모드인데 모델이 답하지 않으면, 규칙 코치의 점수를 모델 점수로 착각하지 않게 멈춘다."""
    config = _llm_config("ollama", model)
    body = {"model": config.model, "messages": [{"role": "user", "content": "네"}], "max_tokens": 1}
    async with httpx.AsyncClient(timeout=120, trust_env=False) as http:
        reply = await http.post(config.base_url.rstrip("/") + "/chat/completions", json=body)
        reply.raise_for_status()


def _llm_config(mode: str, model: str | None) -> LlmConfig:
    if mode == "mock":
        return LlmConfig(mode="mock")
    env = LlmConfig.from_env()  # LLM_BASE_URL, LLM_REWRITE 같은 설정은 제품과 똑같이 따른다
    return replace(env, model=model or env.model, mode="auto")


async def _solve(case: Case, config: LlmConfig) -> list[Answer]:
    board = VirtualBoard(HandBoard().placement(), time_scale=0)

    async def arrange(placement: Mapping[Location, PieceSymbol]) -> None:
        board.set_up(placement)

    # 색을 뒤집은 문항은 사용자의 색도 뒤집어야 정확한 거울이 된다
    side = Side.BLACK if case.mirror_of is not None else Side.WHITE
    async with StockfishEngine() as engine, LlmClient(config) as llm:
        session = SessionManager(
            board, MockSpeech(time_scale=0), engine, llm=llm, config=SessionConfig(user_side=side)
        )
        events = session.bus.subscribe(Event, maxsize=5000)
        await session.start()
        try:
            await session.load_position(case.fen, arrange)
            await session.set_mode(SessionMode.REVIEW)
            answers = []
            for question in case.questions:
                _drain(events)
                answers.append(await _ask(session, events, question))
            return answers
        finally:
            await session.close()


async def _ask(session: SessionManager, events: Any, question: str) -> Answer:
    fen = session.fen
    try:
        async with asyncio.timeout(TURN_TIMEOUT_S):
            await session.handle_utterance(question)
    except Exception as error:  # 제품의 어떤 오류도 채점을 멈추지 않고 그 문항의 오답이 된다
        return Answer(question, None, None, None, None, None, error=f"{type(error).__name__}: {error}")
    spoken = follow(fen, _drain(events))
    return read_answer(question, session.diagnosis, session.explanation, spoken)


def _drain(events: Any) -> list[Event]:
    found = list(events._items)
    events._items.clear()
    return found


def follow(fen: str, events: Sequence[Event]) -> tuple[Spoken, ...]:
    """실제로 재생한 Beat마다, 말하기 전과 뒤의 판을 붙인다. 설명 전에 판을 되돌리는 말도 포함한다."""
    spoken: list[Spoken] = []
    for event in events:
        match event:
            case BeatStarted(beat=beat):
                before, move = fen, None
                if isinstance(beat.board_action, MoveAction):
                    move = beat.board_action.uci
                    # 상대가 한 수 쉰 것으로 보고 두는 위협 수순이다
                    if not _legal(fen, move) and (other := passed(fen)) and _legal(other, move):
                        before = other
                lit = tuple(beat.highlight.squares) if beat.highlight is not None else ()
                spoken.append(Spoken(beat.speak.strip(), lit, move, before, before))
            case MotionFinished(fen=after) if spoken:
                fen = after
                spoken[-1] = replace(spoken[-1], fen_after=after)
    return tuple(spoken)


def _legal(fen: str, uci: str) -> bool:
    return chess.Move.from_uci(uci) in chess.Board(fen).legal_moves


def read_answer(
    question: str,
    diagnosis: PositionDiagnosis | None,
    explanation: ExplanationContext | None,
    spoken: tuple[Spoken, ...],
) -> Answer:
    """세션이 남긴 진단과 설명 상태를 채점 형식으로 옮긴다."""
    active: Evidence | None = None
    concept: str | None = None
    if explanation is not None:
        if explanation.active_evidence is not None:
            active = _evidence(explanation.active_evidence)
            concept = active.concept
        elif explanation.active_concept_id is not None:
            name = str(explanation.active_concept_id)
            concept = CONCEPTS.get(name, name)
    return Answer(
        question=question,
        layer=int(explanation.current_layer) if explanation is not None else None,
        concept=concept,
        severity=str(diagnosis.severity) if diagnosis is not None else None,
        favored=str(diagnosis.leader) if diagnosis is not None and diagnosis.leader else None,
        kind=str(diagnosis.kind) if diagnosis is not None else None,
        evidence=tuple(map(_evidence, diagnosis.evidence)) if diagnosis is not None else (),
        active=active,
        spoken=spoken,
    )


def _concept(item: EvidenceItem) -> str:
    """제품이 한 이름으로 묶은 개념은 정답지의 구분에 맞춰 나눈다."""
    match item.concept_id:
        case ConceptId.OPEN_FILE if item.side == item.favors:
            return "rook_open_file"  # 킹이 아니라 룩이 열린 파일을 차지한 경우
        case ConceptId.PIECE_ACTIVITY if item.factor.kind is FactorKind.MOBILITY:
            return "mobility"  # 기물 하나가 아니라 양쪽의 움직임을 모두 견준 경우
    return CONCEPTS.get(str(item.concept_id), str(item.concept_id))


def _evidence(item: EvidenceItem) -> Evidence:
    plan, factor = item.layer3_plan, item.factor
    return Evidence(
        concept=_concept(item),
        side=str(item.side),
        favors=str(item.favors),
        metrics={key: float(value) for key, value in item.layer1_evidence.metrics.items()},
        leds=tuple(
            LedGroup(str(g.role), str(g.color), tuple(g.squares))
            for g in item.layer1_evidence.led_groups
        ),
        blockers=tuple(ref.square for ref in factor.blockers),
        demo=tuple(plan.demo_moves_uci) if plan is not None else (),
        demo_fen=plan.start_fen if plan is not None else None,
        plan_aligned=plan.plan_aligned if plan is not None else None,
        subject=factor.pieces[0].square if factor.pieces else None,
        others=tuple(ref.square for ref in factor.others),
        aimed=tuple(item.target_pressure.target_squares),
    )
