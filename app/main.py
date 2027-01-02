"""2D 웹 테스트 시뮬레이터 서버.

실행: uvicorn app.main:app  →  http://127.0.0.1:8000

판은 하나이므로 세션도 하나다. 여러 브라우저를 열면 모두 같은 판을 보고, 소리는 마지막에
조작한 브라우저에서만 난다. Windows에서는 --reload를 쓰면 Stockfish를 실행할 수 없다.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Coroutine, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import chess
import chess.svg
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import TypeAdapter, ValidationError

from app.analyzer.stockfish_engine import EngineConfig, StockfishEngine
from app.coach.concept_cards import CARDS
from app.analyzer.move_advice import AdviceConfig, MoveAdvisor
from app.analyzer.move_reasons import ContrastConfig, MoveReasoner
from app.analyzer.remembered_engine import EngineMemory, RememberedEngine
from app.coach.llm_client import LlmClient, LlmConfig
from app.coach.prepare import PrepareConfig, Preparer
from app.coach.review import load_writer
from app.coach.schemas import (
    BoardSnapshot,
    ClientMessage,
    HandMoveMessage,
    InjectFaultMessage,
    InterruptMessage,
    LoadSampleMessage,
    Notice,
    NoticeLevel,
    RecoverMessage,
    SamplePosition,
    SetModeMessage,
    TtsDoneMessage,
    UtteranceMessage,
)
from app.core.schemas import (
    Event,
    Location,
    MotionCommand,
    PieceSymbol,
    PieceTransfer,
    SessionState,
)
from app.hardware.motion_planner import PhysicalBoard
from app.hardware.virtual_board import VirtualBoard
from app.orchestrator.session_manager import SessionConfig, SessionManager
from app.orchestrator.sync_runner import RunnerConfig
from app.plugins.voice_tts import WebSocketTTS
from app.tutor.connect import TutorSettings, connect

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_CLIENT_MESSAGE: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)


def _dump(event: Event) -> dict[str, Any]:
    """LayeredHighlight의 LED 묶음처럼 하위 클래스에만 있는 필드까지 내보낸다."""
    return event.model_dump(mode="json", serialize_as_any=True)


SAMPLES: tuple[SamplePosition, ...] = (
    SamplePosition(
        id="blunder",
        title="전술 블런더",
        description="백 퀸이 e5 폰을 잡으면 c6 나이트에게 퀸을 잃습니다.",
        fen="r1bqkbnr/pppp1ppp/2n5/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR w KQkq - 2 3",
        hand_move=("h5", "e5"),
        question="이거 여기 두면 안 돼?",
    ),
    SamplePosition(
        id="pin",
        title="핀 불법 수",
        description="백 나이트 c3은 b4 비숍의 핀에 걸려 d5 폰을 잡을 수 없습니다.",
        fen="r1bqk2r/ppp2ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 6",
        hand_move=("c3", "d5"),
        question="이거 여기 두면 안 돼?",
    ),
    SamplePosition(
        id="positional",
        title="포지셔널 열세",
        description="기물 수는 같지만 백 킹이 열린 e파일에 남아 있습니다.",
        fen="r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1",
        hand_move=None,
        question="왜 불리해?",
    ),
    SamplePosition(
        id="space",
        title="공간 차이",
        description="기물 수도 같고 킹도 안전하지만, 흑은 중앙이 좁고 d7 비숍이 갇혀 있습니다.",
        fen="r2q1rk1/pp1bbppp/2n1p3/2npP3/5P2/2N1BN2/PPPQB1PP/R4RK1 w - - 0 12",
        hand_move=None,
        question="지금 형세 어때?",
    ),
)

# 복기해 볼 대국. 수까지 둔 상태로 시작한다
GAMES: tuple[SamplePosition, ...] = (
    SamplePosition(
        id="game",
        title="실제 대국 복기",
        description="사람이 둔 대국입니다. 백이 크게 실수한 네 장면을 찾아 차례로 복기합니다.",
        fen=chess.STARTING_FEN,
        hand_move=None,
        question="내 실수 복기해 줘",
        # Lichess 공개 대국(CC0) lichess.org/qvjzlqfs
        moves=tuple(
            "c2c3 g8f6 d2d4 e7e6 d1c2 d7d5 e2e3 c7c5 h2h3 b8c6 d4c5 f8c5 b2b4 c5b6 g2g4 c8d7 "
            "g4g5 h7h6 g5f6 d8f6 c1b2 e8g8 c3c4 e6e5 c4c5 c6b4 c2b3 b6a5 a2a3 b4c2 e1d1 c2a1 "
            "b2a1 f6f2 f1b5 d7f5 g1e2 f2g2 h1g1 g2f3 b1c3 d5d4 e3d4 e5d4 c3d5 d4d3".split()
        ),
    ),
)


def _fen_after(game: SamplePosition) -> str:
    board = chess.Board(game.fen)
    for uci in game.moves:
        board.push_uci(uci)
    return board.fen()


@dataclass(frozen=True)
class Settings:
    llm: LlmConfig = field(default_factory=LlmConfig)
    # 가상 로봇의 속도. 1이면 실제와 비슷한 속도, 0이면 즉시 움직인다
    hardware_time_scale: float = 0.5
    analysis_depth: int = EngineConfig.depth
    # 브라우저가 TTS_DONE을 보내지 않을 때 기다리는 한도
    speech_timeout_s: float = 20.0
    prepare: PrepareConfig | None = PrepareConfig()  # None이면 복기를 미리 준비하지 않는다
    tutor: TutorSettings = TutorSettings()

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm=LlmConfig.from_env(),
            hardware_time_scale=float(os.environ.get("HW_TIME_SCALE", "0.5")),
            tutor=TutorSettings.from_env(),
        )


class Client:
    """브라우저 하나. 보낼 메시지를 큐에 쌓아 느린 연결이 세션을 멈추지 않게 한다."""

    def __init__(self, socket: WebSocket) -> None:
        self._socket = socket
        self._outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def send(self, message: Mapping[str, Any]) -> None:
        self._outbox.put_nowait(dict(message))

    async def pump(self) -> None:
        while True:
            await self._socket.send_json(await self._outbox.get())


class Simulator:
    """세션과 가상 판, 연결된 브라우저들을 잇는다."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        memory = EngineMemory()
        self._engine = RememberedEngine(memory)
        self._llm = LlmClient(settings.llm)
        self._tts = WebSocketTTS()
        self._hardware = VirtualBoard(
            PhysicalBoard().placement(), time_scale=settings.hardware_time_scale
        )
        depth = settings.analysis_depth
        preparer = None
        if settings.prepare is not None:
            ahead = RememberedEngine(memory)  # 대답하는 엔진과 기억을 함께 쓰는 둘째 엔진
            preparer = Preparer(
                ahead,
                load_writer(),
                depth=depth,
                config=settings.prepare,
                reasoner=MoveReasoner(ahead, ContrastConfig()),
                advisor=MoveAdvisor(ahead, AdviceConfig(depth=depth)),
                on_change=self._broadcast_state,
            )
        self._clients: list[Client] = []
        self._tutor, self._tutor_problem = connect(settings.tutor, self._engine, depth)
        self.session = SessionManager(
            self._hardware,
            self._tts,
            self._engine,
            llm=self._llm,
            config=SessionConfig(analysis_depth=settings.analysis_depth),
            runner_config=RunnerConfig(speech_timeout_s=settings.speech_timeout_s),
            preparer=preparer,
            tutor=self._tutor,
        )
        self._tasks: set[asyncio.Task[None]] = set()
        self._hand_task: asyncio.Task[None] | None = None
        self._sample_id: str | None = None
        self._started = time.monotonic()

    async def start(self) -> None:
        self._hardware.set_command_listener(self._on_command)
        self._hardware.set_change_listener(self._broadcast_state)
        self._spawn(self._forward_events())
        self._spawn(self._probe_llm())
        await self.session.start()

    async def close(self) -> None:
        await self.session.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._engine.close()
        await self._llm.close()
        await self._hardware.close()

    # --- 브라우저 연결 ---

    async def serve(self, socket: WebSocket) -> None:
        await socket.accept()
        client = Client(socket)
        client.send(
            {
                "type": "hello",
                "samples": [sample.model_dump(mode="json") for sample in SAMPLES],
                "games": [
                    {**game.model_dump(mode="json"), "shown_fen": _fen_after(game)} for game in GAMES
                ],
                "concepts": {concept: card.name_ko for concept, card in CARDS.items()},
                "state": self._snapshot(),
            }
        )
        self._clients.append(client)
        self._tts.attach(client.send)
        if not self._llm.online:
            self._spawn(self._probe_llm())  # 서버보다 Ollama를 나중에 켰을 수 있다
        pump = asyncio.create_task(client.pump())
        try:
            while True:
                self._receive(client, await socket.receive_text())
        except WebSocketDisconnect:
            pass
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
            self._clients.remove(client)
            self._tts.detach(client.send)
            if self._clients and not self._tts.connected:
                self._tts.attach(self._clients[-1].send)

    def _receive(self, client: Client, text: str) -> None:
        try:
            message = _CLIENT_MESSAGE.validate_json(text)
        except ValidationError as exc:
            client.send({"type": "error", "text": f"잘못된 메시지입니다: {exc.errors()[0]['msg']}"})
            return
        if isinstance(message, TtsDoneMessage):
            self._tts.finish(message.id, message.ok)
            return
        self._tts.attach(client.send)  # 조작한 브라우저에서 소리가 나게 한다
        match message:
            case InterruptMessage():
                self.session.interrupt()
            case UtteranceMessage():
                self._spawn(self._utter(message.text))
            case HandMoveMessage():
                self._hand_task = self._spawn(self._move_by_hand(message.src, message.dst))
            case SetModeMessage():
                self._spawn(self.session.set_mode(message.mode))
            case LoadSampleMessage():
                self._spawn(self._load_sample(message.sample_id))
            case InjectFaultMessage():
                self._spawn(self._inject_fault())
            case RecoverMessage():
                self._spawn(self._recover())

    # --- 명령 ---

    async def _utter(self, text: str) -> None:
        # 손으로 옮기자마자 한 질문이 센서보다 먼저 처리되지 않게 한다.
        if self._hand_task is not None and not self._hand_task.done():
            await asyncio.wait({self._hand_task})
        await self.session.handle_utterance(text)

    async def _move_by_hand(self, src: Location, dst: Location) -> None:
        if src == dst:
            return
        if self.session.state is SessionState.FAULT:
            # 고장 중에는 규칙과 무관하게 기물 하나를 집어 옮길 수 있다.
            piece = self._hardware.placement.get(src)
            if piece is None:
                raise ValueError(f"{src}에 기물이 없습니다")
            self._hardware.human_move((PieceTransfer(piece=piece, src=src, dst=dst),))
            return
        if not (src[0].islower() and dst[0].islower()):
            raise ValueError("대피소의 기물은 고장을 복구할 때만 옮길 수 있습니다")
        await self.session.settle_for_hand(src, dst)
        self._hardware.human_move(self.session.board.hand_transfers(src, dst))

    async def _load_sample(self, sample_id: str) -> None:
        sample = next((s for s in (*SAMPLES, *GAMES) if s.id == sample_id), None)
        if sample is None and sample_id != "start":
            raise ValueError(f"없는 샘플입니다: {sample_id}")

        async def arrange(placement: Mapping[Location, PieceSymbol]) -> None:
            self._hardware.set_up(placement)

        await self.session.load_position(
            sample.fen if sample is not None else chess.STARTING_FEN,
            arrange,
            sample.moves if sample is not None else (),
        )
        self._sample_id = sample_id

    async def _inject_fault(self) -> None:
        """다음 로봇 명령을 실패시키고, 바로 확인할 수 있게 로봇에게 한 수를 시킨다.

        잡는 수가 있으면 잡힌 기물만 치운 뒤 멈추게 해서, 판이 어중간한 상태를 만든다.
        """
        if self.session.state is SessionState.FAULT:
            raise ValueError("이미 고장 상태입니다. RFID 복구를 먼저 실행하세요.")
        self.session.interrupt()
        board = self.session.board.board()
        moves = sorted(board.legal_moves, key=lambda m: (not board.is_capture(m), m.uci()))
        if not moves:
            raise ValueError("둘 수 있는 수가 없어 고장을 시험할 수 없습니다")
        self._hardware.fail_next_command(after_transfers=1 if board.is_capture(moves[0]) else 0)
        await self.session.demonstrate_move(
            moves[0].uci(), "고장 시험을 위해 기물 하나를 옮겨 볼게요."
        )

    async def _recover(self) -> None:
        await self.session.recover_from_fault()

    async def _probe_llm(self) -> None:
        await self._llm.probe()
        self._broadcast_state()

    # --- 화면 갱신 ---

    async def _forward_events(self) -> None:
        with self.session.bus.subscribe(Event) as events:
            async for event in events:
                self._broadcast(
                    {"type": "event", "t": self._now_ms(), "event": _dump(event)}
                )
                self._broadcast_state()

    def _on_command(self, command: MotionCommand) -> None:
        self._broadcast({"type": "motion_started", "command": command.model_dump(mode="json")})

    def _broadcast_state(self) -> None:
        self._broadcast(self._snapshot())

    def _broadcast(self, message: Mapping[str, Any]) -> None:
        for client in self._clients:
            client.send(message)

    def _snapshot(self) -> dict[str, Any]:
        session = self.session
        hand = session.recent_hand_move
        return BoardSnapshot(
            fen=session.fen,
            placement=self._hardware.placement,
            mode=session.mode,
            session=session.state,
            user_side=session.user_side,
            exploring_depth=session.exploring_depth,
            anchor_fen=session.anchor_fen,
            recent_hand_move=hand,
            hand_move_age_s=round(session.hand_move_age, 2) if hand is not None else None,
            pending_move=session.pending_move,
            explanation=session.explanation,
            last_move=session.last_move,
            fault=session.fault,
            evaluation=session.evaluation,
            coach=self._llm.config.model if self._llm.online else "규칙 기반",
            sample_id=self._sample_id,
            review=session.review,
            tutor=self._tutor.name if self._tutor is not None else None,
            tutor_problem=self._tutor_problem,
        ).model_dump(mode="json")

    def _now_ms(self) -> int:
        return round((time.monotonic() - self._started) * 1000)

    def _spawn(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task[None]:
        task = asyncio.create_task(self._supervise(work))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _supervise(self, work: Coroutine[Any, Any, Any]) -> None:
        """명령 하나의 실패가 서버를 멈추지 않게 하고 화면에 알린다."""
        try:
            await work
        except ValueError as exc:  # 할 수 없는 동작. 사용자에게 이유만 알리면 된다
            self.session.bus.publish(Notice(level=NoticeLevel.WARNING, text=str(exc)))
        except Exception as exc:
            logger.exception("명령 처리 실패")
            self.session.bus.publish(
                Notice(level=NoticeLevel.ERROR, text=f"처리하지 못했습니다: {exc!r}")
            )
        self._broadcast_state()


def create_app(settings: Settings | None = None) -> FastAPI:
    chosen = settings if settings is not None else Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _warn_about_event_loop()
        simulator = Simulator(chosen)
        app.state.simulator = simulator
        await simulator.start()
        try:
            yield
        finally:
            await simulator.close()

    app = FastAPI(title="SMART CHESS 시뮬레이터", lifespan=lifespan)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/replay")
    async def replay() -> FileResponse:
        return FileResponse(WEB_DIR / "replay_viewer.html")

    @app.get("/pieces/{name}.svg")
    async def piece(name: str) -> Response:
        """python-chess에 들어 있는 기물 그림. 외부 파일 없이 화면을 그린다."""
        if len(name) != 2 or name[0] not in "wb" or name[1] not in "PNBRQK":
            raise HTTPException(status_code=404)
        symbol = name[1] if name[0] == "w" else name[1].lower()
        svg = chess.svg.piece(chess.Piece.from_symbol(symbol))
        return Response(
            svg, media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"}
        )

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        if not _same_origin(socket):
            await socket.close(code=1008)
            return
        simulator: Simulator = socket.app.state.simulator
        await simulator.serve(socket)

    return app


def _same_origin(socket: WebSocket) -> bool:
    """다른 웹사이트가 사용자의 브라우저를 통해 이 판을 조작하지 못하게 한다."""
    origin = socket.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == socket.headers.get("host")


def _warn_about_event_loop() -> None:
    if sys.platform == "win32":
        if not isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
            logger.error("이 실행 방식에서는 Stockfish를 켤 수 없습니다. --reload 없이 실행하세요.")


app = create_app()
