"""판을 보며 자유롭게 묻고 답하는 화면.

    python -m experiments.review_loop.ask.server            # Gemini. 키는 환경변수 GEMINI_API_KEY
    TUTOR=fake python -m experiments.review_loop.ask.server # 키 없이 화면만

http://127.0.0.1:8002 를 연다. 이 컴퓨터에서만 열린다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import chess
import chess.svg
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.tutor.connect import TutorSettings
from app.tutor.models import TutorError
from experiments.review_loop.ask.room import SPOTS, Room, settings
from experiments.review_loop.ask.talk import STORE
from experiments.review_loop.ask.weigh import Gauge
from experiments.review_loop.engine import RememberingEngine

logger = logging.getLogger(__name__)
_PAGE = Path(__file__).with_name("page.html")


class Opened(BaseModel):
    spot: str = ""
    fen: str = ""
    side: str = "white"


class Played(BaseModel):
    uci: str = ""
    ply: int | None = None


class Asked(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


def create(chosen: TutorSettings, store: Path = STORE, gauge: Gauge | None = None) -> FastAPI:
    @asynccontextmanager
    async def life(app: FastAPI) -> AsyncIterator[None]:
        async with RememberingEngine(store) as engine:
            app.state.room, app.state.busy = Room(engine, chosen, gauge), asyncio.Lock()
            yield
            if app.state.room.tutor is not None:
                await app.state.room.tutor.close()

    app = FastAPI(lifespan=life)

    def state() -> dict[str, Any]:
        room: Room = app.state.room
        board = room.board
        return {
            "fen": board.fen(), "scene": room.scene, "moves": room.moves, "side": room.side.value, "turn": "white" if board.turn else "black",
            "legal": [m.uci() for m in board.legal_moves], "model": room.tutor.name if room.tutor else None, "problem": room.problem,
        }  # fmt: skip

    def idle() -> Room:
        if app.state.busy.locked():
            raise HTTPException(409, "답하는 중입니다")
        room: Room = app.state.room
        return room

    @app.middleware("http")
    async def local_only(request: Request, call_next: Any) -> Any:
        """다른 사이트가 이 화면을 통해 키를 쓰게 하지 못하게 한다."""
        origin = request.headers.get("origin")
        if request.url.hostname not in ("127.0.0.1", "localhost"):
            return HTMLResponse("이 컴퓨터에서만 쓸 수 있습니다", 403)
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return HTMLResponse("다른 사이트에서는 쓸 수 없습니다", 403)
        return await call_next(request)

    @app.get("/")
    async def page() -> HTMLResponse:
        pieces = "".join(f'<symbol id="{s}" viewBox="0 0 45 45">{svg}</symbol>' for s, svg in chess.svg.PIECES.items())
        spots = json.dumps({k: s.title for k, s in SPOTS.items()}, ensure_ascii=False)
        return HTMLResponse(_PAGE.read_text(encoding="utf-8").replace("<!--PIECES-->", pieces).replace("/*SPOTS*/{}", spots))

    @app.get("/state")
    async def read() -> dict[str, Any]:
        return state()

    @app.post("/open")
    async def open_(told: Opened) -> dict[str, Any]:
        room = idle()
        try:
            spot = SPOTS.get(told.spot)
            room.open(spot.fen if spot else told.fen, spot.side if spot else told.side)
        except ValueError as exc:
            raise HTTPException(422, "이 판은 열 수 없습니다. FEN을 확인하세요.") from exc
        return state()

    @app.post("/move")
    async def move(told: Played) -> dict[str, Any]:
        room = idle()
        try:
            room.back(told.ply) if told.ply is not None else room.play(told.uci)
        except ValueError as exc:
            raise HTTPException(422, "둘 수 없는 수입니다") from exc
        return state()

    @app.post("/ask")
    async def ask(told: Asked) -> StreamingResponse:
        room = idle()

        async def stream() -> AsyncIterator[str]:
            notes: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def work() -> None:
                try:
                    notes.put_nowait({"answer": await room.ask(told.text, lambda text: notes.put_nowait({"note": text}))})
                except TutorError as exc:
                    notes.put_nowait({"error": str(exc)})
                except Exception:
                    logger.exception("답하지 못했습니다")
                    notes.put_nowait({"error": "답을 만들다가 문제가 생겼습니다. 다시 물어봐 주세요."})
                finally:
                    notes.put_nowait(None)

            async with app.state.busy:
                task = asyncio.create_task(work())
                try:
                    while (item := await notes.get()) is not None:
                        yield json.dumps(item, ensure_ascii=False) + "\n"
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--model", default="", help="예: gemini-4-argon (유료)")
    parser.add_argument("--store", type=Path, default=STORE)
    told = parser.parse_args()
    uvicorn.run(create(settings(told.model), told.store), host="127.0.0.1", port=told.port)


if __name__ == "__main__":
    main()
