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
from collections import OrderedDict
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

from app.analyzer.stockfish_engine import EngineError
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
    pgn: str = Field(default="", max_length=50_000)
    side: str = "white"


class Played(BaseModel):
    uci: str = ""
    ply: int | None = None
    game: int | None = None  # 불러온 대국의 몇 수째 판으로 갈지


class Asked(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


TABS = 8  # 이보다 많은 탭을 열면 가장 오래 쓰지 않은 탭의 이야기를 잊는다


class Tab:
    """브라우저 탭 하나의 판과 이야기."""

    def __init__(self, room: Room) -> None:
        self.room, self.busy = room, asyncio.Lock()
        self._warming: asyncio.Task[None] | None = None

    def warm(self) -> None:
        self.cool()
        self._warming = asyncio.create_task(self._warm())

    async def _warm(self) -> None:
        try:
            await self.room.warm()
        except EngineError:
            logger.warning("판을 미리 보지 못했습니다. 물을 때 다시 봅니다")

    def cool(self) -> None:
        if self._warming is not None:
            self._warming.cancel()

    async def close(self) -> None:
        self.cool()
        if self.room.tutor is not None:
            await self.room.tutor.close()


def create(chosen: TutorSettings, store: Path = STORE, gauge: Gauge | None = None) -> FastAPI:
    tabs: OrderedDict[str, Tab] = OrderedDict()

    @asynccontextmanager
    async def life(app: FastAPI) -> AsyncIterator[None]:
        async with RememberingEngine(store) as engine:
            app.state.engine = engine
            yield
            for tab in tabs.values():
                await tab.close()

    app = FastAPI(lifespan=life)

    async def find(request: Request) -> Tab:
        name = request.headers.get("x-tab", "")[:64]
        if name not in tabs:
            tabs[name] = Tab(Room(app.state.engine, chosen, gauge))
            tabs[name].warm()
            for old in [n for n, t in tabs.items() if n != name and not t.busy.locked()][: max(0, len(tabs) - TABS)]:
                await tabs.pop(old).close()
        tabs.move_to_end(name)
        return tabs[name]

    async def idle(request: Request) -> Tab:
        tab = await find(request)
        if tab.busy.locked():
            raise HTTPException(409, "답하는 중입니다")
        return tab

    def state(tab: Tab) -> dict[str, Any]:
        room = tab.room
        board = room.board
        return {
            "fen": board.fen(), "scene": room.scene, "moves": room.moves, "side": room.side.value, "turn": "white" if board.turn else "black",
            "game": room.sans(), "ply": room.ply, "start_ply": chess.Board(room.start).ply(), "last": room.game[room.ply - 1] if room.ply else None,
            "legal": [m.uci() for m in board.legal_moves], "model": room.tutor.name if room.tutor else None, "problem": room.problem,
        }  # fmt: skip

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
    async def read(request: Request) -> dict[str, Any]:
        return state(await find(request))

    @app.post("/open")
    async def start(told: Opened, request: Request) -> dict[str, Any]:
        tab = await idle(request)
        try:
            spot = SPOTS.get(told.spot)
            if told.pgn:
                tab.room.load(told.pgn, told.side)
            else:
                tab.room.open(spot.fen if spot else told.fen, spot.side if spot else told.side)
        except ValueError as exc:
            raise HTTPException(422, "이 기보는 읽을 수 없습니다. PGN을 확인하세요." if told.pgn else "이 판은 열 수 없습니다. FEN을 확인하세요.") from exc
        tab.warm()
        return state(tab)

    @app.post("/move")
    async def move(told: Played, request: Request) -> dict[str, Any]:
        tab = await idle(request)
        room = tab.room
        try:
            if told.game is not None:
                room.go(told.game)
            elif told.ply is not None:
                room.back(told.ply)
            else:
                room.play(told.uci)
        except ValueError as exc:
            raise HTTPException(422, "둘 수 없는 수입니다") from exc
        tab.warm()
        return state(tab)

    @app.post("/ask")
    async def ask(told: Asked, request: Request) -> StreamingResponse:
        tab = await idle(request)

        async def stream() -> AsyncIterator[str]:
            notes: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def work() -> None:
                try:
                    notes.put_nowait({"answer": await tab.room.ask(told.text, lambda text: notes.put_nowait({"note": text}))})
                except TutorError as exc:
                    notes.put_nowait({"error": str(exc)})
                except Exception:
                    logger.exception("답하지 못했습니다")
                    notes.put_nowait({"error": "답을 만들다가 문제가 생겼습니다. 다시 물어봐 주세요."})
                finally:
                    notes.put_nowait(None)

            async with tab.busy:
                task = asyncio.create_task(work())
                try:
                    while (item := await notes.get()) is not None:
                        yield json.dumps(item, ensure_ascii=False) + "\n"
                finally:  # 사용자가 그만두거나 탭을 닫아도 여기로 온다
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
