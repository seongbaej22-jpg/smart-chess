"""음성 출력 인터페이스와 테스트용 구현."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from uuid import uuid4


class SpeechOutput(ABC):
    @abstractmethod
    async def speak(self, text: str) -> None:
        """재생이 완전히 끝난 뒤 반환한다. 취소되면 즉시 소리를 멈춰야 한다."""


class MockSpeech(SpeechOutput):
    """글자 수에 비례해 기다리기만 하는 TTS."""

    def __init__(self, chars_per_second: float = 7.0, time_scale: float = 1.0) -> None:
        self._chars_per_second = chars_per_second
        self._time_scale = time_scale
        self.spoken: list[str] = []

    async def speak(self, text: str) -> None:
        await asyncio.sleep(len(text) / self._chars_per_second * self._time_scale)
        self.spoken.append(text)


# 클라이언트로 보낼 메시지를 큐에 넣는 함수. 기다리지 않아야 한다.
TtsSender = Callable[[dict[str, str]], None]


class WebSocketTTS(SpeechOutput):
    """브라우저의 speechSynthesis로 말하는 TTS.

    문장을 보낸 뒤 클라이언트가 같은 id의 TTS_DONE을 돌려줄 때까지 speak()가 끝나지
    않는다. 그래서 BeatRunner의 배리어가 실제 브라우저 재생에 맞춰진다. 소리를 내는
    클라이언트는 하나뿐이고, 없으면 말한 것으로 치고 바로 넘어간다.
    """

    def __init__(self, offline_delay_s: float = 0.05) -> None:
        self._offline_delay_s = offline_delay_s
        self._send: TtsSender | None = None
        self._pending: dict[str, asyncio.Future[None]] = {}

    @property
    def connected(self) -> bool:
        return self._send is not None

    def attach(self, send: TtsSender) -> None:
        """말할 클라이언트를 정한다. 이전 클라이언트가 말하던 문장은 끝난 것으로 본다."""
        if send != self._send:
            self._release()
        self._send = send

    def detach(self, send: TtsSender) -> None:
        if send == self._send:
            self._send = None
            self._release()

    def finish(self, utterance_id: str, ok: bool = True) -> bool:
        """TTS_DONE을 처리한다. 기다리던 문장이 아니면 False."""
        done = self._pending.get(utterance_id)
        if done is None or done.done():
            return False
        if ok:
            done.set_result(None)
        else:
            done.set_exception(RuntimeError("브라우저가 음성을 재생하지 못했습니다"))
        return True

    async def speak(self, text: str) -> None:
        send = self._send
        if send is None:
            await asyncio.sleep(self._offline_delay_s)
            return
        utterance_id = uuid4().hex
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._pending[utterance_id] = done
        try:
            send({"type": "tts_speak", "id": utterance_id, "text": text})
            await done
        except asyncio.CancelledError:
            send({"type": "tts_cancel", "id": utterance_id})
            raise
        finally:
            del self._pending[utterance_id]

    def _release(self) -> None:
        for done in self._pending.values():
            if not done.done():
                done.set_result(None)
