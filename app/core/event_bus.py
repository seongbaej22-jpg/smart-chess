"""프로세스 내부 pub/sub.

UI(WebSocket)와 로그를 위한 '관찰용' 채널이다. 느린 구독자가 시스템을 멈추지
않도록 큐가 가득 차면 오래된 이벤트부터 버린다. 따라서 배리어처럼 유실되면 안 되는
동기화에는 이 버스를 쓰지 않는다.
"""

from __future__ import annotations

import asyncio
from collections import deque
from types import TracebackType
from typing import Generic, Self, TypeVar

from app.core.schemas import Event

E = TypeVar("E", bound=Event)


class Subscription(Generic[E]):
    def __init__(self, bus: EventBus, event_type: type[E], maxsize: int) -> None:
        self._bus = bus
        self._event_type = event_type
        self._maxsize = maxsize
        self._items: deque[E] = deque()
        self._wakeup = asyncio.Event()
        self._closed = False
        self.dropped = 0

    def _offer(self, event: Event) -> None:
        if not isinstance(event, self._event_type):
            return
        if len(self._items) >= self._maxsize:
            self._items.popleft()
            self.dropped += 1
        self._items.append(event)
        self._wakeup.set()

    def close(self) -> None:
        """구독을 끝낸다. 이미 쌓인 이벤트는 계속 읽을 수 있다."""
        self._closed = True
        self._bus._remove(self)
        self._wakeup.set()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> E:
        while not self._items:
            if self._closed:
                raise StopAsyncIteration
            self._wakeup.clear()
            await self._wakeup.wait()
        return self._items.popleft()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class EventBus:
    def __init__(self) -> None:
        self._subscriptions: list[Subscription[Event]] = []

    def subscribe(self, event_type: type[E], maxsize: int = 256) -> Subscription[E]:
        if maxsize < 1:
            raise ValueError("maxsize는 1 이상이어야 합니다")
        subscription = Subscription(self, event_type, maxsize)
        self._subscriptions.append(subscription)  # type: ignore[arg-type]
        return subscription

    def publish(self, event: Event) -> None:
        for subscription in tuple(self._subscriptions):
            subscription._offer(event)

    def _remove(self, subscription: Subscription[E]) -> None:
        self._subscriptions = [s for s in self._subscriptions if s is not subscription]
