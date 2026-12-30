from __future__ import annotations

import asyncio

import pytest

from app.core.event_bus import EventBus
from app.core.fsm import Checkpoint, InvalidTransitionError, SessionFSM, Trigger
from app.core.schemas import (
    BeatCompleted,
    Event,
    SessionState,
    StateChanged,
    UndoAction,
)


def _fire(fsm: SessionFSM, *triggers: Trigger) -> None:
    for trigger in triggers:
        fsm.fire(trigger)


async def test_bus_filters_by_type_and_drains_after_close() -> None:
    bus = EventBus()
    beats = bus.subscribe(BeatCompleted)
    everything = bus.subscribe(Event)
    bus.publish(BeatCompleted(index=0))
    bus.publish(
        StateChanged(previous=SessionState.IDLE, current=SessionState.READY)
    )
    beats.close()
    everything.close()
    bus.publish(BeatCompleted(index=1))
    assert [e.index async for e in beats] == [0]
    assert len([e async for e in everything]) == 2


async def test_bus_drops_oldest_for_slow_subscriber() -> None:
    bus = EventBus()
    with bus.subscribe(BeatCompleted, maxsize=2) as sub:
        for i in range(5):
            bus.publish(BeatCompleted(index=i))
    assert [e.index async for e in sub] == [3, 4]
    assert sub.dropped == 3


async def test_bus_wakes_waiting_subscriber() -> None:
    bus = EventBus()
    sub = bus.subscribe(BeatCompleted)
    waiting = asyncio.ensure_future(anext(sub))
    await asyncio.sleep(0)
    bus.publish(BeatCompleted(index=7))
    assert (await asyncio.wait_for(waiting, 1)).index == 7


async def test_fsm_happy_path_publishes_changes() -> None:
    bus = EventBus()
    sub = bus.subscribe(StateChanged)
    fsm = SessionFSM(bus)
    _fire(fsm, Trigger.START, Trigger.ASK, Trigger.SCRIPT_READY, Trigger.FINISH)
    sub.close()
    assert [e.current async for e in sub] == ["ready", "thinking", "narrating", "ready"]


def test_fsm_rejects_invalid_transition_without_changing_state() -> None:
    fsm = SessionFSM()
    assert not fsm.can(Trigger.ASK)
    with pytest.raises(InvalidTransitionError):
        fsm.fire(Trigger.ASK)
    assert fsm.state is SessionState.IDLE


def test_fault_keeps_rollback_stack_until_session_ends() -> None:
    fsm = SessionFSM()
    fsm.fire(Trigger.START)
    fsm.rollback.push(Checkpoint(label="본선", ply=4, fen="x"))
    _fire(fsm, Trigger.ROLLBACK, Trigger.FAIL)
    assert fsm.is_exploring
    _fire(fsm, Trigger.RECOVER, Trigger.END)
    assert not fsm.is_exploring


def test_checkpoint_computes_undo() -> None:
    checkpoint = Checkpoint(label="본선", ply=4, fen="x")
    assert checkpoint.undo_from(7) == UndoAction(count=3)
    assert checkpoint.undo_from(4) is None
    with pytest.raises(ValueError):
        checkpoint.undo_from(3)
