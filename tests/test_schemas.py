from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.schemas import Beat, BeatScript, MoveAction, UndoAction


def test_llm_json_is_parsed_into_typed_actions() -> None:
    script = BeatScript.model_validate_json(
        """{"beats": [
            {"speak": "나이트가 나갑니다.",
             "board_action": {"type": "move", "uci": "g1f3"},
             "highlight": {"squares": ["f3", "e5"], "tone": "good"}},
            {"speak": "되돌려 보죠.", "board_action": {"type": "undo"}}
        ]}"""
    )
    assert script.beats[0].board_action == MoveAction(uci="g1f3")
    assert script.beats[1].board_action == UndoAction(count=1)
    assert BeatScript.model_validate_json(script.model_dump_json()) == script


@pytest.mark.parametrize(
    "beat",
    [
        {},
        {"speak": "  "},
        {"highlight": {"squares": ["e4"]}},
        {"speak": "x", "evaluation": 1.5},
        {"speak": "x", "board_action": {"type": "move", "uci": "Nf3"}},
        {"speak": "x", "board_action": {"type": "teleport", "uci": "g1f3"}},
        {"speak": "x", "board_action": {"type": "undo", "count": 0}},
        {"speak": "x", "highlight": {"squares": ["i9"]}},
    ],
)
def test_malformed_beats_are_rejected(beat: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Beat.model_validate(beat)
