# =============================================================================
# MedeX - Celery Tasks
# =============================================================================
"""
Async task processing for the Triage AI.

Runs `TriageController.process_turn` inside a Celery worker process instead
of the API request/response cycle. Since `TriageConversationState` holds
Pydantic models and dataclasses that Celery's JSON serializer can't handle
directly, state is passed in/out as plain dicts via the helpers below and
reassembled on each side of the task boundary.
"""

from __future__ import annotations

import asyncio
from typing import Any

from medex.agent.triage_controller import (
    TriageConversationState,
    create_triage_controller,
)
from medex.agent.triage_schema import RiskLevel, Subject
from medex.llm.models import Message
from medex.worker.celery_app import celery_app
from medex.worker.kafka_events import publish_event


def _state_to_dict(state: TriageConversationState) -> dict[str, Any]:
    """Serialize TriageConversationState to a JSON-safe dict."""
    return {
        "subjects": {sid: s.model_dump(mode="json") for sid, s in state.subjects.items()},
        "context_summary": state.context_summary,
        "turns": [m.to_dict() for m in state.turns],
    }


def _state_from_dict(data: dict[str, Any] | None) -> TriageConversationState:
    """Reconstruct TriageConversationState from a JSON-safe dict."""
    if not data:
        return TriageConversationState()
    return TriageConversationState(
        subjects={
            sid: Subject.model_validate(s) for sid, s in data.get("subjects", {}).items()
        },
        context_summary=data.get("context_summary", ""),
        turns=[Message.from_dict(m) for m in data.get("turns", [])],
    )


@celery_app.task(name="medex.worker.tasks.process_triage_turn")
def process_triage_turn(
    session_id: str,
    message: str,
    state_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Process one triage turn asynchronously in a worker process.

    Args:
        session_id: Session identifier (for event correlation only - the
            worker holds no session store of its own).
        message: The user's free-text message.
        state_dict: Serialized TriageConversationState from the caller, or
            None to start a fresh conversation.

    Returns:
        {"ok": bool, "response": dict | None, "state": dict, "error": str | None}
    """
    return asyncio.run(_process_turn_async(session_id, message, state_dict))


async def _process_turn_async(
    session_id: str,
    message: str,
    state_dict: dict[str, Any] | None,
) -> dict[str, Any]:
    controller = create_triage_controller()
    state = _state_from_dict(state_dict)

    result = await controller.process_turn(message, state)

    if not result.ok:
        return {
            "ok": False,
            "response": None,
            "state": _state_to_dict(result.state),
            "error": result.parse_error,
        }

    response_dict = result.response.model_dump(mode="json")

    publish_event(
        "triage.turn.completed",
        {
            "session_id": session_id,
            "risk_level": result.response.risk.level.value,
            "anomaly_count": len(result.response.anomalies),
            "subject_count": len(result.response.subjects),
        },
    )
    for anomaly in result.response.anomalies:
        publish_event(
            "triage.anomaly.detected",
            {
                "session_id": session_id,
                "anomaly_type": anomaly.type.value,
                "description": anomaly.description,
                "subject_id": anomaly.subject_id,
            },
        )
    if result.response.risk.level in (RiskLevel.URGENT, RiskLevel.CRITICAL):
        publish_event(
            "triage.risk.escalated",
            {
                "session_id": session_id,
                "risk_level": result.response.risk.level.value,
                "reason": result.response.risk.reason,
            },
        )

    return {
        "ok": True,
        "response": response_dict,
        "state": _state_to_dict(result.state),
        "error": None,
    }
