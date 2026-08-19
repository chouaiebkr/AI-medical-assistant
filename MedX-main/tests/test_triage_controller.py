# =============================================================================
# MedeX - Triage Controller Tests
# =============================================================================
"""
Tests for the Medical Triage AI state machine.

Uses a stubbed LLM service that returns canned JSON content, so these tests
verify parsing/merge/state-machine correctness deterministically without a
real model call. Real-model scenario coverage lives in
scripts/run_triage_scenarios.py (Phase 3).
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from medex.agent.triage_controller import (
    TriageConversationState,
    TriageController,
)
from medex.agent.triage_schema import AnomalyType, RiskLevel, SymptomStatus
from medex.llm.models import FinishReason, LLMResponse, TokenUsage
from medex.llm.prompts import UserMode


def make_llm_response(payload: dict) -> LLMResponse:
    """Build an LLMResponse whose content is the given payload as JSON."""
    return LLMResponse(
        content=json.dumps(payload),
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(),
    )


class StubLLMService:
    """Stub LLM service returning a queued sequence of canned responses."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.query = AsyncMock(side_effect=self._next)

    async def _next(self, **kwargs) -> LLMResponse:
        self.calls.append(kwargs)
        return self._responses.pop(0)


VALID_PAYLOAD = {
    "subjects": [
        {
            "subject_id": "patient_1",
            "label": "self",
            "age": "unknown",
            "symptoms": [
                {
                    "name": "fever",
                    "status": "confirmed",
                    "duration": "2 days",
                    "severity": None,
                    "onset": None,
                }
            ],
            "observations": [],
            "timeline": [],
        }
    ],
    "anomalies": [],
    "risk": {"level": "low", "reason": None},
    "missing_information": ["severity"],
    "uncertain_information": [],
    "requires_clarification": False,
    "next_question": "How severe is the fever, on a scale of mild/moderate/high?",
    "context_summary": "Patient reports fever for 2 days.",
}


@pytest.mark.asyncio
async def test_valid_json_round_trips_into_triage_response():
    stub = StubLLMService([make_llm_response(VALID_PAYLOAD)])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn("I have had a fever for 2 days")

    assert result.ok
    assert result.response.subjects[0].subject_id == "patient_1"
    assert result.response.subjects[0].symptoms[0].status == SymptomStatus.CONFIRMED
    assert result.response.next_question


@pytest.mark.asyncio
async def test_disclaimer_not_appended_for_clinical_triage_mode():
    stub = StubLLMService([make_llm_response(VALID_PAYLOAD)])
    controller = TriageController(llm_service=stub)

    await controller.process_turn("I have had a fever for 2 days")

    assert stub.calls[0]["user_mode"] == UserMode.CLINICAL_TRIAGE
    assert stub.calls[0]["include_disclaimer"] is False


@pytest.mark.asyncio
async def test_multi_subject_mapping_uses_distinct_subject_ids():
    payload = {
        **VALID_PAYLOAD,
        "subjects": [
            {
                "subject_id": "son",
                "label": "son",
                "age": "unknown",
                "symptoms": [
                    {"name": "vomiting", "status": "confirmed", "duration": None, "severity": None, "onset": None}
                ],
                "observations": [],
                "timeline": [],
            },
            {
                "subject_id": "wife",
                "label": "wife",
                "age": "unknown",
                "symptoms": [
                    {"name": "fever", "status": "confirmed", "duration": None, "severity": None, "onset": None}
                ],
                "observations": [],
                "timeline": [],
            },
        ],
    }
    stub = StubLLMService([make_llm_response(payload)])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn(
        "My son is vomiting, and my wife has a fever"
    )

    ids = {s.subject_id for s in result.response.subjects}
    assert ids == {"son", "wife"}
    assert len(result.state.subjects) == 2


@pytest.mark.asyncio
async def test_contradiction_anomaly_is_preserved():
    payload = {
        **VALID_PAYLOAD,
        "anomalies": [
            {
                "type": "contradiction",
                "description": "User said 'no fever' today but 'high fever' yesterday.",
                "related_field": "symptoms.fever",
                "subject_id": "patient_1",
            }
        ],
    }
    stub = StubLLMService([make_llm_response(payload)])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn("No fever today")

    assert result.response.anomalies[0].type == AnomalyType.CONTRADICTION


@pytest.mark.asyncio
async def test_malformed_json_triggers_repair_retry():
    malformed = LLMResponse(
        content="Sure! Here you go:\n```\nnot valid json{{{\n```",
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(),
    )
    stub = StubLLMService([malformed, make_llm_response(VALID_PAYLOAD)])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn("I have had a fever for 2 days")

    assert result.ok
    assert len(stub.calls) == 2


@pytest.mark.asyncio
async def test_permanently_malformed_json_returns_typed_error_not_crash():
    malformed = LLMResponse(
        content="not json at all",
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(),
    )
    stub = StubLLMService([malformed, malformed])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn("garbled input")

    assert not result.ok
    assert result.parse_error is not None


@pytest.mark.asyncio
async def test_unspecified_fields_default_to_unknown_not_invented():
    payload = {
        **VALID_PAYLOAD,
        "subjects": [
            {
                "subject_id": "patient_1",
                "label": None,
                "age": None,
                "symptoms": [
                    {"name": "cough", "status": "unknown", "duration": None, "severity": None, "onset": None}
                ],
                "observations": [],
                "timeline": [],
            }
        ],
    }
    stub = StubLLMService([make_llm_response(payload)])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn("I have a cough")

    subject = result.response.subjects[0]
    assert subject.age is None
    assert subject.symptoms[0].status == SymptomStatus.UNKNOWN
    assert subject.symptoms[0].duration is None


@pytest.mark.asyncio
async def test_correction_overwrites_scalar_field_on_merge():
    first_turn = {**VALID_PAYLOAD, "subjects": [
        {
            "subject_id": "patient_1", "label": "self", "age": "5",
            "symptoms": [], "observations": [], "timeline": [],
        }
    ]}
    second_turn = {**VALID_PAYLOAD, "subjects": [
        {
            "subject_id": "patient_1", "label": "self", "age": "3",
            "symptoms": [], "observations": [], "timeline": [],
        }
    ], "anomalies": [
        {"type": "correction", "description": "Age corrected from 5 to 3",
         "related_field": "age", "subject_id": "patient_1"}
    ]}
    stub = StubLLMService(
        [make_llm_response(first_turn), make_llm_response(second_turn)]
    )
    controller = TriageController(llm_service=stub)

    state = TriageConversationState()
    result1 = await controller.process_turn("My son is 5 years old", state)
    result2 = await controller.process_turn(
        "Sorry, I meant 3 years old, not 5", result1.state
    )

    assert result2.state.subjects["patient_1"].age == "3"


@pytest.mark.asyncio
async def test_symptom_duration_change_flagged_as_correction_when_model_misses_it():
    """Regression: model changed fever duration 2->5 days without flagging
    a correction anomaly itself; the merge layer must catch it defensively."""
    first_turn = {**VALID_PAYLOAD, "subjects": [
        {
            "subject_id": "son", "label": None, "age": None,
            "symptoms": [
                {"name": "fever", "status": "confirmed", "duration": "2 days", "severity": None, "onset": None}
            ],
            "observations": [], "timeline": [],
        }
    ], "anomalies": []}
    second_turn = {**VALID_PAYLOAD, "subjects": [
        {
            "subject_id": "son", "label": None, "age": None,
            "symptoms": [
                {"name": "fever", "status": "confirmed", "duration": "5 days", "severity": None, "onset": None}
            ],
            "observations": [], "timeline": [],
        }
    ], "anomalies": []}  # model forgets to flag the correction itself
    stub = StubLLMService(
        [make_llm_response(first_turn), make_llm_response(second_turn)]
    )
    controller = TriageController(llm_service=stub)

    state = TriageConversationState()
    result1 = await controller.process_turn("Fever for 2 days", state)
    result2 = await controller.process_turn(
        "Sorry, I meant 5 days, not 2", result1.state
    )

    assert result2.state.subjects["son"].symptoms[0].duration == "5 days"
    assert any(
        a.type == AnomalyType.CORRECTION
        and a.related_field == "symptoms.fever.duration"
        for a in result2.response.anomalies
    )


@pytest.mark.asyncio
async def test_emergency_overlay_escalates_undertriaged_critical_message():
    payload = {**VALID_PAYLOAD, "risk": {"level": "low", "reason": None}}
    stub = StubLLMService([make_llm_response(payload)])
    controller = TriageController(llm_service=stub)

    result = await controller.process_turn(
        "I have severe crushing chest pain and can't breathe"
    )

    assert result.response.risk.level == RiskLevel.CRITICAL
    assert any(
        a.related_field == "risk.level" for a in result.response.anomalies
    )
