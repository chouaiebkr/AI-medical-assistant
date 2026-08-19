# =============================================================================
# MedeX - Triage Controller
# =============================================================================
"""
Structured Medical Triage AI controller.

Runs the MedX Triage Master System Prompt as a state machine: each turn
sends the user's free-text message (plus bounded conversation history) to
the LLM, requires a strict JSON response matching `TriageResponse`, and
merges the extracted subjects/anomalies into a persistent conversation
state. A deterministic keyword-based emergency detector acts as a safety
net that can only escalate (never downgrade) the model's own risk
assessment.

This is deliberately separate from the ReAct `AgentController` in
`medex.agent.controller`: that controller orchestrates tool use and RAG
retrieval for free-text educational/professional answers, while this
controller is a narrow JSON-extraction state machine with no tools.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from medex.agent.triage_schema import (
    Anomaly,
    AnomalyType,
    Risk,
    RiskLevel,
    Subject,
    TriageResponse,
)
from medex.detection.emergency import EmergencyDetector, EmergencyLevel
from medex.llm.models import Message, ResponseFormat
from medex.llm.parser import ResponseParser
from medex.llm.prompts import Language, UserMode
from medex.llm.service import LLMService, get_llm_service

logger = logging.getLogger(__name__)

# Emergency levels are ordered so the deterministic overlay can compare
# against the model's own risk level and only ever escalate.
_RISK_RANK: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MODERATE: 1,
    RiskLevel.URGENT: 2,
    RiskLevel.CRITICAL: 3,
}
_EMERGENCY_TO_RISK: dict[EmergencyLevel, RiskLevel] = {
    EmergencyLevel.URGENT: RiskLevel.URGENT,
    EmergencyLevel.CRITICAL: RiskLevel.CRITICAL,
}

_MAX_HISTORY_TURNS = 8  # user+assistant pairs kept in the prompt
_REPAIR_INSTRUCTION = (
    "Your previous response was not valid JSON matching the required schema. "
    "Respond again with ONLY a single valid JSON object matching the schema. "
    "No markdown, no code fences, no explanation outside the JSON."
)


@dataclass
class TriageConversationState:
    """Accumulated state for a single triage conversation/session."""

    subjects: dict[str, Subject] = field(default_factory=dict)
    context_summary: str = ""
    turns: list[Message] = field(default_factory=list)

    def recap(self) -> str:
        """Compact textual recap of known subjects, for prompt grounding."""
        if not self.subjects:
            return "No subjects tracked yet."
        lines = []
        for subject in self.subjects.values():
            symptoms = ", ".join(
                f"{s.name} ({s.status.value}"
                + (f", duration={s.duration}" if s.duration else "")
                + ")"
                for s in subject.symptoms
            ) or "none recorded"
            lines.append(
                f"- {subject.subject_id} ({subject.label or 'unlabeled'}, "
                f"age={subject.age or 'unknown'}): {symptoms}"
            )
        return "\n".join(lines)


@dataclass
class TriageTurnResult:
    """Result of processing one conversation turn."""

    response: TriageResponse | None
    raw_content: str
    state: TriageConversationState
    parse_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.response is not None


class TriageController:
    """Runs the Medical Triage AI state machine turn by turn."""

    def __init__(
        self,
        llm_service: LLMService | None = None,
        emergency_detector: EmergencyDetector | None = None,
    ) -> None:
        self.llm_service = llm_service or get_llm_service()
        self.parser = ResponseParser()
        self.emergency_detector = emergency_detector or EmergencyDetector()

    async def process_turn(
        self,
        user_message: str,
        state: TriageConversationState | None = None,
    ) -> TriageTurnResult:
        """Process one user message and return the updated triage state."""
        state = state or TriageConversationState()

        grounded_message = (
            f"[Known subjects so far]\n{state.recap()}\n\n"
            f"[Context summary so far]\n{state.context_summary or 'none'}\n\n"
            f"[New user message]\n{user_message}"
        )

        history = state.turns[-(_MAX_HISTORY_TURNS * 2) :]

        llm_response = await self.llm_service.query(
            query=grounded_message,
            history=history,
            user_mode=UserMode.CLINICAL_TRIAGE,
            language=Language.ENGLISH,
            response_format=ResponseFormat.JSON,
            include_disclaimer=False,
            temperature=0.2,
            stream=False,
        )

        triage_response, raw_content, parse_error = self._parse(llm_response.content)

        if triage_response is None:
            # One repair retry: ask the model to fix its own output.
            repair_history = [
                *history,
                Message.user(grounded_message),
                Message.assistant(llm_response.content),
                Message.user(_REPAIR_INSTRUCTION),
            ]
            repair_response = await self.llm_service.query(
                query=_REPAIR_INSTRUCTION,
                history=repair_history[:-1],
                user_mode=UserMode.CLINICAL_TRIAGE,
                language=Language.ENGLISH,
                response_format=ResponseFormat.JSON,
                include_disclaimer=False,
                temperature=0.0,
                stream=False,
            )
            triage_response, raw_content, parse_error = self._parse(
                repair_response.content
            )
            llm_response = repair_response

        if triage_response is None:
            return TriageTurnResult(
                response=None,
                raw_content=raw_content,
                state=state,
                parse_error=parse_error,
            )

        self._apply_emergency_overlay(user_message, triage_response)
        self._merge_state(state, triage_response, user_message)

        state.turns.append(Message.user(user_message))
        state.turns.append(Message.assistant(llm_response.content))

        return TriageTurnResult(
            response=triage_response,
            raw_content=llm_response.content,
            state=state,
        )

    def _parse(self, content: str) -> tuple[TriageResponse | None, str, str | None]:
        """Extract and validate a TriageResponse from raw LLM content."""
        data = self.parser.extract_json(content)
        if data is None:
            return None, content, "No JSON object could be extracted from response."
        try:
            return TriageResponse.model_validate(data), content, None
        except Exception as exc:  # pydantic ValidationError, etc.
            return None, content, str(exc)

    def _apply_emergency_overlay(
        self, user_message: str, response: TriageResponse
    ) -> None:
        """Escalate (never downgrade) risk using a deterministic keyword net."""
        result = self.emergency_detector.detect(user_message)
        overlay_risk = _EMERGENCY_TO_RISK.get(result.level)
        if overlay_risk is None:
            return

        current_rank = _RISK_RANK[response.risk.level]
        overlay_rank = _RISK_RANK[overlay_risk]
        if overlay_rank > current_rank:
            response.anomalies.append(
                Anomaly(
                    type=AnomalyType.INCONSISTENCY,
                    description=(
                        "Deterministic red-flag pattern matched "
                        f"({', '.join(result.matched_keywords)}) but the model's "
                        f"risk assessment was '{response.risk.level.value}'; "
                        "escalated by the safety-net overlay."
                    ),
                    related_field="risk.level",
                )
            )
            response.risk = Risk(
                level=overlay_risk,
                reason=response.risk.reason or f"Red-flag keyword match: {result.category}",
            )

    def _merge_state(
        self,
        state: TriageConversationState,
        response: TriageResponse,
        user_message: str,
    ) -> None:
        """Merge this turn's subjects into the persistent state.

        Scalar subject fields are overwritten by newer values. Symptoms are
        deduped by (subject_id, name), with the newer turn's status/
        duration/severity/onset overwriting the prior entry. Any change to
        a previously-known scalar value that the model did not already flag
        gets a defensive correction anomaly appended, so corrections are
        never silently lost even if the model forgets to flag them.
        """
        for new_subject in response.subjects:
            existing = state.subjects.get(new_subject.subject_id)

            if existing is None:
                state.subjects[new_subject.subject_id] = new_subject
                continue

            self._flag_unflagged_correction(
                response,
                subject_id=new_subject.subject_id,
                related_field="age",
                old_value=existing.age,
                new_value=new_subject.age,
            )

            existing.label = new_subject.label or existing.label
            existing.age = new_subject.age or existing.age

            symptom_index = {s.name.lower(): s for s in existing.symptoms}
            for new_symptom in new_subject.symptoms:
                key = new_symptom.name.lower()
                old_symptom = symptom_index.get(key)
                if old_symptom is not None:
                    for field_name in ("duration", "severity", "onset"):
                        self._flag_unflagged_correction(
                            response,
                            subject_id=new_subject.subject_id,
                            related_field=f"symptoms.{key}.{field_name}",
                            old_value=getattr(old_symptom, field_name),
                            new_value=getattr(new_symptom, field_name),
                        )
                symptom_index[key] = new_symptom
            existing.symptoms = list(symptom_index.values())

            existing.observations.extend(
                obs
                for obs in new_subject.observations
                if obs not in existing.observations
            )
            existing.timeline.extend(
                t for t in new_subject.timeline if t not in existing.timeline
            )

        if response.context_summary:
            state.context_summary = response.context_summary

    @staticmethod
    def _flag_unflagged_correction(
        response: TriageResponse,
        *,
        subject_id: str,
        related_field: str,
        old_value: str | None,
        new_value: str | None,
    ) -> None:
        """Append a defensive correction anomaly for a changed scalar value.

        Only fires when both the old and new values are known and differ,
        and only if the model didn't already flag this exact field itself
        (via `correction` or `contradiction`). This is the safety net for
        directive #12 (manage corrections) in cases the model misses.
        """
        if not old_value or not new_value or old_value == new_value:
            return

        already_flagged = any(
            a.subject_id == subject_id and a.related_field == related_field
            for a in response.anomalies
        )
        if already_flagged:
            return

        response.anomalies.append(
            Anomaly(
                type=AnomalyType.CORRECTION,
                description=(
                    f"'{related_field}' changed from '{old_value}' to "
                    f"'{new_value}' without an explicit correction flag "
                    "from the model."
                ),
                related_field=related_field,
                subject_id=subject_id,
            )
        )


def create_triage_controller(
    llm_service: LLMService | None = None,
) -> TriageController:
    """Create a new TriageController instance."""
    return TriageController(llm_service=llm_service)
