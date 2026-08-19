# =============================================================================
# MedeX - Triage Schema
# =============================================================================
"""
Pydantic schema for the Medical Triage AI structured output.

This is the strict JSON contract the Triage LLM controller must produce on
every turn. Every clinical field is optional and defaults to "unknown"/None
rather than being inferred, matching the zero-hallucination directive.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class SymptomStatus(str, Enum):
    """Certainty level for a reported symptom."""

    CONFIRMED = "confirmed"
    SUSPECTED = "suspected"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


class AnomalyType(str, Enum):
    """Type of logical anomaly detected in the conversation."""

    CONTRADICTION = "contradiction"
    INCONSISTENCY = "inconsistency"
    CORRECTION = "correction"
    AMBIGUITY = "ambiguity"


class RiskLevel(str, Enum):
    """Overall triage risk/urgency level."""

    LOW = "low"
    MODERATE = "moderate"
    URGENT = "urgent"
    CRITICAL = "critical"


def _scalar_to_str(value: Any) -> Any:
    """Coerce a bare int/float/bool to str; pass everything else through.

    Real-world models sometimes emit numeric-looking fields (e.g. age: 5)
    as JSON numbers instead of strings. Pydantic v2 does not auto-coerce
    int -> str, so without this the whole turn would fail to parse over a
    single cosmetic type mismatch.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


def _flatten_observation_value(key: str, value: Any) -> str:
    """Render a dict-shaped observation entry as a flat 'key: value' string."""
    if isinstance(value, dict):
        parts = "; ".join(f"{k}: {v}" for k, v in value.items())
        return f"{key}: {parts}"
    return f"{key}: {value}"


def _normalize_observations(value: Any) -> Any:
    """Normalize `observations` into a list[str].

    Models sometimes emit observations as a dict of key/value findings
    (e.g. {"onset": "yesterday", "duration": "1 day"}) instead of our
    list[str] shape, or as a list containing dict items (e.g.
    {"description": "...", "anomaly": "ambiguity"}). Both are semantically
    fine - this normalizes them into plain strings rather than rejecting
    the whole response over a shape difference.
    """
    if isinstance(value, dict):
        return [_flatten_observation_value(k, v) for k, v in value.items()]

    if isinstance(value, list):
        normalized = []
        for item in value:
            if isinstance(item, str):
                normalized.append(item)
            elif isinstance(item, dict):
                text = (
                    item.get("description")
                    or item.get("text")
                    or item.get("value")
                    or item.get("note")
                )
                if text is None:
                    text = "; ".join(f"{k}: {v}" for k, v in item.items())
                normalized.append(str(text))
            else:
                normalized.append(str(item))
        return normalized

    return value


def _normalize_symptoms(value: Any) -> Any:
    """Normalize `symptoms` into a list of symptom dicts.

    Models sometimes emit symptoms as a dict keyed by symptom name (e.g.
    {"fever": {"status": "confirmed", "duration": "2 days"}}) instead of
    our list[{"name": ..., "status": ..., ...}] shape. Both convey the
    same information - this normalizes rather than rejecting.
    """
    if isinstance(value, dict):
        normalized = []
        for name, details in value.items():
            if isinstance(details, dict):
                normalized.append({"name": name, **details})
            else:
                normalized.append({"name": name, "status": str(details) if details else "unknown"})
        return normalized
    return value


class Symptom(BaseModel):
    """A single reported symptom for a subject."""

    name: str
    status: SymptomStatus = SymptomStatus.UNKNOWN
    duration: str | None = None
    severity: str | None = None
    onset: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def _lenient_status(cls, v: Any) -> Any:
        """Fall back to UNKNOWN for any status string outside our enum,
        rather than rejecting the whole response over a spelling variant
        the model used (e.g. "absent", "denied", "none")."""
        if v is None:
            return SymptomStatus.UNKNOWN
        if isinstance(v, SymptomStatus):
            return v
        if isinstance(v, str) and v.lower() in {s.value for s in SymptomStatus}:
            return v.lower()
        return SymptomStatus.UNKNOWN

    @field_validator("duration", "severity", "onset", mode="before")
    @classmethod
    def _coerce_detail_fields(cls, v: Any) -> Any:
        return _scalar_to_str(v)


class Anomaly(BaseModel):
    """A detected contradiction, inconsistency, correction, or ambiguity."""

    type: AnomalyType
    description: str
    related_field: str | None = None
    subject_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _synthesize_description(cls, data: Any) -> Any:
        """Some models describe a correction/contradiction as structured
        old/new values (e.g. {"field": "age", "old_value": 5,
        "new_value": 3}) instead of a prose `description`. Synthesize a
        readable description from those instead of rejecting the anomaly
        (and losing a real, valid contradiction/correction detection)."""
        if not isinstance(data, dict):
            return data
        description = data.get("description")
        if isinstance(description, str) and description.strip():
            return data

        data = dict(data)
        field = data.get("field") or data.get("related_field") or "value"
        if "old_value" in data or "new_value" in data:
            data["description"] = (
                f"{field} changed from {data.get('old_value')!r} to {data.get('new_value')!r}."
            )
        else:
            data["description"] = description or f"Anomaly detected in {field}."
        if not data.get("related_field") and data.get("field"):
            data["related_field"] = data["field"]
        return data

    @field_validator("related_field", mode="before")
    @classmethod
    def _coerce_related_field(cls, v: Any) -> Any:
        return _scalar_to_str(v)


_RISK_SYNONYMS: dict[str, RiskLevel] = {
    "none": RiskLevel.LOW,
    "mild": RiskLevel.LOW,
    "medium": RiskLevel.MODERATE,
    "high": RiskLevel.URGENT,
    "severe": RiskLevel.URGENT,
    "emergency": RiskLevel.CRITICAL,
}


class Risk(BaseModel):
    """Triage risk assessment."""

    level: RiskLevel = RiskLevel.LOW
    reason: str | None = None

    @field_validator("level", mode="before")
    @classmethod
    def _lenient_level(cls, v: Any) -> Any:
        """Accept common synonyms for our 4 risk buckets, and fall back to
        MODERATE (not LOW) for anything unrecognized - erring toward
        caution rather than silently downgrading an unparseable risk
        signal to the safest-looking-but-wrong value."""
        if v is None:
            return RiskLevel.LOW
        if isinstance(v, RiskLevel):
            return v
        if isinstance(v, str):
            lowered = v.lower().strip()
            if lowered in {r.value for r in RiskLevel}:
                return lowered
            if lowered in _RISK_SYNONYMS:
                return _RISK_SYNONYMS[lowered]
        return RiskLevel.MODERATE

    @field_validator("reason", mode="before")
    @classmethod
    def _coerce_reason(cls, v: Any) -> Any:
        return _scalar_to_str(v)


class Subject(BaseModel):
    """A single patient/subject being tracked in the conversation."""

    subject_id: str
    label: str | None = None
    age: str | None = None
    symptoms: list[Symptom] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    timeline: list[str] = Field(default_factory=list)

    @field_validator("age", mode="before")
    @classmethod
    def _coerce_age(cls, v: Any) -> Any:
        return _scalar_to_str(v)

    @field_validator("symptoms", mode="before")
    @classmethod
    def _coerce_symptoms(cls, v: Any) -> Any:
        return _normalize_symptoms(v)

    @field_validator("observations", mode="before")
    @classmethod
    def _coerce_observations(cls, v: Any) -> Any:
        return _normalize_observations(v)


class TriageResponse(BaseModel):
    """Root structured output emitted by the Triage AI on every turn."""

    subjects: list[Subject] = Field(default_factory=list)
    anomalies: list[Anomaly] = Field(default_factory=list)
    risk: Risk = Field(default_factory=Risk)
    missing_information: list[str] = Field(default_factory=list)
    uncertain_information: list[str] = Field(default_factory=list)
    requires_clarification: bool = False
    next_question: str = ""
    context_summary: str = ""
