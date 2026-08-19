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

from pydantic import BaseModel, Field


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


class Symptom(BaseModel):
    """A single reported symptom for a subject."""

    name: str
    status: SymptomStatus = SymptomStatus.UNKNOWN
    duration: str | None = None
    severity: str | None = None
    onset: str | None = None


class Anomaly(BaseModel):
    """A detected contradiction, inconsistency, correction, or ambiguity."""

    type: AnomalyType
    description: str
    related_field: str | None = None
    subject_id: str | None = None


class Risk(BaseModel):
    """Triage risk assessment."""

    level: RiskLevel = RiskLevel.LOW
    reason: str | None = None


class Subject(BaseModel):
    """A single patient/subject being tracked in the conversation."""

    subject_id: str
    label: str | None = None
    age: str | None = None
    symptoms: list[Symptom] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    timeline: list[str] = Field(default_factory=list)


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
