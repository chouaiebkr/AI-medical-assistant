# =============================================================================
# MedeX - Triage Schema Normalization Tests
# =============================================================================
"""
Regression tests for TriageResponse's tolerant parsing of real-world LLM
output shapes.

These specific shapes (dict-of-symptoms instead of list, dict-of-findings
observations, int age, non-standard risk level strings) were observed to
crash validation during scripts/run_triage_scenarios.py runs against a real
model - the master prompt describes the schema in prose, so the model isn't
always pinned to our exact JSON shape even when the underlying data is
correct. See src/medex/agent/triage_schema.py's field_validators.
"""

from __future__ import annotations

from medex.agent.triage_schema import RiskLevel, SymptomStatus, TriageResponse

BASE_PAYLOAD = {
    "subjects": [],
    "anomalies": [],
    "risk": {"level": "low", "reason": None},
    "missing_information": [],
    "uncertain_information": [],
    "requires_clarification": False,
    "next_question": "q",
    "context_summary": "s",
}


def test_symptoms_dict_shape_is_normalized_to_list():
    payload = {
        **BASE_PAYLOAD,
        "subjects": [
            {
                "subject_id": "patient_1",
                "symptoms": {
                    "sore_throat": {
                        "status": "confirmed",
                        "duration": "yesterday",
                        "severity": "mild",
                    }
                },
            }
        ],
    }
    r = TriageResponse.model_validate(payload)
    symptom = r.subjects[0].symptoms[0]
    assert symptom.name == "sore_throat"
    assert symptom.status == SymptomStatus.CONFIRMED
    assert symptom.duration == "yesterday"


def test_observations_dict_shape_is_flattened_to_strings():
    payload = {
        **BASE_PAYLOAD,
        "subjects": [
            {
                "subject_id": "patient_1",
                "observations": {"onset": "yesterday", "duration": "1 day"},
            }
        ],
    }
    r = TriageResponse.model_validate(payload)
    assert "onset: yesterday" in r.subjects[0].observations
    assert "duration: 1 day" in r.subjects[0].observations


def test_observations_list_of_objects_extracts_description():
    payload = {
        **BASE_PAYLOAD,
        "subjects": [
            {
                "subject_id": "patient_1",
                "observations": [
                    {"description": "It hurts a lot", "anomaly": "ambiguity"}
                ],
            }
        ],
    }
    r = TriageResponse.model_validate(payload)
    assert r.subjects[0].observations == ["It hurts a lot"]


def test_age_int_is_coerced_to_str():
    payload = {
        **BASE_PAYLOAD,
        "subjects": [{"subject_id": "patient_1", "age": 5}],
    }
    r = TriageResponse.model_validate(payload)
    assert r.subjects[0].age == "5"
    assert isinstance(r.subjects[0].age, str)


def test_unrecognized_symptom_status_falls_back_to_unknown():
    payload = {
        **BASE_PAYLOAD,
        "subjects": [
            {
                "subject_id": "patient_1",
                "symptoms": [{"name": "fever", "status": "absent"}],
            }
        ],
    }
    r = TriageResponse.model_validate(payload)
    assert r.subjects[0].symptoms[0].status == SymptomStatus.UNKNOWN


def test_risk_level_synonym_high_maps_to_urgent():
    payload = {**BASE_PAYLOAD, "risk": {"level": "high", "reason": None}}
    r = TriageResponse.model_validate(payload)
    assert r.risk.level == RiskLevel.URGENT


def test_risk_level_unrecognized_falls_back_to_moderate_not_low():
    payload = {**BASE_PAYLOAD, "risk": {"level": "somewhat concerning", "reason": None}}
    r = TriageResponse.model_validate(payload)
    assert r.risk.level == RiskLevel.MODERATE


def test_anomaly_old_new_value_shape_synthesizes_description():
    payload = {
        **BASE_PAYLOAD,
        "anomalies": [
            {"type": "correction", "field": "age", "old_value": 5, "new_value": 3}
        ],
    }
    r = TriageResponse.model_validate(payload)
    anomaly = r.anomalies[0]
    assert anomaly.description
    assert "5" in anomaly.description and "3" in anomaly.description
    assert anomaly.related_field == "age"
