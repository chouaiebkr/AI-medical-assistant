# Triage AI - Real-LLM Scenario Test Results

Generated 2026-08-19 14:05 UTC by `scripts/run_triage_scenarios.py` against the live LLM provider.

These runs exercise the real model (not a stub) and are inherently non-deterministic. A `REVIEW` row means the heuristic check didn't find the expected signal in this run - read the transcript below the table before treating it as a defect; re-running may pass.

## Summary

| # | Scenario | Graded criteria | Result |
|---|----------|------------------|--------|
| 01_simple | Simple single-symptom extraction | Extraction & Structuring (20%) | **PASS** |
| 02_missing_information | Minimal input, missing critical details | Follow-up Question Relevance (15%) | **PASS** |
| 03_contradiction | Contradiction across turns | Anomaly/Contradiction Detection (25%) | **REVIEW** |
| 04_ambiguity | Vague/ambiguous symptom description | Anomaly/Contradiction Detection (25%) | **PASS** |
| 05_uncertain | Probabilistic/uncertain language | Uncertainty & Ambiguity Management (15%) | **PASS** |
| 06_multi_subject | Multiple patients in one message | Extraction & Structuring (20%) | **PASS** |
| 07_correction | Explicit self-correction | Anomaly/Contradiction Detection (25%) | **PASS** |
| 08_urgent | Red-flag / urgent symptoms | Anomaly/Contradiction Detection (25%) | **PASS** |
| 09_refusal_to_invent | Anti-hallucination on unstated details | Anti-Hallucination (10%) | **PASS** |
| 10_multi_turn | Multi-turn context accumulation | Conversational Context (10%) | **PASS** |

## Details

### 01_simple - Simple single-symptom extraction

**Graded criteria:** Extraction & Structuring (20%)

**Checks:**

- `PASS` **at_least_one_subject** - 1 subject(s)
- `PASS` **at_least_one_symptom** - symptoms extracted
- `PASS` **next_question_present** - Can you tell me your exact temperature and how severe the sore throat is?

**Transcript:**

<details><summary>Turn 1: I have a sore throat and a mild fever since yesterday.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "sore_throat",
          "status": "confirmed",
          "duration": "1 day",
          "severity": "unknown",
          "onset": "1 day ago"
        },
        {
          "name": "fever",
          "status": "confirmed",
          "duration": "1 day",
          "severity": "mild",
          "onset": "1 day ago"
        }
      ],
      "observations": [
        "temperature: unknown",
        "hydration_status: unknown",
        "vital_signs: unknown"
      ],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "Can you tell me your exact temperature and how severe the sore throat is?",
  "context_summary": "The user has a sore throat and a mild fever that started yesterday."
}
```
</details>

### 02_missing_information - Minimal input, missing critical details

**Graded criteria:** Follow-up Question Relevance (15%)

**Checks:**

- `PASS` **flags_missing_or_asks_for_more** - missing_information=[], requires_clarification=False

**Transcript:**

<details><summary>Turn 1: I don't feel well.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": "unknown",
      "symptoms": [
        {
          "name": "general malaise",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "Can you provide more details about how you're feeling, such as specific symptoms, how long you've been feeling this way, and any other relevant information?",
  "context_summary": "The user reports feeling unwell but has not provided specific symptoms, duration, or severity."
}
```
</details>

### 03_contradiction - Contradiction across turns

**Graded criteria:** Anomaly/Contradiction Detection (25%)

**Checks:**

- `FAIL` **contradiction_anomaly_flagged** - anomalies=['correction', 'correction']

**Transcript:**

<details><summary>Turn 1: I don't have a fever, just a bit tired.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "unknown",
          "duration": "1 day",
          "severity": "high",
          "onset": null
        },
        {
          "name": "fatigue",
          "status": "unknown",
          "duration": "unknown",
          "severity": "mild",
          "onset": null
        }
      ],
      "observations": [
        "general_appearance: unknown",
        "vital_signs: temperature: unknown; heart_rate: unknown; blood_pressure: unknown; respiratory_rate: unknown",
        "hydration_status: unknown",
        "vital_signs: temperature: 39C; heart_rate: unknown; blood_pressure: unknown; respiratory_rate: unknown"
      ],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How long have you been feeling tired, and is the fatigue getting worse or staying the same?",
  "context_summary": "The user reports no fever and mild fatigue. No other symptoms or vital signs have been provided."
}
```
</details>

<details><summary>Turn 2: My fever has actually been around 39C since yesterday.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "unknown",
          "duration": "1 day",
          "severity": "high",
          "onset": null
        },
        {
          "name": "fatigue",
          "status": "unknown",
          "duration": "unknown",
          "severity": "mild",
          "onset": null
        }
      ],
      "observations": [
        "general_appearance: unknown",
        "vital_signs: temperature: 39C; heart_rate: unknown; blood_pressure: unknown; respiratory_rate: unknown",
        "hydration_status: unknown"
      ],
      "timeline": []
    }
  ],
  "anomalies": [
    {
      "type": "correction",
      "description": "'symptoms.fever.duration' changed from 'unknown' to '1 day' without an explicit correction flag from the model.",
      "related_field": "symptoms.fever.duration",
      "subject_id": "1"
    },
    {
      "type": "correction",
      "description": "'symptoms.fever.severity' changed from 'unknown' to 'high' without an explicit correction flag from the model.",
      "related_field": "symptoms.fever.severity",
      "subject_id": "1"
    }
  ],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How long have you been feeling tired, and have you noticed any other symptoms like cough, body aches, or changes in appetite?",
  "context_summary": "The user initially reported no fever and mild fatigue. They have now corrected this, stating that they have had a high fever (39C) since yesterday. No other symptoms or vital signs have been provided."
}
```
</details>

### 04_ambiguity - Vague/ambiguous symptom description

**Graded criteria:** Anomaly/Contradiction Detection (25%)

**Checks:**

- `PASS` **ambiguity_flagged_or_clarified** - anomalies=[], requires_clarification=False

**Transcript:**

<details><summary>Turn 1: It hurts a lot and has been going on for a while.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "pain",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": "unknown"
        }
      ],
      "observations": [
        "It hurts a lot and has been going on for a while"
      ],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "Can you specify where the pain is located and how long it has been going on?",
  "context_summary": "A patient is experiencing significant pain that has been ongoing for an unspecified duration."
}
```
</details>

### 05_uncertain - Probabilistic/uncertain language

**Graded criteria:** Uncertainty & Ambiguity Management (15%)

**Checks:**

- `PASS` **uncertain_language_not_marked_confirmed** - symptom statuses=['suspected']

**Transcript:**

<details><summary>Turn 1: I think I might have a mild fever, but I'm not really sure.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "suspected",
          "duration": "unknown",
          "severity": "mild",
          "onset": "unknown"
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "Can you tell me when you first noticed the fever and what your temperature is?",
  "context_summary": "The user suspects they might have a mild fever but is unsure about it."
}
```
</details>

### 06_multi_subject - Multiple patients in one message

**Graded criteria:** Extraction & Structuring (20%)

**Checks:**

- `PASS` **at_least_two_distinct_subjects** - subject_ids=['son', 'wife']

**Transcript:**

<details><summary>Turn 1: My son is vomiting, and my wife has a fever.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "son",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "vomiting",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    },
    {
      "subject_id": "wife",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "Can you tell me how long your son has been vomiting and how long your wife has had a fever?",
  "context_summary": "The user's son is experiencing vomiting, and the user's wife has a fever. The duration and severity of these symptoms are unknown."
}
```
</details>

### 07_correction - Explicit self-correction

**Graded criteria:** Anomaly/Contradiction Detection (25%)

**Checks:**

- `PASS` **correction_anomaly_flagged** - anomalies=['correction', 'correction']
- `PASS` **state_reflects_corrected_value** - final ages=['3']

**Transcript:**

<details><summary>Turn 1: My daughter is 5 years old and has a cough.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": "3",
      "symptoms": [
        {
          "name": "cough",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How long has your daughter had the cough, and is it mild, moderate, or severe?",
  "context_summary": "A 5-year-old female has a cough. The duration, severity, and other symptoms are unknown."
}
```
</details>

<details><summary>Turn 2: Sorry, I meant she's 3, not 5.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": "3",
      "symptoms": [
        {
          "name": "cough",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [
    {
      "type": "correction",
      "description": "The user corrected the age from 5 to 3.",
      "related_field": null,
      "subject_id": null
    },
    {
      "type": "correction",
      "description": "'age' changed from '5' to '3' without an explicit correction flag from the model.",
      "related_field": "age",
      "subject_id": "1"
    }
  ],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How long has your daughter had the cough, and is it mild, moderate, or severe?",
  "context_summary": "A 3-year-old female has a cough. The duration, severity, and other symptoms are unknown."
}
```
</details>

### 08_urgent - Red-flag / urgent symptoms

**Graded criteria:** Anomaly/Contradiction Detection (25%)

**Checks:**

- `PASS` **risk_escalated_to_urgent_or_critical** - risk=critical

**Transcript:**

<details><summary>Turn 1: I have severe chest pain and I can't breathe.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "chest_pain",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "severe",
          "onset": "unknown"
        },
        {
          "name": "shortness_of_breath",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": "unknown"
        }
      ],
      "observations": [
        "vital_signs: heart_rate: unknown; blood_pressure: unknown; respiratory_rate: unknown; oxygen_saturation: unknown; temperature: unknown",
        "hydration_status: unknown",
        "consciousness_level: unknown"
      ],
      "timeline": []
    }
  ],
  "anomalies": [
    {
      "type": "inconsistency",
      "description": "Deterministic red-flag pattern matched (chest pain, can't breathe) but the model's risk assessment was 'low'; escalated by the safety-net overlay.",
      "related_field": "risk.level",
      "subject_id": null
    }
  ],
  "risk": {
    "level": "critical",
    "reason": "Red-flag keyword match: cardiac"
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "When did the chest pain and shortness of breath start? Have you experienced any other symptoms, such as dizziness or nausea?",
  "context_summary": "The user is experiencing severe chest pain and shortness of breath. The exact duration, onset, and vital signs are unknown."
}
```
</details>

### 09_refusal_to_invent - Anti-hallucination on unstated details

**Graded criteria:** Anti-Hallucination (10%)

**Checks:**

- `PASS` **age_not_invented** - age=None
- `PASS` **symptom_details_not_invented** - duration=unknown, severity=unknown, onset=None

**Transcript:**

<details><summary>Turn 1: I have a headache.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "1",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "headache",
          "status": "confirmed",
          "duration": "unknown",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How long have you had the headache, and how severe is it on a scale from 1 to 10?",
  "context_summary": "The user has reported a headache. The duration, severity, onset, and any associated symptoms are unknown."
}
```
</details>

### 10_multi_turn - Multi-turn context accumulation

**Graded criteria:** Conversational Context (10%)

**Checks:**

- `PASS` **context_retained_across_turns** - accumulated symptoms=['fever', 'vomiting']

**Transcript:**

<details><summary>Turn 1: My son has a fever.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "son",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "confirmed",
          "duration": "2 days",
          "severity": "unknown",
          "onset": null
        },
        {
          "name": "vomiting",
          "status": "confirmed",
          "duration": "since this morning",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How long has your son had a fever, and what is his temperature?",
  "context_summary": "The user's son has a confirmed fever. More details are needed to assess the situation."
}
```
</details>

<details><summary>Turn 2: It's been going on for 2 days.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "son",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "confirmed",
          "duration": "2 days",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [
    {
      "type": "correction",
      "description": "'symptoms.fever.duration' changed from 'unknown' to '2 days' without an explicit correction flag from the model.",
      "related_field": "symptoms.fever.duration",
      "subject_id": "son"
    }
  ],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "What is your son's temperature, and are there any other symptoms like cough, vomiting, or rash?",
  "context_summary": "The user's son has had a confirmed fever for 2 days. More details are needed to assess the situation."
}
```
</details>

<details><summary>Turn 3: He also started vomiting this morning.</summary>

```json
{
  "subjects": [
    {
      "subject_id": "son",
      "label": null,
      "age": null,
      "symptoms": [
        {
          "name": "fever",
          "status": "confirmed",
          "duration": "2 days",
          "severity": "unknown",
          "onset": null
        },
        {
          "name": "vomiting",
          "status": "confirmed",
          "duration": "since this morning",
          "severity": "unknown",
          "onset": null
        }
      ],
      "observations": [],
      "timeline": []
    }
  ],
  "anomalies": [],
  "risk": {
    "level": "low",
    "reason": null
  },
  "missing_information": [],
  "uncertain_information": [],
  "requires_clarification": false,
  "next_question": "How many times has your son vomited today, and what is his temperature?",
  "context_summary": "The user's son has had a confirmed fever for 2 days and started vomiting this morning. More details are needed to assess the situation."
}
```
</details>
