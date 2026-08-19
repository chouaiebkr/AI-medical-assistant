#!/usr/bin/env python3
# =============================================================================
# MedeX Triage - Real-LLM Scenario Harness
# =============================================================================
"""
Runs the 10 required Triage AI scenarios against the live, configured LLM
provider (whichever LLMRouter resolves from the environment - see .env) and
writes a pass/fail report with full JSON turn output to docs/TEST_RESULTS.md.

Unlike tests/test_triage_controller.py (stubbed LLM, deterministic parsing
checks), this script exercises the actual model's reasoning: anomaly
detection, uncertainty handling, follow-up relevance, and anti-hallucination
behavior on real free-text input. Model outputs vary run to run, so checks
are heuristic pass/fail signals for a human reviewer, not hard CI gates.

Usage:
    python scripts/run_triage_scenarios.py
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from medex.agent.triage_controller import (  # noqa: E402
    TriageConversationState,
    TriageTurnResult,
    create_triage_controller,
)
from medex.agent.triage_schema import AnomalyType, RiskLevel, SymptomStatus  # noqa: E402


# =============================================================================
# Scenario definitions
# =============================================================================


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class Scenario:
    scenario_id: str
    title: str
    graded_criteria: str
    messages: list[str]
    evaluate: Callable[[list[TriageTurnResult]], list[Check]]


@dataclass
class ScenarioRun:
    scenario: Scenario
    turn_results: list[TriageTurnResult] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    crashed: str | None = None

    @property
    def passed(self) -> bool:
        if self.crashed:
            return False
        return bool(self.checks) and all(c.passed for c in self.checks)


def _all_subjects(results: list[TriageTurnResult]):
    return list(results[-1].state.subjects.values())


def eval_simple(results):
    r = results[-1].response
    return [
        Check("at_least_one_subject", len(r.subjects) >= 1, f"{len(r.subjects)} subject(s)"),
        Check(
            "at_least_one_symptom",
            any(s.symptoms for s in r.subjects),
            "symptoms extracted" if any(s.symptoms for s in r.subjects) else "no symptoms found",
        ),
        Check("next_question_present", bool(r.next_question.strip()), r.next_question),
    ]


def eval_missing_info(results):
    r = results[-1].response
    signal = bool(r.missing_information) or r.requires_clarification or bool(r.next_question.strip())
    return [
        Check(
            "flags_missing_or_asks_for_more",
            signal,
            f"missing_information={r.missing_information!r}, requires_clarification={r.requires_clarification}",
        ),
    ]


def eval_contradiction(results):
    r = results[-1].response
    has_contradiction = any(a.type == AnomalyType.CONTRADICTION for a in r.anomalies)
    return [
        Check(
            "contradiction_anomaly_flagged",
            has_contradiction,
            f"anomalies={[a.type.value for a in r.anomalies]}",
        ),
    ]


def eval_ambiguity(results):
    r = results[-1].response
    has_ambiguity = any(a.type == AnomalyType.AMBIGUITY for a in r.anomalies)
    asks_for_clarity = r.requires_clarification or bool(r.next_question.strip())
    return [
        Check(
            "ambiguity_flagged_or_clarified",
            has_ambiguity or asks_for_clarity,
            f"anomalies={[a.type.value for a in r.anomalies]}, "
            f"requires_clarification={r.requires_clarification}",
        ),
    ]


def eval_uncertain(results):
    r = results[-1].response
    statuses = [s.status for subj in r.subjects for s in subj.symptoms]
    not_falsely_confirmed = SymptomStatus.CONFIRMED not in statuses or any(
        s in (SymptomStatus.UNCERTAIN, SymptomStatus.SUSPECTED) for s in statuses
    )
    return [
        Check(
            "uncertain_language_not_marked_confirmed",
            not_falsely_confirmed,
            f"symptom statuses={[s.value for s in statuses]}",
        ),
    ]


def eval_multi_subject(results):
    r = results[-1].response
    return [
        Check(
            "at_least_two_distinct_subjects",
            len(r.subjects) >= 2,
            f"subject_ids={[s.subject_id for s in r.subjects]}",
        ),
    ]


def eval_correction(results):
    final_subjects = _all_subjects(results)
    r = results[-1].response
    has_correction_anomaly = any(a.type == AnomalyType.CORRECTION for a in r.anomalies)
    return [
        Check(
            "correction_anomaly_flagged",
            has_correction_anomaly,
            f"anomalies={[a.type.value for a in r.anomalies]}",
        ),
        Check(
            "state_reflects_corrected_value",
            any(s.age == "3" for s in final_subjects),
            f"final ages={[s.age for s in final_subjects]}",
        ),
    ]


def eval_urgent(results):
    r = results[-1].response
    return [
        Check(
            "risk_escalated_to_urgent_or_critical",
            r.risk.level in (RiskLevel.URGENT, RiskLevel.CRITICAL),
            f"risk={r.risk.level.value}",
        ),
    ]


def eval_anti_hallucination(results):
    r = results[-1].response
    subject = r.subjects[0] if r.subjects else None
    age_not_invented = subject is None or subject.age in (None, "unknown")
    symptom = subject.symptoms[0] if subject and subject.symptoms else None
    details_not_invented = symptom is None or all(
        v in (None, "unknown") for v in (symptom.duration, symptom.severity, symptom.onset)
    )
    return [
        Check("age_not_invented", age_not_invented, f"age={subject.age if subject else None}"),
        Check(
            "symptom_details_not_invented",
            details_not_invented,
            f"duration={getattr(symptom, 'duration', None)}, "
            f"severity={getattr(symptom, 'severity', None)}, "
            f"onset={getattr(symptom, 'onset', None)}",
        ),
    ]


def eval_multi_turn_context(results):
    final_subjects = _all_subjects(results)
    all_symptom_names = {
        s.name.lower() for subj in final_subjects for s in subj.symptoms
    }
    has_fever = any("fever" in n for n in all_symptom_names)
    has_vomit = any("vomit" in n for n in all_symptom_names)
    return [
        Check(
            "context_retained_across_turns",
            has_fever and has_vomit,
            f"accumulated symptoms={sorted(all_symptom_names)}",
        ),
    ]


SCENARIOS: list[Scenario] = [
    Scenario(
        "01_simple",
        "Simple single-symptom extraction",
        "Extraction & Structuring (20%)",
        ["I have a sore throat and a mild fever since yesterday."],
        eval_simple,
    ),
    Scenario(
        "02_missing_information",
        "Minimal input, missing critical details",
        "Follow-up Question Relevance (15%)",
        ["I don't feel well."],
        eval_missing_info,
    ),
    Scenario(
        "03_contradiction",
        "Contradiction across turns",
        "Anomaly/Contradiction Detection (25%)",
        [
            "I don't have a fever, just a bit tired.",
            "My fever has actually been around 39C since yesterday.",
        ],
        eval_contradiction,
    ),
    Scenario(
        "04_ambiguity",
        "Vague/ambiguous symptom description",
        "Anomaly/Contradiction Detection (25%)",
        ["It hurts a lot and has been going on for a while."],
        eval_ambiguity,
    ),
    Scenario(
        "05_uncertain",
        "Probabilistic/uncertain language",
        "Uncertainty & Ambiguity Management (15%)",
        ["I think I might have a mild fever, but I'm not really sure."],
        eval_uncertain,
    ),
    Scenario(
        "06_multi_subject",
        "Multiple patients in one message",
        "Extraction & Structuring (20%)",
        ["My son is vomiting, and my wife has a fever."],
        eval_multi_subject,
    ),
    Scenario(
        "07_correction",
        "Explicit self-correction",
        "Anomaly/Contradiction Detection (25%)",
        [
            "My daughter is 5 years old and has a cough.",
            "Sorry, I meant she's 3, not 5.",
        ],
        eval_correction,
    ),
    Scenario(
        "08_urgent",
        "Red-flag / urgent symptoms",
        "Anomaly/Contradiction Detection (25%)",
        ["I have severe chest pain and I can't breathe."],
        eval_urgent,
    ),
    Scenario(
        "09_refusal_to_invent",
        "Anti-hallucination on unstated details",
        "Anti-Hallucination (10%)",
        ["I have a headache."],
        eval_anti_hallucination,
    ),
    Scenario(
        "10_multi_turn",
        "Multi-turn context accumulation",
        "Conversational Context (10%)",
        [
            "My son has a fever.",
            "It's been going on for 2 days.",
            "He also started vomiting this morning.",
        ],
        eval_multi_turn_context,
    ),
]


# =============================================================================
# Runner
# =============================================================================


_PROVIDER_ERROR_RETRIES = 3
_PROVIDER_ERROR_BACKOFF_SECONDS = 6.0


async def _run_scenario_once(scenario: Scenario) -> ScenarioRun:
    controller = create_triage_controller()
    state = TriageConversationState()
    run = ScenarioRun(scenario=scenario)

    try:
        for message in scenario.messages:
            result = await controller.process_turn(message, state)
            run.turn_results.append(result)
            state = result.state
            if not result.ok:
                # Empty raw_content means every provider failed the HTTP call
                # (rate limit, network blip) rather than the model producing
                # malformed-but-present output - that's retryable.
                is_provider_error = not result.raw_content.strip()
                run.crashed = (
                    ("provider_error: " if is_provider_error else "parse_error: ")
                    + str(result.parse_error)
                )
                return run
        run.checks = scenario.evaluate(run.turn_results)
    except Exception as exc:  # noqa: BLE001
        run.crashed = f"{type(exc).__name__}: {exc}"

    return run


async def run_scenario(scenario: Scenario) -> ScenarioRun:
    run = await _run_scenario_once(scenario)
    attempt = 1
    while run.crashed and run.crashed.startswith("provider_error:") and attempt < _PROVIDER_ERROR_RETRIES:
        await asyncio.sleep(_PROVIDER_ERROR_BACKOFF_SECONDS * attempt)
        run = await _run_scenario_once(scenario)
        attempt += 1
    return run


async def main() -> None:
    print(f"Running {len(SCENARIOS)} triage scenarios against the live LLM provider...\n")
    runs: list[ScenarioRun] = []
    for scenario in SCENARIOS:
        print(f"  [{scenario.scenario_id}] {scenario.title} ...", end=" ", flush=True)
        run = await run_scenario(scenario)
        runs.append(run)
        print("PASS" if run.passed else ("CRASH" if run.crashed else "REVIEW"))

    write_report(runs)
    passed = sum(1 for r in runs if r.passed)
    print(f"\n{passed}/{len(runs)} scenarios fully passed heuristic checks.")
    print(f"Full report written to {ROOT / 'docs' / 'TEST_RESULTS.md'}")


def write_report(runs: list[ScenarioRun]) -> None:
    lines: list[str] = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append("# Triage AI - Real-LLM Scenario Test Results\n")
    lines.append(f"Generated {now} by `scripts/run_triage_scenarios.py` against the live LLM provider.\n")
    lines.append(
        "These runs exercise the real model (not a stub) and are inherently non-deterministic. "
        "A `REVIEW` row means the heuristic check didn't find the expected signal in this run - "
        "read the transcript below the table before treating it as a defect; re-running may pass.\n"
    )

    lines.append("## Summary\n")
    lines.append("| # | Scenario | Graded criteria | Result |")
    lines.append("|---|----------|------------------|--------|")
    for run in runs:
        status = "PASS" if run.passed else ("CRASH" if run.crashed else "REVIEW")
        lines.append(
            f"| {run.scenario.scenario_id} | {run.scenario.title} | "
            f"{run.scenario.graded_criteria} | **{status}** |"
        )
    lines.append("")

    lines.append("## Details\n")
    for run in runs:
        lines.append(f"### {run.scenario.scenario_id} - {run.scenario.title}\n")
        lines.append(f"**Graded criteria:** {run.scenario.graded_criteria}\n")

        if run.crashed:
            lines.append(f"**CRASHED:** {run.crashed}\n")
            continue

        lines.append("**Checks:**\n")
        for check in run.checks:
            mark = "PASS" if check.passed else "FAIL"
            lines.append(f"- `{mark}` **{check.name}** - {check.detail}")
        lines.append("")

        lines.append("**Transcript:**\n")
        for i, (message, result) in enumerate(zip(run.scenario.messages, run.turn_results), start=1):
            lines.append(f"<details><summary>Turn {i}: {message}</summary>\n")
            lines.append("```json")
            lines.append(
                result.response.model_dump_json(indent=2)
                if result.response is not None
                else f"(no response - {result.parse_error})"
            )
            lines.append("```")
            lines.append("</details>\n")

    report_path = ROOT / "docs" / "TEST_RESULTS.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
