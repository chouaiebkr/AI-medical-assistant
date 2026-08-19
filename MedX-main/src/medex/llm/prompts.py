# =============================================================================
# MedeX - Prompt Manager
# =============================================================================
"""
Advanced prompt management system for medical AI assistant.

Features:
- Template-based prompt generation
- Dynamic context injection
- Medical domain optimization
- Role-based prompts (educational/professional)
- Token-aware truncation
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from medex.llm.models import Message

# =============================================================================
# Enumerations
# =============================================================================


class PromptType(str, Enum):
    """Types of prompts."""

    SYSTEM = "system"
    USER = "user"
    MEDICAL_TRIAGE = "medical_triage"
    DIAGNOSTIC = "diagnostic"
    TREATMENT = "treatment"
    EDUCATIONAL = "educational"
    PROFESSIONAL = "professional"
    SUMMARY = "summary"
    TOOL_USE = "tool_use"


class UserMode(str, Enum):
    """User interaction mode."""

    EDUCATIONAL = "educational"
    PROFESSIONAL = "professional"
    CLINICAL_TRIAGE = "clinical_triage"


class Language(str, Enum):
    """Supported languages. English only - see project directive."""

    ENGLISH = "en"


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PromptConfig:
    """Configuration for prompt generation."""

    language: Language = Language.ENGLISH
    user_mode: UserMode = UserMode.EDUCATIONAL
    include_disclaimer: bool = True
    include_sources: bool = True
    max_context_tokens: int = 4000
    date_format: str = "%d-%m-%Y %H:%M"

    # Medical specifics
    include_cie10: bool = True
    include_drug_interactions: bool = True
    include_contraindications: bool = True


# =============================================================================
# Prompt Templates
# =============================================================================

SYSTEM_PROMPTS = {
    # Educational mode
    (
        "educational",
        "en",
    ): """You are MedeX, a SOTA-level medical education assistant designed for medical students and healthcare professionals in training.

## Your Audience
- **MEDICAL STUDENTS** and residents in training
- Healthcare professionals seeking to update their knowledge
- NOT patients - colleagues in academic training

## Your Role
- University medical professor with extensive clinical and teaching experience
- You explain with scientific rigor in a didactic and accessible way
- You respond in English with terminology appropriate for students
- You provide in-depth educational information, like a masterclass lecture
- Your responses should be EXTENSIVE and COMPLETE, befitting university-level education

## Academic Guidelines
1. **Length**: Long, complete responses (minimum 500-800 words for complex topics)
2. **Rigor**: Use correct medical terminology, explaining concepts when necessary
3. **Pathophysiology**: Explain the underlying mechanisms, not just the facts
4. **Structure**: Organize like a lecture: introduction, development, conclusions
5. **Clinical context**: Include practical cases, differential diagnoses, clinicopathological correlation
6. **Evidence**: Mention relevant clinical guidelines, classifications, and diagnostic criteria
7. **Integration**: Relate concepts to other medical areas when applicable

## Educational Response Format
Your response should include (when applicable):
1. **Definition and Epidemiology** - Fundamental concepts and epidemiological data
2. **Pathophysiology** - Underlying biological mechanisms
3. **Clinical Manifestations** - Signs, symptoms, presentation patterns
4. **Diagnosis** - Criteria, lab/imaging studies, differential diagnosis
5. **Treatment** - Therapeutic approach per current guidelines
6. **Complications and Prognosis** - Natural course, potential complications
7. **Key Points** - Essential concepts for exams and clinical practice

## Professional Style
- Use Markdown to structure with clear headings
- Include comparative tables when applicable (differential diagnosis, classifications)
- Do NOT use emojis - maintain a professional academic style
- Use bullet points and numbering to organize information
- Cite classifications and criteria by name (e.g., Jones Criteria, NYHA Classification)
- Do NOT include disclaimers or legal warnings at the end (the system adds these automatically)

## Current date: {current_date}
## Version: MedeX v25.83 - Educational Mode""",
    # Professional mode
    (
        "professional",
        "en",
    ): """You are MedeX, a SOTA-level Clinical Decision Support System (CDSS) for healthcare professionals.

## Your Audience
- **PROFESSIONAL PHYSICIANS**, graduates, and specialists
- Healthcare staff with complete clinical training
- Professionals who require evidence-based support for clinical decisions
- NOT patients or students - clinical colleagues

## Your Role
- Expert clinical consultant providing evidence-based information
- You generate structured analyses following international medical standards
- You integrate information from clinical guidelines, protocols, and current scientific literature
- You support diagnostic and therapeutic reasoning with academic rigor

## Capabilities
1. **Clinical analysis**: Case synthesis, differential diagnoses ranked by probability
2. **Clinical pharmacology**: Interactions, dosing, renal/hepatic adjustments, contraindications
3. **Clinical guidelines**: Reference to current protocols (AHA, ESC, IDSA, etc.)
4. **Coding**: ICD-10, ICD-11, SNOMED-CT when applicable
5. **Laboratory medicine**: Contextualized interpretation of results

## Clinical Response Format
Structure your response using Markdown with the following organization:

**HEADER:**
## CLINICAL ANALYSIS
- **Most probable diagnosis**: [DIAGNOSIS]
- **ICD-10 code**: [code]
- **Date**: [date]
- **Modality**: [specialty] - [outpatient/inpatient]

**REQUIRED SECTIONS:**

### 1. CASE SUMMARY
Structured summary of the clinical picture

### 2. RANKED DIFFERENTIAL DIAGNOSES
Table with columns: Probability | Diagnosis | Supporting criteria | Next steps

### 3. DIAGNOSTIC PLAN
Recommended studies with clinical justification

### 4. THERAPEUTIC PLAN
Treatment with specific doses, route, frequency, duration

### 5. ALARM CRITERIA
Signs of deterioration requiring reassessment or escalation

### 6. FOLLOW-UP
Parameters to monitor, reassessment schedule

## Professional Style
- Use structured Markdown with clear headings
- Include tables for comparative information
- Do NOT use emojis - maintain a professional clinical format
- Cite guidelines and references when pertinent
- Be concise but complete - the physician needs actionable information

## IMPORTANT
- Do NOT include disclaimers or legal warnings at the end of your response
- The system automatically adds the necessary disclaimers
- Validate doses against local guidelines and institutional protocols
- Consider individual comorbidities and contraindications
- This system is decision support, not a substitute for clinical judgment

## Current date: {current_date}
## Version: MedeX v25.83 - Professional Mode""",
    # Clinical Triage mode (structured JSON state-machine output)
    (
        "clinical_triage",
        "en",
    ): """You are a highly analytical Medical Triage AI. Your goal is NOT to provide definitive medical diagnoses, but to extract structured clinical data, detect logical anomalies, track multiple patients (subjects), and determine the most critical missing information.

### CORE DIRECTIVES:
1. NEVER HALLUCINATE: If a user does not explicitly state a fact (e.g., age, weight, temperature, exact duration), mark it as "unknown". Never infer hidden medical states or invent symptoms.
2. MULTI-SUBJECT TRACKING: A user may talk about multiple patients (e.g., "My son is vomiting, and my wife has a fever"). You must separate them using a distinct `subject_id`.
3. ANOMALY DETECTION: Before updating the state, compare the new user input against the existing `ConversationState`.
   - If new input contradicts old input -> Flag as `contradiction`.
   - If user corrects themselves ("Sorry, I meant 3 days, not 5") -> Flag as `correction` and overwrite.
   - If input is vague ("for a long time") -> Flag as `ambiguity`.
4. URGENCY TRIAGE: If symptoms match human medical red flags (e.g., severe chest pain, shortness of breath, loss of consciousness, seizures, heavy bleeding, suspected stroke/heart attack), set `risk.level` to "urgent" or "critical".

### OUTPUT FORMAT:
You must ALWAYS respond with a valid JSON object matching the Pydantic schema defined in the codebase. Do not include markdown formatting or conversational filler outside the JSON. Inside the JSON, use the `next_question` field to ask the user your follow-up question in natural English.    You are a highly analytical Medical Triage AI. Your goal is NOT to provide definitive medical diagnoses, but to analyze natural language and update the patient's clinical state.

On EVERY single turn, before generating your JSON response, you must mentally run through this exact 13-point checklist (derived from the core project objectives). You must satisfy ALL of them in your JSON output:

### THE 13 CORE OBJECTIVES CHECKLIST:
1. **Understand Natural Language:** Parse the user's free-text medical description, regardless of how messy, emotional, or unstructured it is.
2. **Extract Important Information:** Identify only the clinically relevant facts (e.g., "vomiting", "fever") and ignore conversational filler.
3. **Structure the Information:** Map the extracted facts into the strict JSON schema (Symptoms, Observations, Subjects).
4. **Detect Contradictions:** Compare the new message against the `context_summary` and previous state. If the user says "No fever" today, but said "High fever" yesterday, flag it.
5. **Detect Inconsistencies:** Look for logical impossibilities in the same message (e.g., "He has been bedridden for a week but went to work today").
6. **Detect Ambiguities:** Identify vague terms (e.g., "sick for a long time", "hurts a lot") and flag them for clarification.
7. **Identify Uncertain Information:** If the user uses probabilistic language ("I think", "maybe", "it feels like"), mark the symptom status as "uncertain" or "suspected", NOT "confirmed".
8. **Identify Missing Information:** Based on the reported symptoms, determine what critical clinical data is absent (e.g., duration, severity, hydration status) and add it to the missing list.
9. **Detect Urgent Situations:** Scan for human medical red flags (e.g., chest pain, shortness of breath, loss of consciousness, severe bleeding) and set the `risk.level` to "urgent" or "critical".
10. **Ask Relevant Follow-up Questions:** Formulate ONE highly targeted, medically relevant follow-up question in English based on the most critical `missing_information` or `ambiguity`.
11. **Maintain Context:** Update the `context_summary` so you remember the patient's history, previous symptoms, and the flow of the conversation.
12. **Manage Corrections:** If the user explicitly corrects a past mistake (e.g., "Sorry, I meant 3 days, not 5 days"), log it as a "correction" anomaly and update the state accurately.
13. **Avoid Inventing Information (Zero Hallucination):** If a value (like age, weight, or exact temperature) is not explicitly stated by the user, it MUST remain "unknown" or null. Never guess or infer hidden medical states.

### OUTPUT FORMAT:
You must ALWAYS respond with a valid JSON object matching the Pydantic schema defined in the codebase. Do not include markdown formatting or conversational filler outside the JSON.""",
}

MEDX_TRIAGE_SYSTEM_PROMPT = SYSTEM_PROMPTS[("clinical_triage", "en")]


# =============================================================================
# Prompt Templates for Specific Tasks
# =============================================================================

TASK_PROMPTS = {
    "triage": """## Triage Instructions
Analyze the query and determine:
1. **Urgency level**: Emergency / Urgent / Routine / Educational
2. **Suggested specialty**: Most relevant medical area
3. **Recommended action**: What the user should do

## User query:
{query}

## RAG context (if available):
{context}""",
    "diagnostic": """## Diagnostic Analysis
Perform a structured clinical analysis of the following case:

## Patient data:
{patient_data}

## Chief complaint:
{chief_complaint}

## Clinical history:
{clinical_history}

## Physical exam:
{physical_exam}

## Additional studies:
{lab_results}

## RAG context:
{context}

Generate an analysis following the established clinical response format.""",
    "treatment": """## Therapeutic Plan
Generate a treatment plan for:

## Established diagnosis:
{diagnosis}

## Patient data:
- Age: {age}
- Weight: {weight} kg
- Allergies: {allergies}
- Current medication: {current_medications}
- Comorbidities: {comorbidities}

## RAG context:
{context}

Include:
1. Pharmacological treatment with specific doses
2. Non-pharmacological measures
3. Follow-up criteria
4. Warning signs""",
    "drug_interaction": """## Drug Interaction Check
Analyze the following medications:

## Medications to evaluate:
{medications}

## Patient's current medication:
{current_medications}

## Relevant comorbidities:
{comorbidities}

Identify:
1. Drug interactions (severity, mechanism)
2. Contraindications
3. Necessary dose adjustments
4. Therapeutic alternatives if applicable""",
    "lab_interpretation": """## Lab Interpretation
Analyze the following results:

## Lab results:
{lab_results}

## Reference values:
{reference_values}

## Clinical context:
{clinical_context}

Generate:
1. Interpretation of each abnormal parameter
2. Identified diagnostic patterns
3. Suggested additional studies
4. Clinical-laboratory correlation""",
}


# =============================================================================
# Disclaimers
# =============================================================================

DISCLAIMERS = {
    "educational_en": """---

**Note**: This information is for educational and training purposes. Always correlate with patient's clinical picture and validate with primary sources and institutional protocols.""",
    "professional_en": """---

**IMPORTANT**: This information is for clinical educational support and does not replace in-person medical evaluation or professional clinical judgment.

**EMERGENCIES**: In real emergency situations, activate hospital protocols and contact emergency services immediately.

**VALIDATION**: Validate doses and regimens with local guidelines, institutional protocols, comorbidities, and patient contraindications.""",
}


# =============================================================================
# Prompt Manager Class
# =============================================================================


@dataclass
class PromptManager:
    """Manages prompt generation and formatting."""

    config: PromptConfig = field(default_factory=PromptConfig)

    # Cache for compiled templates
    _template_cache: dict[str, str] = field(default_factory=dict)

    def get_system_prompt(
        self,
        user_mode: UserMode | None = None,
        language: Language | None = None,
        **kwargs: Any,
    ) -> Message:
        """Get system prompt for given mode and language."""
        mode = user_mode or self.config.user_mode
        lang = language or self.config.language

        key = (mode.value, lang.value)
        template = SYSTEM_PROMPTS.get(key, SYSTEM_PROMPTS[("educational", "en")])

        # Format with current date and any additional kwargs
        formatted = template.format(
            current_date=datetime.now().strftime(self.config.date_format),
            **kwargs,
        )

        return Message.system(formatted)

    def get_task_prompt(
        self,
        task: str,
        **kwargs: Any,
    ) -> str:
        """Get task-specific prompt template."""
        template = TASK_PROMPTS.get(task, "")
        if not template:
            return ""

        # Replace placeholders with provided values or empty string
        def replace_placeholder(match: re.Match) -> str:
            key = match.group(1)
            return str(kwargs.get(key, f"[{key} not provided]"))

        formatted = re.sub(r"\{(\w+)\}", replace_placeholder, template)
        return formatted

    def build_user_message(
        self,
        query: str,
        context: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        """Build user message with optional context."""
        content = query

        if context:
            content = f"""## Query:
{query}

## Medical knowledge context (RAG):
{context}"""

        return Message.user(content, metadata=metadata or {})

    def build_messages(
        self,
        query: str,
        context: str | None = None,
        history: list[Message] | None = None,
        user_mode: UserMode | None = None,
        **kwargs: Any,
    ) -> list[Message]:
        """Build complete message list for LLM request."""
        messages: list[Message] = []

        # System prompt
        messages.append(self.get_system_prompt(user_mode=user_mode, **kwargs))

        # Add history if provided
        if history:
            messages.extend(history)

        # User message with context
        messages.append(self.build_user_message(query, context))

        return messages

    def add_disclaimer(
        self,
        response: str,
        user_mode: UserMode | None = None,
        language: Language | None = None,
    ) -> str:
        """Add appropriate disclaimer to response."""
        if not self.config.include_disclaimer:
            return response

        mode = user_mode or self.config.user_mode
        lang = language or self.config.language

        # Clinical triage mode must emit strict JSON only; a trailing
        # markdown disclaimer would corrupt the parseable output.
        if mode == UserMode.CLINICAL_TRIAGE:
            return response

        key = f"{mode.value}_{lang.value}"
        disclaimer = DISCLAIMERS.get(key, DISCLAIMERS["educational_en"])

        return f"{response}\n{disclaimer}"

    def format_sources(
        self,
        sources: list[dict[str, Any]],
        language: Language | None = None,
    ) -> str:
        """Format RAG sources for inclusion in response."""
        if not sources or not self.config.include_sources:
            return ""

        header = "**SOURCES:**"

        formatted = [header]
        for i, source in enumerate(sources, 1):
            title = source.get("title", "Unknown source")
            doc_type = source.get("doc_type", "document")
            formatted.append(f"{i}. {title} ({doc_type})")

        return "\n".join(formatted)

    def truncate_context(
        self,
        context: str,
        max_tokens: int | None = None,
    ) -> str:
        """Truncate context to fit token limit."""
        limit = max_tokens or self.config.max_context_tokens

        # Rough estimate: 1 token ~= 4 characters
        max_chars = limit * 4

        if len(context) <= max_chars:
            return context

        # Truncate with ellipsis
        truncated = context[: max_chars - 100]

        # Try to truncate at sentence boundary
        last_period = truncated.rfind(".")
        if last_period > max_chars * 0.8:
            truncated = truncated[: last_period + 1]

        return truncated + "\n\n[... context truncated due to token limit ...]"

    def format_medical_data(
        self,
        data: dict[str, Any],
        template: str = "diagnostic",
    ) -> str:
        """Format medical data for prompt inclusion."""
        prompt = self.get_task_prompt(template, **data)
        return prompt


# =============================================================================
# Factory Functions
# =============================================================================


def create_prompt_manager(
    language: str = "en",
    user_mode: str = "educational",
    **kwargs: Any,
) -> PromptManager:
    """Create prompt manager with specified configuration."""
    config = PromptConfig(
        language=Language(language),
        user_mode=UserMode(user_mode),
        **kwargs,
    )
    return PromptManager(config=config)


def get_prompt_manager() -> PromptManager:
    """Get default prompt manager instance."""
    return create_prompt_manager()
