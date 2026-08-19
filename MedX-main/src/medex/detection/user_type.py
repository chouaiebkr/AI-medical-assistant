"""
User Type Detection Module.

Detects whether a query comes from a medical professional or
a patient/student based on linguistic patterns and scoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

UserType = Literal["Professional", "Educational"]


@dataclass
class DetectionResult:
    """Result of user type detection.

    Attributes:
        user_type: Detected user type
        confidence: Confidence score (0.0 to 1.0)
        professional_score: Raw score for professional patterns
        educational_score: Raw score for educational patterns
        matched_patterns: List of patterns that matched
    """

    user_type: UserType
    confidence: float
    professional_score: int
    educational_score: int
    matched_patterns: list[str]


class UserTypeDetector:
    """Detects user type from query text.

    Uses pattern matching and scoring to classify queries as coming
    from medical professionals or patients/students.

    The detection prioritizes safety: in ambiguous cases, it defaults
    to Educational mode to avoid providing overly technical responses
    to non-professionals.
    """

    # Professional medical language patterns (English)
    PROFESSIONAL_PATTERNS: list[tuple[str, int]] = [
        # High-confidence patterns (score: 3)
        (r"patient\s+of\s+\d+\s+years?", 3),  # "patient of 45 years"
        (r"patient\s+(male|female)", 3),  # "patient male/female"
        (r"differential\s+diagnosis", 3),  # "differential diagnosis"
        (r"icd\s+code", 3),  # "ICD code"
        (r"management\s+protocol", 3),  # "management protocol"
        (r"presents\s+.{5,30}evolution", 3),  # "presents ... of X evolution"
        # Medium-confidence patterns (score: 2)
        (r"clinical\s+case", 2),  # "clinical case"
        (r"treatment\s+with", 2),  # "treatment with"
        (r"dose\s+of", 2),  # "dose of"
        (r"mg\s+every", 2),  # "mg every"
        (r"management\s+of", 2),  # "management of"
        (r"physical\s+examination", 2),  # "physical examination"
        (r"vital\s+signs", 2),  # "vital signs"
        (r"history\s+taking", 2),  # "history taking"
        (r"past\s+medical\s+history", 2),  # "past medical history"
        (r"history\s+of\s+\w+", 2),  # "history of HTN"
        (r"\b(htn|dm2?|ckd|copd|mi)\b", 2),  # medical abbreviations
        (r"radiation\s+to", 2),  # "radiation to"
        (r"diaphoresis", 2),  # "diaphoresis"
        # Low-confidence patterns (score: 1)
        (r"protocol\s+of", 1),  # "protocol of"
        (r"follow-up", 1),  # "follow-up"
        (r"history", 1),  # "history"
        (r"assessment", 1),  # "assessment"
        (r"consultation", 1),  # "consultation"
        (r"referral", 1),  # "referral"
        (r"clinical\s+history", 1),  # "clinical history"
        (r"findings", 1),  # "findings"
        (r"evolution", 1),  # "evolution"
        (r"presents\b", 1),  # "presents"
    ]

    # Patient/educational language patterns (English)
    EDUCATIONAL_PATTERNS: list[tuple[str, int]] = [
        # High-confidence patterns (score: 3)
        (r"my\s+\w+\s+hurts", 3),  # "my head hurts"
        (r"i\s+have\s+pain", 3),  # "I have pain"
        (r"what\s+can\s+i\s+take", 3),  # "what can I take"
        (r"is\s+it\s+serious", 3),  # "is it serious"
        (r"should\s+i\s+worry", 3),  # "should I worry"
        # Medium-confidence patterns (score: 2)
        (r"i\s+feel", 2),  # "I feel"
        (r"i\s+have", 2),  # "I have"
        (r"i\s+feel\b", 2),  # "I feel" (duplicate variant)
        (r"happens\s+to\s+me", 2),  # "happens to me"
        (r"my\s+son", 2),  # "my son"
        (r"my\s+wife", 2),  # "my wife"
        (r"my\s+family", 2),  # "my family"
        (r"what\s+does\s+\w+\s+mean", 2),  # "what does X mean"
        # Low-confidence patterns (score: 1)
        (r"i\s+worry", 1),  # "I worry"
        (r"is\s+it\s+normal", 1),  # "is it normal"
        (r"why", 1),  # "why"
        (r"how\s+can\s+i", 1),  # "how can I"
        (r"i\s+need\s+to\s+know", 1),  # "I need to know"
    ]

    # Professional threshold - scores above this indicate professional
    PROFESSIONAL_THRESHOLD: int = 4

    def __init__(self) -> None:
        """Initialize the detector with compiled patterns."""
        self._professional_compiled = [
            (re.compile(pattern, re.IGNORECASE), score)
            for pattern, score in self.PROFESSIONAL_PATTERNS
        ]
        self._educational_compiled = [
            (re.compile(pattern, re.IGNORECASE), score)
            for pattern, score in self.EDUCATIONAL_PATTERNS
        ]

    def detect(self, query: str) -> DetectionResult:
        """Detect user type from query text.

        Args:
            query: The user's query text

        Returns:
            DetectionResult with user type and confidence
        """
        professional_score = 0
        educational_score = 0
        matched_patterns: list[str] = []

        # Score professional patterns
        for pattern, score in self._professional_compiled:
            if pattern.search(query):
                professional_score += score
                matched_patterns.append(f"PRO: {pattern.pattern}")

        # Score educational patterns
        for pattern, score in self._educational_compiled:
            if pattern.search(query):
                educational_score += score
                matched_patterns.append(f"EDU: {pattern.pattern}")

        # Determine user type
        if (
            professional_score >= self.PROFESSIONAL_THRESHOLD
            and professional_score > educational_score
        ):
            user_type: UserType = "Professional"
            # Confidence based on margin
            margin = professional_score - educational_score
            confidence = min(0.95, 0.6 + margin * 0.05)
        else:
            user_type = "Educational"
            if educational_score > 0:
                confidence = min(0.9, 0.5 + educational_score * 0.05)
            else:
                confidence = 0.5  # Default uncertainty

        return DetectionResult(
            user_type=user_type,
            confidence=confidence,
            professional_score=professional_score,
            educational_score=educational_score,
            matched_patterns=matched_patterns,
        )

    def is_professional(self, query: str) -> bool:
        """Quick check if query is from a professional.

        Args:
            query: The user's query text

        Returns:
            True if detected as professional, False otherwise
        """
        return self.detect(query).user_type == "Professional"