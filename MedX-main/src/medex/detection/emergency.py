"""
Emergency Detection Module.

Detects medical emergencies from query text using keyword matching
and pattern recognition for critical medical conditions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class EmergencyLevel(Enum):
    """Emergency severity levels."""

    NONE = "none"
    URGENT = "urgent"
    CRITICAL = "critical"


@dataclass
class EmergencyResult:
    """Result of emergency detection.

    Attributes:
        is_emergency: Whether an emergency was detected
        level: Severity level of the emergency
        matched_keywords: Keywords that triggered the detection
        category: Medical category of the emergency
    """

    is_emergency: bool
    level: EmergencyLevel
    matched_keywords: list[str]
    category: str


class EmergencyDetector:
    """Detects medical emergencies from query text.

    Uses comprehensive keyword matching for various emergency
    categories including cardiac, respiratory, neurological,
    trauma, and other critical conditions.
    """

    # Critical emergencies - immediate life threat
    CRITICAL_KEYWORDS: set[str] = {
        # Cardiac
        "chest pain",
        "crushing chest pain",
        "chest tightness",
        "heart attack",
        "cardiac arrest",
        # Respiratory
        "can't breathe",
        "cannot breathe",
        "difficulty breathing",
        "severe shortness of breath",
        "gasping for air",
        "blue lips",
        "cyanosis",
        # Neurological
        "loss of consciousness",
        "lost consciousness",
        "passed out",
        "unconscious",
        "unresponsive",
        "seizure",
        "convulsion",
        "sudden paralysis",
        "can't speak",
        "cannot speak",
        "can't move",
        "cannot move one side",
        "stroke",
        "face drooping",
        "slurred speech",
        # Trauma
        "heavy bleeding",
        "massive bleeding",
        "severe accident",
        "head trauma",
        "traumatic brain injury",
        # Other critical
        "anaphylaxis",
        "severe allergic reaction",
        "shock",
        "sepsis",
        "poisoning",
        "overdose",
        "extensive burn",
    }

    # Urgent conditions - require prompt attention
    URGENT_KEYWORDS: set[str] = {
        # Pain
        "severe pain",
        "intense pain",
        "unbearable pain",
        # Fever
        "high fever",
        "fever of 104",
        "persistent fever",
        # Gastrointestinal
        "persistent vomiting",
        "vomiting blood",
        "blood in stool",
        "severe diarrhea",
        "dehydration",
        # Cardiovascular
        "palpitations",
        "tachycardia",
        "irregular heartbeat",
        "very high blood pressure",
        # Respiratory
        "coughing blood",
        "shortness of breath",
        # Neurological
        "severe headache",
        "sudden headache",
        "thunderclap headache",
        "severe dizziness",
        "sudden blurred vision",
        # Trauma
        "fracture",
        "broken bone",
        "deep wound",
        # Obstetric
        "vaginal bleeding",
        "contractions",
        "water broke",
        # Psychiatric
        "suicidal thoughts",
        "want to die",
        "hurt myself",
        "self-harm",
        # General
        "urgent",
        "emergency",
        "call an ambulance",
    }

    # Emergency categories for classification
    CATEGORY_PATTERNS = {
        "cardiac": r"(chest pain|heart attack|cardiac arrest|palpitations|tachycardia)",
        "respiratory": r"(breath|cyanosis|blue lips|coughing blood)",
        "neurological": r"(seizure|stroke|unconscious|unresponsive|paralysis|slurred speech)",
        "trauma": r"(fracture|bleeding|wound|burn|accident)",
        "psychiatric": r"(suicidal|self-harm|want to die)",
        "obstetric": r"(contractions|water broke|vaginal bleeding)",
        "general": r"(urgent|emergency|ambulance)",
    }

    def __init__(self) -> None:
        """Initialize the detector with compiled patterns."""
        self._critical_pattern = self._build_pattern(self.CRITICAL_KEYWORDS)
        self._urgent_pattern = self._build_pattern(self.URGENT_KEYWORDS)
        self._category_patterns = {
            cat: re.compile(pattern, re.IGNORECASE)
            for cat, pattern in self.CATEGORY_PATTERNS.items()
        }

    @staticmethod
    def _build_pattern(keywords: set[str]) -> re.Pattern:
        """Build regex pattern from keyword set.

        Args:
            keywords: Set of keywords to match

        Returns:
            Compiled regex pattern
        """
        # Escape special characters and join with OR
        escaped = [re.escape(kw) for kw in keywords]
        pattern = "|".join(escaped)
        return re.compile(pattern, re.IGNORECASE)

    def detect(self, query: str) -> EmergencyResult:
        """Detect emergency from query text.

        Args:
            query: The user's query text

        Returns:
            EmergencyResult with detection details
        """
        query_lower = query.lower()
        matched_keywords: list[str] = []

        # Check for critical emergencies first
        critical_matches = self._critical_pattern.findall(query_lower)
        if critical_matches:
            matched_keywords.extend(critical_matches)
            category = self._determine_category(query_lower)
            return EmergencyResult(
                is_emergency=True,
                level=EmergencyLevel.CRITICAL,
                matched_keywords=matched_keywords,
                category=category,
            )

        # Check for urgent conditions
        urgent_matches = self._urgent_pattern.findall(query_lower)
        if urgent_matches:
            matched_keywords.extend(urgent_matches)
            category = self._determine_category(query_lower)
            return EmergencyResult(
                is_emergency=True,
                level=EmergencyLevel.URGENT,
                matched_keywords=matched_keywords,
                category=category,
            )

        # No emergency detected
        return EmergencyResult(
            is_emergency=False,
            level=EmergencyLevel.NONE,
            matched_keywords=[],
            category="none",
        )

    def _determine_category(self, query: str) -> str:
        """Determine the medical category of the emergency.

        Args:
            query: The query text (lowercase)

        Returns:
            Category name
        """
        for category, pattern in self._category_patterns.items():
            if pattern.search(query):
                return category
        return "general"

    def is_emergency(self, query: str) -> bool:
        """Quick check if query indicates an emergency.

        Args:
            query: The user's query text

        Returns:
            True if emergency detected, False otherwise
        """
        return self.detect(query).is_emergency

    def is_critical(self, query: str) -> bool:
        """Check if query indicates a critical emergency.

        Args:
            query: The user's query text

        Returns:
            True if critical emergency, False otherwise
        """
        result = self.detect(query)
        return result.is_emergency and result.level == EmergencyLevel.CRITICAL
