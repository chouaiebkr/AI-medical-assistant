"""
Pytest configuration for MedeX tests.
"""

import sys
from pathlib import Path

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def sample_professional_query() -> str:
    """Sample query from a medical professional."""
    return "Patient of 55 years, type 2 diabetic, presents with chest pain of 2 hours duration radiating to the left arm. History of arterial hypertension."


@pytest.fixture
def sample_educational_query() -> str:
    """Sample query from a patient/student."""
    return "My chest has been hurting for a few hours, I'm worried. Is it serious?"


@pytest.fixture
def sample_emergency_query() -> str:
    """Sample emergency query."""
    return "Severe chest pain with difficulty breathing and cold sweat"


@pytest.fixture
def sample_routine_query() -> str:
    """Sample routine (non-emergency) query."""
    return "What is diabetes and how can it be prevented?"
