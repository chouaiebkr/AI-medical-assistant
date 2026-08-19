# =============================================================================
# MedeX - Medical Tools: Dosage Calculator
# =============================================================================
"""
Dosage calculation tools for MedeX V2.

This module provides:
- Pediatric dosage calculations (weight-based)
- Renal dosage adjustments
- Body surface area calculations
- Unit conversions

Safety:
- All calculations are for reference only
- Always validate with clinical pharmacist
- Consider patient-specific factors
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ..models import ParameterType, ToolCategory
from ..registry import ToolParameter, tool

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

# Pediatric dosing reference (mg/kg/day unless specified)
PEDIATRIC_DOSES: dict[str, dict[str, Any]] = {
    "amoxicillin": {
        "standard": {"dose": 25, "max_daily": 3000, "frequency": "q8h"},
        "high_dose": {"dose": 80, "max_daily": 3000, "frequency": "q8h"},
        "indication": "Respiratory infections, acute otitis media",
        "notes": "High dose for AOM or suspected resistance",
    },
    "ibuprofen": {
        "standard": {"dose": 10, "max_daily": 40, "frequency": "q6-8h"},
        "indication": "Fever, pain, inflammation",
        "notes": "Do not use under 6 months. Maximum 40 mg/kg/day",
        "max_single_dose": 400,
    },
    "acetaminophen": {
        "standard": {"dose": 15, "max_daily": 75, "frequency": "q6h"},
        "indication": "Fever, mild-moderate pain",
        "notes": "Maximum 75 mg/kg/day or 4g/day",
        "max_single_dose": 1000,
    },
    "azithromycin": {
        "standard": {"dose": 10, "max_daily": 500, "frequency": "q24h"},
        "indication": "Atypical respiratory infections",
        "notes": "Day 1: 10mg/kg, days 2-5: 5mg/kg",
        "duration": "5 days",
    },
    "amoxicillin_clavulanate": {
        "standard": {"dose": 40, "max_daily": 3000, "frequency": "q8h"},
        "high_dose": {"dose": 80, "max_daily": 3000, "frequency": "q8h"},
        "indication": "Infections with suspected beta-lactamase production",
        "notes": "Dose based on the amoxicillin component",
    },
    "cephalexin": {
        "standard": {"dose": 25, "max_daily": 4000, "frequency": "q6h"},
        "indication": "Skin and soft tissue infections",
        "notes": "May increase to 50-100 mg/kg/day in severe infections",
    },
    "prednisolone": {
        "standard": {"dose": 1, "max_daily": 60, "frequency": "q24h"},
        "high_dose": {"dose": 2, "max_daily": 60, "frequency": "q24h"},
        "indication": "Acute asthma, croup, allergic reactions",
        "notes": "Short 3-5 day courses do not require a taper",
    },
    "nebulized_albuterol": {
        "standard": {"dose": 0.15, "max_daily": 5, "frequency": "q20min x3"},
        "indication": "Acute asthma exacerbation",
        "notes": "Dose in mg/kg. Nebulize with 3ml normal saline. Maximum 5mg/dose",
        "unit": "mg/dose",
    },
}

# Renal adjustment factors
RENAL_ADJUSTMENTS: dict[str, dict[str, Any]] = {
    "metformin": {
        "normal": {"gfr_min": 60, "adjustment": "Full dose"},
        "mild": {
            "gfr_min": 45,
            "gfr_max": 60,
            "adjustment": "Reduce to 50%, monitor",
        },
        "moderate": {"gfr_min": 30, "gfr_max": 45, "adjustment": "Contraindicated"},
        "severe": {"gfr_min": 0, "gfr_max": 30, "adjustment": "Contraindicated"},
    },
    "gabapentin": {
        "normal": {"gfr_min": 60, "adjustment": "300-1200 mg q8h"},
        "mild": {"gfr_min": 30, "gfr_max": 60, "adjustment": "200-700 mg q12h"},
        "moderate": {"gfr_min": 15, "gfr_max": 30, "adjustment": "200-700 mg q24h"},
        "severe": {"gfr_min": 0, "gfr_max": 15, "adjustment": "100-300 mg q24h"},
    },
    "ciprofloxacin": {
        "normal": {"gfr_min": 30, "adjustment": "Full dose"},
        "moderate": {"gfr_min": 0, "gfr_max": 30, "adjustment": "Reduce by 50%"},
    },
    "vancomycin": {
        "normal": {"gfr_min": 90, "adjustment": "15-20 mg/kg q8-12h"},
        "mild": {"gfr_min": 50, "gfr_max": 90, "adjustment": "15-20 mg/kg q12-24h"},
        "moderate": {
            "gfr_min": 20,
            "gfr_max": 50,
            "adjustment": "15-20 mg/kg q24-48h",
        },
        "severe": {
            "gfr_min": 0,
            "gfr_max": 20,
            "adjustment": "Loading dose, then per levels",
        },
        "notes": "Adjust based on trough levels (15-20 mcg/mL)",
    },
    "enoxaparin": {
        "normal": {"gfr_min": 30, "adjustment": "Full dose"},
        "severe": {"gfr_min": 0, "gfr_max": 30, "adjustment": "Reduce 50% or use UFH"},
        "notes": "Monitor anti-Xa in chronic kidney disease",
    },
}


# =============================================================================
# Pediatric Dosage Calculator
# =============================================================================


@tool(
    name="calculate_pediatric_dose",
    description="Calculates a medication's pediatric dose based on patient "
    "weight. Provides dose per administration and dosing frequency.",
    category=ToolCategory.DOSAGE,
    parameters=[
        ToolParameter(
            name="drug_name",
            type=ParameterType.STRING,
            description="Medication name",
            min_length=2,
        ),
        ToolParameter(
            name="weight_kg",
            type=ParameterType.NUMBER,
            description="Patient weight in kilograms",
            minimum=0.5,
            maximum=150,
        ),
        ToolParameter(
            name="dose_type",
            type=ParameterType.STRING,
            description="Dosing type",
            required=False,
            enum=["standard", "high_dose"],
            default="standard",
        ),
    ],
    tags=["pediatrics", "dosing", "calculation"],
)
async def calculate_pediatric_dose(
    drug_name: str,
    weight_kg: float,
    dose_type: str = "standard",
) -> dict[str, Any]:
    """
    Calculate pediatric medication dose.

    Args:
        drug_name: Name of the medication
        weight_kg: Patient weight in kg
        dose_type: Dosing type (standard or high_dose)

    Returns:
        Dict with calculated doses and recommendations
    """
    # Normalize drug name
    drug_key = drug_name.lower().strip().replace(" ", "_")
    drug_key = drug_key.replace("-", "_").replace("/", "_")

    drug_info = PEDIATRIC_DOSES.get(drug_key)
    if not drug_info:
        return {
            "found": False,
            "drug_name": drug_name,
            "message": f"No dosing information found for '{drug_name}'",
            "available_drugs": list(PEDIATRIC_DOSES.keys()),
        }

    # Get dose parameters
    dose_params = drug_info.get(dose_type, drug_info.get("standard"))
    if not dose_params:
        return {
            "found": False,
            "drug_name": drug_name,
            "message": f"Dose type '{dose_type}' not available for {drug_name}",
        }

    dose_per_kg = dose_params["dose"]
    max_daily = dose_params.get("max_daily", float("inf"))
    frequency = dose_params.get("frequency", "q8h")

    # Calculate doses
    daily_dose = dose_per_kg * weight_kg
    daily_dose = min(daily_dose, max_daily)

    # Determine doses per day from frequency
    doses_per_day = _parse_frequency(frequency)
    single_dose = daily_dose / doses_per_day

    # Apply max single dose if specified
    max_single = dose_params.get("max_single_dose")
    if max_single and single_dose > max_single:
        single_dose = max_single
        daily_dose = single_dose * doses_per_day

    return {
        "found": True,
        "drug_name": drug_name,
        "dose_type": dose_type,
        "patient_weight_kg": weight_kg,
        "calculation": {
            "dose_per_kg": dose_per_kg,
            "calculated_daily_dose_mg": round(daily_dose, 1),
            "single_dose_mg": round(single_dose, 1),
            "frequency": frequency,
            "doses_per_day": doses_per_day,
        },
        "indication": drug_info.get("indication"),
        "notes": drug_info.get("notes"),
        "duration": drug_info.get("duration"),
        "max_limits": {
            "max_daily_mg": max_daily,
            "max_single_dose_mg": max_single,
        },
        "disclaimer": "Reference dose. Verify with official sources "
        "and adjust based on the patient's clinical condition.",
    }


def _parse_frequency(frequency: str) -> int:
    """Parse frequency string to doses per day."""
    freq_map = {
        "q4h": 6,
        "q6h": 4,
        "q8h": 3,
        "q12h": 2,
        "q24h": 1,
        "q6-8h": 3,  # Conservative estimate
        "q20min x3": 3,  # Special case for acute nebulization
    }
    return freq_map.get(frequency, 3)


# =============================================================================
# Renal Dose Adjustment
# =============================================================================


@tool(
    name="adjust_dose_renal",
    description="Provides medication dose adjustment based on renal function "
    "(GFR). Includes specific recommendations for renal impairment.",
    category=ToolCategory.DOSAGE,
    parameters=[
        ToolParameter(
            name="drug_name",
            type=ParameterType.STRING,
            description="Medication name",
            min_length=2,
        ),
        ToolParameter(
            name="gfr",
            type=ParameterType.NUMBER,
            description="Glomerular filtration rate (GFR) in mL/min/1.73m2",
            minimum=0,
            maximum=200,
        ),
    ],
    tags=["nephrology", "adjustment", "renal impairment"],
)
async def adjust_dose_renal(
    drug_name: str,
    gfr: float,
) -> dict[str, Any]:
    """
    Get renal dose adjustment recommendations.

    Args:
        drug_name: Name of the medication
        gfr: Glomerular filtration rate in mL/min/1.73m2

    Returns:
        Dict with adjustment recommendations
    """
    drug_key = drug_name.lower().strip()

    adjustments = RENAL_ADJUSTMENTS.get(drug_key)
    if not adjustments:
        return {
            "found": False,
            "drug_name": drug_name,
            "gfr": gfr,
            "message": f"No renal adjustment information found for '{drug_name}'",
            "available_drugs": list(RENAL_ADJUSTMENTS.keys()),
            "recommendation": "Consult pharmacology literature or a clinical pharmacist",
        }

    # Find applicable adjustment level
    applicable_adjustment = None
    renal_stage = "unknown"

    for stage, params in adjustments.items():
        if stage in ("notes",):
            continue

        gfr_min = params.get("gfr_min", 0)
        gfr_max = params.get("gfr_max", float("inf"))

        if gfr_min <= gfr < gfr_max or (gfr_max == float("inf") and gfr >= gfr_min):
            applicable_adjustment = params["adjustment"]
            renal_stage = stage
            break

    return {
        "found": True,
        "drug_name": drug_name,
        "gfr": gfr,
        "gfr_category": _categorize_gfr(gfr),
        "renal_stage": renal_stage,
        "adjustment": applicable_adjustment or "No specific adjustment found",
        "notes": adjustments.get("notes"),
        "disclaimer": "Reference adjustments. Individualize based on clinical "
        "response and serum levels when available.",
    }


def _categorize_gfr(gfr: float) -> str:
    """Categorize GFR according to KDIGO stages."""
    if gfr >= 90:
        return "G1 - Normal or high (>=90)"
    elif gfr >= 60:
        return "G2 - Mildly decreased (60-89)"
    elif gfr >= 45:
        return "G3a - Mildly to moderately decreased (45-59)"
    elif gfr >= 30:
        return "G3b - Moderately to severely decreased (30-44)"
    elif gfr >= 15:
        return "G4 - Severely decreased (15-29)"
    else:
        return "G5 - Kidney failure (<15)"


# =============================================================================
# Body Surface Area Calculator
# =============================================================================


@tool(
    name="calculate_bsa",
    description="Calculates body surface area (BSA) using the Mosteller and "
    "DuBois formulas. Useful for chemotherapy dosing.",
    category=ToolCategory.DOSAGE,
    parameters=[
        ToolParameter(
            name="weight_kg",
            type=ParameterType.NUMBER,
            description="Weight in kilograms",
            minimum=0.5,
            maximum=300,
        ),
        ToolParameter(
            name="height_cm",
            type=ParameterType.NUMBER,
            description="Height in centimeters",
            minimum=30,
            maximum=250,
        ),
    ],
    tags=["oncology", "body surface area", "chemotherapy"],
)
async def calculate_bsa(
    weight_kg: float,
    height_cm: float,
) -> dict[str, Any]:
    """
    Calculate body surface area using multiple formulas.

    Args:
        weight_kg: Weight in kilograms
        height_cm: Height in centimeters

    Returns:
        Dict with BSA calculations
    """
    # Mosteller formula: sqrt((height_cm * weight_kg) / 3600)
    bsa_mosteller = math.sqrt((height_cm * weight_kg) / 3600)

    # DuBois formula: 0.007184 * height^0.725 * weight^0.425
    bsa_dubois = 0.007184 * (height_cm**0.725) * (weight_kg**0.425)

    # Haycock formula (preferred for pediatrics)
    bsa_haycock = 0.024265 * (height_cm**0.3964) * (weight_kg**0.5378)

    # Calculate BMI for reference
    height_m = height_cm / 100
    bmi = weight_kg / (height_m**2)

    return {
        "input": {
            "weight_kg": weight_kg,
            "height_cm": height_cm,
        },
        "bsa_m2": {
            "mosteller": round(bsa_mosteller, 3),
            "dubois": round(bsa_dubois, 3),
            "haycock": round(bsa_haycock, 3),
            "recommended": round(bsa_mosteller, 3),  # Most commonly used
        },
        "bmi": round(bmi, 1),
        "bmi_category": _categorize_bmi(bmi),
        "notes": {
            "mosteller": "Most widely used formula in oncology",
            "dubois": "Classic formula for adults",
            "haycock": "Preferred in pediatrics",
        },
        "disclaimer": "Use BSA to calculate chemotherapy doses "
        "and other medications requiring body-surface-based dosing.",
    }


def _categorize_bmi(bmi: float) -> str:
    """Categorize BMI according to WHO classification."""
    if bmi < 18.5:
        return "Underweight (<18.5)"
    elif bmi < 25:
        return "Normal (18.5-24.9)"
    elif bmi < 30:
        return "Overweight (25-29.9)"
    elif bmi < 35:
        return "Obesity class I (30-34.9)"
    elif bmi < 40:
        return "Obesity class II (35-39.9)"
    else:
        return "Obesity class III (>=40)"


# =============================================================================
# Creatinine Clearance Calculator
# =============================================================================


@tool(
    name="calculate_creatinine_clearance",
    description="Calculates creatinine clearance using the Cockcroft-Gault "
    "formula. Essential for dose adjustment in renal impairment.",
    category=ToolCategory.DOSAGE,
    parameters=[
        ToolParameter(
            name="age_years",
            type=ParameterType.INTEGER,
            description="Age in years",
            minimum=18,
            maximum=120,
        ),
        ToolParameter(
            name="weight_kg",
            type=ParameterType.NUMBER,
            description="Weight in kilograms",
            minimum=30,
            maximum=200,
        ),
        ToolParameter(
            name="creatinine_mg_dl",
            type=ParameterType.NUMBER,
            description="Serum creatinine in mg/dL",
            minimum=0.1,
            maximum=20,
        ),
        ToolParameter(
            name="is_female",
            type=ParameterType.BOOLEAN,
            description="True if the patient is female",
        ),
    ],
    tags=["nephrology", "renal function", "clearance"],
)
async def calculate_creatinine_clearance(
    age_years: int,
    weight_kg: float,
    creatinine_mg_dl: float,
    is_female: bool,
) -> dict[str, Any]:
    """
    Calculate creatinine clearance using Cockcroft-Gault formula.

    Args:
        age_years: Patient age in years
        weight_kg: Weight in kilograms
        creatinine_mg_dl: Serum creatinine in mg/dL
        is_female: True if patient is female

    Returns:
        Dict with calculated clearance and interpretation
    """
    # Cockcroft-Gault formula
    # CrCl = ((140 - age) * weight) / (72 * SCr)
    # Multiply by 0.85 for females

    crcl = ((140 - age_years) * weight_kg) / (72 * creatinine_mg_dl)
    if is_female:
        crcl *= 0.85

    # Estimate GFR stage
    gfr_category = _categorize_gfr(crcl)

    return {
        "input": {
            "age_years": age_years,
            "weight_kg": weight_kg,
            "creatinine_mg_dl": creatinine_mg_dl,
            "sex": "Female" if is_female else "Male",
        },
        "creatinine_clearance_ml_min": round(crcl, 1),
        "gfr_category": gfr_category,
        "formula_used": "Cockcroft-Gault",
        "interpretation": _interpret_crcl(crcl),
        "notes": [
            "Cockcroft-Gault uses actual body weight (not ideal)",
            "In morbid obesity, consider using adjusted body weight",
            "In cachexia, the formula may overestimate GFR",
            "For dose adjustment, prefer this formula over MDRD/CKD-EPI",
        ],
        "disclaimer": "This is an estimate. In critical situations "
        "or complex patients, consider direct GFR measurement.",
    }


def _interpret_crcl(crcl: float) -> str:
    """Interpret creatinine clearance value."""
    if crcl >= 90:
        return "Normal renal function. No dose adjustment needed for most drugs."
    elif crcl >= 60:
        return "Mild decrease. Some drugs may require minor adjustment."
    elif crcl >= 30:
        return "Moderate decrease. Multiple drugs require dose adjustment."
    elif crcl >= 15:
        return (
            "Severe decrease. Most drugs require significant adjustment."
        )
    else:
        return "Kidney failure. Consider alternatives or dialysis for drug clearance."
