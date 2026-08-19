# =============================================================================
# MedeX - Medical Tools: Drug Interactions
# =============================================================================
"""
Drug interaction checking tools for MedeX V2.

This module provides:
- Drug-drug interaction checking
- Severity classification
- Clinical recommendations
- Mechanism explanations

Data Sources:
- DrugBank interactions database
- Clinical pharmacology references
- FDA drug interaction warnings
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import ParameterType, ToolCategory
from ..registry import ToolParameter, tool

logger = logging.getLogger(__name__)


# =============================================================================
# Drug Interaction Database (Simplified)
# =============================================================================

# In production, this would be loaded from a proper database
# This is a simplified demonstration dataset
DRUG_INTERACTIONS: dict[frozenset[str], dict[str, Any]] = {
    frozenset({"warfarin", "aspirin"}): {
        "severity": "high",
        "effect": "Significant increase in bleeding risk",
        "mechanism": "Both drugs affect hemostasis: warfarin inhibits "
        "coagulation factors, aspirin inhibits platelet aggregation",
        "recommendation": "Avoid the combination if possible. If necessary, "
        "monitor INR frequently and watch for signs of bleeding",
        "evidence": "Level A - Multiple clinical studies",
    },
    frozenset({"metformin", "iodinated_contrast"}): {
        "severity": "high",
        "effect": "Risk of lactic acidosis",
        "mechanism": "Iodinated contrast can cause nephropathy, reducing "
        "metformin clearance and causing lactate accumulation",
        "recommendation": "Discontinue metformin 48h before the procedure and "
        "restart 48h after, once renal function is normal",
        "evidence": "Level B - Expert consensus",
    },
    frozenset({"ibuprofen", "lithium"}): {
        "severity": "high",
        "effect": "Increased serum lithium levels (toxicity)",
        "mechanism": "NSAIDs reduce renal lithium excretion by inhibiting "
        "renal prostaglandins",
        "recommendation": "Avoid NSAIDs. If necessary, monitor lithium "
        "levels and reduce dose by 25-50%",
        "evidence": "Level A - Pharmacokinetic studies",
    },
    frozenset({"enalapril", "potassium"}): {
        "severity": "moderate",
        "effect": "Risk of hyperkalemia",
        "mechanism": "ACE inhibitors reduce aldosterone secretion, decreasing "
        "potassium excretion",
        "recommendation": "Monitor serum potassium. Avoid K+ supplements "
        "unless documented hypokalemia is present",
        "evidence": "Level A - Well documented",
    },
    frozenset({"metformin", "alcohol"}): {
        "severity": "moderate",
        "effect": "Increased risk of lactic acidosis and hypoglycemia",
        "mechanism": "Alcohol inhibits hepatic gluconeogenesis and potentiates "
        "the hypoglycemic effect",
        "recommendation": "Limit alcohol consumption. Avoid prolonged fasting "
        "combined with alcohol use",
        "evidence": "Level B - Observational studies",
    },
    frozenset({"omeprazole", "clopidogrel"}): {
        "severity": "moderate",
        "effect": "Reduced antiplatelet efficacy of clopidogrel",
        "mechanism": "Omeprazole inhibits CYP2C19, the enzyme that activates clopidogrel",
        "recommendation": "Prefer pantoprazole or consider alternatives. "
        "Separate administration by 12 hours if possible",
        "evidence": "Level B - Conflicting data",
    },
    frozenset({"simvastatin", "amiodarone"}): {
        "severity": "high",
        "effect": "Increased risk of rhabdomyolysis",
        "mechanism": "Amiodarone inhibits CYP3A4, increasing simvastatin levels",
        "recommendation": "Limit simvastatin to a maximum of 20mg/day with amiodarone. "
        "Consider pravastatin or rosuvastatin as alternatives",
        "evidence": "Level A - FDA warning",
    },
    frozenset({"fluoxetine", "tramadol"}): {
        "severity": "high",
        "effect": "Risk of serotonin syndrome and seizures",
        "mechanism": "Both drugs increase central serotonin. Fluoxetine "
        "also inhibits tramadol metabolism via CYP2D6",
        "recommendation": "Avoid the combination. If necessary, use low doses "
        "and watch for signs of serotonin syndrome",
        "evidence": "Level A - Reported cases",
    },
    frozenset({"ciprofloxacin", "theophylline"}): {
        "severity": "moderate",
        "effect": "Increased theophylline levels (toxicity)",
        "mechanism": "Ciprofloxacin inhibits CYP1A2, the main metabolic "
        "pathway for theophylline",
        "recommendation": "Reduce theophylline dose by 30-50%. Monitor "
        "serum levels and signs of toxicity",
        "evidence": "Level A - Well documented",
    },
    frozenset({"metronidazole", "alcohol"}): {
        "severity": "moderate",
        "effect": "Disulfiram-like reaction",
        "mechanism": "Metronidazole inhibits aldehyde dehydrogenase, causing "
        "acetaldehyde accumulation",
        "recommendation": "Avoid alcohol during treatment and for up to 48h "
        "after finishing metronidazole",
        "evidence": "Level A - Known mechanism",
    },
}

# Drug name normalization (brand/alternate names -> canonical generic name)
DRUG_ALIASES: dict[str, str] = {
    "acetylsalicylic acid": "aspirin",
    "asa": "aspirin",
    "coumadin": "warfarin",
    "sintrom": "warfarin",
    "acenocoumarol": "warfarin",
    "glucophage": "metformin",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "renitec": "enalapril",
    "prilosec": "omeprazole",
    "losec": "omeprazole",
    "plavix": "clopidogrel",
    "zocor": "simvastatin",
    "cordarone": "amiodarone",
    "prozac": "fluoxetine",
    "tramal": "tramadol",
    "cipro": "ciprofloxacin",
    "flagyl": "metronidazole",
    "kcl": "potassium",
}


def normalize_drug_name(drug: str) -> str:
    """Normalize drug name to standard form."""
    normalized = drug.lower().strip()
    return DRUG_ALIASES.get(normalized, normalized)


# =============================================================================
# Drug Interaction Tool
# =============================================================================


@tool(
    name="check_drug_interactions",
    description="Checks drug interactions between two or more medications. "
    "Provides severity, mechanism, and clinical recommendations.",
    category=ToolCategory.DRUG,
    parameters=[
        ToolParameter(
            name="drugs",
            type=ParameterType.ARRAY,
            description="List of medication names to check (minimum 2)",
            items={"type": "string"},
            min_length=2,
        ),
    ],
    tags=["pharmacology", "interactions", "safety"],
    cache_ttl=3600,  # 1 hour cache
)
async def check_drug_interactions(drugs: list[str]) -> dict[str, Any]:
    """
    Check for drug-drug interactions.

    Args:
        drugs: List of drug names to check

    Returns:
        Dict with interactions found and recommendations
    """
    if len(drugs) < 2:
        return {
            "error": "At least 2 medications are required to check interactions",
            "interactions": [],
        }

    # Normalize drug names
    normalized = [normalize_drug_name(d) for d in drugs]
    unique_drugs = list(set(normalized))

    interactions = []
    checked_pairs = set()

    # Check all pairs
    for i, drug1 in enumerate(unique_drugs):
        for drug2 in unique_drugs[i + 1 :]:
            pair = frozenset({drug1, drug2})
            if pair in checked_pairs:
                continue
            checked_pairs.add(pair)

            interaction = DRUG_INTERACTIONS.get(pair)
            if interaction:
                interactions.append(
                    {
                        "drugs": sorted([drug1, drug2]),
                        **interaction,
                    }
                )

    # Sort by severity
    severity_order = {"high": 0, "moderate": 1, "low": 2}
    interactions.sort(key=lambda x: severity_order.get(x["severity"], 3))

    return {
        "drugs_checked": unique_drugs,
        "total_pairs_checked": len(checked_pairs),
        "interactions_found": len(interactions),
        "interactions": interactions,
        "has_severe_interactions": any(i["severity"] == "high" for i in interactions),
        "summary": _generate_interaction_summary(interactions),
    }


def _generate_interaction_summary(interactions: list[dict]) -> str:
    """Generate human-readable summary of interactions."""
    if not interactions:
        return "No known interactions found between the indicated medications."

    severe = [i for i in interactions if i["severity"] == "high"]
    moderate = [i for i in interactions if i["severity"] == "moderate"]

    parts = []
    if severe:
        parts.append(f"{len(severe)} HIGH severity interaction(s)")
    if moderate:
        parts.append(f"{len(moderate)} MODERATE severity interaction(s)")

    return ". ".join(parts) + ". Review the specific recommendations."


# =============================================================================
# Drug Info Tool
# =============================================================================


@tool(
    name="get_drug_info",
    description="Gets basic information about a medication including "
    "therapeutic class, mechanism of action, and precautions.",
    category=ToolCategory.DRUG,
    parameters=[
        ToolParameter(
            name="drug_name",
            type=ParameterType.STRING,
            description="Name of the medication to look up",
            min_length=2,
            max_length=100,
        ),
    ],
    tags=["pharmacology", "information", "reference"],
    cache_ttl=86400,  # 24 hour cache
)
async def get_drug_info(drug_name: str) -> dict[str, Any]:
    """
    Get basic information about a drug.

    Args:
        drug_name: Name of the drug

    Returns:
        Dict with drug information
    """
    normalized = normalize_drug_name(drug_name)

    # Simplified drug database
    drug_db: dict[str, dict[str, Any]] = {
        "metformin": {
            "name": "Metformin",
            "class": "Biguanide - Oral antidiabetic",
            "mechanism": "Reduces hepatic glucose production and increases "
            "peripheral insulin sensitivity",
            "indications": [
                "Type 2 diabetes mellitus",
                "Polycystic ovary syndrome",
            ],
            "contraindications": [
                "Renal impairment (eGFR <30)",
                "Metabolic acidosis",
                "Severe hepatic impairment",
                "Alcoholism",
            ],
            "common_doses": "500-2550 mg/day divided into 2-3 doses",
            "side_effects": ["Nausea", "Diarrhea", "Abdominal pain", "Metallic taste"],
            "monitoring": ["Annual renal function", "Periodic vitamin B12"],
        },
        "enalapril": {
            "name": "Enalapril",
            "class": "ACE inhibitor - Angiotensin-converting enzyme inhibitor",
            "mechanism": "Inhibits conversion of angiotensin I to II, reducing "
            "vasoconstriction and sodium retention",
            "indications": [
                "Arterial hypertension",
                "Heart failure",
                "Diabetic nephropathy",
            ],
            "contraindications": [
                "Pregnancy",
                "Bilateral renal artery stenosis",
                "Prior ACE inhibitor-related angioedema",
            ],
            "common_doses": "5-40 mg/day in 1-2 doses",
            "side_effects": ["Dry cough", "Hypotension", "Hyperkalemia", "Dizziness"],
            "monitoring": ["Serum potassium", "Creatinine", "Blood pressure"],
        },
        "omeprazole": {
            "name": "Omeprazole",
            "class": "PPI - Proton pump inhibitor",
            "mechanism": "Irreversibly inhibits H+/K+-ATPase in parietal cells, "
            "reducing gastric acid secretion",
            "indications": [
                "GERD",
                "Peptic ulcer",
                "NSAID gastroprotection",
                "Zollinger-Ellison syndrome",
            ],
            "contraindications": ["Hypersensitivity to PPIs"],
            "common_doses": "20-40 mg/day before breakfast",
            "side_effects": ["Headache", "Diarrhea", "Abdominal pain", "Nausea"],
            "monitoring": [
                "Magnesium (prolonged use)",
                "Vitamin B12 (prolonged use)",
            ],
        },
    }

    info = drug_db.get(normalized)
    if info:
        return {
            "found": True,
            **info,
            "source": "MedeX database",
            "disclaimer": "Reference information. Consult the official product label.",
        }

    return {
        "found": False,
        "drug_name": drug_name,
        "message": f"No information found for '{drug_name}' in the database.",
        "suggestion": "Verify the medication name or consult official sources.",
    }
