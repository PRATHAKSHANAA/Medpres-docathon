# rule_engine.py
import json
import re
from pathlib import Path
from typing import Dict, Any, Optional, List
from pint import UnitRegistry

UR = UnitRegistry()
Q_ = UR.Quantity

# Load rules helper
def load_rules(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Rules file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

# Utility: parse dose string like "500 mg" -> (500.0, "mg")
DOSE_RE = re.compile(r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mg|g|mcg|µg|units)?", flags=re.IGNORECASE)
def parse_dose_value(dose_str: Optional[str]):
    if not dose_str:
        return None, None
    m = DOSE_RE.search(dose_str)
    if not m:
        return None, None
    val = float(m.group("val"))
    unit = (m.group("unit") or "mg").lower()
    # normalize micro symbol
    unit = unit.replace("µg", "mcg")
    return val, unit

# Convert to mg
def to_mg(value: float, unit: str) -> Optional[float]:
    unit = unit.lower()
    try:
        q = Q_(value, unit)
        mg = q.to("mg").magnitude
        return float(mg)
    except Exception:
        # fallback map
        if unit in ["mg", "milligram"]:
            return value
        if unit in ["g", "gram"]:
            return value * 1000.0
        if unit in ["mcg", "microgram"]:
            return value / 1000.0
    return None

# Frequency parser: convert "once daily", "bd", "tds", "1-0-1" to times_per_day
def freq_to_times(freq_str: Optional[str]) -> Optional[float]:
    if not freq_str:
        return None
    s = freq_str.strip().lower()
    if s in ["od", "once daily", "once a day", "qd"]:
        return 1.0
    if s in ["bd", "bid", "twice daily", "twice a day", "2x/day"]:
        return 2.0
    if s in ["tds", "tid", "three times daily", "three times a day"]:
        return 3.0
    # pattern "1-0-1"
    m = re.match(r"(\d+)-(\d+)-(\d+)", s)
    if m:
        return sum(int(x) for x in m.groups())
    # q8h
    if "q8" in s or "every 8" in s:
        return 3.0
    return None

# Core check function for a single canonical med + patient context
def check_medication(med_line: Dict[str, Any], patient: Dict[str, Any], rules: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    med_line: {
      "original_text": "...",
      "parsed": {"drug": "Amoxicillin", "dose_value": 500, "dose_unit": "mg", "frequency": {"raw":"tds","times_per_day":3}, "duration_days": 5}
      ... optionally rxnorm_id, canonical_name, score ...
    }
    patient: {"age": 34, "weight_kg": 70.0, "pregnant": false, "allergies": ["Penicillin"]}
    rules: loaded JSON rules
    """
    out = []
    parsed = med_line.get("parsed") or {}
    drug = parsed.get("drug") or med_line.get("canonical_name") or med_line.get("original_text")
    drug_key = None
    # find best matching rule by exact name
    if not rules:
        return out
    drugs_rules = rules.get("drugs", {})
    # naive lookup: try exact canonical, then case-insensitive match
    if med_line.get("canonical_name") and med_line.get("canonical_name") in drugs_rules:
        drug_key = med_line.get("canonical_name")
    else:
        # case-insensitive search
        for k in drugs_rules.keys():
            if k.lower() == (drug or "").lower():
                drug_key = k
                break

    if not drug_key:
        # no rule for this drug; return info note
        out.append({
            "severity": "info",
            "rule_id": "NO_RULE_FOUND",
            "message": f"No deterministic rule found for drug '{drug}'.",
            "action": "review",
            "evidence": rules.get("meta", {}),
        })
        return out

    rule = drugs_rules[drug_key]

    # parse dose
    dose_val = parsed.get("dose_value")
    dose_unit = parsed.get("dose_unit")
    # if dose not provided in parsed outcome, try to infer from original_text
    if dose_val is None and med_line.get("original_text"):
        dv, du = parse_dose_value(med_line["original_text"])
        if dv:
            dose_val = dv
            if not dose_unit:
                dose_unit = du

    # convert dose to mg-per-administration or mg-per-day depending on frequency
    times_per_day = None
    freq_obj = parsed.get("frequency")
    if isinstance(freq_obj, dict):
        times_per_day = freq_obj.get("times_per_day")
    else:
        times_per_day = freq_to_times(parsed.get("frequency") or med_line.get("frequency") or "")

    mg_per_admin = None
    mg_per_day = None
    if dose_val is not None and dose_unit:
        mg = to_mg(dose_val, dose_unit)
        if mg is not None:
            mg_per_admin = mg
            if times_per_day:
                mg_per_day = mg * times_per_day

    # per-kg checks
    weight = patient.get("weight_kg")
    if weight:
        if mg_per_admin is not None:
            mg_per_kg_admin = mg_per_admin / weight
        else:
            mg_per_kg_admin = None
        if mg_per_day is not None:
            mg_per_kg_day = mg_per_day / weight
        else:
            mg_per_kg_day = None
    else:
        mg_per_kg_admin = None
        mg_per_kg_day = None

    # Check max per day
    max_per_day = rule.get("max_dose_mg_per_kg_day")
    max_abs_per_day = rule.get("max_dose_mg_absolute_day")
    if mg_per_day is not None:
        # if per-kg rule exists and weight provided
        if max_per_day and weight:
            if mg_per_kg_day > max_per_day:
                out.append({
                    "severity": "critical",
                    "rule_id": f"{drug_key}_MAX_PER_KG_DAY",
                    "message": f"Daily dose {mg_per_kg_day:.1f} mg/kg/day exceeds maximum {max_per_day} mg/kg/day for {drug_key}.",
                    "action": f"reduce_daily_dose_to <= {max_per_day} mg/kg/day",
                    "evidence": {"rule_version": rules.get("version")}
                })
        # absolute cap
        if max_abs_per_day and mg_per_day > max_abs_per_day:
            out.append({
                "severity": "critical",
                "rule_id": f"{drug_key}_MAX_ABS_DAY",
                "message": f"Absolute daily dose {mg_per_day:.1f} mg/day exceeds allowed {max_abs_per_day} mg/day for {drug_key}.",
                "action": f"reduce_daily_dose_to <= {max_abs_per_day} mg/day",
                "evidence": {"rule_version": rules.get("version")}
            })
    # Check minimum per day (under-dosing risk)
    min_per_day = rule.get("min_dose_mg_per_kg_day")
    if min_per_day and mg_per_day is not None and weight:
        if mg_per_kg_day < min_per_day:
            out.append({
                "severity": "warning",
                "rule_id": f"{drug_key}_MIN_PER_KG_DAY",
                "message": f"Daily dose {mg_per_kg_day:.1f} mg/kg/day is below recommended minimum {min_per_day} mg/kg/day for {drug_key}.",
                "action": f"consider increasing dose to >= {min_per_day} mg/kg/day",
                "evidence": {"rule_version": rules.get("version")}
            })

    # Duration checks
    dur = parsed.get("duration_days") or med_line.get("duration_days")
    rec_dur = rule.get("recommended_duration_days")
    if rec_dur and dur:
        if dur < rec_dur.get("min"):
            out.append({
                "severity": "warning",
                "rule_id": f"{drug_key}_DURATION_SHORT",
                "message": f"Duration {dur} days is shorter than recommended minimum {rec_dur.get('min')} days for {drug_key}.",
                "action": f"consider increasing to at least {rec_dur.get('min')} days",
                "evidence": {"rule_version": rules.get("version")}
            })
        if dur > rec_dur.get("max"):
            out.append({
                "severity": "warning",
                "rule_id": f"{drug_key}_DURATION_LONG",
                "message": f"Duration {dur} days exceeds recommended maximum {rec_dur.get('max')} days for {drug_key}.",
                "action": f"consider reducing to <= {rec_dur.get('max')} days",
                "evidence": {"rule_version": rules.get("version")}
            })

    # Age/pediatric contraindications
    age = patient.get("age")
    age_contra = rule.get("age_contraindications")
    if age_contra and age is not None:
        max_age_months = age_contra.get("max_age_months")
        if max_age_months:
            if age * 12 <= max_age_months:
                out.append({
                    "severity": "critical",
                    "rule_id": f"{drug_key}_PEDI_AGE_CONTRA",
                    "message": f"{drug_key} is contraindicated in children <= {max_age_months} months.",
                    "action": "do not prescribe; select alternative",
                    "evidence": {"rule_version": rules.get("version")}
                })

    # Pregnancy check (placeholder): if patient pregnant and drug pregnancy_risk in high-risk list -> warning/critical
    pregnant = patient.get("pregnant")
    preg_risk = rule.get("pregnancy_risk")
    if pregnant and preg_risk and preg_risk in ["D", "X", "C"]:
        out.append({
            "severity": "warning",
            "rule_id": f"{drug_key}_PREGNANCY_RISK",
            "message": f"{drug_key} has pregnancy risk category {preg_risk}; caution in pregnancy.",
            "action": "review alternative therapies or consult OB/GYN",
            "evidence": {"rule_version": rules.get("version")}
        })

    # Allergy check (simple placeholder: if allergy string matches drug or class)
    allergies = patient.get("allergies", []) or []
    for a in allergies:
        if a and drug_key and a.lower() in drug_key.lower():
            out.append({
                "severity": "critical",
                "rule_id": f"{drug_key}_ALLERGY",
                "message": f"Patient allergy '{a}' matches drug '{drug_key}'. Contraindicated.",
                "action": "do not prescribe; choose alternative",
                "evidence": {"rule_version": rules.get("version")}
            })
    if not out:
        out.append({
            "severity": "info",
            "rule_id": f"{drug_key}_OK",
            "message": f"No deterministic rule violation detected for {drug_key}.",
            "action": "ok",
            "evidence": {"rule_version": rules.get("version")}
        })

    return out