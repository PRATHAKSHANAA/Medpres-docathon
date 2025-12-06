# parse_canonical.py
import re
from typing import Optional, Dict, Any

# Simple regex-based parser with reasonable coverage for expected canonical forms.
# This is robust but not exhaustive. Extend with more units, frequency patterns, and edge-cases.

UNIT_PATTERN = r"(mg|g|mcg|µg|iu|units)"
DOSE_VAL_PATTERN = r"(\d+(?:\.\d+)?)\s*(" + UNIT_PATTERN + r")"
ROUTE_PATTERN = r"\b(PO|IV|IM|SC|oral|intravenous|intramuscular|subcutaneous|p\.o\.)\b"
FREQ_WORDS = {
    "once daily": 1,
    "one time daily": 1,
    "twice daily": 2,
    "two times daily": 2,
    "three times daily": 3,
    "three times a day": 3,
    "once a day": 1,
    "bid": 2,
    "bd": 2,
    "tid": 3,
    "tds": 3,
    "q8h": "q8h",
    "every 8 hours": "q8h",
}
DURATION_PATTERN = r"for\s+(\d+)\s*(day|days|d)\b"

def extract_dose_unit(text: str):
    m = re.search(DOSE_VAL_PATTERN, text, flags=re.IGNORECASE)
    if not m:
        return None, None
    val = float(m.group(1))
    unit = m.group(2).lower()
    # normalize micro symbol
    if unit == "µg":
        unit = "mcg"
    return val, unit

def extract_route(text: str):
    m = re.search(ROUTE_PATTERN, text, flags=re.IGNORECASE)
    if not m:
        return None
    r = m.group(0)
    # normalize common forms
    if r.lower() in ["po", "p.o.", "oral"]:
        return "PO"
    if r.lower() in ["iv", "i.v.", "intravenous"]:
        return "IV"
    if r.lower() in ["im", "intramuscular"]:
        return "IM"
    if r.lower() in ["sc", "subcutaneous"]:
        return "SC"
    return r.upper()

def extract_frequency(text: str):
    # try known phrases
    for k, v in FREQ_WORDS.items():
        if re.search(re.escape(k), text, flags=re.IGNORECASE):
            return {"raw": k, "times_per_day": v}
    # fallback patterns like 'x3' or '×3' sometimes appear - but that's duration not freq
    # check patterns like "1-0-1"
    m = re.search(r"\b(\d)-(\d)-(\d)\b", text)
    if m:
        parts = [int(m.group(i)) for i in range(1,4)]
        times = sum(1 for p in parts if p>0)
        return {"raw": m.group(0), "times_per_day": times}
    return None

def extract_duration(text: str):
    m = re.search(DURATION_PATTERN, text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    # sometimes of form 'for 5d' or '5 days'
    m2 = re.search(r"\b(\d+)\s*(d|days|day)\b", text, flags=re.IGNORECASE)
    if m2:
        return int(m2.group(1))
    # look for x3 at end -> treat as duration
    m3 = re.search(r"x\s*(\d+)\b", text, flags=re.IGNORECASE)
    if m3:
        return int(m3.group(1))
    return None

def extract_drug(text: str, dose_val: Optional[float]):
    # drug usually before dose; try to remove dose + route + freq + duration from string and what's left is drug
    temp = text
    # remove dose
    temp = re.sub(DOSE_VAL_PATTERN, "", temp, flags=re.IGNORECASE)
    # remove route
    temp = re.sub(ROUTE_PATTERN, "", temp, flags=re.IGNORECASE)
    # remove freq words
    for k in FREQ_WORDS.keys():
        temp = re.sub(re.escape(k), "", temp, flags=re.IGNORECASE)
    # remove duration phrase
    temp = re.sub(DURATION_PATTERN, "", temp, flags=re.IGNORECASE)
    # remove xN patterns
    temp = re.sub(r"x\s*\d+\b", "", temp, flags=re.IGNORECASE)
    # cleanup
    temp = re.sub(r"for\b", "", temp, flags=re.IGNORECASE)
    temp = re.sub(r"\s+", " ", temp).strip(" -,:;")
    # The leftmost token(s) should be drug; remove common words like 'tablet','capsule'
    temp = re.sub(r"\b(tablet|tab|capsule|cap|po|oral)\b", "", temp, flags=re.IGNORECASE).strip()
    # if empty, fallback to original first token
    if not temp:
        parts = re.split(r"\s+", text)
        return parts[0]
    return temp

def parse_canonical(text: str) -> Dict[str, Any]:
    dose_val, dose_unit = extract_dose_unit(text)
    route = extract_route(text)
    freq = extract_frequency(text)
    duration_days = extract_duration(text)
    drug = extract_drug(text, dose_val)
    parsed = {
        "raw": text,
        "drug": drug,
        "dose_value": dose_val,
        "dose_unit": dose_unit,
        "route": route,
        "frequency": freq,
        "duration_days": duration_days
    }
    return parsed

# Quick test
if __name__ == "__main__":
    examples = [
        "Azithromycin 500 mg PO once daily for 3 days",
        "Amoxicillin 500 mg PO three times daily for 5 days",
        "Cefixime 400 mg PO twice daily for 7 days",
        "Paracetamol 500 mg PO two times daily for 5 days",
        "Azithromycin 250 mg PO once daily for 5 days",
        "Doxycycline 100 mg PO twice daily for 7 days"
    ]
    for e in examples:
        print(parse_canonical(e))