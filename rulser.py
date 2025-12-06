# service_rule_engine.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import uuid
from rule_engine import load_rules, check_medication

APP = FastAPI(title="Deterministic Rule Engine", version="0.1")

# Load sample rules by default
RULES_PATH = Path(__file__).parent / "rules" / "sample_drug_rules.json"
rules = load_rules(str(RULES_PATH))

class CanonicalMedLine(BaseModel):
    prescription_line_id: str
    original_text: str
    parsed: Optional[Dict[str, Any]] = None
    rxnorm_id: Optional[str] = None
    canonical_name: Optional[str] = None
    score: Optional[float] = None

class PatientContext(BaseModel):
    patient_id: Optional[str] = None
    age: Optional[int] = None
    weight_kg: Optional[float] = None
    pregnant: Optional[bool] = False
    allergies: Optional[List[str]] = None

class CheckRequest(BaseModel):
    patient: PatientContext
    medication_lines: List[CanonicalMedLine]

class CheckResponseLine(BaseModel):
    prescription_line_id: str
    checks: List[Dict[str, Any]]

class CheckResponse(BaseModel):
    patient_id: Optional[str]
    results: List[CheckResponseLine]

@APP.post("/check", response_model=CheckResponse)
def check(req: CheckRequest):
    results = []
    for ml in req.medication_lines:
        checks = check_medication(ml.dict(), req.patient.dict(), rules)
        results.append({"prescription_line_id": ml.prescription_line_id, "checks": checks})
    return {"patient_id": req.patient.patient_id, "results": results}

@APP.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("service_rule_engine:APP", host="0.0.0.0", port=8002, reload=True)