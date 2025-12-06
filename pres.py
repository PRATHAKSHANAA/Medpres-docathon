# main.py
import uuid
import json
import re
from datetime import datetime
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
from dateutil import parser as date_parser
from pathlib import Path


# Config / simple persistence

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
STORE_FILE = DATA_DIR / "prescriptions_store.json"
if not STORE_FILE.exists():
    STORE_FILE.write_text("[]")


# Pydantic schemas

class MedicationLine(BaseModel):
    drug_text: str = Field(..., description="Raw medication line (as typed by clinician)")
    # Optional structured fields if clinician already sends some:
    drug_name: Optional[str] = None
    strength: Optional[str] = None
    unit: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    notes: Optional[str] = None

    @validator("drug_text")
    def not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("drug_text must be non-empty")
        return v.strip()

class PrescriptionIn(BaseModel):
    patient_id: str = Field(..., example="P-000123")
    age: Optional[int] = Field(None, ge=0, le=150)
    sex: Optional[str] = Field(None, regex="^(male|female|other|unknown)?$", description="male/female/other/unknown")
    weight_kg: Optional[float] = Field(None, ge=0.0)
    diagnosis: Optional[str] = None
    medications: List[MedicationLine] = Field(..., min_items=1)
    prescriber_id: Optional[str] = None
    timestamp: Optional[str] = None  # ISO datetime or free-text

    @validator("timestamp", pre=True, always=True)
    def parse_or_default_ts(cls, v):
        # If not provided, default to now in ISO format
        if not v:
            return datetime.utcnow().isoformat()
        # allow various formats
        try:
            return date_parser.parse(v).isoformat()
        except Exception as e:
            raise ValueError(f"timestamp parse error: {e}")

class PrescriptionOut(PrescriptionIn):
    prescription_id: str
    received_at: str
    raw_json: Dict[str, Any]  # original incoming payload
    normalized: Dict[str, Any]  # normalized fields (strings / normalized numeric)


# FastAPI app

app = FastAPI(title="Prescription Ingest & Preprocessor", version="0.1")

# helper functions
def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def normalize_med_line_text(line: MedicationLine) -> Dict[str, Any]:
    """
    Basic normalization for a medication line.
    This is intentionally simple: we preserve the raw text but produce a 'clean_text'
    (trimmed, single spaces). Later steps (NER/seq2seq) will do deeper parsing.
    """
    clean = {
        "raw": line.drug_text,
        "clean_text": normalize_whitespace(line.drug_text),
        "drug_name_hint": (line.drug_name.strip() if line.drug_name else None),
        "strength_hint": (line.strength.strip() if line.strength else None),
        "unit_hint": (line.unit.strip() if line.unit else None),
        "route_hint": (line.route.strip() if line.route else None),
        "frequency_hint": (line.frequency.strip() if line.frequency else None),
        "duration_hint": (line.duration.strip() if line.duration else None),
        "notes": (line.notes.strip() if line.notes else None),
    }
    # quick sanity: length
    if len(clean["clean_text"]) > 1000:
        clean["warning"] = "medication text unusually long (>1000 chars)"
    return clean

def read_store() -> List[Dict[str, Any]]:
    try:
        return json.loads(STORE_FILE.read_text())
    except Exception:
        return []

def persist_record(record: Dict[str, Any]) -> None:
    arr = read_store()
    arr.append(record)
    STORE_FILE.write_text(json.dumps(arr, indent=2, ensure_ascii=False))


# API endpoints

@app.post("/prescriptions", response_model=PrescriptionOut)
def ingest_prescription(payload: PrescriptionIn):
    # Basic business validation
    # Example: if age is missing but weight exists, allow; else it's fine
    if payload.age is None and payload.weight_kg is None:
        # not mandatory, but warn: we will allow; we choose to accept but put note
        pass

    # Normalize medication lines
    normalized_lines = []
    for m in payload.medications:
        normalized_lines.append(normalize_med_line_text(m))

    # Build canonical record
    prescription_id = str(uuid.uuid4())
    received_at = datetime.utcnow().isoformat()
    normalized_summary = {
        "patient_id": payload.patient_id,
        "age": payload.age,
        "sex": payload.sex,
        "weight_kg": payload.weight_kg,
        "diagnosis": normalize_whitespace(payload.diagnosis) if payload.diagnosis else None,
        "medication_lines": normalized_lines,
        "prescriber_id": payload.prescriber_id,
        "timestamp": payload.timestamp,
    }

    record = {
        "prescription_id": prescription_id,
        "received_at": received_at,
        "raw_json": payload.dict(),
        "normalized": normalized_summary,
    }

    # Persist to local JSON store (dev/shadow mode)
    try:
        persist_record(record)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"failed to persist: {e}")

    response = {
        **payload.dict(),
        "prescription_id": prescription_id,
        "received_at": received_at,
        "raw_json": payload.dict(),
        "normalized": normalized_summary,
    }
    return response

@app.get("/prescriptions/{prescription_id}")
def get_prescription(prescription_id: str):
    arr = read_store()
    for rec in arr:
        if rec.get("prescription_id") == prescription_id:
            return rec
    raise HTTPException(status_code=404, detail="prescription not found")

@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}