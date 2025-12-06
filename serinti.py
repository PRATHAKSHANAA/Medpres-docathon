# service_interaction_checker.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from pathlib import Path
import json
from itertools import combinations

DB_DIR = Path(__file__).parent / "db"
INDEX_PATH = DB_DIR / "interactions_index.json"
INTERACTIONS_PATH = DB_DIR / "interactions.json"

app = FastAPI(title="Interaction Checker", version="0.1")

# Load DB (simple JSON index)
if INDEX_PATH.exists():
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        INTERACTIONS_INDEX = json.load(f)
else:
    INTERACTIONS_INDEX = {}

if INTERACTIONS_PATH.exists():
    with open(INTERACTIONS_PATH, "r", encoding="utf-8") as f:
        INTERACTIONS_LIST = json.load(f)
else:
    INTERACTIONS_LIST = []

# Simplistic name-to-id mapping (optional)
# In prod, replace with robust mapping (RxNorm lookup); here we allow canonical_name lookup into index if rxnorm missing
NAME_TO_RX = {}  # e.g., {"amoxicillin": "12345", ...} - optional

class MedItem(BaseModel):
    rxnorm_id: Optional[str] = None
    canonical_name: Optional[str] = None

class CheckRequest(BaseModel):
    meds: List[MedItem]

class InteractionItem(BaseModel):
    rxnorm_a: str
    rxnorm_b: str
    severity: str
    description: str
    evidence_url: Optional[str] = None

class CheckResponse(BaseModel):
    interactions: List[InteractionItem]
    notes: Optional[List[str]] = None

def canonicalize_rx(item: MedItem):
    # prefer rxnorm_id; else try canonical name lookup
    if item.rxnorm_id:
        return item.rxnorm_id.strip()
    if item.canonical_name:
        key = item.canonical_name.strip().lower()
        return NAME_TO_RX.get(key)
    return None

@app.post("/interactions/check", response_model=CheckResponse)
def check_interactions(req: CheckRequest):
    meds = req.meds
    if not meds or len(meds) < 2:
        return {"interactions": [], "notes": ["Need at least two meds to check interactions."]}

    # canonicalize meds -> list of rx ids (keep mapping back to names)
    meds_rx = []
    name_map = {}
    for m in meds:
        rx = canonicalize_rx(m)
        if not rx and m.canonical_name:
            # fallback: try to find any index entries whose canonical_name contains the provided name
            nm = m.canonical_name.strip().lower()
            # linear search through interactions list (cheap for demo)
            found = None
            for e in INTERACTIONS_LIST:
                if nm in (e.get("canonical_name","") or "").lower():
                    found = e.get("rxnorm_a")
                    break
            rx = found
        if rx:
            meds_rx.append(rx)
            name_map[rx] = m.canonical_name or rx
        else:
            # keep None entries too (we will skip)
            name_map[m.canonical_name or "unknown"] = m.canonical_name or "unknown"

    results = []
    notes = []
    # check all unique pairs
    for a, b in combinations(meds_rx, 2):
        key = "|".join(sorted([a, b]))
        entry = INTERACTIONS_INDEX.get(key)
        if entry:
            results.append({
                "rxnorm_a": entry["rxnorm_a"],
                "rxnorm_b": entry["rxnorm_b"],
                "severity": entry["severity"],
                "description": entry["description"],
                "evidence_url": entry.get("evidence_url")
            })
    # optionally, mark if any meds were not mapped
    if len(meds_rx) < len(meds):
        notes.append("Some meds could not be mapped to RxNorm IDs; interactions for those could not be checked.")

    return {"interactions": results, "notes": notes}

@app.get("/interactions/health")
def health():
    return {"status": "ok", "num_indexed": len(INTERACTIONS_INDEX)}

# Run with: uvicorn service_interaction_checker:app --reload --port 8003