# service_normalizer.py
import json
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn
import re

# Transformers / sentence-transformers / faiss imports
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

# Local parser (from previous step)
from parse_canonical import parse_canonical  # ensure parse_canonical.py is in same dir

# --------------------
# Config
# --------------------
NER_MODEL_DIR = "ner_model_output"          # output of train_ner.py
FAISS_INDEX_DIR = "rx_index"                # output of build_faiss_index.py
BI_ENCODER_NAME = "sentence-transformers/all-mpnet-base-v2"  # model used to build index
T5_MODEL_DIR = "t5_normalizer_model"        # output of train_t5.py
CANONICAL_STORE = Path("data/canonical_store.json")
CANONICAL_STORE.parent.mkdir(exist_ok=True)
if not CANONICAL_STORE.exists():
    CANONICAL_STORE.write_text("[]")

# Thresholds
LINK_THRESHOLD = 0.70   # cosine/inner-product threshold for accepting a link (tune this)
TOPK = 8                # how many faiss hits to fetch then aggregate

# --------------------
# Simple schemas
# --------------------
class MedicationLine(BaseModel):
    drug_text: str = Field(...)

class PrescriptionIn(BaseModel):
    patient_id: str
    age: Optional[int] = None
    sex: Optional[str] = None
    weight_kg: Optional[float] = None
    diagnosis: Optional[str] = None
    medications: List[MedicationLine]
    prescriber_id: Optional[str] = None
    timestamp: Optional[str] = None

class CanonicalMed(BaseModel):
    prescription_line_id: str
    original_text: str
    link_confident: bool
    link_candidates: List[Dict[str, Any]]
    used_fallback: bool
    fallback_output: Optional[str] = None
    parsed: Optional[Dict[str, Any]] = None
    timestamp: str
    rxnorm_id: Optional[str] = None
    canonical_name: Optional[str] = None
    score: Optional[float] = None

# --------------------
# Helpers: persistence
# --------------------
def read_store():
    try:
        return json.loads(CANONICAL_STORE.read_text(encoding="utf-8"))
    except Exception:
        return []

def persist_record(rec: Dict[str, Any]):
    arr = read_store()
    arr.append(rec)
    CANONICAL_STORE.write_text(json.dumps(arr, indent=2, ensure_ascii=False), encoding="utf-8")

# --------------------
# Load models & indices (lazy)
# --------------------
print("Loading NER pipeline...")
try:
    ner_pipe = pipeline("token-classification", model=NER_MODEL_DIR, tokenizer=NER_MODEL_DIR, aggregation_strategy="simple")
    print("Loaded NER pipeline from", NER_MODEL_DIR)
except Exception as e:
    print("NER pipeline NOT loaded:", e)
    ner_pipe = None

print("Loading bi-encoder (sentence-transformers) and FAISS index...")
try:
    bi_encoder = SentenceTransformer(BI_ENCODER_NAME)
    faiss_index = faiss.read_index(str(Path(FAISS_INDEX_DIR) / "index.faiss"))
    # load meta
    meta = []
    with open(Path(FAISS_INDEX_DIR) / "meta.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            meta.append(json.loads(ln))
    print("Loaded FAISS index with", len(meta), "entries")
except Exception as e:
    print("FAISS or bi-encoder NOT loaded:", e)
    bi_encoder = None
    faiss_index = None
    meta = []

print("Loading T5 normalizer model (fallback)...")
try:
    t5_tokenizer = AutoTokenizer.from_pretrained(T5_MODEL_DIR)
    t5_model = AutoModelForSeq2SeqLM.from_pretrained(T5_MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t5_model = t5_model.to(device)
    print("Loaded T5 model from", T5_MODEL_DIR, "on", device)
except Exception as e:
    print("T5 model NOT loaded:", e)
    t5_tokenizer = None
    t5_model = None
    device = "cpu"

# --------------------
# FAISS query util
# --------------------
def query_faiss_agg(query: str, topk: int = TOPK):
    """
    Query FAISS with bi-encoder and return aggregated candidates by rxnorm_id.
    Returns sorted list of dicts: {rxnorm_id, canonical_name, matched_text, score}
    """
    if not (bi_encoder and faiss_index):
        return []
    q_emb = bi_encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = faiss_index.search(q_emb, topk)
    scores = scores[0].tolist()
    ids = ids[0].tolist()
    # build candidates
    cand = []
    for idx, sc in zip(ids, scores):
        if idx < 0:
            continue
        m = meta[idx]
        cand.append({"rxnorm_id": m["rxnorm_id"], "canonical_name": m["canonical_name"], "matched_text": m["text"], "score": float(sc)})
    # aggregate by rxnorm_id (take best scoring record per rxnorm)
    agg = {}
    for c in cand:
        rid = c["rxnorm_id"]
        if rid not in agg or c["score"] > agg[rid]["score"]:
            agg[rid] = c
    # return sorted list
    out = sorted(list(agg.values()), key=lambda x: x["score"], reverse=True)
    return out

# --------------------
# T5 fallback util
# --------------------
def run_t5_fallback(text: str, max_len: int = 128, num_beams: int = 4):
    if not (t5_model and t5_tokenizer):
        return None
    inputs = t5_tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        generated = t5_model.generate(
            **inputs, max_length=max_len, num_beams=num_beams, early_stopping=True, no_repeat_ngram_size=2
        )
    decoded = t5_tokenizer.decode(generated[0], skip_special_tokens=True)
    return decoded

# --------------------
# NER util: extract drug mention texts
# --------------------
def extract_mentions_from_ner(ner_out: List[Dict[str, Any]]) -> List[str]:
    """
    ner_out is list of dicts from HF pipeline with keys 'entity_group' and 'word'
    aggregated strategy returns grouped words; we filter by DRUG_NAME entity
    """
    mentions = []
    for ent in ner_out:
        ent_type = ent.get("entity_group") or ent.get("entity")
        if ent_type and ent_type.upper().endswith("DRUG_NAME"):
            mentions.append(ent.get("word"))
    return mentions

# --------------------
# FastAPI app
# --------------------
app = FastAPI(title="Prescription Normalizer Service", version="0.2")

@app.post("/prescriptions/normalize")
def normalize_prescription(payload: PrescriptionIn):
    # basic sanity
    if not payload.medications or len(payload.medications) == 0:
        raise HTTPException(status_code=400, detail="medications must contain at least one line")
    results = []
    for idx, m in enumerate(payload.medications):
        line_id = str(uuid.uuid4())
        raw = m.drug_text.strip()
        used_fallback = False
        link_confident = False
        link_candidates = []
        chosen = None
        chosen_score = None
        canonical_text = None
        parsed = None

        # 1) NER -> extract mentions
        ner_mentions = []
        if ner_pipe:
            try:
                ner_res = ner_pipe(raw)
                ner_mentions = extract_mentions_from_ner(ner_res)
            except Exception as e:
                ner_mentions = []
        # fallback: if no mention found, treat full line as mention
        if not ner_mentions:
            ner_mentions = [raw]

        # Process each mention sequentially (we'll treat first mention as primary)
        primary_mention = ner_mentions[0]

        # 2) Link via FAISS
        candidates = query_faiss_agg(primary_mention, topk=TOPK)
        link_candidates = candidates
        if candidates:
            top = candidates[0]
            chosen = top
            chosen_score = top["score"]
            if chosen_score >= LINK_THRESHOLD:
                link_confident = True
                canonical_text = top["canonical_name"]  # note: this is canonical name only; we'll build canonical phrase later
        # 3) If no good link -> fallback to T5 normalizer (if available)
        if not link_confident:
            # run seq2seq to normalize full raw phrase to canonical phrase
            fallback_out = run_t5_fallback(raw)
            if fallback_out:
                used_fallback = True
                canonical_text = fallback_out
            else:
                canonical_text = None

        # 4) Parse canonical text (try two possibilities: if canonical_text is only name -> build canonical phrase,
        # if canonical_text is full phrase like "Azithromycin 500 mg PO once daily for 3 days" parse directly)
        parsed = None
        rxnorm_id = chosen["rxnorm_id"] if chosen else None
        canonical_name = chosen["canonical_name"] if chosen else None
        try:
            if canonical_text:
                # If canonical_text equals canonical_name or is short (no dose), try to create a phrase:
                if canonical_text.strip().lower() == (canonical_name or "").strip().lower() or len(canonical_text.split()) < 4:
                    # try to extract dose/freq info from original raw text and stitch
                    # simple heuristic: if raw contains digits and mg/g, append to canonical name before parsing
                    m = re.search(r"(\d+(?:\.\d+)?)\s*(mg|g|mcg|µg|iu|units)\b", raw, flags=re.IGNORECASE)
                    freq = re.search(r"\b(od|bd|bid|tds|tid|once daily|twice daily|three times daily|q8h|every 8 hours)\b", raw, flags=re.IGNORECASE)
                    dur = re.search(r"x\s*(\d+)|for\s+(\d+)\s*days|\b(\d+)\s*d\b", raw, flags=re.IGNORECASE)
                    # build candidate phrase
                    parts = [canonical_text]
                    if m:
                        parts.append(m.group(0))
                    if freq:
                        parts.append(freq.group(0))
                    if dur:
                        # pick first non-None capture
                        dd = None
                        for g in dur.groups():
                            if g:
                                dd = g
                                break
                        if dd:
                            parts.append(f"for {dd} days")
                    candidate = " ".join(parts)
                    parsed = parse_canonical(candidate)
                else:
                    parsed = parse_canonical(canonical_text)
        except Exception as e:
            parsed = None

        # finalize chosen rxnorm if parsed drug matches candidate canonical_name loosely
        # (optional heuristic)
        if parsed and not rxnorm_id:
            # try to match parsed['drug'] with canonical entries returned earlier
            # look into candidates to find substring match
            for c in candidates:
                if parsed["drug"] and c["canonical_name"].lower() in parsed["drug"].lower():
                    rxnorm_id = c["rxnorm_id"]
                    canonical_name = c["canonical_name"]
                    chosen_score = c["score"]
                    link_confident = c["score"] >= LINK_THRESHOLD
                    break

        rec = {
            "prescription_line_id": line_id,
            "original_text": raw,
            "link_confident": link_confident,
            "link_candidates": link_candidates,
            "used_fallback": used_fallback,
            "fallback_output": canonical_text if used_fallback else None,
            "parsed": parsed,
            "timestamp": datetime.utcnow().isoformat(),
            "rxnorm_id": rxnorm_id,
            "canonical_name": canonical_name,
            "score": chosen_score,
        }
        results.append(rec)

        # persist per-line canonical record to dev store (append)
        persist_record(rec)

    return {"patient_id": payload.patient_id, "prescriber_id": payload.prescriber_id, "normalized": results}

@app.get("/health")
def health():
    return {"status":"ok", "time": datetime.utcnow().isoformat()}

# Run via `uvicorn service_normalizer:app --reload --port 8001`
if __name__ == "__main__":
    uvicorn.run("service_normalizer:app", host="0.0.0.0", port=8001, reload=True)