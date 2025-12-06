# build_interaction_db.py
import csv
import json
from pathlib import Path
from typing import Dict, List

DATA_DIR = Path("interaction_checker/data")
OUT_DIR = Path("interaction_checker/db")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "sample_interactions.csv"
OUT_JSON = OUT_DIR / "interactions.json"
OUT_INDEX = OUT_DIR / "interactions_index.json"

def normalize_rx(rx: str):
    return rx.strip()

def build():
    rows = []
    index = {}
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            a = normalize_rx(r["rxnorm_a"])
            b = normalize_rx(r["rxnorm_b"])
            severity = r.get("severity", "minor").lower()
            desc = r.get("description", "")
            url = r.get("evidence_url", "")
            entry = {"rxnorm_a": a, "rxnorm_b": b, "severity": severity, "description": desc, "evidence_url": url}
            rows.append(entry)
            key = "|".join(sorted([a, b]))
            index[key] = entry
    # write
    with open(OUT_JSON, "w", encoding="utf-8") as fw:
        json.dump(rows, fw, indent=2, ensure_ascii=False)
    with open(OUT_INDEX, "w", encoding="utf-8") as fw:
        json.dump(index, fw, indent=2, ensure_ascii=False)
    print(f"Wrote {len(rows)} interactions to {OUT_JSON} and index to {OUT_INDEX}")

if __name__ == "__main__":
    build()