# build_faiss_index.py
import argparse
import pandas as pd
import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"  # high-quality; swap if needed

def build_index(csv_path: str, out_dir: str, model_name: str = MODEL_NAME, embedding_dim: int = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    # Build a list of canonical texts to index. We'll index canonical_name + synonyms as separate entries,
    # but store metadata to map back to canonical_id.
    rows = []
    for _, r in df.iterrows():
        rx = r["rxnorm_id"]
        name = r["canonical_name"].strip()
        syns = [s.strip() for s in r.get("synonyms","").split("|") if s.strip()]
        # include canonical name first
        entries = [name] + syns
        for text in entries:
            rows.append({"rxnorm_id": rx, "canonical_name": name, "text": text})

    print(f"Total index entries: {len(rows)}")
    texts = [r["text"] for r in rows]

    # load model
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)

    d = embeddings.shape[1]
    print("Embedding dim:", d)

    # Build FAISS index (cosine via inner product on normalized vectors)
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)

    # Save index
    faiss.write_index(index, str(out_dir / "index.faiss"))

    # Save metadata (one-per-vector)
    meta_path = out_dir / "meta.jsonl"
    with open(meta_path, "w", encoding="utf-8") as fw:
        for r in rows:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save model name
    with open(out_dir / "meta_info.json", "w", encoding="utf-8") as fm:
        json.dump({"model_name": model_name, "num_vectors": len(rows), "dim": d}, fm, indent=2)

    print("Saved FAISS index and metadata to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/rxn_vocab.csv")
    parser.add_argument("--out", type=str, default="rx_index")
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    args = parser.parse_args()
    build_index(args.csv, args.out, model_name=args.model)