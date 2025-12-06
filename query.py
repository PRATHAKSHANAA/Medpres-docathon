# query_faiss.py
import argparse
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from pathlib import Path
from collections import defaultdict

def load_index(index_dir: str):
    index_dir = Path(index_dir)
    idx = faiss.read_index(str(index_dir / "index.faiss"))
    # load meta
    meta = []
    with open(index_dir + "/meta.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    return idx, meta

def query_single(query, model, index, meta, topk=5):
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = index.search(q_emb, topk)
    scores = scores[0].tolist()
    ids = ids[0].tolist()
    candidates = []
    for idx, sc in zip(ids, scores):
        if idx < 0:
            continue
        m = meta[idx]
        candidates.append({"rxnorm_id": m["rxnorm_id"], "canonical_name": m["canonical_name"], "text": m["text"], "score": float(sc)})
    # aggregate by rxnorm_id: keep best score and best text
    agg = {}
    for c in candidates:
        rid = c["rxnorm_id"]
        if rid not in agg or c["score"] > agg[rid]["score"]:
            agg[rid] = {"rxnorm_id": rid, "canonical_name": c["canonical_name"], "text": c["text"], "score": c["score"]}
    # sort aggregated candidates by score desc
    ag_list = sorted(agg.values(), key=lambda x: x["score"], reverse=True)
    return ag_list

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_dir", type=str, default="rx_index")
    parser.add_argument("--model", type=str, default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--query", type=str, default=None)
    args = parser.parse_args()

    model = SentenceTransformer(args.model)
    index, meta = load_index(args.index_dir)

    if args.query:
        q = args.query
        res = query_single(q, model, index, meta, topk=args.topk)
        print("Query:", q)
        print("Candidates:")
        for r in res:
            print(f"  - {r['rxnorm_id']} | {r['canonical_name']} | matched_text={r['text']} | score={r['score']:.4f}")
    else:
        # interactive mode: read from stdin
        print("Enter query lines (empty line to quit):")
        while True:
            q = input(">> ").strip()
            if not q:
                break
            res = query_single(q, model, index, meta, topk=args.topk)
            for r in res:
                print(f"  - {r['rxnorm_id']} | {r['canonical_name']} | matched_text={r['text']} | score={r['score']:.4f}")