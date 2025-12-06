# rerank_with_crossencoder.py
import argparse
from sentence_transformers import SentenceTransformer
from cross_encoder import CrossEncoder
import json
from pathlib import Path
import faiss

def rerank_query(query, index_dir="rx_index", bi_model_name="sentence-transformers/all-mpnet-base-v2", cross_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", topk=10):
    # load bi-encoder for candidate generation
    bi_model = SentenceTransformer(bi_model_name)
    idx = faiss.read_index(str(Path(index_dir) / "index.faiss"))
    meta = [json.loads(l) for l in open(Path(index_dir)/"meta.jsonl","r",encoding="utf-8")]

    q_emb = bi_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = idx.search(q_emb, topk)
    ids = ids[0].tolist()
    cand_texts = []
    cand_meta = []
    for i in ids:
        if i >= 0:
            cand_meta.append(meta[i])
            cand_texts.append(meta[i]["text"])

    # build pairs
    pairs = [[query, c] for c in cand_texts]
    # load cross-encoder
    ce = CrossEncoder(cross_model_name)
    rerank_scores = ce.predict(pairs)  # list of floats
    # map back to meta
    combined = []
    for m, sc in zip(cand_meta, rerank_scores):
        combined.append({"rxnorm_id": m["rxnorm_id"], "canonical_name": m["canonical_name"], "matched_text": m["text"], "score": float(sc)})
    combined = sorted(combined, key=lambda x: x["score"], reverse=True)
    return combined

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--index_dir", type=str, default="rx_index")
    parser.add_argument("--bi_model", type=str, default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--cross_model", type=str, default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()

    out = rerank_query(args.query, index_dir=args.index_dir, bi_model_name=args.bi_model, cross_model_name=args.cross_model, topk=args.topk)
    print("Reranked candidates:")
    for o in out:
        print(f"- {o['rxnorm_id']} | {o['canonical_name']} | matched_text={o['matched_text']} | score={o['score']:.4f}")