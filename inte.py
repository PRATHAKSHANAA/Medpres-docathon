# inference_t5.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import argparse

MODEL_DIR = "t5_normalizer_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def normalize_lines(lines, model_dir=MODEL_DIR, max_length=128, num_beams=4):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(DEVICE)
    model.eval()
    results = []
    for line in lines:
        inputs = tokenizer(line, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=2,
            )
        decoded = tokenizer.decode(generated[0], skip_special_tokens=True)
        results.append(decoded)
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--input", type=str, default=None, help="Input file (one noisy phrase per line) or single phrase")
    args = parser.parse_args()

    if args.input is None:
        samples = [
            "Azithro 500 OD x3",
            "Amox 500mg tds 5d",
            "Paracetamol 500 1-0-1 prn"
        ]
    else:
        # read file lines
        p = args.input
        if p.endswith(".txt"):
            with open(p, "r", encoding="utf-8") as f:
                samples = [l.strip() for l in f if l.strip()]
        else:
            samples = [p]

    outs = normalize_lines(samples, model_dir=args.model_dir)
    for s, o in zip(samples, outs):
        print("NOISY:", s)
        print("CANON:", o)
        print("-" * 60)