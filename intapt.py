# inference_apt.py
import torch
from transformers import AutoTokenizer
from train_apt_classifier import ClinicalMultiTaskModel, MODEL_NAME, OUT_DIR, ISSUE_LABELS, MAX_LEN
import numpy as np
from captum.attr import IntegratedGradients

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path=None):
    model = ClinicalMultiTaskModel(MODEL_NAME, len(ISSUE_LABELS))
    model.load_state_dict(torch.load(model_path or f"{OUT_DIR}/best_model.pth", map_location=device))
    model.to(device)
    model.eval()
    return model

def predict(text, model, tokenizer, topk_issues=3):
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits_bin = out["logits_binary"].cpu().numpy()
    prob_bin = torch.sigmoid(torch.tensor(logits_bin)).item()
    logits_issues = out["logits_issues"].cpu().numpy().flatten()
    probs_issues = torch.sigmoid(torch.tensor(logits_issues)).numpy()
    issues_idx = np.argsort(-probs_issues)[:topk_issues]
    issues = [(ISSUE_LABELS[i], float(probs_issues[i])) for i in issues_idx if probs_issues[i] > 0.2]

    # risk
    logits_risk = out["logits_risk"].cpu().numpy()
    risk = float(torch.sigmoid(torch.tensor(logits_risk)).item())  # map to 0..1

    return {"appropriate_prob": prob_bin, "issues": issues, "risk": risk}

# Captum explanation: Integrated Gradients for binary head
def explain(text, model, tokenizer, target=1):
    # returns token-level attributions
    enc = tokenizer(text, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    model.eval()

    def forward_func(input_ids_tensor, attention_mask_tensor):
        out = model(input_ids=input_ids_tensor, attention_mask=attention_mask_tensor)
        logits_bin = out["logits_binary"]
        probs = torch.sigmoid(logits_bin)
        return probs

    ig = IntegratedGradients(forward_func)
    attributions, delta = ig.attribute(inputs=input_ids,
                                       additional_forward_args=(attention_mask,),
                                       return_convergence_delta=True,
                                       target=target)
    # aggregate token attributions and map to tokens
    tok_ids = input_ids[0].cpu().numpy().tolist()
    tokens = tokenizer.convert_ids_to_tokens(tok_ids)
    attr = attributions.sum(dim=-1).squeeze(0).cpu().detach().numpy().tolist()
    # pair tokens and attribution
    token_attrs = [{"token": t, "attr": float(a)} for t,a in zip(tokens, attr)]
    return {"tokens": token_attrs, "delta": float(delta)}

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(OUT_DIR)
    model = load_model()
    # sample
    sample_text = "Diagnosis: acute bronchitis likely viral. Medication: Azithromycin 500 mg once daily for 3 days. Patient: age 45, weight 75 kg."
    pred = predict(sample_text, model, tokenizer)
    exp = explain(sample_text, model, tokenizer)
    print("PRED:", pred)
    print("EXPLAIN (top tokens):", exp["tokens"][:40])