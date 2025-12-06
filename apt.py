# train_apt_classifier.py
import os
import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from datasets import load_dataset, DatasetDict, ClassLabel, load_metric
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ----- CONFIG -----
MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
OUT_DIR = "apt_classifier_output"
BATCH_SIZE = 8
NUM_EPOCHS = 4
LR = 2e-5
MAX_LEN = 256
SEED = 42

# multi-label issue classes (order is important)
ISSUE_LABELS = ["WrongSpectrum","WrongDose","WrongDuration","UnnecessaryCombo","AllergyConflict","ContraindicatedInPregnancy"]
NUM_ISSUES = len(ISSUE_LABELS)

# paths
TRAIN_PATH = "data/apt_train.jsonl"
VAL_PATH = "data/apt_val.jsonl"

# ----- Model definition -----
class ClinicalMultiTaskModel(nn.Module):
    def __init__(self, model_name: str, num_issues: int):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        hidden_size = self.config.hidden_size
        # pooled classification vector: use CLS embedding (bert.pooler or first token)
        self.dropout = nn.Dropout(0.1)
        # head for binary appropriateness
        self.classifier = nn.Linear(hidden_size, 1)
        # head for multi-label issues
        self.issues = nn.Linear(hidden_size, num_issues)
        # head for risk regression
        self.risk = nn.Linear(hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels_binary=None, labels_issues=None, labels_risk=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        # outputs[0] = last_hidden_state, outputs[1] may be pooled_output depending on model
        # Some ClinicalBERTs don't return pooled_output; derive from CLS token
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:,0,:]  # CLS
        pooled = self.dropout(pooled)
        logits_bin = self.classifier(pooled).squeeze(-1)  # shape (batch,)
        logits_issues = self.issues(pooled)  # shape (batch, num_issues)
        logits_risk = self.risk(pooled).squeeze(-1)  # shape (batch,)

        loss = None
        loss_fct_bin = nn.BCEWithLogitsLoss()
        loss_fct_multi = nn.BCEWithLogitsLoss()
        loss_fct_reg = nn.MSELoss()

        if labels_binary is not None and labels_issues is not None:
            # labels_binary: tensor float (0/1)
            b_loss = loss_fct_bin(logits_bin, labels_binary.float())
            m_loss = loss_fct_multi(logits_issues, labels_issues.float())
            if labels_risk is not None:
                r_loss = loss_fct_reg(logits_risk, labels_risk.float())
            else:
                r_loss = torch.tensor(0.0, device=logits_bin.device)
            # weighted sum
            loss = b_loss + m_loss + 0.5 * r_loss
        outputs = {
            "loss": loss,
            "logits_binary": logits_bin,
            "logits_issues": logits_issues,
            "logits_risk": logits_risk
        }
        return outputs

# ----- Helpers: dataset mapping -----
def prepare_examples(ex):
    # ex: dict with 'text_input', 'label_appropriate', 'label_issues', 'label_risk' (optional)
    text = ex.get("text_input","")
    out = {"text_input": text}
    out["labels_binary"] = float(ex.get("label_appropriate", 0))
    # multi-label to vector
    lab_issues = ex.get("label_issues", []) or []
    vec = [1.0 if l in lab_issues else 0.0 for l in ISSUE_LABELS]
    out["labels_issues"] = vec
    out["labels_risk"] = float(ex.get("label_risk", 0.0))
    return out

def collate_fn(batch, tokenizer):
    texts = [b["text_input"] for b in batch]
    enc = tokenizer(texts, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    labels_bin = torch.tensor([b["labels_binary"] for b in batch], dtype=torch.float)
    labels_issues = torch.tensor([b["labels_issues"] for b in batch], dtype=torch.float)
    labels_risk = torch.tensor([b["labels_risk"] for b in batch], dtype=torch.float)
    enc["labels_binary"] = labels_bin
    enc["labels_issues"] = labels_issues
    enc["labels_risk"] = labels_risk
    return enc

# ----- Metrics -----
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, accuracy_score

def compute_metrics(preds, labels):
    # preds: dict outputs, labels: dict true values
    # compute binary metrics
    bin_logits = preds["logits_binary"]
    bin_prob = torch.sigmoid(torch.tensor(bin_logits)).numpy()
    bin_pred = (bin_prob >= 0.5).astype(int)
    bin_true = labels["binary"].astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(bin_true, bin_pred, average="binary", zero_division=0)
    auc = None
    try:
        auc = roc_auc_score(bin_true, bin_prob)
    except Exception:
        auc = 0.0

    # issues multi-label
    issues_logits = preds["logits_issues"]
    issues_prob = torch.sigmoid(torch.tensor(issues_logits)).numpy()
    issues_pred = (issues_prob >= 0.5).astype(int)
    issues_true = labels["issues"].astype(int)
    # compute micro-averaged F1
    p_i, r_i, f1_i, _ = precision_recall_fscore_support(issues_true.flatten(), issues_pred.flatten(), average="binary", zero_division=0)

    return {"binary_precision": precision, "binary_recall": recall, "binary_f1": f1, "binary_auc": auc, "issues_f1": f1_i}

# ----- Training wrapper (simpler custom loop) -----
def train():
    # load datasets
    data_files = {}
    if Path(TRAIN_PATH).exists():
        data_files["train"] = TRAIN_PATH
    else:
        raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")
    if Path(VAL_PATH).exists():
        data_files["validation"] = VAL_PATH
    ds = load_dataset("json", data_files=data_files)
    # preprocess mapping
    ds = ds.map(lambda ex: prepare_examples(ex), remove_columns=ds["train"].column_names)
    # tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = ClinicalMultiTaskModel(MODEL_NAME, NUM_ISSUES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # dataloaders
    train_ds = ds["train"]
    val_ds = ds["validation"]
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=lambda b: collate_fn(b, tokenizer))

    # optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps)

    best_val_f1 = 0.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k:v.to(device) for k,v in batch.items()}
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            labels_binary=batch["labels_binary"], labels_issues=batch["labels_issues"], labels_risk=batch["labels_risk"])
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} train_loss={avg_train_loss:.4f}")

        # Validation
        model.eval()
        all_preds = {"binary": [], "issues": []}
        all_true = {"binary": [], "issues": []}
        with torch.no_grad():
            for batch in val_loader:
                batch_device = {k:v.to(device) for k,v in batch.items()}
                out = model(input_ids=batch_device["input_ids"], attention_mask=batch_device["attention_mask"])
                logits_bin = out["logits_binary"].cpu().numpy()
                logits_issues = out["logits_issues"].cpu().numpy()
                all_preds["binary"].extend(logits_bin.tolist())
                all_preds["issues"].extend(logits_issues.tolist())
                all_true["binary"].extend(batch["labels_binary"].numpy().tolist())
                all_true["issues"].extend(batch["labels_issues"].numpy().tolist())

        metrics = compute_metrics({"logits_binary": np.array(all_preds["binary"]), "logits_issues": np.array(all_preds["issues"])},
                                  {"binary": np.array(all_true["binary"]), "issues": np.array(all_true["issues"])})
        print(f"Validation metrics: {metrics}")
        # checkpoint best by binary f1
        if metrics["binary_f1"] > best_val_f1:
            best_val_f1 = metrics["binary_f1"]
            # save model
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pth"))
            # also save tokenizer
            tokenizer.save_pretrained(OUT_DIR)
            print("Saved best model to", OUT_DIR)

    print("Training complete. Best val binary F1:", best_val_f1)

if __name__ == "__main__":
    train()