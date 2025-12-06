# train_t5.py
import os
import json
from pathlib import Path
from datasets import load_dataset, load_metric
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import numpy as np

# CONFIG
DATA_PATH = "data/seq2seq_pairs_20k.jsonl"   # change as needed
MODEL_NAME = "t5-small"
OUTPUT_DIR = "t5_normalizer_model"
MAX_SOURCE_LENGTH = 128
MAX_TARGET_LENGTH = 128
BATCH_SIZE = 16
NUM_EPOCHS = 3
SEED = 42

def main():
    # load dataset (json lines with keys: input, target)
    ds = load_dataset("json", data_files={"train": DATA_PATH})
    # split train/val if single file
    ds = ds["train"].train_test_split(test_size=0.05, seed=SEED)
    train_ds = ds["train"]
    val_ds = ds["test"]

    # tokenizer + model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # tokenization function
    def preprocess(batch):
        inputs = [x for x in batch["input"]]
        targets = [x for x in batch["target"]]
        model_inputs = tokenizer(inputs, max_length=MAX_SOURCE_LENGTH, truncation=True, padding="max_length")
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, max_length=MAX_TARGET_LENGTH, truncation=True, padding="max_length")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    tokenized_eval = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # metrics: sacrebleu and rouge
    rouge = load_metric("rouge")
    sacrebleu = load_metric("sacrebleu")

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        # replace -100 in labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # rouge
        rouge_res = rouge.compute(predictions=decoded_preds, references=decoded_labels)
        # sacrebleu expects list of references per prediction
        sacre_res = sacrebleu.compute(predictions=decoded_preds, references=[[r] for r in decoded_labels])

        # return summaries
        out = {
            "rouge1": rouge_res["rouge1"].mid.fmeasure,
            "rouge2": rouge_res["rouge2"].mid.fmeasure,
            "rougeL": rouge_res["rougeL"].mid.fmeasure,
            "sacrebleu": sacre_res["score"] / 100.0,
        }
        return out

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        predict_with_generate=True,
        num_train_epochs=NUM_EPOCHS,
        logging_steps=200,
        save_strategy="epoch",
        save_total_limit=3,
        fp16=False,
        learning_rate=3e-4,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        seed=SEED,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Saved model to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()