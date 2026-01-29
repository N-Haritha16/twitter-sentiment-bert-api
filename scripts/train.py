import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def load_data(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    for col in ["text", "label"]:
        if col not in train_df.columns or col not in test_df.columns:
            raise ValueError(f"Missing column '{col}' in train/test CSV")

    return train_df, test_df


def tokenize_function(examples, tokenizer, max_length: int):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Train sentiment model.")
    parser.add_argument("--train-csv", type=str, default="data/processed/train.csv")
    parser.add_argument("--test-csv", type=str, default="data/processed/test.csv")
    parser.add_argument(
        "--model-name",
        type=str,
        default=os.getenv("MODEL_NAME", "distilbert-base-uncased"),
    )
    parser.add_argument("--output-dir", type=str, default="model_output")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--num-labels",
        type=int,
        default=3,  # 3 classes: negative, neutral, positive
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_df, test_df = load_data(args.train_csv, args.test_csv)

    # 0 = negative, 1 = neutral, 2 = positive
    label2id = {"negative": 0, "neutral": 1, "positive": 2}
    id2label = {v: k for k, v in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=args.num_labels,
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    train_ds = Dataset.from_pandas(train_df)
    test_ds = Dataset.from_pandas(test_df)

    train_ds = train_ds.map(
        lambda x: tokenize_function(x, tokenizer, args.max_length), batched=True
    )
    test_ds = test_ds.map(
        lambda x: tokenize_function(x, tokenizer, args.max_length), batched=True
    )

    train_ds = train_ds.rename_column("label", "labels")
    test_ds = test_ds.rename_column("label", "labels")

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    training_args = TrainingArguments(
        output_dir=os.path.join(args.results_dir, "checkpoints"),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        logging_dir=os.path.join(args.results_dir, "logs"),
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    metrics = trainer.evaluate()

    metrics_path = os.path.join(args.results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "accuracy": float(metrics["eval_accuracy"]),
                "precision": float(metrics["eval_precision"]),
                "recall": float(metrics["eval_recall"]),
                "f1_score": float(metrics["eval_f1_score"]),
            },
            f,
            indent=2,
        )

    run_summary = {
        "hyperparameters": {
            "model_name": args.model_name,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "num_epochs": args.num_epochs,
        },
        "final_metrics": {
            "accuracy": float(metrics["eval_accuracy"]),
            "f1_score": float(metrics["eval_f1_score"]),
        },
    }

    run_summary_path = os.path.join(args.results_dir, "run_summary.json")
    with open(run_summary_path, "w") as f:
        json.dump(run_summary, f, indent=2)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved run summary to {run_summary_path}")
    print(f"Saved model artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
