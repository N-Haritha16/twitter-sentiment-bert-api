import argparse
import os

import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoConfig,
)

TEXT_COLUMN_ALIASES = (
    "text",
    "tweet",
    "tweet_text",
    "full_text",
    "content",
    "message",
    "body",
)


def resolve_text_column(
    df: pd.DataFrame,
    requested_column: str | None = None,
) -> str:
    columns_by_lower = {column.lower(): column for column in df.columns}

    if requested_column:
        exact_match = columns_by_lower.get(requested_column.lower())
        if exact_match:
            return exact_match
        raise ValueError(
            f"Text column '{requested_column}' not found. "
            f"Available columns: {', '.join(df.columns)}"
        )

    for alias in TEXT_COLUMN_ALIASES:
        if alias in columns_by_lower:
            return columns_by_lower[alias]

    raise ValueError(
        "Input CSV must contain a text column. "
        f"Tried: {', '.join(TEXT_COLUMN_ALIASES)}"
    )


def load_model(model_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    config = AutoConfig.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        config=config,
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def predict_batch(
    df: pd.DataFrame,
    tokenizer,
    model,
    device: str,
    max_length: int = 128,
):
    sentiments = []
    confidences = []

    for text in df["text"].tolist():
        encodings = tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encodings = {k: v.to(device) for k, v in encodings.items()}

        with torch.no_grad():
            outputs = model(**encodings)
            probs = torch.softmax(outputs.logits, dim=-1)
            conf, pred = torch.max(probs, dim=-1)

        label_idx = int(pred.item())
        sentiment = model.config.id2label.get(label_idx, "neutral")
        confidence = float(conf.item())

        sentiments.append(sentiment)
        confidences.append(confidence)

    return sentiments, confidences


def main():
    parser = argparse.ArgumentParser(description="Batch prediction script.")
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv("MODEL_PATH", "model_output"),
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default=None,
        help="Optional CSV column to classify. Defaults to common text aliases.",
    )
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        raise FileNotFoundError(f"Input file not found: {args.input_file}")

    df = pd.read_csv(args.input_file)
    text_column = resolve_text_column(df, args.text_column)

    df = df.dropna(subset=[text_column]).copy()
    df["text"] = df[text_column].astype(str)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_model(args.model_path, device)

    sentiments, confidences = predict_batch(
        df, tokenizer, model, device, args.max_length,
    )

    df["predicted_sentiment"] = sentiments
    df["confidence"] = confidences

    output_dir = os.path.dirname(args.output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(args.output_file, index=False)
    print(f"Saved predictions to {args.output_file}")


if __name__ == "__main__":
    main()
