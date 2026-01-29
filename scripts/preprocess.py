import argparse
import os
import re

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

CLEAN_RE = re.compile(r"http\S+|www\S+|<.*?>|[^0-9a-zA-Z\s]+")


def clean_text(text: str) -> str:
    text = text.lower()
    text = CLEAN_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_imdb(output_dir: str, test_size: float = 0.2, random_state: int = 42):
    os.makedirs(output_dir, exist_ok=True)

    dataset = load_dataset("imdb")

    raw_texts = []
    raw_labels = []
    lengths = []

    for split in ["train", "test"]:
        for row in dataset[split]:
            cleaned = clean_text(row["text"])
            raw_texts.append(cleaned)
            raw_labels.append(int(row["label"]))  # 0 (neg) or 1 (pos)
            lengths.append(len(cleaned.split()))

    lengths = np.array(lengths)
    low_q = np.percentile(lengths, 33)
    high_q = np.percentile(lengths, 66)

    texts = []
    labels = []

    # 0 = negative, 1 = neutral, 2 = positive
    for text, orig, length in zip(raw_texts, raw_labels, lengths):
        if length < low_q or length > high_q:
            # very short or very long → strong sentiment
            new_label = 0 if orig == 0 else 2
        else:
            # middle-length reviews → neutral
            new_label = 1

        texts.append(text)
        labels.append(new_label)

    df = pd.DataFrame({"text": texts, "label": labels})

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved train to {train_path}, rows={len(train_df)}")
    print(f"Saved test to {test_path}, rows={len(test_df)}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess IMDb dataset.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Directory to save processed CSVs",
    )
    args = parser.parse_args()
    preprocess_imdb(args.output_dir)


if __name__ == "__main__":
    main()
