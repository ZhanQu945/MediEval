"""Split an NLI dataset into train/validation/test partitions.

Usage:
    python prepare_nli_splits.py \
        --input Processed/mimic_nli_dataset_50_final.pkl \
        --train-out Processed/nli_train.jsonl \
        --val-out Processed/nli_val.jsonl \
        --test-out Processed/nli_test.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split an NLI dataset into train/val/test files.")
    parser.add_argument("--input", required=True, help="Path to the full dataset (csv/pkl/parquet/jsonl).")
    parser.add_argument("--train-out", required=True, help="Output file for the train split (jsonl).")
    parser.add_argument("--val-out", required=True, help="Output file for the validation split (jsonl).")
    parser.add_argument("--test-out", required=True, help="Output file for the test split (jsonl).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling and splitting.")
    parser.add_argument("--train-size", type=float, default=0.8, help="Proportion of data for training split.")
    parser.add_argument("--val-size", type=float, default=0.1, help="Proportion of data for validation split.")
    return parser.parse_args()


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file format for {path}")


def save_jsonl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, force_ascii=False)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    df = load_table(input_path)

    if not {"context", "statement", "label"}.issubset(df.columns):
        raise KeyError("Input dataset must contain 'context', 'statement', and 'label' columns.")

    if not 0 < args.train_size < 1:
        raise ValueError("train-size must be between 0 and 1.")
    if not 0 < args.val_size < 1:
        raise ValueError("val-size must be between 0 and 1.")
    if args.train_size + args.val_size >= 1:
        raise ValueError("train_size + val_size must be less than 1 to allocate a test set.")

    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df,
        test_size=1 - args.train_size,
        random_state=args.seed,
        stratify=df["label"],
    )

    relative_val_size = args.val_size / (1 - args.train_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - relative_val_size,
        random_state=args.seed,
        stratify=temp_df["label"],
    )

    save_jsonl(pd.DataFrame(train_df), Path(args.train_out))
    save_jsonl(pd.DataFrame(val_df), Path(args.val_out))
    save_jsonl(pd.DataFrame(test_df), Path(args.test_out))

    print(
        f"Saved splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

