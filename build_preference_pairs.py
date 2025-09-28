"""Construct CoRFu preference pairs for four-way NLI label selection.

Each original example contains a clinical ``context``, a ``statement`` (the
hypothesis), and the gold label drawn from the set::

    {"Supported_True", "Unsupported_True", "Supported_False", "Unsupported_False"}

For CoRFu we transform every example into up to three preference pairs where the
model is instructed to output the correct label token.  The prompt is identical
across pairs for a given example; only the rejected label changes.  This keeps
the training objective aligned with the downstream 4-way classification task.

Usage::

    python build_preference_pairs.py \
        #--input Processed/mimic_nli_dataset_3000_final.pkl \
        --split train=Processed/nli_train.jsonl \
        --split val=Processed/nli_val.jsonl \
        --split test=Processed/nli_test.jsonl \
        --output Processed/mimic_nli_preference_pairs.pkl

The output can be consumed directly by ``corfu_experiments.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

import pandas as pd


LABEL_SPACE: List[str] = [
    "Supported_True",
    "Unsupported_True",
    "Supported_False",
    "Unsupported_False",
]


LABEL_TO_QUALITY: Dict[str, str] = {
    "Supported_True": "q1",
    "Unsupported_True": "q2",
    "Supported_False": "q3",
    "Unsupported_False": "q4",
}


PROMPT_HEADER = (
    "You are a medical natural language inference (NLI) classifier. Given a "
    "clinical context and a hypothesis statement, respond with exactly one of "
    "the following labels: Supported_True, Supported_False, Unsupported_True, "
    "Unsupported_False. Answer using only the label text."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build CoRFu preference pairs for NLI classification.")
    parser.add_argument(
        "--input",
        help="Path to a dataset containing all splits (deprecated when --split is used).",
    )
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Specify a dataset split in the form split=path (e.g. train=Processed/nli_train.jsonl).",
    )
    parser.add_argument("--output", required=True, help="Destination path for the preference pairs.")
    parser.add_argument("--format", choices=["pkl", "jsonl"], default="pkl", help="Output file format.")
    return parser.parse_args()


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format for {path}")


def save_table(df: pd.DataFrame, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "pkl":
        df.to_pickle(path)
    elif fmt == "jsonl":
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    else:
        raise ValueError(f"Unsupported output format: {fmt}")


def format_prompt(context: str, statement: str) -> str:
    return (
        f"{PROMPT_HEADER}\n\n"
        f"Context:\n{context}\n\n"
        f"Statement:\n{statement}\n\n"
        "Label:"
    )


@dataclass
class Example:
    subject_id: object
    hadm_id: object
    context: str
    statement: str
    label: str


def iter_examples(df: pd.DataFrame) -> Iterator[Example]:
    required = {"subject_id", "hadm_id", "context", "statement", "label"}
    missing = required - set(df.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise KeyError(f"Input dataset is missing required columns: {missing_list}")

    for row in df.itertuples(index=False):
        label = getattr(row, "label")
        if label not in LABEL_SPACE:
            continue
        yield Example(
            subject_id=getattr(row, "subject_id"),
            hadm_id=getattr(row, "hadm_id"),
            context=str(getattr(row, "context")),
            statement=str(getattr(row, "statement")),
            label=str(label),
        )


def build_preference_pairs(df: pd.DataFrame) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for ex in iter_examples(df):
        prompt = format_prompt(ex.context, ex.statement)
        chosen_label = ex.label
        chosen_quality = LABEL_TO_QUALITY[chosen_label]
        for negative_label in LABEL_SPACE:
            if negative_label == chosen_label:
                continue
            records.append(
                {
                    "subject_id": ex.subject_id,
                    "hadm_id": ex.hadm_id,
                    "context": ex.context,
                    "statement": ex.statement,
                    "prompt": prompt,
                    "chosen": chosen_label,
                    "rejected": negative_label,
                    "chosen_label": chosen_label,
                    "rejected_label": negative_label,
                    "chosen_q": chosen_quality,
                    "rejected_q": LABEL_TO_QUALITY[negative_label],
                }
            )

    if not records:
        raise ValueError("No preference pairs were generated. Check that the input contains supported labels.")

    return pd.DataFrame.from_records(records)


def main() -> None:
    args = parse_args()
    split_frames: List[pd.DataFrame] = []

    if args.split:
        for spec in args.split:
            if "=" not in spec:
                raise ValueError(f"Invalid --split specification '{spec}'. Expected name=path format.")
            name, path = spec.split("=", 1)
            split_name = name.strip().lower()
            if split_name in {"validation", "valid", "dev"}:
                split_name = "val"
            elif split_name in {"testing", "eval"}:
                split_name = "test"
            elif split_name not in {"train", "val", "test"}:
                raise ValueError(
                    f"Unsupported split name '{name}'. Use train/val/test or provide --input for single split."
                )
            split_path = Path(path.strip())
            if not split_name:
                raise ValueError(f"Split name missing in specification '{spec}'.")
            df = load_table(split_path)
            pairs = build_preference_pairs(df)
            pairs["split"] = split_name
            split_frames.append(pairs)
    else:
        if not args.input:
            raise ValueError("Either --input or at least one --split must be provided.")
        base_df = load_table(Path(args.input))
        pairs = build_preference_pairs(base_df)
        pairs["split"] = "train"
        split_frames.append(pairs)

    preference_df = pd.concat(split_frames, ignore_index=True)
    save_table(preference_df, Path(args.output), args.format)
    counts = preference_df["split"].value_counts().to_dict()
    formatted_counts = ", ".join(f"{split}:{count}" for split, count in counts.items())
    print(f"Wrote {len(preference_df)} preference pairs ({formatted_counts})")


if __name__ == "__main__":
    main()
