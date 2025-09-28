"""Re-evaluate trained CoRFu adapters without rerunning training.

This script loads the preference dataset and replays the evaluation logic from
``corfu_experiments.py`` so that updated decoding/normalisation fixes can be
applied to existing checkpoints.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from corfu_experiments import (
    DEFAULT_LABELS,
    build_eval_dataframe,
    evaluate_adapters,
    load_preference_dataset,
    load_tokenizer,
)


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate CoRFu adapters without retraining.")
    parser.add_argument("--preference-dataset", type=Path, required=True, help="Path to the preference dataset used for training.")
    parser.add_argument("--output-root", type=Path, default=Path("corfu_runs"), help="Directory containing trained adapter runs.")
    parser.add_argument("--model-name", default="meta-llama/Meta-Llama-3-8B-Instruct", help="Base model identifier.")
    parser.add_argument("--tokenizer-name", default=None, help="Optional tokenizer identifier (defaults to model name).")
    parser.add_argument("--runs", nargs="*", default=None, help="Specific run subdirectories to evaluate (defaults to all).")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code when loading tokenizer/model.")
    return parser.parse_args()

def iter_run_dirs(root: Path, requested: Optional[Iterable[str]]) -> Iterable[Path]:
    if requested:
        for name in requested:
            run_dir = root / name
            if run_dir.is_dir():
                yield run_dir
            else:
                logging.warning("Skipping %s (not a directory).", run_dir)
        return

    for child in sorted(root.iterdir()):
        if child.is_dir():
            yield child


def main() -> None:
    args = parse_args()

    dataset = load_preference_dataset(args.preference_dataset)

    split_field = "split" if "split" in dataset.column_names else None
    eval_sources: dict[str, pd.DataFrame] = {}
    if split_field:
        for split_name in ("val", "test"):
            subset = dataset.filter(lambda ex: ex[split_field] == split_name)
            if subset is not None and len(subset) > 0:
                eval_sources[split_name] = build_eval_dataframe(subset)
        if not eval_sources:
            train_subset = dataset.filter(lambda ex: ex[split_field] == "train")
            eval_sources["train"] = build_eval_dataframe(train_subset)
    else:
        eval_sources["eval"] = build_eval_dataframe(dataset)

    tokenizer = load_tokenizer(args.model_name, args.tokenizer_name, args.trust_remote_code)

    evaluated_runs: List[Path] = []
    unified_log = args.output_root / "corfu_evaluation_log.jsonl"

    for run_dir in iter_run_dirs(args.output_root, args.runs):
        adapter_config = run_dir / "adapter_config.json"
        if not adapter_config.exists():
            logging.warning("Skipping %s (adapter_config.json not found).", run_dir)
            continue

        logging.info("Re-evaluating %s", run_dir.name)
        for split_name, eval_df in eval_sources.items():
            label_space = sorted({str(lbl) for lbl in eval_df["label"].dropna().unique()}) or DEFAULT_LABELS
            evaluate_adapters(
                model_name=args.model_name,
                adapter_dir=run_dir,
                tokenizer=tokenizer,
                eval_df=eval_df,
                label_space=label_space,
                split_name=split_name,
                unified_log=unified_log,
            )
        evaluated_runs.append(run_dir)

    if not evaluated_runs:
        logging.warning("No runs were evaluated. Check --runs or output_root contents.")
    else:
        logging.info("Completed evaluation for %d runs.", len(evaluated_runs))


if __name__ == "__main__":
    main()
