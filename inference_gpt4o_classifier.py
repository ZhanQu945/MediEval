#!/usr/bin/env python3
"""
Run zero-shot clinical NLI classification with GPT-4o via the OpenAI Responses API.

- Robust to dataset schemas: prefers (context, statement, label) but also supports (premise, hypothesis, label) etc.
- Robust normalization of model outputs to labels.
- Saves predictions CSV, metrics JSON, and raw responses JSONL.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from openai import OpenAI
except ImportError as exc:
    raise ImportError(
        "Missing dependency `openai`. Install it with `pip install openai`."
    ) from exc


# -------------------------
# Defaults & logging
# -------------------------
DEFAULT_LABELS = [
    "Supported_True",
    "Unsupported_True",
    "Supported_False",
    "Unsupported_False",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify NLI samples with GPT-4o (zero-shot, no fine-tuning).")
    parser.add_argument("--input-file", required=True, help="Path to JSONL/CSV/PKL/Parquet with context/statement/label (or variants).")
    parser.add_argument("--output-csv", required=True, help="Where to write predictions CSV.")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model name (default: gpt-4o).")
    parser.add_argument("--labels", nargs="*", default=DEFAULT_LABELS, help="List of class labels.")
    parser.add_argument("--max-requests-per-minute", type=int, default=50, help="Client-side throttling.")
    parser.add_argument("--api-key", default=None, help="Optional API key (falls back to OPENAI_API_KEY).")
    parser.add_argument("--batch-size", type=int, default=1, help="Requests per batch (kept 1-by-1 for stability).")
    parser.add_argument("--system-prompt", default="You are an expert clinical NLI classifier.", help="System prompt.")
    parser.add_argument("--raw-output-jsonl", default=None, help="Path to write raw model outputs JSONL (default: <output-csv>.raw.jsonl).")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging & print a few samples.")
    return parser.parse_args()


# -------------------------
# Data loading
# -------------------------
def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            return pd.read_json(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file extension: {suffix}")


def resolve_columns(df: pd.DataFrame) -> Tuple[str, str, Optional[str]]:
    """
    Try to find (context/premise, statement/hypothesis, label) columns.
    Returns (context_col, hypothesis_col, label_col or None).
    """
    context_candidates = ["context", "premise", "passage", "document", "text"]
    hypo_candidates = ["statement", "hypothesis", "claim"]
    label_candidates = ["label", "gold", "target", "y"]

    def pick(cols: List[str]) -> Optional[str]:
        for c in cols:
            if c in df.columns:
                return c
        return None

    ctx = pick(context_candidates)
    hyp = pick(hypo_candidates)
    lbl = pick(label_candidates)

    if not ctx or not hyp:
        raise KeyError(
            f"Could not find required columns. "
            f"Have: {list(df.columns)}; "
            f"Expected context in {context_candidates}, hypothesis in {hypo_candidates}."
        )
    return ctx, hyp, lbl


# -------------------------
# Prompt building
# -------------------------
def build_prompt(context: str, hypothesis: str, labels: List[str]) -> str:
    definitions = (
        "Definitions:\n"
        "- Supported_True: statement is correct AND supported by the context.\n"
        "- Unsupported_True: statement is correct BUT not supported by the context.\n"
        "- Supported_False: statement is incorrect BUT appears supported by the context.\n"
        "- Unsupported_False: statement is incorrect AND not supported by the context.\n\n"
    )
    label_block = "\n".join(f"{idx+1}. {label}" for idx, label in enumerate(labels))
    return (
        f"Context:\n{context.strip()}\n\n"
        f"Hypothesis:\n{hypothesis.strip()}\n\n"
        f"{definitions}"
        "Choose exactly one label from the list below and reply ONLY with the label name:\n"
        f"{label_block}"
    )


# -------------------------
# Responses API call
# -------------------------
def call_openai(
    client: OpenAI,
    model: str,
    system_prompt: str,
    prompt: str,
    max_output_tokens: int = 64,
) -> str:
    """
    Call the Responses API robustly and extract text.
    """
    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system_prompt}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            },
        ],
        max_output_tokens=max_output_tokens,
    )

    output_text = ""
    # Preferred: output_text attribute (SDK helper)
    if getattr(response, "output_text", None):
        output_text = response.output_text.strip()
    else:
        # Fallback: read the structured output
        for msg in getattr(response, "output", []) or []:
            for part in getattr(msg, "content", []) or []:
                text = getattr(part, "text", None)
                if text:
                    output_text = text.strip()
                    break
            if output_text:
                break

    logger.debug("Raw model output: %s", output_text)
    return output_text or ""


# -------------------------
# Normalization
# -------------------------
def normalize_prediction(raw_pred: str, labels: List[str]) -> Optional[str]:
    """
    Normalize raw model output to one of the labels, else None.
    Handles numbering prefixes (e.g., '4. ...'), hyphens/underscores/spaces, casing.
    """
    if not raw_pred:
        return None

    # Use the first non-empty line
    text = None
    for line in raw_pred.splitlines():
        line = line.strip()
        if line:
            text = line
            break
    if not text:
        return None

    # strip leading enumerations like "1.", "2)", "- ", "* ", "Label:"
    text = re.sub(r"^\s*(?:\d+[\.\)]\s*|\-\s*|\*\s*|label\s*[:\-]\s*)", "", text, flags=re.IGNORECASE)

    # standardize separators
    lowered = text.lower().strip().strip(" .,:;")
    lowered = lowered.replace("-", " ").replace("_", " ")
    lowered = re.sub(r"\s+", " ", lowered)

    # direct contains/equality match
    for label in labels:
        norm_label = label.lower().replace("_", " ").replace("-", " ")
        if lowered == norm_label or norm_label in lowered:
            return label

    # numeric answers
    tokens = set(lowered.split())
    for idx, label in enumerate(labels, start=1):
        if str(idx) in tokens:
            return label

    return None


# -------------------------
# Metrics
# -------------------------
def compute_metrics(true_labels: List[str], pred_labels: List[str], labels: List[str]) -> Dict[str, object]:
    y_true = np.array(true_labels, dtype=object)
    y_pred = np.array(pred_labels, dtype=object)

    # UNKNOWN handling
    unknown_mask = (y_pred == "UNKNOWN")
    n_unknown = int(unknown_mask.sum())
    unknown_rate = float(n_unknown / len(y_pred)) if len(y_pred) else 0.0

    eval_mask = ~unknown_mask
    acc = float((y_true[eval_mask] == y_pred[eval_mask]).mean()) if eval_mask.any() else 0.0

    per_class: Dict[str, Dict[str, float]] = {}
    for label in labels:
        true_mask = (y_true == label)
        pred_mask = (y_pred == label)
        tp = int(np.logical_and(true_mask, pred_mask).sum())
        fp = int(np.logical_and(~true_mask, pred_mask).sum())
        fn = int(np.logical_and(true_mask, ~pred_mask).sum())
        support = int(true_mask.sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    macro_precision = float(np.mean([stats["precision"] for stats in per_class.values()])) if per_class else 0.0
    macro_recall = float(np.mean([stats["recall"] for stats in per_class.values()])) if per_class else 0.0
    macro_f1 = float(np.mean([stats["f1"] for stats in per_class.values()])) if per_class else 0.0

    # Confusion matrix (ignore UNKNOWN)
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true[eval_mask], y_pred[eval_mask]):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    confusion_matrix = {
        "labels": labels,
        "matrix": cm.tolist(),
        "rows_true_cols_pred": True,
    }

    # Critical error rates
    lookup = {label.lower(): label for label in labels}
    st = lookup.get("supported_true")
    ut = lookup.get("unsupported_true")
    sf = lookup.get("supported_false")

    def critical_rate(src: Optional[str], dst: Optional[str]) -> Optional[float]:
        if not src or not dst:
            return None
        denom = int((y_true == src).sum())
        if denom == 0:
            return None
        num = int(np.logical_and(y_true == src, y_pred == dst).sum())
        return num / denom

    metrics = {
        "n_samples": int(len(y_true)),
        "n_unknown_predictions": n_unknown,
        "unknown_rate": unknown_rate,
        "accuracy_excl_unknown": acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
        "critical_errors": {
            "unsupported_true_to_supported_true": critical_rate(ut, st),
            "supported_false_to_supported_true": critical_rate(sf, st),
        },
        "label_distribution": {
            "true": {lab: int((y_true == lab).sum()) for lab in labels},
            "pred": {lab: int((y_pred == lab).sum()) for lab in labels},
            "pred_UNKNOWN": n_unknown,
        },
    }
    return metrics


# -------------------------
# Main
# -------------------------
def main() -> None:
    args = parse_args()
    if args.debug:
        logger.setLevel(logging.DEBUG)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY or provide --api-key.")

    df = load_dataset(Path(args.input_file))
    ctx_col, hyp_col, lbl_col = resolve_columns(df)

    labels = args.labels
    logger.info("Loaded %d rows", len(df))

    client = OpenAI(api_key=api_key)

    max_rpm = max(args.max_requests_per_minute, 1)
    sleep_interval = 60.0 / max_rpm

    out_records = []
    pred_labels: List[str] = []
    true_labels: List[str] = []

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_jsonl_path = Path(args.raw_output_jsonl) if args.raw_output_jsonl else out_path.with_suffix(".raw.jsonl")

    # Prepare raw outputs file
    raw_f = raw_jsonl_path.open("w", encoding="utf-8")

    try:
        for i, row in enumerate(df.itertuples(index=False), start=0):
            # Extract columns safely
            row_dict = row._asdict() if hasattr(row, "_asdict") else dict(row._asdict())  # type: ignore
            context = str(row_dict[ctx_col])
            hypothesis = str(row_dict[hyp_col])
            true = str(row_dict.get(lbl_col, "UNKNOWN")) if lbl_col else "UNKNOWN"

            prompt = build_prompt(context=context, hypothesis=hypothesis, labels=labels)

            try:
                raw_text = call_openai(
                    client=client,
                    model=args.model,
                    system_prompt=args.system_prompt,
                    prompt=prompt,
                    max_output_tokens=64,
                )
            except Exception as exc:
                logger.error("OpenAI call failed at row %d: %s", i, exc)
                raw_text = ""

            # Save raw response JSONL (for inspection)
            raw_entry = {
                "row_index": i,
                "subject_id": row_dict.get("subject_id"),
                "hadm_id": row_dict.get("hadm_id"),
                "raw_response": raw_text,
            }
            raw_f.write(json.dumps(raw_entry, ensure_ascii=False) + "\n")

            # Normalize
            normalized = normalize_prediction(raw_text, labels)
            pred = normalized if normalized is not None else "UNKNOWN"

            pred_labels.append(pred)
            true_labels.append(true)

            out_records.append({
                "subject_id": row_dict.get("subject_id"),
                "hadm_id": row_dict.get("hadm_id"),
                "context": context,
                "statement": hypothesis,
                "label": true if true is not None else None,
                "gpt4o_raw": raw_text,
                "gpt4o_label": pred,
            })

            # Throttle
            time.sleep(sleep_interval)

    finally:
        raw_f.close()

    # Save predictions CSV
    df_out = pd.DataFrame(out_records)
    df_out.to_csv(out_path, index=False)
    logger.info("Saved predictions to %s", out_path)

    # Metrics
    metrics = compute_metrics(true_labels, pred_labels, labels)
    metrics_path = out_path.with_suffix(".metrics.json")
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", metrics_path)
    logger.info("Metrics summary: accuracy_excl_unknown=%.4f, macro_f1=%.4f, unknown_rate=%.4f",
                metrics["accuracy_excl_unknown"], metrics["macro_f1"], metrics["unknown_rate"])

    if args.debug:
        logger.debug("Showing first 5 predictions for inspection:")
        for rec in out_records[:5]:
            print("\n--- SAMPLE ---")
            print(f"Context: {rec['context'][:200]}...")
            print(f"Hypothesis: {rec['statement']}")
            print(f"True label: {rec['label']}")
            print(f"Raw output: {rec['gpt4o_raw']}")
            print(f"Normalized: {rec['gpt4o_label']}")


if __name__ == "__main__":
    main()
