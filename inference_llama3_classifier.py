"""Run inference with a fine-tuned LLaMA 3 classifier on an NLI dataset."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # BitsAndBytesConfig is optional (only needed for 4-bit models)
    BitsAndBytesConfig = None  # type: ignore


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned LLaMA classifier on NLI data.")
    parser.add_argument("--model-dir", required=True, help="Directory containing the fine-tuned model.")
    parser.add_argument("--test-file", required=True, help="Path to the test JSONL file.")
    parser.add_argument("--output-csv", required=True, help="Destination CSV for predictions.")
    parser.add_argument("--max-length", type=int, default=1024, help="Maximum sequence length for tokenization.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for inference.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Computation device.")
    parser.add_argument("--tokenizer-name", default=None, help="Optional Hugging Face tokenizer identifier.")
    parser.add_argument("--base-model", default=None, help="Override base model identifier (for LoRA adapters).")
    return parser.parse_args()


def select_device(preference: str) -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device("mps")
    return torch.device("cpu")


def load_dataset(path: Path) -> Dataset:
    records = [json.loads(line) for line in path.open("r", encoding="utf-8")]
    return Dataset.from_list(records)


def compute_metrics(preds: np.ndarray, labels: np.ndarray, id2label: Dict[int, str]) -> Dict[str, float]:
    accuracy = float((preds == labels).mean())
    per_class = {}
    for idx, label_name in id2label.items():
        mask = labels == idx
        supp = mask.sum()
        if supp == 0:
            per_class[label_name] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
            continue
        tp = ((preds == idx) & mask).sum()
        pred_pos = (preds == idx).sum()
        precision = float(tp / pred_pos) if pred_pos else 0.0
        recall = float(tp / supp) if supp else 0.0
        denom = precision + recall
        f1 = float(2 * precision * recall / denom) if denom else 0.0
        per_class[label_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(supp),
        }

    macro_precision = float(sum(stats["precision"] for stats in per_class.values()) / len(per_class))
    macro_recall = float(sum(stats["recall"] for stats in per_class.values()) / len(per_class))
    macro_f1 = float(sum(stats["f1"] for stats in per_class.values()) / len(per_class))

    label_lookup = {v.lower(): k for k, v in id2label.items()}
    st_idx = label_lookup.get("supported_true")
    ut_idx = label_lookup.get("unsupported_true")
    sf_idx = label_lookup.get("supported_false")

    def critical_rate(source_idx: int | None, target_idx: int | None) -> float | None:
        if source_idx is None or target_idx is None:
            return None
        mask = labels == source_idx
        denom = mask.sum()
        if denom == 0:
            return None
        num = ((preds == target_idx) & mask).sum()
        return float(num / denom)

    critical_metrics = {
        "unsupported_true_to_supported_true": critical_rate(ut_idx, st_idx),
        "supported_false_to_supported_true": critical_rate(sf_idx, st_idx),
    }

    metrics = {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "critical_errors": critical_metrics,
    }
    return metrics


def main() -> None:
    args = parse_args()

    device = select_device(args.device)
    logging.info("Using device: %s", device)

    model_dir = Path(args.model_dir)
    label_map_path = model_dir / "label_mapping.json"
    if not label_map_path.exists():
        raise FileNotFoundError(f"label_mapping.json not found in {model_dir}")
    with label_map_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    label2id = {k: int(v) for k, v in mapping["label2id"].items()}
    id2label = {int(k): v for k, v in mapping["id2label"].items()}
    num_labels = len(label2id)

    tokenizer_source = args.tokenizer_name or mapping.get("tokenizer_name") or model_dir
    trust_remote_code = bool(mapping.get("trust_remote_code", False))
    tokenizer_kwargs = {"trust_remote_code": trust_remote_code}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                "Tokenizer has neither pad_token nor eos_token defined. Provide a tokenizer with padding support."
            )
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None and tokenizer.pad_token is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    padding_side = mapping.get("tokenizer_padding_side")
    if padding_side:
        tokenizer.padding_side = padding_side

    base_model_name = args.base_model or mapping.get("base_model_name")
    use_lora = bool(mapping.get("use_lora", False))
    load_in_4bit = bool(mapping.get("load_in_4bit", False))

    base_config = None
    if base_model_name:
        base_config = AutoConfig.from_pretrained(base_model_name, trust_remote_code=trust_remote_code)
        base_config.num_labels = num_labels
        base_config.id2label = id2label
        base_config.label2id = label2id
        if tokenizer.pad_token_id is not None:
            base_config.pad_token_id = tokenizer.pad_token_id

    model_kwargs = {"trust_remote_code": trust_remote_code}
    quant_config = None
    if load_in_4bit:
        if BitsAndBytesConfig is None:
            raise ImportError("BitsAndBytesConfig is required for 4-bit models. Update transformers/bitsandbytes installation.")
        if device.type != "cuda":
            logging.warning("4-bit quantization requested but device %s is not CUDA; falling back to full precision.", device)
        else:
            compute_dtype_name = mapping.get("bnb_compute_dtype", "float16")
            compute_dtype = getattr(torch, compute_dtype_name, torch.float16)
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=bool(mapping.get("bnb_4bit_use_double_quant", False)),
                bnb_4bit_quant_type=mapping.get("bnb_4bit_quant_type", "nf4"),
            )
            device_id = device.index if device.index is not None else 0
            model_kwargs["quantization_config"] = quant_config
            model_kwargs["device_map"] = {"": f"cuda:{device_id}"}

    if quant_config is None:
        if device.type == "cuda":
            model_kwargs["torch_dtype"] = torch.float16
        elif device.type == "mps":
            model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = torch.float32

    if use_lora:
        if base_model_name is None:
            raise ValueError("LoRA adapter specified but base model name is missing. Provide --base-model or ensure label_mapping.json has base_model_name.")
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError("This model was trained with LoRA adapters. Install peft to load them (pip install peft).") from exc

        logging.info("Loading base model %s for LoRA adapters", base_model_name)
        if base_config is None:
            base_config = AutoConfig.from_pretrained(base_model_name, trust_remote_code=trust_remote_code)
            base_config.num_labels = num_labels
            base_config.id2label = id2label
            base_config.label2id = label2id
        base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            config=base_config,
            **model_kwargs,
        )
        if tokenizer.pad_token_id is not None:
            base_model.config.pad_token_id = tokenizer.pad_token_id
        model = PeftModel.from_pretrained(base_model, model_dir)
        if tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id
        if quant_config is None:
            model.to(device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, **model_kwargs)
        if tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id
        if quant_config is None:
            model.to(device)
    model.eval()

    test_ds = load_dataset(Path(args.test_file))

    def preprocess(example):
        text = f"Context:\n{example['context']}\n\nHypothesis:\n{example['statement']}"
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )
        encoded["labels"] = label2id.get(example["label"], -1)
        encoded["text"] = text
        return encoded

    encoded_ds = test_ds.map(preprocess, batched=False)

    columns_to_remove = [col for col in ["text", "context", "statement", "label"] if col in encoded_ds.column_names]
    model_inputs = encoded_ds.remove_columns(columns_to_remove)
    def collate_fn(features):
        batch = {}
        for key in model_inputs.column_names:
            batch[key] = torch.tensor([f[key] for f in features])
        return batch

    dataloader = torch.utils.data.DataLoader(
        model_inputs,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
    )

    all_preds: List[int] = []
    all_labels: List[int] = []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        with torch.no_grad():
            outputs = model(**batch)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds_np = np.concatenate(all_preds)
    all_labels_np = np.concatenate(all_labels)
    metrics = compute_metrics(all_preds_np, all_labels_np, id2label)
    logging.info("Test metrics: %s", metrics)

    decoded_preds = [id2label[int(idx)] for idx in all_preds_np]
    records = test_ds.to_pandas().copy()
    records["predicted_label"] = decoded_preds
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(args.output_csv, index=False)
    logging.info("Saved predictions to %s", args.output_csv)

    log_entry = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "model_dir": str(model_dir),
        "tokenizer": tokenizer_source if isinstance(tokenizer_source, (str, Path)) else str(tokenizer_source),
        "output_csv": str(args.output_csv),
        "metrics": metrics,
    }
    log_path = Path("inference_metrics_log.jsonl")
    try:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(log_entry) + "\n")
        logging.info("Appended metrics to %s", log_path)
    except OSError as err:
        logging.warning("Failed to append metrics to %s: %s", log_path, err)


if __name__ == "__main__":
    main()
