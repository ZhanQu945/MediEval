#!/usr/bin/env python
"""CoRFu (Contrastive Reliability Fine-tuning) experimental suite.

This script trains LoRA adapters for several preference-learning scenarios using
Hugging Face transformers, trl, and peft. It implements a custom CoRFuTrainer
that extends trl.DPOTrainer with an asymmetric penalty on negative preference
logits. The suite runs:

  • Baseline DPO on the full dataset.
  • CoRFu ablations on filtered subsets (Q1 vs Q2/3/4, Q1 vs mixed).
  • Three-step curriculum (Q1 vs Q2 → Q1 vs Q3 → Q1 vs Q4).

Each run saves LoRA adapters under output_root/run_name and logs evaluation
metrics (accuracy, macro precision/recall/F1, per-class metrics, critical
errors) to evaluation_log.jsonl inside the run directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaTokenizer,
    set_seed,
)
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from trl import DPOTrainer
from trl.trainer.dpo_config import DPOConfig


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@dataclass
class ExperimentConfig:
    name: str
    dataset_filter: str
    use_corfu: bool
    lambda_penalty: float = 1.0
    curriculum_steps: Optional[List[str]] = field(default=None)


EXPERIMENTS: List[ExperimentConfig] = [
    ExperimentConfig(name="baseline_dpo_all", dataset_filter="all", use_corfu=False),
    ExperimentConfig(name="corfu_q1_q2", dataset_filter="q1_q2", use_corfu=True),
    ExperimentConfig(name="corfu_q1_q3", dataset_filter="q1_q3", use_corfu=True),
    ExperimentConfig(name="corfu_q1_q4", dataset_filter="q1_q4", use_corfu=True),
    ExperimentConfig(name="corfu_q1_qmixed", dataset_filter="q1_qmixed", use_corfu=True),
    ExperimentConfig(
        name="corfu_curriculum",
        dataset_filter="curriculum",
        use_corfu=True,
        curriculum_steps=["q1_q2", "q1_q3", "q1_q4"],
    ),
]

DEFAULT_LABELS = ["Supported_True", "Unsupported_True", "Supported_False", "Unsupported_False"]
PROMPT_HEADER = (
    "You are a medical natural language inference (NLI) classifier. Given a "
    "clinical context and a hypothesis statement, respond with exactly one of "
    "the following labels: Supported_True, Supported_False, Unsupported_True, "
    "Unsupported_False. Answer using only the label text."
)


def format_prompt(context: str, statement: str) -> str:
    return (
        f"{PROMPT_HEADER}\n\n"
        f"Context:\n{context}\n\n"
        f"Statement:\n{statement}\n\n"
        "Label:"
    )


def load_preference_dataset(path: Path) -> Dataset:
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        return load_dataset("json", data_files=str(path), split="train")
    if suffix == ".csv":
        return load_dataset("csv", data_files=str(path), split="train")
    if suffix in {".pkl", ".pickle"}:
        df = pd.read_pickle(path)
        return Dataset.from_pandas(df)
    if suffix == ".parquet":
        df = pd.read_parquet(path)
        return Dataset.from_pandas(df)
    raise ValueError(f"Unsupported dataset format: {path}")


def validate_label_space(ds: Dataset) -> None:
    """Ensure the preference dataset covers the four target NLI classes."""

    label_columns = [
        "chosen_label",
        "rejected_label",
        "label",
    ]
    observed: set[str] = set()
    for column in label_columns:
        if column in ds.column_names:
            observed.update(
                str(value)
                for value in ds[column]
                if value not in (None, "")
            )

    missing = [label for label in DEFAULT_LABELS if label not in observed]
    if missing:
        raise ValueError(
            "Preference dataset is missing required labels for 4-way classification: "
            + ", ".join(missing)
        )

    extras = sorted(label for label in observed if label not in DEFAULT_LABELS)
    if extras:
        logging.warning(
            "Preference dataset includes additional labels beyond the canonical four: %s",
            ", ".join(extras),
        )


def filter_dataset(ds: Dataset, mode: str) -> Dataset:
    if mode == "all":
        return ds
    if mode in {"q1_q2", "q1_q3", "q1_q4"}:
        mapping = {"q1_q2": ("q1", "q2"), "q1_q3": ("q1", "q3"), "q1_q4": ("q1", "q4")}
        q_chosen, q_rejected = mapping[mode]
        return ds.filter(lambda ex: ex.get("chosen_q") == q_chosen and ex.get("rejected_q") == q_rejected)
    if mode == "q1_qmixed":
        return ds.filter(lambda ex: ex.get("chosen_q") == "q1" and ex.get("rejected_q") != "q1")
    raise ValueError(f"Unsupported dataset filter: {mode}")


def sample_curriculum_splits(ds: Dataset, steps: List[str]) -> List[Dataset]:
    return [filter_dataset(ds, step) for step in steps]


class CoRFuTrainer(DPOTrainer):
    """DPO trainer with penalty on negative preference logits."""

    def __init__(self, *args, lambda_penalty: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_penalty = lambda_penalty

    def dpo_loss(
        self,
        chosen_logps,
        rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        loss_type: str = "sigmoid",
        model_output: Optional[Dict[str, torch.Tensor]] = None,
    ):
        losses, chosen_rewards, rejected_rewards = super().dpo_loss(
            chosen_logps,
            rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
            loss_type=loss_type,
            model_output=model_output,
        )

        if loss_type == "sigmoid" and self.lambda_penalty > 0:
            logits = self.beta * (
                (chosen_logps - ref_chosen_logps) - (rejected_logps - ref_rejected_logps)
            )
            penalty = self.lambda_penalty * (logits < 0).float() * (logits**2)
            losses = losses + penalty

        return losses, chosen_rewards, rejected_rewards


def load_tokenizer(model_name: str, tokenizer_name: Optional[str], trust_remote_code: bool):
    name = tokenizer_name or model_name
    kwargs = {"trust_remote_code": trust_remote_code}
    if trust_remote_code:
        kwargs["use_fast"] = False
        kwargs["legacy"] = False
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    except Exception:
        logging.warning("Falling back to LlamaTokenizer for %s", name)
        try:
            tokenizer = LlamaTokenizer.from_pretrained(name, use_fast=False, legacy=False, tokenizer_file="tokenizer.json")
        except Exception:
            tokenizer = LlamaTokenizer.from_pretrained(name, use_fast=False, legacy=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_backbone(
    model_name: str,
    tokenizer,
    trust_remote_code: bool,
    load_in_4bit: bool,
    bnb_compute_dtype: str,
    bnb_use_double_quant: bool,
    bnb_quant_type: str,
):
    base_config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if not hasattr(base_config, "qk_head_dim"):
        qk_dim = getattr(base_config, "qk_rope_head_dim", None) or getattr(base_config, "qk_nope_head_dim", None)
        if qk_dim is None and hasattr(base_config, "v_head_dim"):
            qk_dim = base_config.v_head_dim
        if qk_dim is not None:
            setattr(base_config, "qk_head_dim", qk_dim)
    existing_quant = getattr(base_config, "quantization_config", None)
    if isinstance(existing_quant, dict):
        logging.info(
            "Model %s has dict quantization config; removing to load weights in full precision.",
            model_name,
        )
        existing_quant = None
        base_config.quantization_config = None

    quant_config = None
    use_bitsandbytes = False
    if existing_quant is not None:
        logging.info(
            "Model %s ships with quantization config %s.",
            model_name,
            type(existing_quant).__name__,
        )
        if type(existing_quant).__name__.lower().startswith("finegrained"):
            logging.info("Removing builtin quantization config to load weights in full precision.")
            base_config.quantization_config = None
        else:
            if load_in_4bit:
                logging.warning(
                    "Model %s already has quantization config %s; ignoring --load-in-4bit",
                    model_name,
                    type(existing_quant).__name__,
                )
            base_config.quantization_config = existing_quant
            load_in_4bit = False
    elif load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, bnb_compute_dtype),
            bnb_4bit_use_double_quant=bnb_use_double_quant,
            bnb_4bit_quant_type=bnb_quant_type,
        )
        use_bitsandbytes = True

    def _load_with_class(model_id: str, *, quant_cfg, use_device_map: bool):
        kwargs = dict(trust_remote_code=trust_remote_code, config=base_config)
        if quant_cfg is not None:
            kwargs["quantization_config"] = quant_cfg
            if use_device_map:
                kwargs["device_map"] = "auto"
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    def _load_dynamic(model_id: str, *, quant_cfg, use_device_map: bool):
        auto_map = getattr(base_config, "auto_map", {}) or {}
        target = auto_map.get("AutoModelForCausalLM")
        if not target:
            return None
        model_cls = get_class_from_dynamic_module(target, model_id, trust_remote_code=trust_remote_code)
        kwargs = dict(trust_remote_code=trust_remote_code, config=base_config)
        if quant_cfg is not None:
            kwargs["quantization_config"] = quant_cfg
            if use_device_map:
                kwargs["device_map"] = "auto"
        return model_cls.from_pretrained(model_id, **kwargs)

    def _try_load(quant_cfg, use_device_map: bool):
        try:
            return _load_with_class(model_name, quant_cfg=quant_cfg, use_device_map=use_device_map)
        except ValueError as err:
            dynamic_model = _load_dynamic(model_name, quant_cfg=quant_cfg, use_device_map=use_device_map)
            if dynamic_model is None:
                raise err
            return dynamic_model

    try:
        model = _try_load(quant_config, use_bitsandbytes)
    except ValueError as err:
        err_msg = str(err).lower()
        if use_bitsandbytes and ("bitsandbytes" in err_msg or "quantized" in err_msg):
            logging.warning("4-bit loading failed (%s). Retrying without quantization.", err)
            quant_config = None
            use_bitsandbytes = False
            if hasattr(base_config, "quantization_config"):
                base_config.quantization_config = None
            model = _try_load(None, False)
        else:
            raise RuntimeError(f"Failed to load model {model_name}: {err}") from err

    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return model


def prepare_for_training(
    model,
    gradient_checkpointing: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: Optional[List[str]],
):
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if getattr(model, "is_loaded_in_4bit", False):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    return model


def compute_metrics(predictions: List[str], references: List[str], labels: List[str]) -> Dict[str, object]:
    cleaned_refs = [ref if ref not in (None, "") else "UNKNOWN" for ref in references]
    cleaned_preds = [pred if pred not in (None, "") else "UNKNOWN" for pred in predictions]

    y_true = np.array(cleaned_refs, dtype=object)
    y_pred = np.array(cleaned_preds, dtype=object)

    if not labels:
        labels = sorted({str(val) for val in y_true if val != "UNKNOWN"})
    if any(val == "UNKNOWN" for val in y_true) or any(val == "UNKNOWN" for val in y_pred):
        labels = list(dict.fromkeys(list(labels) + ["UNKNOWN"]))

    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0

    per_class: Dict[str, Dict[str, float]] = {}
    for label in labels:
        true_mask = y_true == label
        pred_mask = y_pred == label
        tp = int(np.logical_and(true_mask, pred_mask).sum())
        fp = int(np.logical_and(~true_mask, pred_mask).sum())
        fn = int(np.logical_and(true_mask, ~pred_mask).sum())
        support = int(true_mask.sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        denom = precision + recall
        f1 = 2 * precision * recall / denom if denom else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    macro_precision = float(np.mean([stats["precision"] for stats in per_class.values()]))
    macro_recall = float(np.mean([stats["recall"] for stats in per_class.values()]))
    macro_f1 = float(np.mean([stats["f1"] for stats in per_class.values()]))

    lookup = {label.lower(): label for label in labels}
    st = lookup.get("supported_true")
    ut = lookup.get("unsupported_true")
    sf = lookup.get("supported_false")

    def critical_rate(src: Optional[str], tgt: Optional[str]) -> Optional[float]:
        if src is None or tgt is None:
            return None
        denom = int((y_true == src).sum())
        if denom == 0:
            return None
        num = int(np.logical_and(y_true == src, y_pred == tgt).sum())
        return num / denom

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "critical_errors": {
            "unsupported_true_to_supported_true": critical_rate(ut, st),
            "supported_false_to_supported_true": critical_rate(sf, st),
        },
    }


def build_eval_dataframe(ds: Dataset) -> pd.DataFrame:
    unique_records: Dict[tuple, Dict[str, object]] = {}
    for ex in ds:
        context = str(ex.get("context", ""))
        statement = str(ex.get("statement", ""))
        prompt = ex.get("prompt")
        if not prompt:
            prompt = format_prompt(context, statement)
        label = ex.get("chosen_label") or ex.get("label") or ex.get("chosen")
        key = (context, statement)
        if key in unique_records:
            continue
        unique_records[key] = {
            "context": context,
            "statement": statement,
            "prompt": prompt,
            "label": str(label) if label not in (None, "") else "UNKNOWN",
        }
    if not unique_records:
        raise ValueError("No evaluation records could be constructed from the dataset.")
    return pd.DataFrame(unique_records.values())


def save_metrics(
    metrics: Dict[str, object],
    output_dir: Path,
    run_name: str,
    split_name: str,
    unified_log: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    unified_log.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_name": run_name,
        "split": split_name,
        "metrics": metrics,
    }
    per_run_log = output_dir / "evaluation_log.jsonl"
    line = json.dumps(record) + "\n"
    with per_run_log.open("a", encoding="utf-8") as handle:
        handle.write(line)
    with unified_log.open("a", encoding="utf-8") as handle:
        handle.write(line)
    logging.info(
        "Metrics appended to %s and %s (split=%s)",
        per_run_log,
        unified_log,
        split_name,
    )


def evaluate_adapters(
    model_name: str,
    adapter_dir: Path,
    tokenizer,
    eval_df: pd.DataFrame,
    label_space: Optional[List[str]] = None,
    split_name: str = "eval",
    unified_log: Optional[Path] = None,
):
    logging.info("Evaluating adapters from %s on split=%s", adapter_dir, split_name)
    base_model = load_backbone(
        model_name=model_name,
        tokenizer=tokenizer,
        trust_remote_code=True,
        load_in_4bit=False,
        bnb_compute_dtype="float16",
        bnb_use_double_quant=False,
        bnb_quant_type="nf4",
    )
    base_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    base_model.to("cuda" if torch.cuda.is_available() else "cpu")
    base_model.eval()

    canonical_labels = list(DEFAULT_LABELS)
    if label_space:
        for label in label_space:
            if label not in canonical_labels:
                canonical_labels.append(label)

    def normalize_prediction(text: str) -> str:
        if not text:
            return "UNKNOWN"
        stripped = text.strip()
        lower = stripped.lower()
        stripped_basic = stripped.strip(".:;!\n\t ")
        normalized_variants = {
            stripped,
            stripped_basic,
            stripped_basic.replace("_", " "),
            stripped_basic.replace(" ", "_"),
        }
        lookup = {}
        for label in canonical_labels:
            base_lower = label.lower()
            space_lower = label.replace("_", " ").lower()
            lookup[base_lower] = label
            lookup[space_lower] = label
        for variant in normalized_variants:
            key = variant.lower()
            if key in lookup:
                return lookup[key]
        for label_lower, label in lookup.items():
            if label_lower in lower:
                return label
        tokens = stripped.split()
        if tokens:
            first = tokens[0].lower()
            if first in lookup:
                return lookup[first]
        return stripped

    preds = []
    gold = []
    for _, row in eval_df.iterrows():
        prompt = row.get("prompt")
        if not prompt:
            prompt = format_prompt(str(row.get("context", "")), str(row.get("statement", "")))
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(base_model.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = base_model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                return_dict_in_generate=True,
            )
        sequences = generated.sequences
        input_len = inputs["input_ids"].shape[-1]
        output_ids = sequences[0][input_len:]
        decoded = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

        preds.append(normalize_prediction(decoded))
        label_value = row.get("label")
        gold.append(label_value if label_value not in (None, "") else "UNKNOWN")

    metrics = compute_metrics(preds, gold, canonical_labels)
    unified_target = unified_log or (adapter_dir.parent / "corfu_evaluation_log.jsonl")
    save_metrics(metrics, adapter_dir, adapter_dir.name, split_name, unified_target)


def run_experiment(
    cfg: ExperimentConfig,
    dataset_splits: Dict[str, Optional[Dataset]],
    tokenizer,
    model_name: str,
    tokenizer_name: Optional[str],
    output_root: Path,
    trainer_kwargs: Dict,
    corfu_lambda: float,
):
    run_dir = output_root / cfg.name
    if run_dir.exists():
        logging.info("Removing existing run directory %s for fresh training.", run_dir)
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    unified_log = output_root / "corfu_evaluation_log.jsonl"

    train_dataset = dataset_splits.get("train")
    if train_dataset is None or len(train_dataset) == 0:
        raise ValueError("Training split is empty. Ensure build_preference_pairs produced train data.")

    if cfg.dataset_filter == "curriculum":
        splits = sample_curriculum_splits(train_dataset, cfg.curriculum_steps or [])
    else:
        splits = [filter_dataset(train_dataset, cfg.dataset_filter)]

    model = None
    for idx, split in enumerate(splits):
        logging.info("[%s] Step %d/%d with %d samples", cfg.name, idx + 1, len(splits), len(split))

        dpo_cfg = DPOConfig(
            output_dir=str(run_dir),
            per_device_train_batch_size=trainer_kwargs["per_device_train_batch_size"],
            per_device_eval_batch_size=trainer_kwargs["per_device_eval_batch_size"],
            gradient_accumulation_steps=trainer_kwargs["gradient_accumulation_steps"],
            num_train_epochs=trainer_kwargs["num_train_epochs"],
            learning_rate=trainer_kwargs["learning_rate"],
            warmup_ratio=trainer_kwargs["warmup_ratio"],
            logging_steps=trainer_kwargs["logging_steps"],
            beta=trainer_kwargs["beta"],
            remove_unused_columns=False,
            report_to=trainer_kwargs.get("report_to", []),
            gradient_checkpointing=trainer_kwargs["gradient_checkpointing"],
            bf16=False,
            fp16=torch.cuda.is_available(),
        )

        if model is None:
            model = load_backbone(
                model_name=model_name,
                tokenizer=tokenizer,
                trust_remote_code=trainer_kwargs["trust_remote_code"],
                load_in_4bit=trainer_kwargs["load_in_4bit"],
                bnb_compute_dtype=trainer_kwargs["bnb_compute_dtype"],
                bnb_use_double_quant=trainer_kwargs["bnb_use_double_quant"],
                bnb_quant_type=trainer_kwargs["bnb_quant_type"],
            )
            model = prepare_for_training(
                model,
                gradient_checkpointing=trainer_kwargs["gradient_checkpointing"],
                lora_r=trainer_kwargs["lora_r"],
                lora_alpha=trainer_kwargs["lora_alpha"],
                lora_dropout=trainer_kwargs["lora_dropout"],
                target_modules=trainer_kwargs["lora_target_modules"],
            )
        else:
            logging.info("Reusing adapters from previous curriculum stage.")

        trainer_cls = CoRFuTrainer if cfg.use_corfu else DPOTrainer
        trainer_kwargs_common = dict(
            model=model,
            ref_model=None,
            args=dpo_cfg,
            train_dataset=split,
            eval_dataset=None,
            processing_class=tokenizer,
        )
        if cfg.use_corfu:
            trainer = trainer_cls(lambda_penalty=corfu_lambda, **trainer_kwargs_common)
        else:
            trainer = trainer_cls(**trainer_kwargs_common)
        trainer.train()
        model = trainer.model

    logging.info("Saving adapters for %s", cfg.name)
    trainer.save_model(str(run_dir))

    available_eval_splits: Dict[str, Dataset] = {}
    for split_name in ("val", "test"):
        split_ds = dataset_splits.get(split_name)
        if split_ds is None or len(split_ds) == 0:
            continue
        filtered = filter_dataset(split_ds, cfg.dataset_filter)
        if len(filtered) == 0:
            logging.info("No %s samples for %s; skipping evaluation on this split.", split_name, cfg.name)
            continue
        available_eval_splits[split_name] = filtered

    if not available_eval_splits:
        logging.warning(
            "No validation/test splits available for %s; evaluating on training split instead.",
            cfg.name,
        )
        fallback_ds = filter_dataset(train_dataset, cfg.dataset_filter)
        if len(fallback_ds) == 0:
            logging.warning("Training split empty after filtering; skipping evaluation entirely for %s.", cfg.name)
            return
        available_eval_splits["train"] = fallback_ds

    for split_name, split_ds in available_eval_splits.items():
        eval_df = build_eval_dataframe(split_ds)
        label_space = sorted({str(lbl) for lbl in eval_df["label"].dropna().unique()}) or DEFAULT_LABELS
        evaluate_adapters(
            model_name,
            run_dir,
            tokenizer,
            eval_df,
            label_space,
            split_name=split_name,
            unified_log=unified_log,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Run CoRFu experiments with LoRA.")
    parser.add_argument("--preference-dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("corfu_runs"))
    parser.add_argument("--model-name", default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--tokenizer-name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambda-penalty", type=float, default=1.0)
    parser.add_argument("--max-experiments", type=int, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--lora-target-modules", nargs="*", default=None)
    parser.add_argument("--bnb-compute-dtype", default="float16")
    parser.add_argument("--bnb-use-double-quant", action="store_true")
    parser.add_argument("--bnb-quant-type", default="nf4")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--report-to", nargs="*", default=[])
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    dataset = load_preference_dataset(args.preference_dataset)
    validate_label_space(dataset)
    tokenizer = load_tokenizer(args.model_name, args.tokenizer_name, args.trust_remote_code)

    split_field = "split" if "split" in dataset.column_names else None

    def select_split(name: str) -> Optional[Dataset]:
        if split_field is None:
            return dataset if name == "train" else None
        return dataset.filter(lambda ex: ex[split_field] == name)

    dataset_splits: Dict[str, Optional[Dataset]] = {}
    for name in ("train", "val", "test"):
        subset = select_split(name)
        dataset_splits[name] = subset if subset is not None and len(subset) > 0 else None

    if dataset_splits.get("train") is None:
        raise ValueError(
            "Preference dataset must contain a 'train' split. Rerun build_preference_pairs with --split train=..."
        )

    required_fields = {
        "prompt",
        "chosen",
        "rejected",
        "chosen_q",
        "rejected_q",
        "chosen_label",
        "rejected_label",
        "context",
        "statement",
    }
    missing_fields = [field for field in required_fields if field not in dataset.column_names]
    if missing_fields:
        raise KeyError(
            "Preference dataset is missing required columns: "
            + ", ".join(missing_fields)
            + ". Expected prompt/chosen/rejected with quality annotations."
        )

    trainer_kwargs = dict(
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        beta=args.beta,
        load_in_4bit=args.load_in_4bit,
        bnb_compute_dtype=args.bnb_compute_dtype,
        bnb_use_double_quant=args.bnb_use_double_quant,
        bnb_quant_type=args.bnb_quant_type,
        gradient_checkpointing=args.gradient_checkpointing,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        trust_remote_code=args.trust_remote_code,
        report_to=args.report_to,
    )

    experiments = EXPERIMENTS[: args.max_experiments] if args.max_experiments else EXPERIMENTS
    for cfg in experiments:
        logging.info("=== Running experiment: %s ===", cfg.name)
        run_experiment(
            cfg,
            dataset_splits,
            tokenizer,
            args.model_name,
            args.tokenizer_name,
            args.output_root,
            trainer_kwargs,
            args.lambda_penalty,
        )
        logging.info("=== Finished experiment: %s ===", cfg.name)


if __name__ == "__main__":
    main()
