"""Fine-tune a LLaMA 3 model for 4-way NLI classification."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
    LlamaTokenizer,
    set_seed,
)
from transformers.dynamic_module_utils import get_class_from_dynamic_module

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
except ImportError as exc:
    LoraConfig = None  # type: ignore
    get_peft_model = None  # type: ignore
    prepare_model_for_kbit_training = None  # type: ignore


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


MODEL_FAMILY_OVERRIDES: Dict[str, Dict[str, object]] = {
    "qwen": {"trust_remote_code": True, "padding_side": "left", "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "deepseek": {"trust_remote_code": True, "padding_side": "left", "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "meditron": {"trust_remote_code": False, "padding_side": "right", "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "mistral": {"trust_remote_code": True, "padding_side": "left", "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "vicuna": {"trust_remote_code": True, "padding_side": "left", "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune LLaMA 3 for NLI classification.")
    parser.add_argument("--train-file", required=True, help="Path to the training JSONL file.")
    parser.add_argument("--val-file", required=True, help="Path to the validation JSONL file.")
    parser.add_argument("--output-dir", required=True, help="Directory to save checkpoints and the final model.")
    parser.add_argument("--model-name", default="meta-llama/Llama-3.2-1B", help="Base model identifier.")
    parser.add_argument("--tokenizer-name", default=None, help="Optional tokenizer identifier (defaults to model-name).")
    parser.add_argument("--max-length", type=int, default=1024, help="Maximum sequence length.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--gradient-accumulation", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio for the learning rate scheduler.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Limit for total checkpoints to keep.")
    parser.add_argument("--logging-steps", type=int, default=50, help="Number of update steps between logs.")
    parser.add_argument("--eval-steps", type=int, default=200, help="Evaluation frequency (steps).")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing to save memory.")
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 training if available.")
    parser.add_argument("--fp16", action="store_true", help="Use float16 training if available.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code when loading models/tokenizers.")
    parser.add_argument(
        "--padding-side",
        choices=["left", "right"],
        default=None,
        help="Override tokenizer padding side (defaults based on model family).",
    )
    parser.add_argument("--use-lora", action="store_true", help="Enable LoRA adapters for fine-tuning.")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha scaling.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument(
        "--lora-target-modules",
        nargs="*",
        default=None,
        help="Names of modules to adapt with LoRA (defaults depend on model family).",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load the base model in 4-bit (QLoRA).")
    parser.add_argument(
        "--bnb-compute-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="Compute dtype for 4-bit quantized layers.",
    )
    parser.add_argument("--bnb-use-double-quant", action="store_true", help="Use double quantization for 4-bit weights.")
    parser.add_argument(
        "--bnb-quant-type",
        choices=["nf4", "fp4"],
        default="nf4",
        help="Quantization type for 4-bit weights.",
    )
    return parser.parse_args()


def resolve_model_overrides(model_name: str, explicit_trust: bool, explicit_padding: str | None) -> Dict[str, object]:
    name_lower = model_name.lower()
    overrides: Dict[str, object] = {}
    for key, values in MODEL_FAMILY_OVERRIDES.items():
        if key in name_lower:
            overrides.update(values)

    if explicit_trust:
        overrides["trust_remote_code"] = True
    if explicit_padding is not None:
        overrides["padding_side"] = explicit_padding

    overrides.setdefault("trust_remote_code", False)
    overrides.setdefault("padding_side", "right")
    overrides.setdefault("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"])
    return overrides


def load_dataset(path: Path) -> Dataset:
    records: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return Dataset.from_list(records)


def build_label_mapping(train_ds: Dataset, val_ds: Dataset) -> Dict[str, int]:
    labels = sorted(list(set(train_ds["label"]) | set(val_ds["label"])))
    return {label: idx for idx, label in enumerate(labels)}


def prepare_dataset(ds: Dataset, tokenizer, label2id: Dict[str, int], max_length: int) -> Dataset:
    def _format_text(example):
        text = f"Context:\n{example['context']}\n\nHypothesis:\n{example['statement']}"
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        encoded["labels"] = label2id[example["label"]]
        return encoded

    features = ds.map(_format_text, batched=False, remove_columns=ds.column_names)
    return features


def compute_metrics_builder(id2label: Dict[int, str]):
    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        accuracy = (preds == labels).mean()
        precision, recall, f1, support = {}, {}, {}, {}
        for idx, name in id2label.items():
            mask = labels == idx
            supp = mask.sum()
            support[name] = int(supp)
            if supp == 0:
                precision[name] = recall[name] = f1[name] = 0.0
                continue
            true_pos = ((preds == idx) & mask).sum()
            pred_pos = (preds == idx).sum()
            precision[name] = float(true_pos / pred_pos) if pred_pos else 0.0
            recall[name] = float(true_pos / supp) if supp else 0.0
            denom = precision[name] + recall[name]
            f1[name] = float(2 * precision[name] * recall[name] / denom) if denom else 0.0

        macro_precision = float(sum(precision.values()) / len(precision))
        macro_recall = float(sum(recall.values()) / len(recall))
        macro_f1 = float(sum(f1.values()) / len(f1))

        return {
            "accuracy": float(accuracy),
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
        }

    return _compute_metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.load_in_4bit and not args.use_lora:
        raise ValueError("4-bit loading is intended for parameter-efficient fine-tuning. Please enable --use-lora when using --load-in-4bit.")

    train_ds = load_dataset(Path(args.train_file))
    val_ds = load_dataset(Path(args.val_file))

    label2id = build_label_mapping(train_ds, val_ds)
    id2label = {idx: label for label, idx in label2id.items()}

    tokenizer_name = args.tokenizer_name or args.model_name
    overrides = resolve_model_overrides(tokenizer_name, args.trust_remote_code, args.padding_side)

    tokenizer_kwargs = {
        "trust_remote_code": overrides["trust_remote_code"],
    }
    if overrides["trust_remote_code"]:
        tokenizer_kwargs["use_fast"] = False
        tokenizer_kwargs["legacy"] = False

    try:
        tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        **tokenizer_kwargs,
    )
    except KeyError:
        logging.warning(
            "AutoTokenizer could not map config for %s; falling back to LlamaTokenizer.",
            tokenizer_name,
        )
        try:
            tokenizer = LlamaTokenizer.from_pretrained(
                tokenizer_name,
                use_fast=False,
                legacy=False,
                tokenizer_file="tokenizer.json",
            )
        except ImportError as err:
            raise ImportError(
                "Falling back to LlamaTokenizer requires the `protobuf` package. "
                "Install it with `pip install protobuf` and rerun."
            ) from err
        except OSError:
            # Retry without specifying tokenizer_file (expects tokenizer.model)
            tokenizer = LlamaTokenizer.from_pretrained(
                tokenizer_name,
                use_fast=False,
                legacy=False,
            )
        except Exception as err:
            raise RuntimeError(
                "Failed to load tokenizer for model. Consider updating `transformers` "
                "or installing required dependencies (sentencepiece, protobuf)."
            ) from err
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = overrides["padding_side"]

    tokenized_train = prepare_dataset(train_ds, tokenizer, label2id, args.max_length)
    tokenized_val = prepare_dataset(val_ds, tokenizer, label2id, args.max_length)

    base_config = AutoConfig.from_pretrained(args.model_name, trust_remote_code=overrides["trust_remote_code"])
    base_config.num_labels = len(label2id)
    base_config.id2label = id2label
    base_config.label2id = label2id
    if not hasattr(base_config, "qk_head_dim"):
        qk_dim = getattr(base_config, "qk_rope_head_dim", None) or getattr(base_config, "qk_nope_head_dim", None)
        if qk_dim is None and hasattr(base_config, "v_head_dim"):
            qk_dim = base_config.v_head_dim
        if qk_dim is not None:
            setattr(base_config, "qk_head_dim", qk_dim)
    existing_quant = getattr(base_config, "quantization_config", None)

    bnb_config = None
    use_bitsandbytes = False
    if existing_quant is not None:
        logging.info(
            "Model %s ships with quantization config %s.",
            args.model_name,
            type(existing_quant).__name__,
        )
        if args.load_in_4bit:
            logging.warning(
                "Model %s already has quantization config %s; ignoring --load-in-4bit",
                args.model_name,
                type(existing_quant).__name__,
            )
        load_in_4bit = False
    elif args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, args.bnb_compute_dtype),
            bnb_4bit_use_double_quant=args.bnb_use_double_quant,
            bnb_4bit_quant_type=args.bnb_quant_type,
        )
        use_bitsandbytes = True

    def _load_sequence_classifier(model_name: str):
        load_kwargs = dict(
            trust_remote_code=overrides["trust_remote_code"],
            config=base_config,
        )
        if use_bitsandbytes:
            load_kwargs["quantization_config"] = bnb_config
            load_kwargs["device_map"] = "auto"
        return AutoModelForSequenceClassification.from_pretrained(model_name, **load_kwargs)

    try:
        model = _load_sequence_classifier(args.model_name)
    except ValueError as err:
        if "Unrecognized configuration class" not in str(err):
            raise
        auto_map = getattr(base_config, "auto_map", {}) or {}
        target = auto_map.get("AutoModelForSequenceClassification")
        if not target:
            raise RuntimeError(
                "This checkpoint does not provide an AutoModelForSequenceClassification implementation."
            ) from err
        model_cls = get_class_from_dynamic_module(
            target,
            args.model_name,
            trust_remote_code=overrides["trust_remote_code"],
        )
        load_kwargs = dict(
            trust_remote_code=overrides["trust_remote_code"],
            config=base_config,
        )
        if use_bitsandbytes:
            load_kwargs["quantization_config"] = bnb_config
            load_kwargs["device_map"] = "auto"
        model = model_cls.from_pretrained(args.model_name, **load_kwargs)

    lora_used = False
    if args.use_lora:
        if LoraConfig is None or get_peft_model is None:
            raise ImportError("peft is required for LoRA fine-tuning. Install it with `pip install peft`." )
        target_modules = args.lora_target_modules or overrides["lora_targets"]
        if args.load_in_4bit:
            if prepare_model_for_kbit_training is None:
                raise ImportError("peft.prepare_model_for_kbit_training is required for QLoRA. Update peft package.")
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=args.gradient_checkpointing,
            )
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="SEQ_CLS",
            target_modules=target_modules,
            modules_to_save=["score"],
        )
        model = get_peft_model(model, lora_config)
        try:
            model.print_trainable_parameters()
        except AttributeError:
            pass
        lora_used = True

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if args.fp16 and args.bf16:
        raise ValueError("Specify at most one of --fp16 or --bf16.")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="steps",
        save_strategy="steps",
        save_steps=args.eval_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        report_to=[],
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_builder(id2label),
    )

    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    effective_load_in_4bit = use_bitsandbytes
    label_map_payload = {
        "label2id": label2id,
        "id2label": id2label,
        "base_model_name": args.model_name,
        "tokenizer_padding_side": overrides["padding_side"],
        "trust_remote_code": overrides["trust_remote_code"],
        "tokenizer_name": tokenizer_name,
        "max_length": args.max_length,
        "use_lora": lora_used,
        "lora_r": args.lora_r if lora_used else None,
        "lora_alpha": args.lora_alpha if lora_used else None,
        "lora_dropout": args.lora_dropout if lora_used else None,
        "lora_target_modules": (args.lora_target_modules or overrides["lora_targets"]) if lora_used else None,
        "lora_modules_to_save": ["score"] if lora_used else None,
        "load_in_4bit": effective_load_in_4bit,
        "bnb_compute_dtype": args.bnb_compute_dtype if effective_load_in_4bit else None,
        "bnb_4bit_use_double_quant": args.bnb_use_double_quant if effective_load_in_4bit else None,
        "bnb_4bit_quant_type": args.bnb_quant_type if effective_load_in_4bit else None,
    }
    with open(Path(args.output_dir) / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label_map_payload, f, indent=2)

    metrics = trainer.evaluate(tokenized_val)
    logging.info("Validation metrics: %s", metrics)


if __name__ == "__main__":
    main()
