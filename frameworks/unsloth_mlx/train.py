"""Train Unsloth's native MLX DPO on the lab's merged text-only Qwen3.5."""

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path
from typing import cast

import mlx.core as mx
import torch
from mlx.utils import tree_flatten
from mlx_lm.utils import MODEL_REMAPPING
from transformers import AutoTokenizer
from unsloth_zoo.mlx.loader import FastMLXModel
from unsloth_zoo.mlx.preference import (
    resolve_preference_length_policy,
    tokenize_preference_row,
)
from unsloth_zoo.mlx.trainer import MLXDPOConfig, MLXDPOTrainer

from posttrain.data import read_rows, save_json, sha256, shared_groups


def examples(tokenizer, rows, expected, config):
    policy = resolve_preference_length_policy(
        "dpo", config, max_seq_length=2048, tokenizer=tokenizer
    )
    data = []
    for row, digest in zip(rows, expected, strict=True):
        prompt = tokenizer.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ex = {
            "prompt": prompt,
            "chosen": row["chosen"] + tokenizer.eos_token,
            "rejected": row["rejected"] + tokenizer.eos_token,
        }
        item = tokenize_preference_row(tokenizer, ex, length_policy=policy)
        raw = json.dumps(
            [item.chosen_prompt_ids, item.chosen_ids, item.rejected_ids],
            separators=(",", ":"),
        ).encode()
        if (
            item.chosen_prompt_ids != item.rejected_prompt_ids
            or hashlib.sha256(raw).hexdigest() != digest
        ):
            raise ValueError(f"{row['id']}: token IDs differ from the lab")
        data.append(ex)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "train", "valid", "protocol", "initial-adapter", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--eval-every", type=int, default=84)
    args = parser.parse_args()
    if args.eval_every < 1:
        parser.error("--eval-every must be positive")
    start = time.monotonic()
    protocol = json.loads(args.protocol.read_text())
    train, valid = read_rows(args.train), read_rows(args.valid)
    if shared_groups(train, valid):
        raise ValueError("Train and validation groups overlap")
    for split in ("train", "valid"):
        if protocol[split]["sha256"] != sha256(getattr(args, split)):
            raise ValueError(f"{split} pairs changed")
    order = json.loads((args.initial_adapter / "order.json").read_text())["epochs"]
    if not order or any(sorted(epoch) != list(range(len(train))) for epoch in order):
        raise ValueError("Each epoch must contain every pair exactly once")
    for epoch, indices in enumerate(order):
        generator = torch.Generator().manual_seed(42 + epoch)
        if torch.randperm(len(train), generator=generator).tolist() != indices:
            raise ValueError(
                f"Unsloth torch_randperm differs from TRL at epoch {epoch}"
            )
    steps = len(order) * len(train)
    args.out.mkdir(parents=True, exist_ok=False)
    config = MLXDPOConfig(
        output_dir=str(args.out / "adapter"),
        max_seq_length=2048,
        max_length=2048,
        max_prompt_length=2048,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=steps,
        num_train_epochs=len(order),
        warmup_steps=0,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        optim="adamw",
        beta=0.1,
        weight_decay=0.0,
        max_grad_norm=1.0,
        seed=42,
        logging_steps=min(14, len(train)),
        eval_steps=args.eval_every,
        save_steps=0,
        dataset_order="torch_randperm",
        gradient_checkpointing=False,
        compile_auto_tune=False,
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=1,
    )
    # mlx-lm names its Qwen3.5 text implementation qwen3_5. The HF text checkpoint uses this alias.
    MODEL_REMAPPING.setdefault("qwen3_5_text", "qwen3_5")
    model, _ = FastMLXModel.from_pretrained(
        str(args.model.resolve()),
        dtype="bfloat16",
        text_only=True,
        load_in_4bit=False,
        load_in_16bit=True,
        max_seq_length=2048,
        random_state=42,
    )
    model = FastMLXModel.get_peft_model(
        model,
        r=8,
        lora_alpha=16,
        lora_dropout=0,
        target_modules="all-linear",
        random_state=42,
        use_gradient_checkpointing=False,
    )
    # Both trainers start from the same LoRA parameter values, including the random A matrices.
    initial = mx.load(str(args.initial_adapter / "adapter_model.safetensors"))
    if not isinstance(initial, dict):
        raise TypeError("Expected a safetensors mapping of PEFT weights")
    parameters = cast(
        list[tuple[str, mx.array]], tree_flatten(model.trainable_parameters())
    )
    updates = []
    for name, value in parameters:
        layer, side = name.removeprefix("language_model.").rsplit(".", 1)
        leaf = {"lora_a": "lora_A.weight", "lora_b": "lora_B.weight"}[side]
        tensor = initial.pop(f"base_model.model.{layer}.{leaf}").T
        if tensor.shape != value.shape:
            raise ValueError(f"{name}: incompatible initial LoRA tensor")
        updates.append((name, tensor))
    if initial:
        raise ValueError(f"Unmatched initial tensors: {list(initial)}")
    model.load_weights(updates, strict=False)
    mx.eval(model.trainable_parameters())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pairs = examples(tokenizer, train, protocol["train"]["tokens"], config)
    heldout = examples(tokenizer, valid, protocol["valid"]["tokens"], config)
    weights = sum(x.size for _, x in parameters)
    if weights != 16232448:
        raise ValueError(f"Unexpected Qwen3.5-4B trainable parameter count: {weights}")
    trainer = MLXDPOTrainer(
        model=model,
        tokenizer=tokenizer,
        args=config,
        train_dataset=pairs,
        eval_dataset=heldout,
    )
    before_train = time.monotonic()
    trainer.train()
    mx.synchronize()
    elapsed = time.monotonic() - before_train
    if trainer.state.global_step != steps:
        raise ValueError(f"Finished {trainer.state.global_step} of {steps} steps")
    trainer.save_model(str(args.out / "adapter"))
    save_json(
        args.out / "run.json",
        {
            "backend": "unsloth-zoo/MLXDPOTrainer",
            "unsloth_zoo": version("unsloth-zoo"),
            "mlx": version("mlx"),
            "model": str(args.model),
            "train_sha256": sha256(args.train),
            "valid_sha256": sha256(args.valid),
            "steps": steps,
            "eval_every": args.eval_every,
            "precompute_reference": True,
            "epochs": len(order),
            "rank": 8,
            "trainable_parameters": weights,
            "beta": 0.1,
            "learning_rate": args.learning_rate,
            "train_seconds": elapsed,
            "wall_seconds": time.monotonic() - start,
            "mlx_peak_bytes": mx.get_peak_memory(),
            "history": trainer.state.log_history,
        },
    )


if __name__ == "__main__":
    main()
