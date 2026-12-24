"""Train a LoRA adapter on the lab's preference JSONL files."""

import argparse
import math
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from accelerate.data_loader import DataLoaderShard
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback, set_seed
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

from posttrain.data import save_json, sha256, shared_groups
from posttrain.dpo import read_pairs
from posttrain.encode import IGNORE, encode
from posttrain.models import load, stop_ids

TEMPLATE = {"enable_thinking": False}


def dataset(rows, method, tokenizer, stops, *, include_tool_calls=False) -> Dataset:
    examples = []
    for row in rows:
        if include_tool_calls:
            messages = row["messages"] + [
                {"role": "assistant", "content": row["chosen"]}
            ]
            ids, labels = encode(
                tokenizer, {**row, "messages": messages}, 2048, TEMPLATE, stops
            )
            examples.append({"input_ids": ids, "labels": labels})
            continue
        prompt = tokenizer.apply_chat_template(
            row["messages"],
            tools=row.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            **TEMPLATE,
        )
        example = {"prompt": prompt}
        prefix = tokenizer(prompt)["input_ids"]
        for side in ("chosen", "rejected") if method == "dpo" else ("chosen",):
            reply = row[side]
            messages = row["messages"] + [{"role": "assistant", "content": reply}]
            lab_ids, labels = encode(
                tokenizer,
                {**row, "messages": messages},
                2048,
                TEMPLATE,
                stops,
                only_last=True,
            )
            # TRL appends EOS to plain-text completions. Check its input against the lab mask.
            completion = reply + tokenizer.eos_token
            ids = tokenizer(prompt + completion)["input_ids"]
            expected = [label for label in labels if label != IGNORE]
            if (
                ids != prefix + expected
                or prefix != lab_ids[: labels.index(expected[0])]
            ):
                raise ValueError(
                    f"{row['id']}: {side} tokenization differs from the lab"
                )
            example[side if method == "dpo" else "completion"] = completion
        examples.append(example)
    return Dataset.from_list(examples)


class MpsMemoryLog(TrainerCallback):
    """Print the memory PyTorch holds on the Apple GPU every 20 steps."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 20 == 0:
            used = torch.mps.current_allocated_memory() / 2**30
            held = torch.mps.driver_allocated_memory() / 2**30
            print(
                f"mps step {state.global_step}: used {used:.1f} GB, held {held:.1f} GB",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sft", "dpo"))
    parser.add_argument("--model", required=True, help="Local merged SFT checkpoint")
    parser.add_argument("--train", required=True, help="Training pairs JSONL")
    parser.add_argument("--valid", required=True, help="Validation pairs JSONL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--beta", type=float, help="DPO only (default 0.1)")
    parser.add_argument(
        "--sft-weight",
        type=float,
        help="DPO only: add TRL's SFT loss on the chosen reply with this weight",
    )
    parser.add_argument(
        "--eval-every", type=int, help="Evaluate after this many updates"
    )
    parser.add_argument(
        "--precompute-reference",
        action="store_true",
        help="Cache reference log probabilities once for DPO",
    )
    parser.add_argument("--cpu", action="store_true", help="Run a small CPU check")
    parser.add_argument(
        "--include-tool-calls",
        action="store_true",
        help="Match the original lab SFT labels",
    )
    parser.add_argument(
        "--capture-start",
        action="store_true",
        help="Save the initial adapter and actual training sampler order for a paired comparison",
    )
    args = parser.parse_args()
    if args.eval_every is not None and args.eval_every < 1:
        parser.error("--eval-every must be positive")
    if args.precompute_reference and args.method != "dpo":
        parser.error("--precompute-reference requires DPO")
    if args.include_tool_calls and args.method != "sft":
        parser.error("--include-tool-calls is an SFT setting")
    if args.epochs < 1 or not (0 < args.learning_rate < math.inf):
        parser.error("epochs and learning rate must be positive")
    if args.beta is not None and (
        args.method != "dpo" or not (0 < args.beta < math.inf)
    ):
        parser.error("--beta requires DPO and a positive value")
    if args.sft_weight is not None and (args.method != "dpo" or args.sft_weight <= 0):
        parser.error("--sft-weight requires DPO and a positive value")
    if not Path(args.model).is_dir():
        parser.error("--model must be a local checkpoint directory")
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new output directory.")
    train_sha, valid_sha = sha256(args.train), sha256(args.valid)
    train, valid = read_pairs(args.train), read_pairs(args.valid)
    if (train_sha, valid_sha) != (sha256(args.train), sha256(args.valid)):
        parser.error("Input files changed while being read")
    if overlap := shared_groups(train, valid):
        parser.error(f"Training and validation share groups: {sorted(overlap)}")
    start = time.perf_counter()
    tokenizer, model, runtime = load(args.model, "cpu" if args.cpu else None)
    stops = stop_ids(tokenizer, model)
    train_data = dataset(
        train, args.method, tokenizer, stops, include_tool_calls=args.include_tool_calls
    )
    valid_data = dataset(
        valid, args.method, tokenizer, stops, include_tool_calls=args.include_tool_calls
    )
    args.out.mkdir(parents=True, exist_ok=False)
    set_seed(42)
    config: dict[str, Any] = {
        "output_dir": str(args.out),
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "constant",
        "optim": "adamw_torch",
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "activation_checkpointing": False,
        "max_length": 2048,
        "bf16": False,
        "fp16": False,
        "use_cpu": args.cpu,
        "dataloader_pin_memory": False,
        "save_strategy": "no",
        "eval_strategy": "epoch",
        "logging_strategy": "epoch",
        "report_to": "none",
    }
    common: dict[str, Any] = {
        "model": model,
        "processing_class": tokenizer,
        "train_dataset": train_data,
        "eval_dataset": valid_data,
        "peft_config": LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules="all-linear",
        ),
    }
    if args.eval_every:
        config.update(eval_strategy="steps", eval_steps=args.eval_every)
    if args.precompute_reference:
        config.update(precompute_ref_log_probs=True, precompute_ref_batch_size=1)
    if args.sft_weight:
        config.update(loss_type=["sigmoid", "sft"], loss_weights=[1.0, args.sft_weight])
    if args.method == "dpo" and runtime["device"] == "mps":
        config["torch_empty_cache_steps"] = 1
        config["pad_to_multiple_of"] = 32
    if args.method == "sft":
        trainer = SFTTrainer(
            args=SFTConfig(**config, completion_only_loss=True), **common
        )
    else:
        trainer = DPOTrainer(args=DPOConfig(**config, beta=args.beta or 0.1), **common)
    if args.capture_start:
        initial = args.out / "initial-adapter"
        trainer.save_model(str(initial))
        loader = trainer.get_train_dataloader()
        if not isinstance(loader, DataLoaderShard) or loader.batch_sampler is None:
            raise ValueError("Expected the single-device Accelerate batch sampler")
        order = []
        for epoch in range(args.epochs):
            loader.set_epoch(epoch)
            order.append(
                [int(index) for batch in loader.batch_sampler for index in batch]
            )
        save_json(initial / "order.json", {"epochs": order})
    if runtime["device"] == "mps":
        trainer.add_callback(MpsMemoryLog())
    trainer.train()
    trainer.save_model(str(args.out / "adapter"))
    save_json(
        args.out / "run.json",
        {
            "method": args.method,
            "runtime": runtime,
            "trl": version("trl"),
            "rank": 8,
            "train_file": args.train,
            "train_sha256": train_sha,
            "rows": len(train),
            "valid_file": args.valid,
            "valid_sha256": valid_sha,
            "valid_rows": len(valid),
            "template_args": TEMPLATE,
            "include_tool_calls_in_loss": args.include_tool_calls,
            "learning_rate": args.learning_rate,
            "beta": (args.beta or 0.1) if args.method == "dpo" else None,
            "sft_weight": args.sft_weight,
            "epochs": args.epochs,
            "steps": trainer.state.global_step,
            "eval_every": args.eval_every,
            "precompute_reference": args.precompute_reference,
            "seed": trainer.args.seed,
            "wall_seconds": time.perf_counter() - start,
            "history": trainer.state.log_history,
        },
    )


if __name__ == "__main__":
    main()
