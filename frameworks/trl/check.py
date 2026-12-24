"""One offline CPU update per trainer. Compare its held-out loss with the lab."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig, set_seed

from posttrain import dpo, sft
from posttrain.data import read_rows, write_rows
from posttrain.encode import encode
from posttrain.models import load, stop_ids

from .train import TEMPLATE, dataset

DATA = Path("data/order_support/preference")
START = Path("results/order_support/qwen3.5-4b/sft-checkpoint/model")


def check(directory: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(START, local_files_only=True)
    assert tokenizer is not None
    set_seed(10)
    model = Qwen3_5ForCausalLM(
        Qwen3_5TextConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            layer_types=["full_attention"],
            tie_word_embeddings=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    )
    checkpoint = directory / "model"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    stops = stop_ids(tokenizer, model)
    for split in ("train", "valid"):
        rows = read_rows(DATA / f"{split}-pairs.jsonl")
        # Check both completion boundaries against the PyTorch encoder on every pair.
        dataset(rows, "dpo", tokenizer, stops)
        write_rows(directory / f"{split}.jsonl", rows[:1])
    options = SimpleNamespace(template_args=TEMPLATE, max_length=2048)
    pairs = dpo.encode_pairs(
        tokenizer, read_rows(directory / "valid.jsonl"), options, stops
    )
    reference = dpo.log_probs(model, "cpu", pairs)
    for name in ("sft", "dpo", "sft-with-tools"):
        method = "dpo" if name == "dpo" else "sft"
        out = directory / name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "frameworks.trl.train",
                method,
                "--cpu",
                *(["--include-tool-calls"] if name == "sft-with-tools" else []),
                "--model",
                str(checkpoint),
                "--train",
                str(directory / "train.jsonl"),
                "--valid",
                str(directory / "valid.jsonl"),
                "--learning-rate",
                "0.003",
                "--epochs",
                "1",
                "--out",
                str(out),
            ],
            check=True,
            timeout=180,
        )
        record = json.loads((out / "run.json").read_text())
        assert record["steps"] == 1
        logged = next(
            row["eval_loss"] for row in record["history"] if "eval_loss" in row
        )
        _, policy, _ = load(str(checkpoint), "cpu", adapter=str(out / "adapter"))
        if method == "sft":
            chosen = pairs[0][0]
            if name == "sft-with-tools":
                row = read_rows(directory / "valid.jsonl")[0]
                messages = row["messages"] + [
                    {"role": "assistant", "content": row["chosen"]}
                ]
                chosen = encode(
                    tokenizer, {**row, "messages": messages}, 2048, TEMPLATE, stops
                )
            expected = sft.mean_loss(policy, "cpu", [chosen])
        else:
            current = dpo.log_probs(policy, "cpu", pairs)
            assert abs(current[0][0] - reference[0][0]) > 1e-4
            expected = dpo.measure(0.1, current, reference)["loss"]
        assert math.isclose(logged, expected, abs_tol=2e-5), (method, logged, expected)
        print(f"{name}: TRL {logged:.6f}, PyTorch {expected:.6f}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as path:
        check(Path(path))
