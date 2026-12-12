"""On-policy GRPO. Use each group once, before the sampling policy changes."""

import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, pstdev

from .data import read_rows, save_json, sha256
from .dpo import log_prob
from .encode import IGNORE
from .models import add_lora, load, trainable
from .rollout import responder, run_row
from .sft import Example
from .tasks import load_task


def check_rewards(rewards: Sequence[float]) -> None:
    if len(rewards) < 2 or not all(math.isfinite(r) for r in rewards):
        raise ValueError("A group needs at least two finite rewards")


def best_weights(rewards: Sequence[float], *, mixed_only: bool = False) -> list[float]:
    """Supervised control. Average the losses of the best positive attempts."""
    check_rewards(rewards)
    best = max(rewards)
    if mixed_only and min(rewards) == best:
        return [0.0] * len(rewards)
    # update() divides by group size, even if we only imitate one attempt.
    scale = len(rewards) / rewards.count(best)
    return [scale if r == best and r > 0 else 0.0 for r in rewards]


def advantages(rewards: Sequence[float]) -> list[float]:
    check_rewards(rewards)
    mean, std = fmean(rewards), pstdev(rewards)
    return [(r - mean) / std if std else 0.0 for r in rewards]


def actions(trace: dict) -> list[Example]:
    """Score sampled IDs, including malformed actions. Never reconstruct them from parsed text."""
    examples = []
    for turn in trace["turns"]:
        for generation in turn["generations"]:
            prefix, ids = generation.pop("prompt_ids"), generation["ids"]
            examples.append((prefix + ids, [IGNORE] * len(prefix) + ids))
    return examples


def update(
    model, device, optimizer, group: list[list[Example]], weights: list[float]
) -> float:
    import torch

    # Repeated lookups often have identical inputs *and* outputs. With dropout
    # off their gradients are identical, so score them once with the sum of weights.
    scales: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = defaultdict(float)
    optimizer.zero_grad(set_to_none=True)
    for trajectory, advantage in zip(group, weights, strict=True):
        tokens = sum(label != IGNORE for _, labels in trajectory for label in labels)
        if not tokens:
            raise ValueError("An attempt needs at least one sampled token")
        for ids, labels in trajectory:
            scales[tuple(ids), tuple(labels)] -= advantage / (len(group) * tokens)
    # At the sampling weights the probability ratio is one. Its gradient is
    # grad(log p). Accumulate one turn at a time to bound activation memory.
    for (inputs, targets), scale in scales.items():
        if scale:
            score = log_prob(model, device, (list(inputs), list(targets)))
            (scale * score).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        trainable(model), 1.0, error_if_nonfinite=True, foreach=False
    )
    optimizer.step()
    return norm.item()


def train(args) -> None:
    import torch
    from transformers import set_seed

    if args.samples < 2 or args.max_new_tokens < 1:
        raise SystemExit("Use at least two samples and a positive generation limit")
    if args.rank < 1 or not 0 < args.learning_rate < math.inf or args.epochs < 1:
        raise SystemExit("Use a positive rank, learning rate and epoch count")
    rows = read_rows(args.train)
    task = load_task(args.task)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a new --out.")
    tokenizer, model, info = load(
        args.model, args.device, revision=args.revision, four_bit=args.four_bit
    )
    set_seed(args.seed)
    device = info["device"]
    optimizer = None
    if not args.sample_only:
        model = add_lora(model, args.rank, args.target_modules)
        optimizer = torch.optim.AdamW(
            trainable(model), lr=args.learning_rate, weight_decay=0.0, foreach=False
        )
    model.eval()  # No dropout between sampling and scoring. Gradients still work.
    method = "sample" if args.sample_only else "grpo"
    mixed_only = args.imitate_best == "mixed"
    if args.imitate_best:
        method = "best-of-n-sft-mixed" if mixed_only else "best-of-n-sft"
    order = random.Random(args.seed)
    out.mkdir(parents=True)
    groups = []
    started = time.perf_counter()
    with (out / "traces.jsonl").open("w") as stream:
        for epoch in range(args.epochs):
            batch = rows.copy()
            order.shuffle(batch)
            for row in batch:
                respond = responder(
                    tokenizer,
                    model,
                    device,
                    tools=task.tools(row),
                    template_args=args.template_args,
                    max_new_tokens=args.max_new_tokens,
                    temperature=1.0,
                    on_policy=True,
                )
                sampled = time.perf_counter()
                traces = [run_row(row, task, respond) for _ in range(args.samples)]
                seconds = time.perf_counter() - sampled
                group = [actions(t) for t in traces]
                rewards = [t["verdict"]["reward"] for t in traces]
                weights = (
                    best_weights(rewards, mixed_only=mixed_only)
                    if args.imitate_best
                    else advantages(rewards)
                )
                for attempt, (trace, weight) in enumerate(
                    zip(traces, weights, strict=True)
                ):
                    trace.update(epoch=epoch + 1, attempt=attempt)
                    trace["sft_weight" if args.imitate_best else "advantage"] = weight
                    stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
                stream.flush()
                before = time.perf_counter()
                norm = None
                if optimizer is not None and any(weights):
                    norm = update(model, device, optimizer, group, weights)
                groups.append(
                    {
                        "id": row["id"],
                        "epoch": epoch + 1,
                        "rewards": rewards,
                        "grad_norm": norm,
                        "rollout_seconds": seconds,
                        "update_seconds": time.perf_counter() - before,
                        "generated_tokens": sum(
                            label != IGNORE
                            for t in group
                            for _, labels in t
                            for label in labels
                        ),
                    }
                )
                memory = ""
                if device == "mps":
                    # Different tool histories need different tensor sizes. Returning
                    # unused buffers limits pressure on the Mac's shared memory.
                    allocated = torch.mps.driver_allocated_memory()
                    torch.mps.empty_cache()
                    retained = torch.mps.driver_allocated_memory()
                    groups[-1].update(
                        mps_driver_bytes=allocated, mps_retained_bytes=retained
                    )
                    memory = (
                        f" MPS {allocated / 2**30:.1f} -> {retained / 2**30:.1f} GiB"
                    )
                print(
                    f"{len(groups)} {row['id']} {rewards} grad={norm}{memory}",
                    flush=True,
                )
    elapsed = time.perf_counter() - started
    steps = sum(g["grad_norm"] is not None for g in groups)
    if steps:
        model.save_pretrained(str(out / "adapter"))
    save_json(
        out / "run.json",
        {
            "method": method,
            "runtime": info,
            "train_file": args.train,
            "train_sha256": sha256(args.train),
            "task": args.task,
            "template_args": args.template_args,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "epochs": args.epochs,
            "samples": args.samples,
            "rank": None if args.sample_only else args.rank,
            "target_modules": args.target_modules,
            "learning_rate": None if args.sample_only else args.learning_rate,
            "steps": steps,
            "seconds": elapsed,
            "groups": groups,
        },
    )
    if not steps and not args.sample_only:
        reason = "No winners selected." if args.imitate_best else "All groups tied."
        raise SystemExit(f"{reason} No adapter was trained.")
    print(f"{steps} updates in {elapsed:.1f} seconds")
