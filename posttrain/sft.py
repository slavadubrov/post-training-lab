"""Supervised fine-tuning: raise the probability of the reference answers."""

import random
import time
from pathlib import Path

from .data import read_rows, require_answers, save_json, sha256, shared_groups
from .encode import IGNORE, encode, scored_text
from .models import add_lora, load, stop_ids, trainable

Example = tuple[list[int], list[int]]


def loss_of(model, device: str, ids: list[int], labels: list[int]):
    import torch

    return model(
        input_ids=torch.tensor([ids], device=device),
        labels=torch.tensor([labels], device=device),
    ).loss


def fit(
    model, device: str, examples: list[Example], learning_rate: float
) -> list[float]:
    """One optimizer step per example, in the order given. Returns the loss of each step."""
    import torch

    weights = trainable(model)
    if not weights:
        raise SystemExit("No weight is trainable")
    optimizer = torch.optim.AdamW(
        weights, lr=learning_rate, weight_decay=0.0, foreach=False
    )
    model.train()
    losses = []
    for ids, labels in examples:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_of(model, device, ids, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            weights, 1.0, error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        if device == "mps":
            # MPS keeps a buffer for every new sequence length, and memory grows each step.
            torch.mps.empty_cache()
        losses.append(loss.item())
    return losses


def mean_loss(model, device: str, examples: list[Example]) -> float:
    import torch

    model.eval()
    with torch.no_grad():
        return sum(
            loss_of(model, device, *example).item() for example in examples
        ) / len(examples)


def prepare(model, args):
    """Make either a LoRA adapter or every weight trainable."""
    if not args.full:
        return add_lora(model, args.rank, args.target_modules)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model


def check(args) -> None:
    rows = read_rows(args.train)
    require_answers(rows, args.train)
    tokenizer, model, info = load(
        args.model,
        args.device,
        revision=args.revision,
        full_precision=args.full,
        four_bit=args.four_bit,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    device = info["device"]
    stops = stop_ids(tokenizer, model)
    examples = [
        encode(tokenizer, row, args.max_length, args.template_args, stops)
        for row in rows
    ]
    ids, labels = examples[0]
    scored = sum(label != IGNORE for label in labels)
    print(f"1. Scored text of {rows[0]['id']} ({scored} of {len(ids)} tokens):")
    for span in scored_text(tokenizer, ids, labels):
        print(f"   {span!r}")
    longest = max(range(len(rows)), key=lambda i: len(examples[i][0]))
    model = prepare(model, args)
    loss = fit(model, device, [examples[longest]], args.learning_rate)[0]
    print(
        f"2. One training step on the longest example, {rows[longest]['id']} "
        f"({len(examples[longest][0])} tokens), ran on {device}. Loss {loss:.3f}."
    )
    before = mean_loss(model, device, [examples[0]])
    fit(model, device, [examples[0]] * 8, 3 * args.learning_rate)
    after = mean_loss(model, device, [examples[0]])
    verdict = (
        "ok"
        if after < 0.5 * before
        else "NOT LEARNING: check the labels and the trainable layers"
    )
    print(
        f"3. Eight steps on {rows[0]['id']} alone: loss {before:.3f} -> {after:.3f} ({verdict})."
    )


def train(args) -> None:
    from transformers import set_seed

    rows = read_rows(args.train)
    require_answers(rows, args.train)
    valid_rows = read_rows(args.valid) if args.valid else []
    require_answers(valid_rows, args.valid)
    if shared := shared_groups(rows, valid_rows):
        raise SystemExit(
            f"Groups in both the training and validation files: {sorted(shared)}"
        )
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a new --out for each run.")
    tokenizer, model, info = load(
        args.model,
        args.device,
        revision=args.revision,
        full_precision=args.full,
        four_bit=args.four_bit,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    device = info["device"]
    stops = stop_ids(tokenizer, model)
    examples = [
        encode(tokenizer, row, args.max_length, args.template_args, stops)
        for row in rows
    ]
    valid = [
        encode(tokenizer, row, args.max_length, args.template_args, stops)
        for row in valid_rows
    ]
    # The seed fixes the adapter's starting values and the order of the examples.
    set_seed(args.seed)
    model = prepare(model, args)
    weights = sum(p.numel() for p in trainable(model))
    print(f"{weights:,} trainable weights on {device}", flush=True)
    order = random.Random(args.seed)
    epochs = []
    started = time.perf_counter()
    for number in range(1, args.epochs + 1):
        epoch = examples.copy()
        order.shuffle(epoch)
        losses = fit(model, device, epoch, args.learning_rate)
        record: dict = {"epoch": number, "training_loss": sum(losses) / len(losses)}
        line = f"epoch {number}: training loss {record['training_loss']:.4f}"
        if valid:
            record["validation_loss"] = mean_loss(model, device, valid)
            line += f", validation loss {record['validation_loss']:.4f}"
        record["step_losses"] = losses
        epochs.append(record)
        print(line, flush=True)
    seconds = time.perf_counter() - started
    target = out / ("model" if args.full else "adapter")
    model.save_pretrained(str(target))
    if args.full:
        tokenizer.save_pretrained(str(target))
    save_json(
        out / "run.json",
        {
            "method": "sft",
            "runtime": info,
            "train_file": args.train,
            "train_sha256": sha256(args.train),
            "valid_file": args.valid,
            "rows": len(rows),
            "groups": len({row["group"] for row in rows}),
            "trained": "all weights" if args.full else "lora",
            "rank": None if args.full else args.rank,
            "target_modules": None if args.full else args.target_modules,
            "trainable_weights": weights,
            "learning_rate": args.learning_rate,
            "gradient_checkpointing": args.gradient_checkpointing,
            "seed": args.seed,
            "template_args": args.template_args,
            "steps": len(examples) * args.epochs,
            "training_seconds": seconds,
            "epochs": epochs,
        },
    )
    print(f"Saved {target} after {seconds:.0f} s")
