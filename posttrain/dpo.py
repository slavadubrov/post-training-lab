"""Direct preference optimization: move the chosen reply above the rejected one.

A pair row holds `messages` (the prompt, ending before the reply), optional `tools`,
and two replies to that prompt: `chosen` and `rejected`.

The loss of one pair is -log sigmoid(beta * margin). The margin is the gain of the chosen
reply minus the gain of the rejected reply, and a gain is the reply's log-probability under
the trained model minus its log-probability under the model the run started from.
"""

import random
import time
from pathlib import Path

from .data import read_rows, save_json, sha256, shared_groups
from .encode import IGNORE, encode
from .models import load, stop_ids, trainable
from .sft import Example, loss_of, prepare

Pair = tuple[Example, Example]


def log_prob(model, device: str, example: Example):
    """The log-probability of the whole reply: the sum over its tokens."""
    ids, labels = example
    scored = sum(label != IGNORE for label in labels)
    return -loss_of(model, device, ids, labels) * scored


def pair_loss(beta: float, chosen, rejected, reference: tuple[float, float]):
    """Return the DPO loss of one pair and its margin."""
    from torch.nn.functional import logsigmoid

    margin = (chosen - reference[0]) - (rejected - reference[1])
    return -logsigmoid(beta * margin), margin


def step_loss(model, device: str, pair: Pair, reference: tuple[float, float], beta):
    """Score both replies of one pair with the trained model. Returns loss, margin, both log-probs."""
    chosen = log_prob(model, device, pair[0])
    rejected = log_prob(model, device, pair[1])
    return *pair_loss(beta, chosen, rejected, reference), chosen, rejected


def read_pairs(path: str) -> list[dict]:
    rows = read_rows(path)
    for row in rows:
        if not (row.get("chosen") and row.get("rejected") and row.get("messages")):
            raise SystemExit(
                f"{path}, {row['id']}: a pair needs messages, chosen and rejected"
            )
        if row["messages"][-1]["role"] == "assistant" and not row["messages"][-1].get(
            "tool_calls"
        ):
            raise SystemExit(f"{path}, {row['id']}: messages must end before the reply")
    return rows


def encode_pairs(tokenizer, rows: list[dict], args, stops: set[int]) -> list[Pair]:
    def one(row: dict, reply: str) -> Example:
        messages = row["messages"] + [{"role": "assistant", "content": reply}]
        return encode(
            tokenizer,
            {**row, "messages": messages},
            args.max_length,
            args.template_args,
            stops,
            only_last=True,
        )

    return [(one(row, row["chosen"]), one(row, row["rejected"])) for row in rows]


def log_probs(model, device: str, pairs: list[Pair]) -> list[tuple[float, float]]:
    import torch

    model.eval()
    with torch.no_grad():
        return [
            (
                log_prob(model, device, chosen).item(),
                log_prob(model, device, rejected).item(),
            )
            for chosen, rejected in pairs
        ]


def measure(
    beta: float,
    current: list[tuple[float, float]],
    reference: list[tuple[float, float]],
) -> dict:
    """Describe a set of pairs: the loss, the two gains and how often the chosen reply ranks first."""
    import torch

    count = len(current)
    gains = [(c - rc, r - rr) for (c, r), (rc, rr) in zip(current, reference)]
    margins = [chosen - rejected for chosen, rejected in gains]
    losses = pair_loss(beta, torch.tensor(margins), torch.tensor(0.0), (0.0, 0.0))[0]
    return {
        "loss": losses.mean().item(),
        "margin": sum(margins) / count,
        "chosen_gain": sum(g[0] for g in gains) / count,
        "rejected_gain": sum(g[1] for g in gains) / count,
        "chosen_log_prob": sum(c for c, _ in current) / count,
        "rejected_log_prob": sum(r for _, r in current) / count,
        # The share of pairs in which the model gives the chosen reply the higher probability.
        "chosen_ranked_first": sum(c > r for c, r in current) / count,
    }


def train(args) -> None:
    from transformers import set_seed

    rows = read_pairs(args.pairs)
    valid_rows = read_pairs(args.valid) if args.valid else []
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
    pairs = encode_pairs(tokenizer, rows, args, stops)
    valid = encode_pairs(tokenizer, valid_rows, args, stops)
    # Replay rows are complete conversations of the earlier SFT stage. They are trained
    # with the SFT loss between the pairs, so that the earlier behavior is not forgotten.
    replay = [
        encode(tokenizer, row, args.max_length, args.template_args, stops)
        for row in (read_rows(args.replay) if args.replay else [])
    ]
    # The reference is the model before training. Its log-probabilities never change,
    # so one pass over the pairs replaces a second model in memory.
    reference = log_probs(model, device, pairs)
    valid_reference = log_probs(model, device, valid)
    set_seed(args.seed)
    model = prepare(model, args)
    weights = trainable(model)
    print(f"{sum(p.numel() for p in weights):,} trainable weights on {device}")
    import torch

    optimizer = torch.optim.AdamW(
        weights, lr=args.learning_rate, weight_decay=0.0, foreach=False
    )
    order = random.Random(args.seed)
    steps: list[dict] = []
    replayed: list[float] = []
    checkpoints: list[dict] = []
    name = "model" if args.full else "adapter"

    def validate(epoch: int) -> None:
        if not valid:
            return
        record = {
            "step": len(steps),
            "epoch": epoch,
            **measure(args.beta, log_probs(model, device, valid), valid_reference),
        }
        checkpoints.append(record)
        print(
            f"step {record['step']}: validation loss {record['loss']:.4f}, "
            f"chosen gain {record['chosen_gain']:+.2f}, rejected gain {record['rejected_gain']:+.2f}, "
            f"chosen ranked first {record['chosen_ranked_first']:.0%}",
            flush=True,
        )
        # The loss does not show which checkpoint writes the best replies. The last one is
        # saved after the loop.
        if args.keep_checkpoints and 0 < len(steps) < args.epochs * len(pairs):
            model.save_pretrained(str(out / f"step-{len(steps)}" / name))

    validate(0)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        # An index past the last pair is a replay row.
        indexes = list(range(len(pairs) + len(replay)))
        order.shuffle(indexes)
        for index in indexes:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if index >= len(pairs):
                loss = loss_of(model, device, *replay[index - len(pairs)])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    weights, 1.0, error_if_nonfinite=True, foreach=False
                )
                optimizer.step()
                if device == "mps":
                    torch.mps.empty_cache()
                replayed.append(loss.item())
                continue
            loss, margin, chosen, rejected = step_loss(
                model, device, pairs[index], reference[index], args.beta
            )
            dpo_loss = loss.item()
            if args.sft_weight:
                # Ordinary SFT on the chosen reply, as a mean over its tokens. It keeps the
                # chosen reply probable while the DPO term lowers the rejected one.
                scored = sum(label != IGNORE for label in pairs[index][0][1])
                loss = loss + args.sft_weight * -chosen / scored
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                weights, 1.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            if device == "mps":
                # MPS keeps a buffer for every new sequence length, and memory grows each step.
                torch.mps.empty_cache()
            steps.append(
                {
                    "pair": rows[index]["id"],
                    "loss": dpo_loss,
                    "margin": margin.item(),
                    "chosen_gain": chosen.item() - reference[index][0],
                    "rejected_gain": rejected.item() - reference[index][1],
                }
            )
            last = index == indexes[-1]
            if args.valid_every and len(steps) % args.valid_every == 0 and not last:
                validate(epoch)
        validate(epoch)
        mean = sum(s["loss"] for s in steps[-len(pairs) :]) / len(pairs)
        print(f"epoch {epoch}: training loss {mean:.4f}", flush=True)
    seconds = time.perf_counter() - started
    target = out / name
    model.save_pretrained(str(target))
    if args.full:
        tokenizer.save_pretrained(str(target))
    save_json(
        out / "run.json",
        {
            "method": "dpo",
            "runtime": info,
            "pairs_file": args.pairs,
            "pairs_sha256": sha256(args.pairs),
            "valid_file": args.valid,
            "pairs": len(rows),
            "groups": len({row["group"] for row in rows}),
            "beta": args.beta,
            "sft_weight": args.sft_weight,
            "replay_file": args.replay,
            "replay_steps": len(replayed),
            "trained": "all weights" if args.full else "lora",
            "rank": None if args.full else args.rank,
            "target_modules": None if args.full else args.target_modules,
            "trainable_weights": sum(p.numel() for p in weights),
            "learning_rate": args.learning_rate,
            "gradient_checkpointing": args.gradient_checkpointing,
            "seed": args.seed,
            "template_args": args.template_args,
            "steps": len(steps),
            "training_seconds": seconds,
            "validation": checkpoints,
            "step_records": steps,
        },
    )
    print(f"Saved {target} after {seconds:.0f} s")


def score(args) -> None:
    """Measure a pair file with an adapter against the model without it.

    Works for an adapter of any method, so it shows what further SFT did to the rejected replies.
    """
    rows = read_pairs(args.pairs)
    tokenizer, model, info = load(
        args.model, args.device, revision=args.revision, adapter=args.adapter
    )
    device = info["device"]
    pairs = encode_pairs(tokenizer, rows, args, stop_ids(tokenizer, model))
    with model.disable_adapter():
        reference = log_probs(model, device, pairs)
    current = log_probs(model, device, pairs)
    report = {
        "runtime": info,
        "pairs_file": args.pairs,
        "pairs": len(rows),
        "beta": args.beta,
        "reference_chosen_ranked_first": sum(c > r for c, r in reference) / len(rows),
        **measure(args.beta, current, reference),
        "per_pair": [
            {
                "id": row["id"],
                "chosen_gain": c - rc,
                "rejected_gain": r - rr,
            }
            for row, (c, r), (rc, rr) in zip(rows, current, reference)
        ],
    }
    save_json(args.out, report)
    print(
        f"chosen gain {report['chosen_gain']:+.2f}, rejected gain {report['rejected_gain']:+.2f}, "
        f"margin {report['margin']:+.2f}, chosen ranked first {report['chosen_ranked_first']:.0%} "
        f"(reference {report['reference_chosen_ranked_first']:.0%})"
    )
