"""Train a released chat model further and measure the result.

    python -m posttrain check    --model MODEL --train train.jsonl
    python -m posttrain sft      --model MODEL --train train.jsonl --valid valid.jsonl --out run/sft
    python -m posttrain eval     --model MODEL --data test.jsonl --out run/control
    python -m posttrain eval     --model MODEL --adapter run/sft/adapter --data test.jsonl --out run/tuned
    python -m posttrain compare  --control run/control --candidate run/tuned
    python -m posttrain answers  --model TEACHER --data inputs.jsonl --task my_task.py --out run/teacher
    python -m posttrain merge    --model MODEL --adapter run/sft/adapter --out run/sft-model
    python -m posttrain sample   --model MODEL --data prompts.jsonl --samples 4 --temperature 0.8 --out replies.jsonl
    python -m posttrain dpo      --model run/sft-model --pairs pairs.jsonl --valid valid-pairs.jsonl --out run/dpo
    python -m posttrain grpo     --model run/sft-model --task my_task.py --train cases.jsonl --out run/grpo
    python -m posttrain margins  --model run/sft-model --adapter run/dpo/adapter --pairs valid-pairs.jsonl --out margins.json

The README describes the data format, tasks and every setting.
"""

import argparse
import json

from . import dpo, evaluate, grpo, models, sft


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def model_command(name: str, function, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=function)
        command.add_argument("--model", required=True, help="Hugging Face name or path")
        command.add_argument("--revision", help="commit of the model repository")
        command.add_argument("--device", choices=["cuda", "mps", "cpu"])
        command.add_argument(
            "--four-bit",
            action="store_true",
            help="load the base model in 4-bit precision (QLoRA, NVIDIA only)",
        )
        command.add_argument(
            "--template-args",
            type=json.loads,
            default={},
            help="JSON passed to the chat template, for example '{\"enable_thinking\": false}'",
        )
        return command

    for name, function, text in (
        ("check", sft.check, "three checks before a training run"),
        ("sft", sft.train, "supervised fine-tuning"),
        ("dpo", dpo.train, "direct preference optimization on pairs of replies"),
    ):
        command = model_command(name, function, text)
        if name == "dpo":
            command.add_argument("--pairs", required=True)
            command.add_argument("--beta", type=float, default=0.1)
            command.add_argument(
                "--sft-weight",
                type=float,
                default=0.0,
                help="add this weight times the SFT loss of the chosen reply",
            )
            command.add_argument(
                "--replay",
                help="SFT rows of the earlier stage, trained between the pairs",
            )
            command.add_argument(
                "--valid-every",
                type=int,
                default=0,
                help="also measure the validation pairs every N steps",
            )
            command.add_argument(
                "--keep-checkpoints",
                action="store_true",
                help="save the adapter at every validation point, as step-N",
            )
        else:
            command.add_argument("--train", required=True)
        command.add_argument("--rank", type=int, default=16)
        command.add_argument("--target-modules", nargs="+", default=["all-linear"])
        command.add_argument(
            "--full",
            action="store_true",
            help="train all weights in 32-bit precision and save a whole model",
        )
        command.add_argument(
            "--gradient-checkpointing",
            action="store_true",
            help="need less memory: compute activations again in the backward pass",
        )
        # DPO needs a much lower rate. With 1e-4 the order-support model repeated one word.
        command.add_argument(
            "--learning-rate", type=float, default=5e-6 if name == "dpo" else 1e-4
        )
        command.add_argument("--max-length", type=int, default=2048)
        if name != "check":
            command.add_argument("--valid")
            command.add_argument("--epochs", type=int, default=2)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--out", required=True)

    for name, function, text in (
        ("eval", evaluate.evaluate, "answer and grade every row"),
        ("answers", evaluate.answers, "save the answers that pass as training rows"),
    ):
        command = model_command(name, function, text)
        command.add_argument("--adapter", help="directory of a trained adapter")
        command.add_argument("--data", required=True)
        command.add_argument("--task", help="module or .py file; default: exact match")
        command.add_argument("--variant", help="a prompt variant the task defines")
        command.add_argument("--max-new-tokens", type=int, default=192)
        command.add_argument("--out", required=True)

    command = model_command(
        "grpo", grpo.train, "compare sampled trajectories within each group"
    )
    command.add_argument("--train", required=True)
    command.add_argument("--task", required=True)
    command.add_argument("--samples", type=int, default=4)
    mode = command.add_mutually_exclusive_group()
    mode.add_argument(
        "--imitate-best",
        nargs="?",
        const="positive",
        choices=("positive", "mixed"),
        help="imitate the best positive attempts online. Use mixed to skip groups with equal rewards",
    )
    mode.add_argument(
        "--sample-only",
        action="store_true",
        help="measure reward variation without updates",
    )
    command.add_argument("--rank", type=int, default=8)
    command.add_argument("--target-modules", nargs="+", default=["all-linear"])
    command.add_argument("--learning-rate", type=float, default=1e-5)
    command.add_argument("--max-new-tokens", type=int, default=96)
    command.add_argument("--epochs", type=int, default=1)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--out", required=True)

    command = model_command("merge", models.merge, "save a model with an adapter added")
    command.add_argument("--adapter", required=True)
    command.add_argument("--out", required=True)

    command = model_command("sample", evaluate.candidates, "sample several replies")
    command.add_argument("--adapter", help="directory of a trained adapter")
    command.add_argument("--data", required=True)
    command.add_argument("--task", help="module or .py file that defines TOOLS")
    command.add_argument("--samples", type=int, default=4)
    command.add_argument("--temperature", type=float, default=0.8)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--max-new-tokens", type=int, default=192)
    command.add_argument("--out", required=True, help="a JSON lines file")

    command = model_command("margins", dpo.score, "measure pairs with an adapter")
    command.add_argument("--adapter", required=True)
    command.add_argument("--pairs", required=True)
    command.add_argument("--beta", type=float, default=0.1)
    command.add_argument("--max-length", type=int, default=2048)
    command.add_argument("--out", required=True, help="a JSON file")

    command = commands.add_parser("compare", help="count paired outcomes of two runs")
    command.set_defaults(run=evaluate.compare)
    command.add_argument("--candidate", required=True, help="directory of an eval run")
    command.add_argument("--control", required=True, nargs="+")
    command.add_argument("--min-pass-rate", type=float)
    command.add_argument("--min-gain", type=int)
    command.add_argument("--no-critical", action="store_true")
    command.add_argument("--out", help="write the report as JSON")

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
