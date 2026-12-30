"""Load a Hugging Face chat model, with or without an adapter, and record what was loaded."""

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any


def pick_device(device: str | None) -> str:
    import torch

    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(
    name: str,
    device: str | None = None,
    *,
    revision: str | None = None,
    adapter: str | None = None,
    full_precision: bool = False,
    four_bit: bool = False,
    gradient_checkpointing: bool = False,
) -> tuple[Any, Any, dict]:
    """Return the tokenizer, the model in evaluation mode and a record of the run environment.

    `full_precision` loads 32-bit weights, which training all weights needs.
    `four_bit` loads the base model in 4-bit precision for QLoRA (NVIDIA only).
    `gradient_checkpointing` computes most activations again in the backward pass instead of
    keeping them. Training then needs less memory. The gradients are the same.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(device)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer is None or not tokenizer.chat_template:
        raise SystemExit(f"{name} has no chat template. Choose a chat model.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    half = (
        device != "cpu"
        and not full_precision
        and (device != "cuda" or torch.cuda.is_bf16_supported())
    )
    options: dict = {"dtype": torch.bfloat16 if half else torch.float32}
    if device == "mps":
        # On the tested Mac, the default attention path changed generated tokens.
        options["attn_implementation"] = "eager"
    if four_bit:
        from transformers import BitsAndBytesConfig

        options.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": 0},
        )
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, **options)
    if four_bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model.to(device)
    if gradient_checkpointing:
        model.activation_checkpointing_enable()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    info = {
        "model": name,
        "revision": getattr(model.config, "_commit_hash", None) or revision,
        "adapter": adapter,
        "chat_template_sha256": hashlib.sha256(
            str(tokenizer.chat_template).encode()
        ).hexdigest(),
        "device": device,
        "precision": "4-bit" if four_bit else "bf16" if half else "fp32",
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "transformers", "peft")},
        "code_commit": commit.stdout.strip() or None,
        "code_has_uncommitted_changes": bool(dirty.stdout.strip()),
    }
    return tokenizer, model, info


def stop_ids(tokenizer, model) -> set[int]:
    """The tokens that end an assistant turn for this model."""
    stops = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    configured = model.generation_config.eos_token_id
    stops.update(configured if isinstance(configured, list) else [configured])
    stops.discard(None)
    return stops


def add_lora(model, rank: int, target_modules: list[str]):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=target_modules[0]
        if target_modules == ["all-linear"]
        else target_modules,
    )
    return get_peft_model(model, config)


def trainable(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


def merge(args) -> None:
    """Add an adapter to the base weights and save the result as one model.

    A later stage then starts from that directory as its `--model`, and the same
    directory is the frozen reference of a DPO run.
    """
    from .data import save_json

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a new --out.")
    tokenizer, model, info = load(
        args.model, args.device, revision=args.revision, adapter=args.adapter
    )
    model.merge_and_unload().save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    save_json(out / "merge.json", info)
    print(f"Saved {out}")
