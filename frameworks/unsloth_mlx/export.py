"""Export the trained Qwen3.5 MLX adapter for the lab's PyTorch evaluator."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from posttrain.data import save_json


def export(source: Path, template: Path, out: Path) -> None:
    config = json.loads((source / "adapter_config.json").read_text())
    peft = json.loads((template / "adapter_config.json").read_text())
    rank, alpha = peft["r"], peft["lora_alpha"]
    if peft.get("use_rslora") or peft.get("alpha_pattern") or peft.get("rank_pattern"):
        raise ValueError(
            "This comparison expects constant rank and ordinary LoRA scaling"
        )
    scales = config.get("unsloth_mlx_lora_module_scales", {}).values()
    if config["lora_parameters"]["rank"] != rank or any(
        scale != alpha / rank for scale in [config["lora_parameters"]["scale"], *scales]
    ):
        raise ValueError("LoRA scale or rank differs between adapters")
    weights = {}
    for key, tensor in load_file(source / "adapters.safetensors").items():
        name, _, side = key.removeprefix("language_model.").rpartition(".")
        leaf = {"lora_a": "lora_A.weight", "lora_b": "lora_B.weight"}[side]
        target = f"base_model.model.{name}.{leaf}"
        if target in weights or tensor.ndim != 2 or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid LoRA tensor {key}")
        weights[target] = tensor.T.contiguous()
    with safe_open(template / "adapter_model.safetensors", framework="pt") as schema:
        if set(schema.keys()) != set(weights):
            raise ValueError(
                f"PEFT target mismatch: {set(schema.keys()) ^ set(weights)}"
            )
        for key, tensor in weights.items():
            if list(tensor.shape) != schema.get_slice(key).get_shape():
                raise ValueError(f"PEFT shape mismatch for {key}")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "adapter_config.json", peft)
    save_file(weights, out / "adapter_model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "template", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.template, args.out)
