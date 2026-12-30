#!/bin/sh
# Run from the repository root with an unused output path.
set -eu
out=${1:?pass a new output directory}
mkdir "$out"
model=results/order_support/qwen3.5-4b/sft-checkpoint/model
data=data/order_support/preference
train="$data/train-pairs-contrast.jsonl"
valid="$data/valid-pairs-contrast.jsonl"
trl=frameworks/trl/.venv/bin/python
mlx=frameworks/unsloth_mlx/.venv/bin/python
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
shasum -a 256 "$model"/model*.safetensors "$train" "$valid" > "$out/inputs.sha256"
shasum -a 256 posttrain/*.py tasks/order_support/*.py "$data/valid.jsonl" "$data/test.jsonl" data/order_support/test.jsonl > "$out/eval-inputs.sha256"
"$trl" -m frameworks.unsloth_mlx.prepare --model "$model" --train "$train" --valid "$valid" --out "$out/protocol.json"
date -Iseconds > "$out/started-at.txt"
/usr/bin/time -lp -o "$out/trl.time" "$trl" -m frameworks.trl.train dpo --model "$model" --train "$train" --valid "$valid" --capture-start --epochs 2 --learning-rate 5e-6 --beta 0.1 --precompute-reference --eval-every 84 --out "$out/trl" > "$out/trl.log" 2>&1
/usr/bin/time -lp -o "$out/mlx.time" "$mlx" -m frameworks.unsloth_mlx.train --model "$model" --train "$train" --valid "$valid" --protocol "$out/protocol.json" --initial-adapter "$out/trl/initial-adapter" --eval-every 84 --out "$out/mlx" > "$out/mlx.log" 2>&1
"$trl" -m frameworks.unsloth_mlx.export --source "$out/mlx/adapter" --template "$out/trl/adapter" --out "$out/mlx-peft" > "$out/export.log" 2>&1
for split in valid test part1-test; do
    rows="$data/$split.jsonl"
    if [ "$split" = part1-test ]; then rows=data/order_support/test.jsonl; fi
    for backend in trl mlx; do
        adapter="$out/trl/adapter"
        if [ "$backend" = mlx ]; then adapter="$out/mlx-peft"; fi
        shasum -a 256 -c "$out/eval-inputs.sha256" > /dev/null
        .venv/bin/python -m posttrain eval --model "$model" --adapter "$adapter" --task tasks.order_support --template-args '{"enable_thinking": false}' --data "$rows" --out "$out/$split-$backend" > "$out/$split-$backend.log" 2>&1
    done
    if [ "$split" != part1-test ]; then
        .venv/bin/python -m tasks.order_support.preferences report "$out/$split-trl" "$out/$split-mlx" --out "$out/$split-quality.json"
    fi
done
shasum -a 256 -c "$out/inputs.sha256" > /dev/null
shasum -a 256 -c "$out/eval-inputs.sha256" > /dev/null
for backend in trl mlx; do
    adapter="$out/trl/adapter"
    if [ "$backend" = mlx ]; then adapter="$out/mlx-peft"; fi
    .venv/bin/python -m posttrain margins --model "$model" --template-args '{"enable_thinking": false}' --adapter "$adapter" --pairs "$valid" --out "$out/margins-$backend.json" > "$out/margins-$backend.log" 2>&1
done
