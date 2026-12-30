# SFT and DPO with Hugging Face TRL

Run these commands from the laboratory repository root. Both trainers use the merged Qwen checkpoint from part 1 and read the same preference JSONL files as the PyTorch experiment. SFT learns from the chosen reply. DPO uses both replies and evaluates its reference with the new LoRA adapter disabled. The reference already contains the merged part 1 adapter.

## Train and evaluate

First prepare the checkpoint and pairs described in the [order-support experiment](../../tasks/order_support/README.md). The commands below create two new output directories. Choose fresh paths for each repeat.

```sh
MODEL=results/order_support/qwen3.5-4b/sft-checkpoint/model
DATA=data/order_support/preference
OUT=run/trl-order-support
uv sync --locked --project frameworks/trl
for method in sft dpo; do
    uv run --locked --project frameworks/trl python -m frameworks.trl.train "$method" \
        --model "$MODEL" --train "$DATA/train-pairs.jsonl" --valid "$DATA/valid-pairs.jsonl" \
        --epochs 2 --learning-rate 2e-5 --out "$OUT/$method" || exit 1
    uv run --locked python -m posttrain eval --model "$MODEL" --adapter "$OUT/$method/adapter" \
        --task tasks.order_support --template-args '{"enable_thinking": false}' \
        --data "$DATA/valid.jsonl" --out "$OUT/valid-$method" || exit 1
done
```

The example uses a rank-8 LoRA adapter with alpha 16, all linear layers, one example per optimizer step, constant AdamW learning rate, gradient clipping at 1 and seed 42. DPO uses the sigmoid loss with β = 0.1. Pass `--beta` to change it. Pass `--sft-weight 0.2` to add TRL's SFT loss on the chosen reply with that weight. On Apple Silicon the trainer prints the GPU memory PyTorch holds every 20 steps; the 252-pair run needs 54 to 58 GB. The model loader selects MPS, CUDA or CPU. Each run writes an adapter and a `run.json` with the input hashes, settings, steps, validation metrics and elapsed time including loading and saving.

To compare generated answers with a saved PyTorch run, score the same validation conversations with the same order-support rubric. The report compares each run against the first directory. The following example matches the DPO settings above.

```sh
PYTORCH=results/order_support/qwen3.5-4b/preference
uv run --locked python -m tasks.order_support.preferences report \
    "$PYTORCH/valid-dpo-beta-0.1-lr-2e-5" "$OUT/valid-dpo"
```

## Match the training objectives

By default, both TRL trainers score only the final reply and its end token. The code checks the tokenized boundary against the lab encoder. Tool calls and their results are context. The original PyTorch SFT control also scores the two assistant tool calls. For a framework comparison of that control, add `--include-tool-calls` to TRL SFT and use one epoch on both sides. The PyTorch SFT loop creates a new optimizer each epoch. TRL keeps its optimizer state throughout training. The trainers can shuffle examples in different orders even with the same seed.

DPO uses the same reply mask in both implementations. The PyTorch trainer precomputes reference scores. This TRL recipe computes them during training. For a speed comparison, measure both commands from start to finish on the same device. The native training timer excludes its reference precomputation.

The current pair files include factually incorrect rejected replies. They can test whether the implementations agree. To study a preference between two factually correct answers, use reviewed pair files in both runs and compare their hashes.

## Check the implementation

```sh
uv run --locked pyrefly check --config frameworks/trl/pyproject.toml
OMP_NUM_THREADS=2 uv run --locked --project frameworks/trl python -m frameworks.trl.check
```

The check uses the local Qwen tokenizer, checks the token boundaries on both splits, then trains small randomly initialized Qwen adapters on CPU. It reloads each adapter through the lab loader and compares TRL's held-out loss with the lab's own calculation. It writes temporary files and does not change the 4B checkpoint. Use the evaluation command above to measure answer quality on the full model.

[TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) · [TRL DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer)
