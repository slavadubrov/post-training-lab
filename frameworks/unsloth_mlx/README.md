# Compare DPO on Apple Silicon

This example trains Hugging Face TRL on PyTorch MPS and Unsloth's native MLX DPO trainer on the lab's merged Qwen3.5-4B SFT checkpoint. It uses the 252 contrast pairs from 85 training customers. The 128 validation pairs include rejected replies that start with an incorrect “Yes”.

From the lab root, choose an unused output path and run the two trainers on an idle Apple Silicon GPU.

```sh
uv sync --locked
uv sync --locked --project frameworks/trl
uv sync --locked --project frameworks/unsloth_mlx
/usr/bin/caffeinate -i sh frameworks/unsloth_mlx/compare.sh run/mac-dpo-contrast
```

Both trainers read the same BF16 checkpoint and make two passes of 252 updates each. They use sigmoid DPO, one pair per update, rank 8, alpha 16, no dropout, all linear layers, and 16,232,448 trainable weights. AdamW uses a constant learning rate of 5e-6, zero weight decay and global gradient clipping at 1. Beta is 0.1. Both trainers compute the frozen reference scores once and evaluate the 128 validation pairs every 84 updates.

The tokenizer applies the chat template with thinking disabled and a 2,048-token limit. The earlier messages and tool results form the prompt. Only the final reply and its stop token enter the log-probability sum. The runner verifies the token IDs for every chosen and rejected reply against the lab encoder. Both trainers pad batches to a multiple of 32. TRL clears its MPS caches on each training step.

TRL saves its initial LoRA weights and both epoch permutations. MLX imports the same weights and verifies its seeded sample order against the saved permutations. Unsloth's sampler uses PyTorch on the CPU to reproduce the TRL order. MLX handles training. The original PyTorch lab uses Python's own shuffle with the same seed, 42.

The script times each training process with macOS time. Elapsed time and peak process memory include checkpoint loading, reference scoring, optimization, pair validation and saving the adapter. Answer generation and adapter conversion happen after both timers stop. The original lab's training timer starts after reference scoring and initial validation.

The MLX adapter exporter verifies tensor names, shapes, rank and scale. The lab's PyTorch evaluator then runs both adapters with the same greedy decoder, tool implementations and grader. The results include 45 deadline validation questions, 60 deadline test questions and the 60 original order-support test conversations. Inspect individual replies in each output directory's traces.jsonl. The phrase-based grader can reject a correct paraphrase.
