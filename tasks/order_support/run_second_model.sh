#!/bin/sh
# Check that the same commands work with a second model and without a task module.
# Run after tasks/order_support/run.sh, from the repository root. To repeat the runs, name new folders:
# QWEN=run/order-support GEMMA=run/order-support-gemma sh tasks/order_support/run_second_model.sh
set -eu

DATA=data/order_support
QWEN=${QWEN:-results/order_support/qwen3.5-4b}
GEMMA=${GEMMA:-results/order_support/gemma-4-e4b}
ANSWER='{"enable_thinking": false}'

pt() { uv run --locked python -m posttrain "$@"; }
step() { out=$1; shift; [ -e "$out" ] || pt "$@" --out "$out"; }

# Without a task, a reply passes when it equals the reference answer of its row.
step $QWEN/chat-control eval --model Qwen/Qwen3.5-4B --template-args "$ANSWER" \
    --data $DATA/valid-chat.jsonl
step $QWEN/chat-60-rank-8 eval --model Qwen/Qwen3.5-4B --template-args "$ANSWER" \
    --data $DATA/valid-chat.jsonl --adapter $QWEN/sft-60-rank-8/adapter
pt compare --candidate $QWEN/chat-60-rank-8 --control $QWEN/chat-control

# Gemma 4 writes tool calls in another format. Its tokenizer describes that format.
mkdir -p $GEMMA
[ -e $GEMMA/check.log ] || {
    pt check --model google/gemma-4-E4B-it --train $DATA/train-60.jsonl --rank 8 > $GEMMA/check.tmp
    mv $GEMMA/check.tmp $GEMMA/check.log
}
step $GEMMA/sft-60-rank-8 sft --model google/gemma-4-E4B-it --rank 8 \
    --train $DATA/train-60.jsonl --valid $DATA/valid-chat.jsonl
step $GEMMA/chat-control eval --model google/gemma-4-E4B-it --data $DATA/valid-chat.jsonl
step $GEMMA/chat-60-rank-8 eval --model google/gemma-4-E4B-it --data $DATA/valid-chat.jsonl \
    --adapter $GEMMA/sft-60-rank-8/adapter
pt compare --candidate $GEMMA/chat-60-rank-8 --control $GEMMA/chat-control

# The full task with the tool loop: Gemma calls the tools itself.
step $GEMMA/valid-control eval --model google/gemma-4-E4B-it --task tasks.order_support \
    --data $DATA/valid.jsonl
step $GEMMA/valid-60-rank-8 eval --model google/gemma-4-E4B-it --task tasks.order_support \
    --data $DATA/valid.jsonl --adapter $GEMMA/sft-60-rank-8/adapter
pt compare --candidate $GEMMA/valid-60-rank-8 --control $GEMMA/valid-control \
    --out $GEMMA/valid-60-rank-8/compare.json
