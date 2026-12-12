#!/bin/sh
# Run from the repository root with the merged Part 1 checkpoint.
set -eu

DATA=data/order_support/repeat
OUT=results/order_support/qwen3.5-4b
START=$OUT/sft-checkpoint/model
RUNS=${RUNS:-run/repeat}
TASK=tasks.order_support.repeat
ANSWER='{"enable_thinking": false}'

pt() { uv run --locked python -m posttrain "$@"; }
model() {
    command=$1
    shift
    pt "$command" --model "$START" --template-args "$ANSWER" "$@"
}
evaluate() {
    split=$1 name=$2
    shift 2
    model eval --task "$TASK" --data "$DATA/$split.jsonl" --max-new-tokens 96 \
        --out "$RUNS/$split-$name" "$@"
}
fit() {
    method=$1 rate=$2 seed=$3
    name=$method-$rate-$seed
    if [ "$method" = sft ]; then
        set -- --train "$DATA/train-chat.jsonl"
    else
        set -- --train "$DATA/train.jsonl" --task "$TASK" --samples 4
    fi
    model "$method" "$@" --rank 8 --epochs 1 --learning-rate "$rate" --seed "$seed" --out "$RUNS/$name"
    evaluate valid "$name" --adapter "$RUNS/$name/adapter"
}

case "${1:-}" in
    probe)
        model grpo --sample-only --task "$TASK" --train "$DATA/dev.jsonl" --out "$RUNS/dev-start"
        model grpo --sample-only --task "$TASK" --train "$DATA/dev-cutoff.jsonl" --out "$RUNS/dev-cutoff"
        ;;
    validation)
        evaluate valid start
        evaluate valid count --variant count
        fit sft 2e-5 42
        fit sft 1e-4 42
        fit grpo 1e-5 42
        fit grpo 5e-5 42
        ;;
    *) echo "Use probe or validation." >&2; exit 2 ;;
esac
