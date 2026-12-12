#!/bin/sh
# Run from the repository root with the merged Part 1 checkpoint.
set -eu

DATA=data/order_support/repeat
OUT=results/order_support/qwen3.5-4b
START=$OUT/sft-checkpoint/model
RUNS=${RUNS:-run/repeat}
TASK=tasks.order_support.repeat
SFT=1e-4
GRPO=5e-5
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

original() {
    split=$1 name=$2
    shift 2
    model eval --task tasks.order_support --data "data/order_support/$split.jsonl" \
        --out "$RUNS/part1-$split-$name" "$@"
}
compare() {
    pt compare --candidate "$RUNS/$1" --control "$RUNS/$2" --out "$RUNS/$1/compare.json"
}

case "${1:-}" in
    prepare)
        base=Qwen/Qwen3.5-4B
        rev=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
        [ ! -e "$START" ] || { echo "$START already exists" >&2; exit 1; }
        pt sft --model "$base" --revision "$rev" --template-args "$ANSWER" \
            --train data/order_support/train-60.jsonl --valid data/order_support/valid-chat.jsonl \
            --rank 1 --out "$RUNS/part1"
        pt merge --model "$base" --revision "$rev" --adapter "$RUNS/part1/adapter" --out "$START"
        ;;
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
    examples)
        evaluate valid examples --variant examples
        ;;
    repeat)
        fit sft "$SFT" 7
        fit grpo "$GRPO" 7
        ;;
    warm)
        mkdir -p "$RUNS"
        set -C
        # Two examples of each kind. Reserve the other 60 training rows for GRPO.
        sed -n '1,8p;49,52p' "$DATA/train-chat.jsonl" > "$RUNS/warm-chat.jsonl"
        sed '1,8d;49,52d' "$DATA/train.jsonl" > "$RUNS/remaining.jsonl"
        model sft --train "$RUNS/warm-chat.jsonl" --rank 8 --epochs 1 --learning-rate "$SFT" \
            --seed 42 --out "$RUNS/warm"
        model merge --adapter "$RUNS/warm/adapter" --out "$RUNS/warm/model"
        START=$RUNS/warm/model
        evaluate valid warm
        model grpo --train "$RUNS/remaining.jsonl" --task "$TASK" --samples 4 --rank 8 \
            --learning-rate "$GRPO" --seed 42 --out "$RUNS/warm-grpo"
        evaluate valid warm-grpo --adapter "$RUNS/warm-grpo/adapter"
        compare valid-warm-grpo valid-warm
        ;;
    longer)
        model grpo --train "$DATA/train.jsonl" --task "$TASK" --samples 4 --rank 8 \
            --epochs 3 --learning-rate "$GRPO" --seed 42 --out "$RUNS/grpo-longer"
        evaluate valid longer --adapter "$RUNS/grpo-longer/adapter"
        compare valid-longer "valid-grpo-$GRPO-42"
        ;;
    retention)
        original valid start
        for name in "sft-$SFT-42" "grpo-$GRPO-42"; do
            original valid "$name" --adapter "$RUNS/$name/adapter"
            compare "part1-valid-$name" part1-valid-start
        done
        ;;
    test)
        evaluate test start
        original test start
        for seed in 42 7; do
            for name in "sft-$SFT-$seed" "grpo-$GRPO-$seed"; do
                evaluate test "$name" --adapter "$RUNS/$name/adapter"
                original test "$name" --adapter "$RUNS/$name/adapter"
                compare "part1-test-$name" part1-test-start
            done
            compare "test-sft-$SFT-$seed" test-start
            pt compare --candidate "$RUNS/test-grpo-$GRPO-$seed" \
                --control "$RUNS/test-start" "$RUNS/test-sft-$SFT-$seed" \
                --out "$RUNS/test-grpo-$GRPO-$seed/compare.json"
        done
        ;;
    *) echo "Use prepare, probe, validation, examples, repeat, warm, retention, longer or test." >&2; exit 2 ;;
esac
