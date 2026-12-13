#!/bin/sh
# Use the same merged Part 1 weights as the repeat-order experiment.
set -eu
DATA=run/wands
OUT=${OUT:-run/search}
START=results/order_support/qwen3.5-4b/sft-checkpoint/model
REV=3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5
pt() {
    command=$1
    shift
    uv run --locked python -m posttrain "$command" --model "$START" \
        --task tasks.catalog_search --template-args '{"enable_thinking": false}' \
        --max-new-tokens 24 "$@"
}
evaluate() {
    split=$1 name=$2
    shift 2
    pt eval --data "$DATA/$split.jsonl" --out "$OUT/$split-$name" "$@"
}
fit() {
    method=$1 rate=$2 seed=$3 split=${4:-valid}
    name=$method-$rate-$seed
    set --
    if [ "$method" = imitate ]; then set -- --imitate-best; fi
    if [ "$method" = mixed ]; then set -- --imitate-best mixed; fi
    pt grpo --train "$DATA/train.jsonl" --samples 4 --learning-rate "$rate" \
        --seed "$seed" --out "$OUT/$name" "$@"
    evaluate "$split" "$name" --adapter "$OUT/$name/adapter"
}

case "${1:-}" in
    data)
        mkdir -p "$DATA"
        for file in label product query; do
            curl -fsSL --retry 2 "https://raw.githubusercontent.com/wayfair/WANDS/$REV/dataset/$file.csv" \
                -o "$DATA/$file.csv"
        done
        uv run --locked python -m tasks.catalog_search
        ;;
    probe)
        evaluate dev plain --variant plain
        evaluate dev short --variant short
        pt grpo --train "$DATA/dev.jsonl" --sample-only --out "$OUT/probe"
        ;;
    validate)
        evaluate valid start
        for seed in 42 7 123; do
            for rate in 1e-5 5e-5; do
                for method in grpo imitate; do
                    fit "$method" "$rate" "$seed"
                done
            done
        done
        ;;
    ties)
        for seed in 42 7 123; do fit mixed 1e-5 "$seed"; done
        ;;
    repeat)
        # Additional seeds use the rates fixed in the initial comparison.
        for seed in 0 1 2 3 4 5 6; do
            for method in grpo imitate; do fit "$method" 1e-5 "$seed" test; done
        done
        ;;
    test|retention)
        # Pass each method's selected rate after measuring all validation scores.
        grpo=${2:?GRPO learning rate} imitate=${3:?imitation learning rate}
        if [ "$1" = test ]; then evaluate test start; fi
        for seed in 42 7 123; do
            for name in "grpo-$grpo-$seed" "imitate-$imitate-$seed"; do
                if [ "$1" = test ]; then
                    evaluate test "$name" --adapter "$OUT/$name/adapter"
                else
                    uv run --locked python -m posttrain eval --model "$START" \
                        --template-args '{"enable_thinking": false}' --task tasks.order_support \
                        --data data/order_support/test.jsonl --adapter "$OUT/$name/adapter" \
                        --out "$OUT/part1-$name"
                fi
            done
        done
        ;;
    *) echo "Usage: $0 data|probe|validate|ties|repeat|(test|retention) GRPO_RATE IMITATION_RATE" >&2; exit 2 ;;
esac
