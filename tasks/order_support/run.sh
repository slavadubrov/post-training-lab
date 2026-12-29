#!/bin/sh
# Repeat the order-support experiment: prompts, controls, adapters, learning curve, final test.
# Run from the repository root: sh tasks/order_support/run.sh
# A step whose output directory exists is skipped, so an interrupted run can continue.
# The published outputs are in the default folder. To repeat the runs, name a new one:
# OUT=run/order-support sh tasks/order_support/run.sh
set -eu

MODEL="Qwen/Qwen3.5-4B"
REVISION="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATA=data/order_support
OUT=${OUT:-results/order_support/qwen3.5-4b}
ANSWER='{"enable_thinking": false}'
REASON='{"enable_thinking": true}'

pt() { uv run --locked python -m posttrain "$@"; }

# eval NAME DATA_FILE [extra arguments]: the prompted model or an adapter on one data file
evaluate() {
    name=$1 file=$2
    shift 2
    [ -e "$OUT/$name" ] || pt eval --model "$MODEL" --revision "$REVISION" \
        --task tasks.order_support --data "$DATA/$file" --out "$OUT/$name" "$@"
}

# train NAME TRAIN_FILE RANK
train() {
    [ -e "$OUT/$1" ] || pt sft --model "$MODEL" --revision "$REVISION" --template-args "$ANSWER" \
        --train "$DATA/$2" --valid "$DATA/valid-chat.jsonl" --rank "$3" --out "$OUT/$1"
}

# 1. Three prompts and the reasoning control on two sets of six conversations
for set in prompt-dev prompt-check; do
    for variant in default explicit few_shot; do
        evaluate "$set-$variant" "$set.jsonl" --variant "$variant" --template-args "$ANSWER"
    done
    evaluate "$set-reasoning" "$set.jsonl" --template-args "$REASON" --max-new-tokens 1216
done

# 2. The two controls on the validation set
evaluate valid-control valid.jsonl --template-args "$ANSWER"
evaluate valid-reasoning valid.jsonl --template-args "$REASON" --max-new-tokens 1216

# 3. One adapter per rank on 60 training conversations
for rank in 1 2 4 8 16; do
    train "sft-60-rank-$rank" train-60.jsonl "$rank"
    evaluate "valid-60-rank-$rank" valid.jsonl --template-args "$ANSWER" \
        --adapter "$OUT/sft-60-rank-$rank/adapter"
done

# 4. Learning curve at rank 8
for size in 12 240; do
    train "sft-$size-rank-8" "train-$size.jsonl" 8
    evaluate "valid-$size-rank-8" valid.jsonl --template-args "$ANSWER" \
        --adapter "$OUT/sft-$size-rank-8/adapter"
done

# 5. Final test with the adapter the validation rule selected: rank 1
evaluate test-control test.jsonl --template-args "$ANSWER"
evaluate test-reasoning test.jsonl --template-args "$REASON" --max-new-tokens 1216
evaluate test-60-rank-1 test.jsonl --template-args "$ANSWER" \
    --adapter "$OUT/sft-60-rank-1/adapter"

# 6. Paired outcomes and the rules written before the runs
for rank in 1 2 4 8 16; do
    pt compare --candidate "$OUT/valid-60-rank-$rank" \
        --control "$OUT/valid-control" "$OUT/valid-reasoning" \
        --min-pass-rate 0.95 --out "$OUT/valid-60-rank-$rank/compare.json"
done
pt compare --candidate "$OUT/test-60-rank-1" --control "$OUT/test-control" "$OUT/test-reasoning" \
    --min-pass-rate 0.95 --min-gain 3 --no-critical --out "$OUT/test-60-rank-1/compare.json"
