#!/bin/sh
# Part 2, second experiment: what if the better reply is not good enough to copy?
# In these pairs both replies are too long, and only the chosen one answers first.
# Run from the repository root: sh tasks/order_support/run_dpo_flawed.sh
# It needs the part 1 adapter from run.sh and the data files in the repository.
# A step whose output exists is skipped, so an interrupted run can continue.
set -eu

BASE="Qwen/Qwen3.5-4B"
REVISION="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATA=data/order_support
PREF=$DATA/preference
OUT=results/order_support/qwen3.5-4b
RUNS=$OUT/preference
START=$OUT/sft-checkpoint/model
REPLAY=$DATA/train-60.jsonl
ANSWER='{"enable_thinking": false}'

pt() { uv run --locked python -m posttrain "$@"; }
pref() { uv run --locked python -m tasks.order_support.preferences "$@"; }

# 1. The starting model: the rank-1 adapter of part 1, added to the base weights
[ -e "$START" ] || pt merge --model "$BASE" --revision "$REVISION" \
    --adapter "$OUT/sft-60-rank-1/adapter" --out "$START"

# 2. The replies: the base model answers the same customers under two instructions that ask
#    for a full explanation. One of them also asks for the answer first.
[ -e "$PREF/train-flawed-prompts.jsonl" ] || pref build --flawed
# sample PROMPTS REPLIES SAMPLES SEED
sample() {
    [ -e "$PREF/$2.jsonl" ] || pt sample --model "$BASE" --revision "$REVISION" \
        --task tasks.order_support --template-args "$ANSWER" --samples "$3" --seed "$4" \
        --temperature 0.8 --data "$PREF/$1.jsonl" --out "$PREF/$2.jsonl"
}
sample train-flawed-prompts train-flawed-replies 3 42
sample train-flawed-prompts-no train-flawed-replies-no 4 43
sample valid-flawed-prompts valid-flawed-replies 2 42

# 3. The rubric keeps accurate replies over the word limit and pairs them by length
[ -e "$PREF/train-flawed-pairs.jsonl" ] || pref pairs --split train --flawed --replies \
    "$PREF/train-flawed-replies.jsonl" "$PREF/train-flawed-replies-no.jsonl"
[ -e "$PREF/valid-flawed-pairs.jsonl" ] || pref pairs --split valid --flawed --replies \
    "$PREF/valid-flawed-replies.jsonl"
[ -e "$PREF/train-flawed-chosen-replay.jsonl" ] || cat "$PREF/train-flawed-chosen.jsonl" \
    "$REPLAY" > "$PREF/train-flawed-chosen-replay.jsonl"

# evaluate NAME DATA_FILE [ADAPTER]
evaluate() {
    [ -e "$RUNS/$1" ] || pt eval --model "$START" --task tasks.order_support \
        --template-args "$ANSWER" --data "$2" --out "$RUNS/$1" ${3:+--adapter "$3"}
}
sft() {
    [ -e "$RUNS/$1" ] || pt sft --model "$START" --template-args "$ANSWER" \
        --train "$PREF/train-flawed-chosen-replay.jsonl" --valid "$PREF/valid-flawed-chosen.jsonl" \
        --rank 8 --epochs 2 --learning-rate 2e-5 --gradient-checkpointing \
        --seed "$2" --out "$RUNS/$1"
}
dpo() {
    [ -e "$RUNS/$1" ] || pt dpo --model "$START" --template-args "$ANSWER" \
        --pairs "$PREF/train-flawed-pairs-contrast.jsonl" \
        --valid "$PREF/valid-flawed-pairs-contrast.jsonl" --valid-every 168 \
        --rank 8 --epochs 2 --beta 0.1 --learning-rate 5e-6 --replay "$REPLAY" \
        --gradient-checkpointing --sft-weight "$2" --seed "$3" --out "$RUNS/$1"
}

# 4. SFT on the chosen replies, and DPO on the pairs with three weights of the SFT term.
#    Every run repeats the 70 part 1 training conversations.
sft flawed-sft-replay 42
for weight in 0.0 0.2 1.0; do
    dpo "flawed-dpo-replay-sft-$weight" "$weight" 42
done

# A look at the 45 validation questions before the test questions are used
for run in flawed-sft-replay flawed-dpo-replay-sft-0.0 flawed-dpo-replay-sft-0.2 \
    flawed-dpo-replay-sft-1.0; do
    evaluate "valid-$run" "$PREF/valid.jsonl" "$RUNS/$run/adapter"
done

# 5. A second seed for SFT, for plain DPO and for the SFT term of the first experiment
sft flawed-sft-replay-seed-7 7
for weight in 0.0 0.2; do
    dpo "flawed-dpo-replay-sft-$weight-seed-7" "$weight" 7
done

# 6. The final test, run once: 60 customers that no earlier step has used, and the part 1 test
evaluate fresh-start "$PREF/fresh.jsonl"
for run in flawed-sft-replay flawed-dpo-replay-sft-0.0 flawed-dpo-replay-sft-0.2 \
    flawed-dpo-replay-sft-1.0 flawed-sft-replay-seed-7 flawed-dpo-replay-sft-0.0-seed-7 \
    flawed-dpo-replay-sft-0.2-seed-7; do
    evaluate "fresh-$run" "$PREF/fresh.jsonl" "$RUNS/$run/adapter"
    evaluate "part1-test-$run" "$DATA/test.jsonl" "$RUNS/$run/adapter"
done

# 7. The same questions for three runs of the first experiment, whose chosen replies follow
#    every rule. They need the adapters from run_dpo.sh.
for run in sft-replay-lr-2e-5 dpo-contrast-replay-sft-0.0-beta-0.1-lr-5e-6 \
    dpo-contrast-replay-sft-0.2-beta-0.1-lr-5e-6; do
    [ ! -e "$RUNS/$run/adapter" ] || evaluate "fresh-$run" "$PREF/fresh.jsonl" "$RUNS/$run/adapter"
done
pref report "$RUNS/fresh-start" "$RUNS"/fresh-*lr-* "$RUNS"/fresh-flawed-* \
    --out "$RUNS/fresh-report.json"
