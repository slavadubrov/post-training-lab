#!/bin/sh
# Part 2: does DPO on preference pairs beat further SFT on the chosen replies?
# Run from the repository root, after run.sh: sh tasks/order_support/run_dpo.sh
# A step whose output exists is skipped, so an interrupted run can continue.
set -eu

BASE="Qwen/Qwen3.5-4B"
REVISION="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
DATA=data/order_support
PREF=$DATA/preference
OUT=results/order_support/qwen3.5-4b
RUNS=$OUT/preference
START=$OUT/sft-checkpoint/model
ANSWER='{"enable_thinking": false}'

pt() { uv run --locked python -m posttrain "$@"; }
pref() { uv run --locked python -m tasks.order_support.preferences "$@"; }

# evaluate NAME DATA_FILE [extra arguments]: the starting model, alone or with an adapter
evaluate() {
    name=$1 file=$2
    shift 2
    [ -e "$RUNS/$name" ] || pt eval --model "$START" --task tasks.order_support \
        --template-args "$ANSWER" --data "$file" --out "$RUNS/$name" "$@"
}

# 1. The starting model: the rank-1 adapter of part 1, added to the base weights
[ -e "$START" ] || pt merge --model "$BASE" --revision "$REVISION" \
    --adapter "$OUT/sft-60-rank-1/adapter" --out "$START"

# 2. Deadline questions for new customers, and the prompts that collect replies to them
[ -e "$PREF/train.jsonl" ] || pref build

# 3. Candidate replies: one from the starting model and six from the prompted base model,
#    then four more from the base model with a stricter instruction
for split in train valid; do
    [ -e "$PREF/$split-replies-sft.jsonl" ] || pt sample --model "$START" \
        --task tasks.order_support --template-args "$ANSWER" --samples 1 --temperature 0 \
        --data "$PREF/$split-prompts-sft.jsonl" --out "$PREF/$split-replies-sft.jsonl"
    [ -e "$PREF/$split-replies-base.jsonl" ] || pt sample --model "$BASE" --revision "$REVISION" \
        --task tasks.order_support --template-args "$ANSWER" --samples 2 --temperature 0.8 \
        --data "$PREF/$split-prompts.jsonl" --out "$PREF/$split-replies-base.jsonl"
    [ -e "$PREF/$split-replies-second.jsonl" ] || pt sample --model "$BASE" --revision "$REVISION" \
        --task tasks.order_support --template-args "$ANSWER" --samples 4 --temperature 0.8 --seed 7 \
        --data "$PREF/$split-prompts-second.jsonl" --out "$PREF/$split-replies-second.jsonl"
    # 4. The rubric scores every reply and pairs the best one with up to two worse ones
    [ -e "$PREF/$split-pairs.jsonl" ] || pref pairs --split "$split" \
        --replies "$PREF/$split-replies-sft.jsonl" "$PREF/$split-replies-base.jsonl" \
        "$PREF/$split-replies-second.jsonl"
done

# 5. Two controls without training: the starting model, and the rubric written into its prompt
evaluate valid-start "$PREF/valid.jsonl"
evaluate valid-rubric-prompt "$PREF/valid.jsonl" --variant rubric

# 6. Both methods from the same model, with the same prompts, rank, steps and learning rates
EPOCHS=2
for rate in 2e-5 1e-4; do
    [ -e "$RUNS/sft-lr-$rate" ] || pt sft --model "$START" --template-args "$ANSWER" \
        --train "$PREF/train-chosen.jsonl" --valid "$PREF/valid-chosen.jsonl" \
        --rank 8 --epochs $EPOCHS --learning-rate "$rate" --out "$RUNS/sft-lr-$rate"
    evaluate "valid-sft-lr-$rate" "$PREF/valid.jsonl" --adapter "$RUNS/sft-lr-$rate/adapter"
    for beta in 0.1 0.5; do
        name="dpo-beta-$beta-lr-$rate"
        [ -e "$RUNS/$name" ] || pt dpo --model "$START" --template-args "$ANSWER" \
            --pairs "$PREF/train-pairs.jsonl" --valid "$PREF/valid-pairs.jsonl" --valid-every 56 \
            --rank 8 --epochs $EPOCHS --beta "$beta" --learning-rate "$rate" --out "$RUNS/$name"
        evaluate "valid-$name" "$PREF/valid.jsonl" --adapter "$RUNS/$name/adapter"
    done
done

# 7. Added after the validation results of step 6: every DPO run wrote fewer preferred
#    replies than further SFT. Two lower learning rates for DPO on the same pairs.
dpo() {
    name=$1 pairs=$2 every=$3 rate=$4
    [ -e "$RUNS/$name" ] || pt dpo --model "$START" --template-args "$ANSWER" \
        --pairs "$PREF/train-$pairs.jsonl" --valid "$PREF/valid-$pairs.jsonl" --valid-every "$every" \
        --rank 8 --epochs $EPOCHS --beta 0.1 --learning-rate "$rate" --out "$RUNS/$name"
    evaluate "valid-$name" "$PREF/valid.jsonl" --adapter "$RUNS/$name/adapter"
}
dpo dpo-beta-0.1-lr-5e-6 pairs 56 5e-6
dpo dpo-beta-0.1-lr-2e-6 pairs 56 2e-6

# 8. Added after step 7: the DPO replies opened with "Yes" for every verdict. One more
#    pair per prompt rejects the chosen reply with the wrong verdict (252 pairs, 504 steps).
dpo dpo-contrast-beta-0.1-lr-5e-6 pairs-contrast 84 5e-6

pref report "$RUNS/valid-start" "$RUNS/valid-rubric-prompt" "$RUNS"/valid-sft-* "$RUNS"/valid-dpo-* \
    --out "$RUNS/valid-report.json"

# 9. The runs chosen on validation by the rule in the task README
SFT=$RUNS/sft-lr-2e-5/adapter
DPO=$RUNS/dpo-contrast-beta-0.1-lr-5e-6/adapter
DPO_FIRST=$RUNS/dpo-beta-0.1-lr-5e-6/adapter

# 10. The chosen runs must not fail a part 1 validation conversation
evaluate part1-valid-start "$DATA/valid.jsonl"
evaluate part1-valid-sft "$DATA/valid.jsonl" --adapter "$SFT"
evaluate part1-valid-dpo "$DATA/valid.jsonl" --adapter "$DPO"
for run in sft dpo; do
    pt compare --candidate "$RUNS/part1-valid-$run" --control "$RUNS/part1-valid-start" \
        --out "$RUNS/part1-valid-$run/compare.json"
done

# 11. The final test, run once: new deadline questions and the part 1 test
for set in test part1-test; do
    file=$PREF/test.jsonl
    [ $set = test ] || file=$DATA/test.jsonl
    evaluate "$set-start" "$file"
    evaluate "$set-rubric-prompt" "$file" --variant rubric
    evaluate "$set-sft" "$file" --adapter "$SFT"
    evaluate "$set-dpo" "$file" --adapter "$DPO"
done
evaluate test-dpo-first-pairs "$PREF/test.jsonl" --adapter "$DPO_FIRST"
pref report "$RUNS/test-start" "$RUNS/test-rubric-prompt" "$RUNS/test-sft" "$RUNS/test-dpo" \
    "$RUNS/test-dpo-first-pairs" --out "$RUNS/test-report.json"
for run in rubric-prompt sft dpo; do
    pt compare --candidate "$RUNS/part1-test-$run" --control "$RUNS/part1-test-start" \
        --out "$RUNS/part1-test-$run/compare.json"
done

# 12. How far each adapter moved the two replies of every validation pair
for run in sft-lr-2e-5 dpo-beta-0.1-lr-5e-6 dpo-contrast-beta-0.1-lr-5e-6; do
    [ -e "$RUNS/$run/margins.json" ] || pt margins --model "$START" --template-args "$ANSWER" \
        --adapter "$RUNS/$run/adapter" --pairs "$PREF/valid-pairs-contrast.jsonl" \
        --out "$RUNS/$run/margins.json"
done

# Steps 13 to 17 were added after the first test. They aim at both results at once:
# the new replies, and the part 1 conversations the first two adapters had lost.

# both NAME: the new validation questions and the part 1 validation conversations
both() {
    evaluate "valid-$1" "$PREF/valid.jsonl" --adapter "$RUNS/$1/adapter"
    evaluate "part1-valid-$1" "$DATA/valid.jsonl" --adapter "$RUNS/$1/adapter"
}
# train NAME PAIRS EVERY [extra arguments]: DPO at beta 0.1 and learning rate 5e-6
train() {
    name=$1 pairs=$2 every=$3
    shift 3
    [ -e "$RUNS/$name" ] || pt dpo --model "$START" --template-args "$ANSWER" \
        --pairs "$PREF/$pairs" --valid "$PREF/valid-pairs-contrast.jsonl" --valid-every "$every" \
        --rank 8 --epochs $EPOCHS --beta 0.1 --learning-rate 5e-6 --out "$RUNS/$name" "$@"
    both "$name"
}

# 13. An SFT term on the chosen reply, with two weights
for weight in 1.0 0.2; do
    train "dpo-contrast-sft-$weight-beta-0.1-lr-5e-6" train-pairs-contrast.jsonl 84 \
        --sft-weight "$weight"
done

# 14. Replay: the 70 training conversations of part 1 are trained again, for SFT and for DPO
REPLAY=$DATA/train-60.jsonl
[ -e "$PREF/train-chosen-replay.jsonl" ] || cat "$PREF/train-chosen.jsonl" "$REPLAY" \
    > "$PREF/train-chosen-replay.jsonl"
[ -e "$RUNS/sft-replay-lr-2e-5" ] || pt sft --model "$START" --template-args "$ANSWER" \
    --train "$PREF/train-chosen-replay.jsonl" --valid "$PREF/valid-chosen.jsonl" \
    --rank 8 --epochs $EPOCHS --learning-rate 2e-5 --out "$RUNS/sft-replay-lr-2e-5"
both sft-replay-lr-2e-5
for weight in 0.0 0.2; do
    train "dpo-contrast-replay-sft-$weight-beta-0.1-lr-5e-6" train-pairs-contrast.jsonl 84 \
        --sft-weight "$weight" --replay "$REPLAY"
done
FINAL=dpo-contrast-replay-sft-0.2-beta-0.1-lr-5e-6

# 15. The final configuration with a second seed
train dpo-contrast-replay-sft-0.2-seed-7 train-pairs-contrast.jsonl 168 \
    --sft-weight 0.2 --replay "$REPLAY" --seed 7

# 16. Three times the prompts: 180 more training customers, sampled and paired as in steps 3 and 4
[ -e "$PREF/more.jsonl" ] || pref build --more
[ -e "$PREF/more-replies-sft.jsonl" ] || pt sample --model "$START" \
    --task tasks.order_support --template-args "$ANSWER" --samples 1 --temperature 0 \
    --data "$PREF/more-prompts-sft.jsonl" --out "$PREF/more-replies-sft.jsonl"
[ -e "$PREF/more-replies-base.jsonl" ] || pt sample --model "$BASE" --revision "$REVISION" \
    --task tasks.order_support --template-args "$ANSWER" --samples 2 --temperature 0.8 \
    --data "$PREF/more-prompts.jsonl" --out "$PREF/more-replies-base.jsonl"
[ -e "$PREF/more-replies-second.jsonl" ] || pt sample --model "$BASE" --revision "$REVISION" \
    --task tasks.order_support --template-args "$ANSWER" --samples 4 --temperature 0.8 --seed 7 \
    --data "$PREF/more-prompts-second.jsonl" --out "$PREF/more-replies-second.jsonl"
[ -e "$PREF/more-pairs.jsonl" ] || pref pairs --split more \
    --replies "$PREF/more-replies-sft.jsonl" "$PREF/more-replies-base.jsonl" \
    "$PREF/more-replies-second.jsonl"
[ -e "$PREF/large-pairs-contrast.jsonl" ] || cat "$PREF/train-pairs-contrast.jsonl" \
    "$PREF/more-pairs-contrast.jsonl" > "$PREF/large-pairs-contrast.jsonl"
[ -e "$PREF/large-chosen-replay.jsonl" ] || cat "$PREF/train-chosen.jsonl" \
    "$PREF/more-chosen.jsonl" "$REPLAY" > "$PREF/large-chosen-replay.jsonl"
[ -e "$RUNS/sft-large-replay-lr-2e-5" ] || pt sft --model "$START" --template-args "$ANSWER" \
    --train "$PREF/large-chosen-replay.jsonl" --valid "$PREF/valid-chosen.jsonl" \
    --rank 8 --epochs $EPOCHS --learning-rate 2e-5 --out "$RUNS/sft-large-replay-lr-2e-5"
both sft-large-replay-lr-2e-5
train dpo-large-replay-sft-0.2 large-pairs-contrast.jsonl 168 --sft-weight 0.2 --replay "$REPLAY"

# 17. The second test: the final configuration, and four runs reported next to it
for run in $FINAL dpo-contrast-replay-sft-0.2-seed-7 dpo-large-replay-sft-0.2 \
    sft-replay-lr-2e-5 sft-large-replay-lr-2e-5; do
    evaluate "test-$run" "$PREF/test.jsonl" --adapter "$RUNS/$run/adapter"
    evaluate "part1-test-$run" "$DATA/test.jsonl" --adapter "$RUNS/$run/adapter"
    [ -e "$RUNS/part1-test-$run/compare.json" ] || pt compare \
        --candidate "$RUNS/part1-test-$run" --control "$RUNS/part1-test-start" \
        --out "$RUNS/part1-test-$run/compare.json"
done
pref report "$RUNS/test-$FINAL" "$RUNS/test-dpo-contrast-replay-sft-0.2-seed-7" \
    "$RUNS/test-dpo-large-replay-sft-0.2" "$RUNS/test-sft-replay-lr-2e-5" \
    "$RUNS/test-sft-large-replay-lr-2e-5" --out "$RUNS/test-report-2.json"
for run in $FINAL dpo-contrast-sft-0.2-beta-0.1-lr-5e-6 \
    dpo-contrast-replay-sft-0.0-beta-0.1-lr-5e-6 sft-replay-lr-2e-5; do
    [ -e "$RUNS/$run/margins.json" ] || pt margins --model "$START" --template-args "$ANSWER" \
        --adapter "$RUNS/$run/adapter" --pairs "$PREF/valid-pairs-contrast.jsonl" \
        --out "$RUNS/$run/margins.json"
done

# 18. Added after the second test: the final configuration with 14 and with 28 of the 70 replay rows
[ -e "$PREF/replay-24.jsonl" ] || head -28 "$REPLAY" > "$PREF/replay-24.jsonl"
train dpo-contrast-replay-12-sft-0.2 train-pairs-contrast.jsonl 168 \
    --sft-weight 0.2 --replay "$DATA/train-12.jsonl"
train dpo-contrast-replay-24-sft-0.2 train-pairs-contrast.jsonl 168 \
    --sft-weight 0.2 --replay "$PREF/replay-24.jsonl"
