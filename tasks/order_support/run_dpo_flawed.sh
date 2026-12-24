#!/bin/sh
# Part 2, second experiment: what if the better reply is not good enough to copy?
#   Steps 1 to 4: replies of the base model. Both sides of a pair are too long, and only the
#                 chosen one answers first.
#   Steps 5 to 7: the model's own replies. Both sides answer first and are too long, and the
#                 chosen one is shorter.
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
PART1=$OUT/sft-checkpoint/model
LONG=$OUT/flawed-sft-checkpoint/model
REPLAY=$DATA/train-60.jsonl
ANSWER='{"enable_thinking": false}'

pt() { uv run --locked python -m posttrain "$@"; }
pref() { uv run --locked python -m tasks.order_support.preferences "$@"; }

# with_replay FILE: the SFT rows in FILE.jsonl and the 70 training conversations of part 1
with_replay() {
    [ -e "$PREF/$1-replay.jsonl" ] || cat "$PREF/$1.jsonl" "$REPLAY" > "$PREF/$1-replay.jsonl"
}
# sft NAME MODEL KIND SEED: SFT on the chosen replies of the KIND pairs
sft() {
    [ -e "$RUNS/$1" ] || pt sft --model "$2" --template-args "$ANSWER" \
        --train "$PREF/train-$3-chosen-replay.jsonl" --valid "$PREF/valid-$3-chosen.jsonl" \
        --rank 8 --epochs 2 --learning-rate 2e-5 --gradient-checkpointing \
        --seed "$4" --out "$RUNS/$1"
}
# dpo NAME MODEL PAIRS EVERY WEIGHT SEED [extra arguments]
dpo() {
    name=$1 model=$2 pairs=$3 every=$4 weight=$5 seed=$6
    shift 6
    [ -e "$RUNS/$name" ] || pt dpo --model "$model" --template-args "$ANSWER" \
        --pairs "$PREF/train-$pairs.jsonl" --valid "$PREF/valid-$pairs.jsonl" \
        --valid-every "$every" --rank 8 --epochs 2 --beta 0.1 --learning-rate 5e-6 \
        --replay "$REPLAY" --gradient-checkpointing --sft-weight "$weight" --seed "$seed" \
        --out "$RUNS/$name" "$@"
}
# evaluate NAME DATA_FILE MODEL [ADAPTER]
evaluate() {
    [ -e "$RUNS/$1" ] || pt eval --model "$3" --task tasks.order_support \
        --template-args "$ANSWER" --data "$2" --out "$RUNS/$1" ${4:+--adapter "$RUNS/$4"}
}

# 1. The starting model: the rank-1 adapter of part 1, added to the base weights
[ -e "$PART1" ] || pt merge --model "$BASE" --revision "$REVISION" \
    --adapter "$OUT/sft-60-rank-1/adapter" --out "$PART1"

# 2. The base model answers the training questions under two instructions that ask for a full
#    explanation. One of them also asks for the answer first.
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
with_replay train-flawed-chosen

# 4. SFT on the chosen replies, and DPO on the pairs without and with the SFT term
sft flawed-sft-replay "$PART1" flawed 42
evaluate valid-flawed-sft-replay "$PREF/valid.jsonl" "$PART1" flawed-sft-replay/adapter
for weight in 0.0 0.2; do
    run=flawed-dpo-replay-sft-$weight
    dpo "$run" "$PART1" flawed-pairs-contrast 168 "$weight" 42
    evaluate "valid-$run" "$PREF/valid.jsonl" "$PART1" "$run/adapter"
done

# 5. The SFT model of step 4 answers first and writes too much. It is the new starting model,
#    and it answers the same questions several times. The rubric pairs short with long replies.
[ -e "$LONG" ] || pt merge --model "$PART1" --adapter "$RUNS/flawed-sft-replay/adapter" --out "$LONG"
# own PROMPTS REPLIES SAMPLES
own() {
    [ -e "$PREF/$2.jsonl" ] || pt sample --model "$LONG" --task tasks.order_support \
        --template-args "$ANSWER" --samples "$3" --seed 42 --temperature 0.8 \
        --data "$PREF/$1.jsonl" --out "$PREF/$2.jsonl"
}
own train-prompts-sft train-shorter-replies 6
own valid-prompts-sft valid-shorter-replies 4
for split in train valid; do
    [ -e "$PREF/$split-shorter-pairs.jsonl" ] || pref pairs --split $split --shorter \
        --replies "$PREF/$split-shorter-replies.jsonl"
done
with_replay train-shorter-chosen

# 6. SFT on the shorter replies, and DPO on the pairs without and with the SFT term.
#    Validation chooses the DPO checkpoint: the most replies that follow every rule, and
#    the earlier step when two are equal.
sft shorter-sft-replay "$LONG" shorter 42
evaluate valid-shorter-sft-replay "$PREF/valid.jsonl" "$LONG" shorter-sft-replay/adapter
for weight in 0.0 0.2; do
    run=shorter-dpo-replay-sft-$weight
    dpo "$run" "$LONG" shorter-pairs 67 "$weight" 42 --keep-checkpoints
    for step in 67 134 201; do
        evaluate "valid-$run-step-$step" "$PREF/valid.jsonl" "$LONG" "$run/step-$step/adapter"
    done
    evaluate "valid-$run" "$PREF/valid.jsonl" "$LONG" "$run/adapter"
done

# 7. The final test, run once: 60 customers that no earlier step has used
FRESH=$PREF/fresh.jsonl
FIRST_SFT=sft-replay-lr-2e-5
FIRST_DPO=dpo-contrast-replay-sft-0.0-beta-0.1-lr-5e-6
FIRST_DPO_SFT=dpo-contrast-replay-sft-0.2-beta-0.1-lr-5e-6
evaluate fresh-start "$FRESH" "$PART1"
for run in $FIRST_SFT $FIRST_DPO $FIRST_DPO_SFT \
    flawed-sft-replay flawed-dpo-replay-sft-0.0 flawed-dpo-replay-sft-0.2; do
    evaluate "fresh-$run" "$FRESH" "$PART1" "$run/adapter"
done
evaluate fresh-shorter-start "$FRESH" "$LONG"
evaluate part1-test-shorter-start "$DATA/test.jsonl" "$LONG"
# DPO_STEP and DPO_SFT_STEP are the checkpoints that validation chose in step 6
DPO_STEP=134
DPO_SFT_STEP=134
# both RUN ADAPTER: the new questions and the part 1 test
both() {
    evaluate "fresh-$1" "$FRESH" "$LONG" "$2/adapter"
    evaluate "part1-test-$1" "$DATA/test.jsonl" "$LONG" "$2/adapter"
}
both shorter-sft-replay shorter-sft-replay
both shorter-dpo-replay-sft-0.0-step-$DPO_STEP shorter-dpo-replay-sft-0.0/step-$DPO_STEP
both shorter-dpo-replay-sft-0.2-step-$DPO_SFT_STEP shorter-dpo-replay-sft-0.2/step-$DPO_SFT_STEP

# 8. The three methods of step 6 with a second seed, at the same steps. Validation at step 201
#    and at the end shows whether the second epoch changes the replies in the same way.
sft shorter-sft-replay-seed-7 "$LONG" shorter 7
evaluate fresh-shorter-sft-replay-seed-7 "$FRESH" "$LONG" shorter-sft-replay-seed-7/adapter
for spec in 0.0:$DPO_STEP 0.2:$DPO_SFT_STEP; do
    run=shorter-dpo-replay-sft-${spec%:*}-seed-7
    dpo "$run" "$LONG" shorter-pairs 67 "${spec%:*}" 7 --keep-checkpoints
    evaluate "fresh-$run-step-${spec#*:}" "$FRESH" "$LONG" "$run/step-${spec#*:}/adapter"
    evaluate "valid-$run-step-201" "$PREF/valid.jsonl" "$LONG" "$run/step-201/adapter"
    evaluate "valid-$run" "$PREF/valid.jsonl" "$LONG" "$run/adapter"
done

# 9. Control: the same starting model with SFT on the good chosen replies of the first experiment
run=shorter-start-sft-good-replay
[ -e "$RUNS/$run" ] || pt sft --model "$LONG" --template-args "$ANSWER" \
    --train "$PREF/train-chosen-replay.jsonl" --valid "$PREF/valid-chosen.jsonl" \
    --rank 8 --epochs 2 --learning-rate 2e-5 --gradient-checkpointing \
    --seed 42 --out "$RUNS/$run"
both "$run" "$run"

pref report "$RUNS/fresh-start" "$RUNS/fresh-$FIRST_SFT" "$RUNS/fresh-$FIRST_DPO" \
    "$RUNS/fresh-$FIRST_DPO_SFT" "$RUNS"/fresh-flawed-* "$RUNS"/fresh-shorter-* \
    --out "$RUNS/fresh-report.json"

# 10. What samples of the two starting models show about the choice between SFT and DPO. This
#    check was added after the runs.
[ -e "$PREF/valid-start-samples.jsonl" ] || pt sample --model "$PART1" \
    --task tasks.order_support --template-args "$ANSWER" --samples 8 --seed 42 \
    --temperature 0.8 --data "$PREF/valid-prompts-sft.jsonl" --out "$PREF/valid-start-samples.jsonl"
for replies in valid-start-samples valid-shorter-replies; do
    pref samples --split valid --replies "$PREF/$replies.jsonl"
done

# 11. Would other instructions be enough, without training? This control was added after the runs.
# prompted NAME VARIANT SET MODEL [RUN]
prompted() {
    [ -e "$RUNS/$1" ] || pt eval --model "$4" --task tasks.order_support --variant "$2" \
        --template-args "$ANSWER" --data "$PREF/$3.jsonl" --out "$RUNS/$1" \
        ${5:+--adapter "$RUNS/$5/adapter"}
}
for variant in no_guarantee rubric rubric_no_guarantee; do
    prompted "valid-shorter-start-$variant" "$variant" valid "$LONG"
done
for run in shorter-dpo-replay-sft-0.2 shorter-dpo-replay-sft-0.2-seed-7; do
    prompted "valid-$run-no_guarantee" no_guarantee valid "$LONG" "$run"
done
# Validation chose the variant for the 60 new questions
prompted fresh-start-rubric_no_guarantee rubric_no_guarantee fresh "$PART1"
prompted fresh-shorter-start-rubric_no_guarantee rubric_no_guarantee fresh "$LONG"

# 12. Rules that say when each opening applies, with and without three example conversations, on
#     both trained models and on the base model. This control was added after step 11.
# instructed NAME VARIANT DATA_FILE MODEL [extra arguments]
instructed() {
    name=$1 variant=$2 file=$3 model=$4
    shift 4
    [ -e "$RUNS/$name" ] || pt eval --model "$model" --task tasks.order_support \
        --variant "$variant" --template-args "$ANSWER" --data "$file" --out "$RUNS/$name" "$@"
}
for variant in explicit rubric rubric_no_guarantee clear_rules clear_rules_examples; do
    instructed "valid-base-$variant" "$variant" "$PREF/valid.jsonl" "$BASE" --revision "$REVISION"
done
instructed valid-base-clear_rules-reasoning clear_rules "$PREF/valid.jsonl" "$BASE" \
    --revision "$REVISION" --template-args '{"enable_thinking": true}' --max-new-tokens 1216
instructed valid-start-rubric_no_guarantee rubric_no_guarantee "$PREF/valid.jsonl" "$PART1"
for variant in clear_rules clear_rules_examples; do
    instructed "valid-start-$variant" "$variant" "$PREF/valid.jsonl" "$PART1"
    instructed "valid-shorter-start-$variant" "$variant" "$PREF/valid.jsonl" "$LONG"
done
# Validation chose one variant per model for the new questions and the part 1 test. The base model
# also answers the new questions with the policy alone, for comparison.
instructed fresh-base-explicit explicit "$FRESH" "$BASE" --revision "$REVISION"
for spec in "fresh $FRESH" "part1-test $DATA/test.jsonl"; do
    set=${spec% *} file=${spec#* }
    instructed "$set-base-clear_rules" clear_rules "$file" "$BASE" --revision "$REVISION"
    instructed "$set-start-clear_rules_examples" clear_rules_examples "$file" "$PART1"
    instructed "$set-shorter-start-clear_rules_examples" clear_rules_examples "$file" "$LONG"
done
