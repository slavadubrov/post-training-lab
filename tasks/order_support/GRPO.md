# When does GRPO improve multi-step tool use?

## Decision before training

Start from the merged rank-1 SFT checkpoint of Part 1. Its model file has SHA-256 `a1237b104b7024b54ba33d08bb41c12961342d41c69a78ca1d97e4c70c469e3a` on this Mac. Neither method sees the Part 2 adapter. The prompt, tool results and final record format are identical across training methods.

Each attempt starts a new conversation against the same read-only orders. Only the application knows the target. An accepted answer either asks for clarification before any shipment read or gives the selected order ID, the status and the estimate (UNKNOWN for null) after retrieving the record. A downstream application would render the response. We do not grade prose. Extra reads of the signed-in customer's orders are allowed on resolved requests. Inspect the call counts as a separate cost.

Use the 12 simple development cases and 12 cutoff cases for sampling checks. The first 12 produced no reward variation in four attempts apiece, so I added the cutoff cases. Never fit these development rows. The synthetic training, validation and test sets contain 72, 36 and 90 distinct customer fixtures. Each set has equal numbers of six question types. The test changes the items, wording, month and number of orders. Each ID belongs to one fixture. Repeated templates limit what these counts tell us about real support requests.

1. Evaluate the original prompt and a prompt with an explicit counting rule. Use one greedy attempt per fixture, no thinking, at most 96 generated tokens per assistant turn. Choose on validation, breaking ties in favor of the original.
2. Train a fresh rank-8 all-linear LoRA adapter for each method and learning rate. Use seed 42, one pass over the same shuffled training questions. SFT gets one reference trajectory per question. Try 2e-5 and 1e-4. GRPO gets four independent attempts per question at temperature one. Try 1e-5 and 5e-5. Use the same binary reward on every assistant action. Skip tied groups, including the optimizer step. Log all sampling time, generated tokens and updates. Compare costs directly because the two methods use different amounts of compute.
3. Pick each method's highest validation pass count. Break ties by fewer premature reads and then lower learning rate. Repeat the selected recipe with seed 7. If a method fails systematically, record the failure, try a change using validation only and report it separately from this comparison.
4. Freeze the choices before generating test responses. Run the selected prompt, both training methods and their repeat seeds on the same 90 new fixtures. Check for regressions on the 60 earlier Part 1 conversations with their original prompt and limits. Count paired fixes and regressions, successes by question type and unsupported records. The earlier suite has already informed Part 1.
5. For this demonstration, prefer the cheapest method reaching 86/90 (at least 95%) with no premature reads on ambiguous cases and no loss on the original 60. To justify GRPO over SFT, require at least five additional passes on the new cases for both seeds as well. A small gain on this synthetic sample would need a larger independent test.

Report verifier mistakes separately from model mistakes. Use controlled positive and negative traces, and check the recorded calls and answers against the fixtures. This is a programmatic audit. No human panel has labelled the data.

## Choice before the test

These are the primary validation runs. Each count is for one greedy answer to each of the same 36 questions. The trained adapters use seed 42. A premature read means the model requested a shipment before resolving which order the customer meant on one of the six ambiguous questions.

| Method | Passed | Premature reads | Correct on 12 missing estimates |
| --- | ---: | ---: | ---: |
| Original prompt | 21 | 6 | 8 |
| Counting instruction | 13 | 0 | 3 |
| SFT, 2e-5 | 30 | 0 | 9 |
| SFT, 1e-4 | 35 | 0 | 11 |
| GRPO, 1e-5 | 21 | 6 | 8 |
| GRPO, 5e-5 | 26 | 6 | 11 |

I selected the original prompt, SFT at 1e-4 and GRPO at 5e-5. The higher rate won on pass count for each training method. GRPO fixed five date selections and broke none of the starting model's successes. SFT fixed 14 and broke none. The test uses these settings for both seeds. The extra examples in the prompt and the short supervised start below are validation diagnostics. Neither can replace a primary run.

### What changed with the seed

The supervised repeat passed 34/36, fixing 13 and breaking none. The GRPO repeat passed 23/36, fixing two and breaking none. Both GRPO models read shipments on all six ambiguous questions. With seed 7, 43 questions produced four passes and 21 produced four failures during training. That left just eight updates. Seed 42 gave 21 updates, even though its sampled success count was lower (174/288 against 191/288). These counts measure attempts as the policy changes. Validation uses the final model. Changing the seed also changes adapter initialization, example order and sampling.

## Read the saved attempts

[Run records and conversations](../../results/order_support/qwen3.5-4b/repeat) are in Git. The model weights and adapters stay local. From the repository root, this audit uses only the Python standard library.

```sh
runs=results/order_support/qwen3.5-4b/repeat
python3 -m tasks.order_support.audit_grpo "$runs"/dev-* "$runs"/valid-* "$runs"/test-* \
    "$runs"/grpo-* "$runs"/warm-grpo
```

Open [the cutoff attempts](../../results/order_support/qwen3.5-4b/repeat/dev-cutoff/traces.jsonl) and search for `dev-before-008`. The user wants the last kettle bought before February 12. Three attempts pick February 1 and copy `ORD-32291 shipped 2027-02-25`. Only the second picks February 11 and returns `ORD-12042 shipped UNKNOWN`. With a mean of 0.25 and a population standard deviation of about 0.433, the winner receives +1.732 and the three failures get −0.577 each.

The [fixture generator and grading rule](repeat.py) use the requested item and the hidden target. The target never enters the prompt or a tool response as a label. A list and shipment call generated together fail because the model chose the ID before it saw the list. The [audit](audit_grpo.py) separately resolves the request from its text and dates. It reads the tool responses in chat history, checks the recorded verdict and reward, and recomputes group sizes and token totals. `copied` counts exact records from any returned shipment. `wrong_order` counts those for a different order on resolved requests. `records` counts individual lines with three fields starting with `ORD-`. `unsupported` counts those lines that do not match any returned shipment. A reply with two supported records still fails the one-record interface. These two counts exclude claims in free prose. `premature` counts ambiguous cases with shipment calls.

The development probes cost 48 attempts each. The 12 simple questions yielded nine groups with four successes and three with four failures. None could teach the policy from within-group differences. Of the 12 questions with a cutoff, four groups had four successes, three had four failures and five were mixed. Grading only whether the reply matched a returned shipment would have passed 46 attempts. Nineteen of those used the wrong order. The full rule passed 27.

The [controlled tests](../../tests/test_grpo.py) rejected all 90 invalid attempts and accepted all 33 valid ones, including alternate read sequences. They also check that the fixtures remain unchanged, that no order ID crosses splits and that the supervised demonstrations match the training inputs. The examples share templates and a synthetic data generator. They cannot establish a real-world verifier error rate.

In the first complete GRPO fit, the 48 attempts at ambiguous questions all failed. Of the 48, 43 read shipments. Four other replies asked which purchase the customer meant after listing orders. These were attempts 2 and 3 of `train-015` and attempt 1 of both `train-011` and `train-003` in [the saved traces](../../results/order_support/qwen3.5-4b/repeat/grpo-1e-5-42/traces.jsonl), counting from zero. Attempt 3 of `train-043` explained the ambiguity before writing `CLARIFY`. None of the five gave the application the required one-word command. Accepting just the four natural requests would have given three mixed groups in the saved sample. This is a retrospective count, with no change to the reward or the weights.

## Run the experiment

Use Python 3.11 and `uv sync --locked`. The [script](run_grpo.sh) writes to `run/repeat` by default so the saved reports stay intact. The commands refuse existing outputs. Set `RUNS` to a new directory for a fresh run. The initial weights live at `results/order_support/qwen3.5-4b/sft-checkpoint/model`. If you already built that checkpoint for Part 2, skip `prepare`.

```sh
script=tasks/order_support/run_grpo.sh
sh "$script" prepare
sh "$script" probe
sh "$script" validation
# Compare validation before proceeding. The script repeats the settings selected here.
sh "$script" examples
sh "$script" repeat
sh "$script" warm
sh "$script" retention
sh "$script" longer
sh "$script" test
```

`prepare` trains the Part 1 rank-1 adapter and merges it into Qwen3.5-4B at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. The Part 1 file called `train-60.jsonl` contains 70 rows with its additional examples. To vary the synthetic task, change the generator and run `uv run --locked python -m tasks.order_support.repeat`. This rewrites the fixtures in `data/order_support/repeat`, so use a separate checkout if you want to preserve the published comparison.

### What the trainer computes

For every question the [trainer](../../posttrain/grpo.py) keeps the weights fixed while drawing four complete conversations. It uses temperature one, no probability filtering, no dropout and the task's tools. Each row has one customer question and can require several model turns. A turn is limited to 96 output tokens. The existing loop caps a conversation at eight generations and six calls. Errors and truncated attempts receive zero and their sampled actions remain in the comparison.

For a mixed group let `A_i` be the centered reward divided by the population standard deviation and `T_i` the total number of model tokens in attempt i. The loss is the negative group mean of `A_i / T_i` times the sum of sampled log probabilities for that attempt. Each generation uses its actual input token IDs. Only the newly generated IDs, including sampled stop tokens, enter that sum. Prompt and tool tokens are masked. When two turns have identical input IDs, generated IDs and masks, the trainer adds their signed weights and scores the turn once.

This is the gradient of outcome GRPO at the sampling policy for **one fresh update with no KL penalty**. The probability ratio starts at one, so clipping is inactive. Multiple updates on old attempts would require retaining the sampling probabilities and a different objective. A tie skips even the optimizer step. For mixed groups the trainer clips the gradient norm to 1 and takes an AdamW step with zero weight decay. The adapter has rank 8 and alpha 16 on all linear layers. Continued SFT sees one demonstration for each of the same training fixtures with the same shuffled order for a given seed.

### What changed during the runs

I first sampled the two development sets before committing the training code. To check those observations I repeated the probes at [73eccee](https://github.com/slavadubrov/post-training-lab/tree/73ecceeb1b9557be864820f2c856bf40bef8754f). All 96 attempts matched the originals in generated token IDs, conversation history and verdict. Git contains the repeats with their revision and timings. The cost summary counts both rounds.

The [interrupted 1e-5 fit](../../results/order_support/qwen3.5-4b/repeat/interrupted-1e-5-42) generated 240 attempts. I interrupted its 60th group after an update took over three minutes and the Mac reported memory pressure. It never saved an adapter. Both learning rates then started from the original weights with the same changes. I combined duplicate terms as above and released unused MPS buffers between groups. A unit test with unequal trajectory lengths checks the combined gradient. Another test compares every gradient on a tiny language model to the clipped ratio objective at the sampling policy. That objective is zero on the two opposite advantages even though the update changes the probabilities. The run records give Metal driver allocations before and after releasing the cache at each group boundary. Neither value measures peak memory during backpropagation.

The [prompt with examples](../../results/order_support/qwen3.5-4b/repeat/valid-examples) describes a lamp and two mugs. I tried it after the counting instruction led to too many clarification requests. It passed 24/36 on validation, fixing four and breaking one compared with the original prompt. It read shipments on all six ambiguous requests. This prompt was a later diagnostic. It did not enter the test.

The `warm` diagnostic uses the first two training examples of each of the six kinds for SFT. It merges that adapter, evaluates the merged model and runs GRPO on the other 60 training rows. Both evaluations use validation only. This asks whether demonstrations can make a correct action available to sample. It uses extra supervision, so it remains separate from the comparison with the Part 1 weights.

The short SFT run took 14.7 seconds. I merged the adapter into the starting model before evaluating either stage. The resulting `model.safetensors` on this Mac has SHA-256 `52c2a383ac1eaed5145eb4f35e599b8dc4a811db7990b864e70d5a9788194165`. The [twelve demonstrations](../../results/order_support/qwen3.5-4b/repeat/warm-chat.jsonl) and the [60 remaining rows](../../results/order_support/qwen3.5-4b/repeat/remaining.jsonl) are disjoint by customer and order ID.

- **With twelve demonstrations**, the merged model passed 31/36, fixing 12 questions and breaking two relative to the original prompt. It handled all six requests that needed clarification.
- **During the next training pass**, 38/40 attempts on the ten ambiguous questions returned exactly `CLARIFY`. On those same ten prompts each GRPO run from the Part 1 weights had 0/40 successes. These observations come from changing policies at different points in training. The 60-row pass omits the twelve customers that supplied the demonstrations.
- **After GRPO**, the model still passed 31/36. [The paired comparison](../../results/order_support/qwen3.5-4b/repeat/valid-warm-grpo/compare.json) shows that it now picked the correct vase for `valid-013` but switched from the right pan to an earlier one on `valid-before-008`. The models agreed on 30 successes and four failures.

The `longer` diagnostic tests whether one pass gave GRPO too few updates. The selected seed 42 run made 21 updates, while supervised training took 72. I chose three passes over the original 72 questions with the selected GRPO learning rate and seed 42. Every pass samples four fresh attempts per question. This increases the sampling budget to 864 attempts. The number of updates still depends on the outcomes. This run uses validation only.
