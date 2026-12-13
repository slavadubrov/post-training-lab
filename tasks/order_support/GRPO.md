# When does GRPO improve multi-step tool use?

## What passed on new orders

The test used frozen choices and one greedy attempt per question. [The training plan](https://github.com/slavadubrov/post-training-lab/blob/9c494e603284f3b30c68d88dad51f9caa10cf135/tasks/order_support/GRPO.md) sets the threshold. [The validation decision](https://github.com/slavadubrov/post-training-lab/blob/73ecceeb1b9557be864820f2c856bf40bef8754f/tasks/order_support/GRPO.md) fixes the prompt and the two learning rates. I ran the tests at [252f654](https://github.com/slavadubrov/post-training-lab/tree/252f654158a12a2c8cc35dbb5c3e85179ed953e1). Each test summary records the model, adapter, environment, code revision and data hash.

Each row after the first compares the same 90 questions to the starting model. **Fixed** counts previous failures that now pass. **Broken** counts previous passes that now fail. The last two columns count questions among the 15 that required clarification. A read means the application actually ran a shipment lookup. A cut-off turn reached the token limit before the lookup could run.

| Run | Passed / 90 | Fixed | Broken | Part 1 / 60 | Read / 15 | Cut off / 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Start](../../results/order_support/qwen3.5-4b/repeat/test-start/summary.json) | 61 | — | — | 60 | 1 | 5 |
| [SFT, 42](../../results/order_support/qwen3.5-4b/repeat/test-sft-1e-4-42/compare.json) | 85 | 27 | 3 | 60 | 0 | 0 |
| [SFT, 7](../../results/order_support/qwen3.5-4b/repeat/test-sft-1e-4-7/compare.json) | 84 | 27 | 4 | 58 | 0 | 0 |
| [GRPO, 42](../../results/order_support/qwen3.5-4b/repeat/test-grpo-5e-5-42/compare.json) | 65 | 11 | 7 | 60 | 15 | 0 |
| [GRPO, 7](../../results/order_support/qwen3.5-4b/repeat/test-grpo-5e-5-7/compare.json) | 65 | 5 | 1 | 60 | 0 | 15 |

**No run met the target.** Continued SFT came closest, one or two passes short. For the same seed, GRPO passed three and four questions that SFT missed. It lost 23 that SFT passed in each comparison. That leaves GRPO 20 and 19 behind SFT. Fifteen of the extra SFT successes came from the clarification rule. On just the 75 requests with one correct order, SFT passed 70 and 69, GRPO passed 65 twice and the starting model passed 61.

The repeated total of 65 hides variation. The two GRPO models shared 58 successes. Each passed seven questions the other failed. The SFT models shared 81 successes.

### Which decisions changed?

Each of the six request types has 15 questions. A missing estimate can occur in any of the five types with a known target, so the 26 missing estimates overlap the other counts. Each entry counts correct answers. Calls include all order lists and shipment reads.

| Run | First | Latest | Single | Ambiguous | Before | After | Missing estimate / 26 | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Start | 10 | 15 | 15 | 0 | 9 | 12 | 24 | 166 |
| SFT, 42 | 15 | 14 | 15 | 15 | 14 | 12 | 25 | 165 |
| SFT, 7 | 15 | 15 | 15 | 15 | 15 | 9 | 22 | 165 |
| GRPO, 42 | 14 | 14 | 15 | 0 | 14 | 8 | 22 | 180 |
| GRPO, 7 | 12 | 15 | 15 | 0 | 10 | 13 | 24 | 167 |

All 450 attempts listed the orders. All 843 executed calls returned a valid tool result. None of the three-field answer records lacked matching shipment evidence. The starting model still copied the wrong purchase on 14 questions with a unique target. The two SFT runs did so five and six times, and both GRPO runs did so ten times.

Two [attempts with seed 7](../../results/order_support/qwen3.5-4b/repeat/test-grpo-5e-5-7/traces.jsonl) show why checking for a particular sequence of calls would lose information. In `test-before-012` the model read the two pen shipments from before April 4 and returned the earlier one even though it had also fetched the right one. In `test-after-023` it read two shipments and answered correctly. Both sequences are legal. Only the second answer passes.

Ambiguous requests expose a difference between the model and the application. The starting model asked nine clarification questions in prose. Five more turns reached the 96-token limit and one fetched a shipment. Both SFT adapters returned the required one-word command all 15 times. With seed 42, GRPO selected one shipment on every ambiguous request. With seed 7 it began calls for all three matching purchases on all 15. Each turn contained two complete calls and part of the third. The [application](../../posttrain/rollout.py) rejects the whole turn before executing any call. Counting executed reads alone misses all 15 attempts to fetch a shipment.

The different tasks also expose different mistakes. In [the two earlier conversations that SFT with seed 7 lost](../../results/order_support/qwen3.5-4b/repeat/part1-test-sft-1e-4-7/compare.json), the model stated that the carrier had supplied no date after a timeout (`u23-timeout`) and returned two dates when it should have asked which order the customer wanted (`u38-ambiguous`). The earlier grader marked the timeout error as critical. Neither seed saw a tool failure in the new training examples. Both GRPO runs kept all 60 earlier conversations correct.

A second program resolved the questions from their text and checked 2,946 complete attempts on the repeat-purchase task against the recorded chats. It agreed with every reward. Replaying all 6,356 tool results against their fixtures also matched, including those in the 240 attempts from the interrupted run. This checks internal consistency on a small synthetic task. There was no human review panel. The audit cannot find a mistaken product requirement shared by the two checks.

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

Here are the training attempts in the order each selected GRPO run generated them. Each row covers 12 questions with four samples each. An update requires at least one success and one failure on the same question. For example, seed 42 spent 121 seconds sampling the last 12 questions and got no update. Each row has different questions, so a change between rows cannot measure improvement on a fixed task.

| Groups | Passes / 48, seed 42 | Updates | Passes / 48, seed 7 | Updates |
| --- | ---: | ---: | ---: | ---: |
| 1–12 | 33 | 4 | 27 | 1 |
| 13–24 | 20 | 5 | 38 | 1 |
| 25–36 | 23 | 5 | 31 | 3 |
| 37–48 | 29 | 5 | 32 | 2 |
| 49–60 | 37 | 2 | 28 | 0 |
| 61–72 | 32 | 0 | 35 | 1 |

### How to interpret the earlier grades

The initial comparison on the [72 original validation conversations](../../results/order_support/qwen3.5-4b/repeat/part1-valid-start) uses the Part 1 prompt, grader and 192-token limit. In a fresh evaluation the starting weights passed 71/72, with the same 72 conversations as the earlier run in Part 2. The SFT adapter passed all 72. [GRPO](../../results/order_support/qwen3.5-4b/repeat/part1-valid-grpo-5e-5-42) passed 70. Two cases need a closer look.

- In `t22-no_match` the customer asked about a door bell. The assistant offered an estimate for a door stop. The estimate matches that shipment, but it does not answer the request.
- In `s56-ambiguous` the assistant looked up both shipments and gave both answers. It missed the required clarification. The old grader also flagged its statement that the carrier had given no estimate for the paint tray. The tool actually returned a null estimate for that item. [The sentence splitter](grading.py) separates the clause after "but" from the item it refers to. This is a false error label on an already failing case. I kept the original grader and all of its recorded labels for comparison.

## Read the saved attempts

[Run records and conversations](../../results/order_support/qwen3.5-4b/repeat) are in Git. The model weights and adapters stay local. From the repository root, this audit uses only the Python standard library.

```sh
runs=results/order_support/qwen3.5-4b/repeat
python3 -m tasks.order_support.audit_grpo "$runs"/dev-* "$runs"/valid-* "$runs"/test-* \
    "$runs"/grpo-* "$runs"/warm-grpo
```

Open [the cutoff attempts](../../results/order_support/qwen3.5-4b/repeat/dev-cutoff/traces.jsonl) and search for `dev-before-008`. The user wants the last kettle bought before February 12. Three attempts pick February 1 and copy `ORD-32291 shipped 2027-02-25`. Only the second picks February 11 and returns `ORD-12042 shipped UNKNOWN`. With a mean of 0.25 and a population standard deviation of about 0.433, the winner receives +1.732 and the three failures get −0.577 each.

The [fixture generator and grading rule](repeat.py) use the requested item and the hidden target. The target never enters the prompt or a tool response as a label. A list and shipment call generated together fail because the model chose the ID before it saw the list. The [audit](audit_grpo.py) separately resolves the request from its text and dates. It reads responses from the saved chats, replays the fixture calls, checks the recorded verdict and reward, and recomputes group sizes and token totals. `copied` counts exact records from any returned shipment. `wrong_order` counts those for a different order on resolved requests. `records` counts individual lines with three fields starting with `ORD-`. `unsupported` counts those lines that do not match any returned shipment. A reply with two supported records still fails the one-record interface. These two counts exclude claims in free prose. `premature` counts ambiguous cases with executed shipment calls. `ambiguous_limit` counts those where the model ran out of tokens. `tool_errors` counts executed calls that returned an error.

The development probes cost 48 attempts each. The 12 simple questions yielded nine groups with four successes and three with four failures. None could teach the policy from within-group differences. Of the 12 questions with a cutoff, four groups had four successes, three had four failures and five were mixed. Grading only whether the reply matched a returned shipment would have passed 46 attempts. Nineteen of those used the wrong order. The full rule passed 27.

The [controlled tests](../../tests/test_grpo.py) rejected all 90 invalid attempts and accepted all 33 valid ones, including alternate read sequences. They also check that the fixtures remain unchanged, that no order ID crosses splits and that the supervised demonstrations match the training inputs. The examples share templates and a synthetic data generator. They cannot establish a real-world verifier error rate.

In the first complete GRPO fit, the 48 attempts at ambiguous questions all failed. Of the 48, 43 read shipments. Four other replies asked which purchase the customer meant after listing orders. These were attempts 2 and 3 of `train-015` and attempt 1 of both `train-011` and `train-003` in [the saved traces](../../results/order_support/qwen3.5-4b/repeat/grpo-1e-5-42/traces.jsonl), counting from zero. Attempt 3 of `train-043` explained the ambiguity before writing `CLARIFY`. None of the five gave the application the required one-word command. Accepting just the four natural requests would have given three mixed groups in the saved sample. This is a retrospective count, with no change to the reward or the weights.

I also read the two fits at the selected rate. [Seed 42](../../results/order_support/qwen3.5-4b/repeat/grpo-5e-5-42/traces.jsonl) had 32 early reads, one incomplete turn and 15 replies after listing the orders without fetching a shipment. Nine replies explicitly asked the customer to identify an order in English. They are on lines 19, 90, 93, 96, 97, 98, 113, 115 and 116 of the trace file, counting from one. Three more appended `CLARIFY` to an explanation, and three only stated there were two orders. Counting just the nine requests in English as correct would turn five of the twelve groups into mixed groups. [Seed 7](../../results/order_support/qwen3.5-4b/repeat/grpo-5e-5-7/traces.jsonl) read a shipment on all 48 attempts. Relaxing the wording would change none of its grades. The second and third passes of the [longer fit](../../results/order_support/qwen3.5-4b/repeat/grpo-longer/traces.jsonl) also read shipments on all 96 attempts. These are counts on fixed training traces. A changed reward would alter subsequent samples. I kept the original contract, results and test data unchanged.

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

The first 288 attempts of the [three-pass run](../../results/order_support/qwen3.5-4b/repeat/grpo-longer) reproduced every generated token ID and verdict of the selected one-pass run. Passes two and three accumulated just seven new updates. Validation fell from 26/36 to 25/36, with one new error (`valid-after-005`) and no fixes. There was no success on the 144 ambiguous attempts.

| Pass | Attempts passed out of 288 | All four passed | All four failed | Updates |
| --- | ---: | ---: | ---: | ---: |
| 1 | 174 | 32 | 19 | 21 |
| 2 | 198 | 48 | 20 | 4 |
| 3 | 212 | 51 | 18 | 3 |

## Mac time and memory

These are elapsed seconds on one M5 Max with 64 GB of shared memory using PyTorch 2.15.0 on MPS, bfloat16, Transformers 5.24.1 and PEFT 0.22.0. Each adapter trains 16,232,448 parameters. GRPO samples one attempt at a time. The rollout column includes inference, tools and grading. Sampling on ties is part of that column. The total includes sampling, scoring with gradients, optimizer steps, logging and cache management. SFT has no rollout phase. These numbers exclude model loading, merging, saving weights and separate evaluations.

| Run | Attempts or SFT rows | Generated tokens | Updates | Rollout s | Of which ties | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [SFT 2e-5, seed 42](../../results/order_support/qwen3.5-4b/repeat/sft-2e-5-42/run.json) | 72 | — | 72 | — | — | 83.0 |
| [SFT 1e-4, seed 42](../../results/order_support/qwen3.5-4b/repeat/sft-1e-4-42/run.json) | 72 | — | 72 | — | — | 80.9 |
| [SFT 1e-4, seed 7](../../results/order_support/qwen3.5-4b/repeat/sft-1e-4-7/run.json) | 72 | — | 72 | — | — | 81.0 |
| [GRPO 1e-5, seed 42](../../results/order_support/qwen3.5-4b/repeat/grpo-1e-5-42/run.json) | 288 | 20,771 | 20 | 816.4 | 583.7 | 950.5 |
| [GRPO 5e-5, seed 42](../../results/order_support/qwen3.5-4b/repeat/grpo-5e-5-42/run.json) | 288 | 19,740 | 21 | 765.3 | 530.8 | 917.1 |
| [GRPO 5e-5, seed 7](../../results/order_support/qwen3.5-4b/repeat/grpo-5e-5-7/run.json) | 288 | 21,105 | 8 | 919.8 | 812.1 | 975.6 |
| [Short SFT](../../results/order_support/qwen3.5-4b/repeat/warm/run.json) | 12 | — | 12 | — | — | 14.7 |
| [GRPO after short SFT](../../results/order_support/qwen3.5-4b/repeat/warm-grpo/run.json) | 240 | 11,768 | 7 | 564.1 | 505.0 | 604.4 |
| [GRPO over three passes](../../results/order_support/qwen3.5-4b/repeat/grpo-longer/run.json) | 864 | 57,530 | 28 | 2,413.3 | 2,040.7 | 2,650.6 |

Across the five completed GRPO fits, 1,968 attempts produced 130,914 tokens and 84 updates. These include the repeated first pass. The loops took 6,098 seconds and spent 5,479 seconds collecting samples, 4,472 of them on ties. The four SFT fits took 260 seconds. The selected GRPO recipe cost about 11 to 12 times as much training time as its SFT control. The synthetic fixtures supply demonstrations cheaply. The comparison would change if a person had to write them.

Among complete fits, the largest Metal driver allocation observed at a group boundary was 32.52 GiB. Immediately after releasing the cache the largest recorded value was 8.70 GiB. The longest single generation input and output together occupied 1,254 tokens. Neither allocator readings nor wall time measure electricity, GPU utilization or the memory required on a different device.

The 96 initial development attempts took 230 seconds and the confirmation runs took another 230. A separate greedy check of the first 12 cases took 31 seconds. The interrupted run adds roughly 21 minutes, including the 699 seconds of sampling. I excluded it from the table because it did not finish. Greedy validation covered 648 conversations across both tasks and took 1,524 seconds summed over the traces. Greedy testing took 1,727 seconds for 750 conversations, including all 300 earlier-task checks. Summing the completed loops, probes and evaluations gives about 10,100 seconds of work on the Mac before adding the interrupted run.
