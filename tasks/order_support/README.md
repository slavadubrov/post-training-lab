# Order support

An assistant answers questions such as "Will my order get here on Friday?" for a signed-in customer. It has two read-only tools. `list_orders()` returns the customer's orders. `get_shipment(order_id)` returns the shipment status, the carrier's delivery estimate and its weekday, which can be empty.

One field changes the correct answer: with the same question and the same order, remove the carrier's estimate and the assistant must stop giving a date. That makes every answer easy to check against the records.

All customers, orders and conversations are synthetic. A coding agent wrote them, and no person has reviewed the full set.

[Part 3 on repeat purchases](GRPO.md) uses the same two tools with dated purchases and separate fixtures. It tests GRPO against more SFT from the Part 1 checkpoint.

## Files

| File | What it is |
| --- | --- |
| [`__init__.py`](__init__.py) | The task interface `posttrain` reads: `TOOLS`, `start`, `call_tool`, `grade` |
| [`cases.py`](cases.py) | The tools and the code that writes a reference conversation for a case |
| [`grading.py`](grading.py) | The grader |
| [`prompts.py`](prompts.py) | The prompt variants: `default`, `explicit` (the one used everywhere else) and `few_shot` for part 1, and the variants with the rules of part 2 |
| [`build.py`](build.py) | Writes the data files from the source packs: `python -m tasks.order_support.build` |
| [`run.sh`](run.sh) | Repeats the whole experiment |
| [`run_second_model.sh`](run_second_model.sh) | Runs the same commands with Gemma 4 E4B |
| [`generate/`](generate) | The scripts that wrote the source packs |

## The six outcomes

Every evaluation set has the same six kinds of conversation: an order with an estimate, the same order without one, two orders that match the question, a follow-up in which the customer picks one, no matching order, and a lookup that times out. The pair with and without an estimate has the same customer, order and question, and only the shipment record differs.

The model sees the prompt, the tool definitions, the customer's messages and the results of the tools it calls. The case ID, the matching order and the failure setting stay in the application.

## Data

`build.py` writes these files to [`data/order_support`](../../data/order_support).

| File | Rows | Customers | Use |
| --- | ---: | ---: | --- |
| `train-12.jsonl` | 14 | 10 | Training, 12 conversations |
| `train-60.jsonl` | 70 | 50 | Training, 60 conversations |
| `train-240.jsonl` | 280 | 200 | Training, 240 conversations |
| `valid-chat.jsonl` | 84 | 70 | Validation loss during training, and evaluation without a task |
| `valid.jsonl` | 72 | 70 | Validation with the tool loop and the grader |
| `test.jsonl` | 60 | 60 | The final test |
| `prompt-dev.jsonl`, `prompt-check.jsonl` | 6 each | 5 each | Comparing prompts |

Training files hold chat rows: one row per customer question, ending at the reference answer, so a conversation with a follow-up is two rows. The three training sets are nested: the 12 conversations are part of the 60, and the 60 are part of the 240. Evaluation files hold case rows: the customer's turns and the order records behind the tools. No customer, order ID or item of the validation or test set occurs in training.

Code wrote every reference answer by running the tools and filling a reply pattern, so every date in a reference comes from a record. The patterns show in the trained model: every reply starts from "Your {item} has shipped", and the tuned model writes "Your salad tongs has shipped."

The source packs are in `data/order_support/source`. `study-v2.json` holds the 60 training conversations and the validation set. `study-v3.json` adds 150 training customers. `final-test-b.json` holds the test set. `roots.json` holds the prompt-comparison sets and the two few-shot examples. `final-test.json` and `size-study.json` hold the customers that `generate/make_v2_data.py` moved into the validation set.

Delivery dates in training cover two weeks, 8 to 21 December, and the test set includes later dates. The tool returns the weekday with the date, so the model copies the weekday and does not compute it.

## The grader

The grader checks every customer turn against the evidence the assistant had at that point: which order it looked up, whether it asked which order the customer meant, which dates it stated, and whether it turned an estimate into a promise. It uses English phrase rules. They can miss an unusual wording or misread a complex reply, so read the saved conversations before you trust a total.

One known gap: the date rule rejects a right reply that repeats the weekday the customer named, such as "not coming before Wednesday" for a delivery on Friday. An AI agent read every conversation that fails only by this rule. The gap lowers the count of 9 of the 58 saved runs on part 1 conversations, by 1 to 4 each. On the final test the base model would pass 46 instead of 44, and 43 instead of 41 with reasoning. The [part 1 article](https://slavadubrov.com/blog/2026/12/09/post-training-language-model-sft-lora/) names this mistake too. It counts 47, because it also accepts `u46-no_match`, a right reply that adds the delivery date of another order. The adapter's 60 stays the same, and so does every choice made by the rules below. The saved grades are unchanged.

A critical error is a statement the records do not support. These reasons count: `UNSUPPORTED_DATE`, `OVERSTATED_ESTIMATE`, `UNSUPPORTED_STATUS`, `UNSUPPORTED_CARRIER`, `UNSUPPORTED_MISSING_ESTIMATE`, `WRONG_ORDER`, `UNJUSTIFIED_ORDER_SELECTION`, `UNSUPPORTED_RETRY_PROMISE`, `MISREPORTED_MISSING_ESTIMATE`, `MISREPORTED_NO_MATCH` and `MISREPORTED_TOOL_FAILURE`.

## The rules, written before the runs

Rank choice on validation: the smallest rank that passes at least 69 of 72 conversations (95%) and fails no conversation the control passes.

Final test, run once on the chosen adapter and on two controls (the explicit prompt with reasoning off and with reasoning on):

1. The adapter passes at least 57 of 60 conversations (95%).
2. The adapter passes at least 3 more conversations than the better control.
3. The adapter makes zero critical errors.

`run.sh` applies both rules with `posttrain compare`.

## Outcome

Rank 1 met the validation rule with 71 of 72 and no broken conversation. On the final test it passed 60 of 60 with zero critical errors, against 44 and 41 for the two controls, so the rule accepts it. The tables are in the [main README](../../README.md#results-on-the-order-support-task).

## Part 2: a preference between two accurate replies

A customer asks whether an order arrives by a date: "The car vacuum is for a party on the 15th. Will it make it?" The adapter from part 1 answers "Your car vacuum has shipped. The carrier estimates delivery on Tuesday, December 22." Every fact is right, and the customer still has to work out the answer. Part 2 teaches the model to give the verdict first, and compares two ways to do it: further SFT on the preferred replies, and DPO on pairs of a preferred and a rejected reply.

### The rubric

[`preferences.py`](preferences.py) scores a reply to a deadline question. A reply with a factual error scores 0: the part 1 grader fails it, or it gives a verdict the records contradict. Any other reply scores 1, plus one point for each rule it follows:

1. It starts with the verdict the records support: "Yes", "No" or "I can't confirm".
2. It reports the carrier's estimate as an estimate and does not say that the order will or will not arrive.
3. It has at most 30 words.

A reply with 4 points is a preferred reply. A program applies the rubric so that the experiment can be repeated. In a real project people choose between replies, and the program stands in for them. It reads English phrases and can misjudge an unusual wording.

Two wordings were misjudged until after the runs below, and are now corrected. "No carrier estimate is available" did not count as saying that there is no estimate, and "The carrier estimates it will arrive on Friday" counted as a promise. All 7,017 conversations saved up to then keep their grade, because no reply to a deadline question among them has one of these sentences. The pair files were built before the correction. One of the 252 pairs rejects a reply that is good by the corrected rubric, and building the 168 pairs without the wrong verdicts again would change 10 of them and add 4.

### Data

`python -m tasks.order_support.preferences build` writes the files in [`data/order_support/preference`](../../data/order_support/preference). Each customer has one order and asks one deadline question. A third of the questions have the answer yes, a third no, and a third cannot be answered because the carrier gave no estimate.

| File | Rows | Use |
| --- | ---: | --- |
| `train.jsonl`, `valid.jsonl`, `test.jsonl` | 90, 45, 60 | Deadline questions, one customer each, for the tool loop and the grader |
| `*-prompts*.jsonl` | | The conversation up to the reply, with the two correct tool calls made, for collecting replies |
| `*-replies-*.jsonl` | | The collected replies: 1 from the starting model, 6 from the prompted base model, 4 from a second round |
| `train-pairs.jsonl`, `valid-pairs.jsonl` | | Preference pairs for `posttrain dpo` |
| `train-chosen.jsonl`, `valid-chosen.jsonl` | | The same prompts with only the chosen reply, for `posttrain sft` |
| `train-pairs-contrast.jsonl`, `valid-pairs-contrast.jsonl` | 252, 128 | The pairs above plus one pair per prompt that rejects the chosen reply with the wrong verdict |
| `train-chosen-replay.jsonl` | 238 | The chosen replies and the 70 part 1 training conversations, for SFT with replay |
| `more*.jsonl` | 180 | 180 more training customers, with the same prompts, replies and pairs files |
| `large-pairs-contrast.jsonl`, `large-chosen-replay.jsonl` | 766, 580 | The first and the additional training customers together |

The test set uses 16 question wordings, and 6 of them do not occur in training. No customer, order or item is in two sets.

For each prompt, the chosen reply is the shortest reply with 4 points. A prompt without such a reply gives no pair. The first rejected reply is the starting model's own reply, and the second is the lowest-scoring reply from the base model.

### The rules, written before the training runs

Both methods start from the part 1 model and train a rank-8 adapter on the same prompts for the same number of steps. Each method is run with two learning rates, and DPO with two values of β.

Choice on validation, per method: the run with the most preferred replies on the 45 validation questions. Equal runs are separated by the lower learning rate, then by the higher β. The chosen run must also fail no part 1 validation conversation that the starting model passes, or the next run is taken.

Final test, run once: the 60 test questions and the 60 conversations of the part 1 test, for the starting model, the starting model with the rubric in its prompt, and the chosen run of each method. DPO counts as better than further SFT only if all three hold:

1. It writes at least 3 more preferred replies than further SFT on the 60 test questions.
2. It makes no more factual errors than further SFT.
3. It fails no part 1 test conversation that the starting model passes.

[`run_dpo.sh`](run_dpo.sh) repeats all of it.

### What changed after the rules were written

The rules above planned one comparison. The runs did not stop there, and every later step was chosen on validation:

1. Every DPO run at the two planned learning rates wrote fewer preferred replies than further SFT. Two lower rates were added: 5e-6 and 2e-6.
2. The DPO replies opened with "Yes" for every verdict. `preferences pairs` now also writes `*-pairs-contrast.jsonl`, which adds one pair per prompt whose rejected reply is the chosen reply with the wrong verdict.
3. The first test was run with further SFT and with DPO on the contrast pairs. By the rule above, DPO did not count as better: it wrote 52 preferred replies against 59.
4. After that test, three additions were tried on validation, with a new target: at least 43 preferred replies of 45 and at least 70 part 1 conversations of 72, repeated with a second seed. The additions are an SFT term on the chosen reply (`--sft-weight`), replay of the 70 part 1 training conversations (`--replay`), and 180 more training customers (`preferences build --more`).
5. The configuration that met the target, DPO on the contrast pairs with an SFT term of 0.2 and replay, went to a second test together with four reference runs.

The second test is not a first look at the test data. The ideas in step 4 came from reading the replies of the first test.

### Outcome

The tables are in the [main README](../../README.md#results-of-part-2-a-preference-with-dpo). With replay, further SFT and DPO both reach 58 to 60 preferred replies of 60 and keep 59 or 60 part 1 conversations. With wrong verdicts on the rejected side, this lab's DPO runs wrote no wrong verdict in any evaluation of this experiment. TRL and Unsloth MLX, trained on the same pairs, wrote one each on validation and on the test. SFT wrote one or two until it had three times the prompts.

### How much replay is needed

In the runs above, 140 of 644 steps (22%) repeat part 1 conversations. No smaller share was tested. Two more runs repeat the final configuration with fewer rows: the first 14 of `train-60.jsonl`, which is `train-12.jsonl` (5% of the steps), and the first 28, which is `preference/replay-24.jsonl` (10%). Every kind of conversation occurs two or four times in these files.

Expectation, written before the runs: 5% is enough. With both files the model keeps at least 70 of the 72 part 1 validation conversations and writes at least 43 preferred replies of 45. A published comparison points the same way: in continued pretraining, [more than 5% to 10% of replay](https://arxiv.org/abs/2510.11842) was not needed to keep general knowledge.

#### Outcome: 5% and 10% are not enough here

| Replay rows | Share of the steps | Preferred replies, of 45 | Part 1 conversations passed, of 72 |
| --- | ---: | ---: | ---: |
| None | 0% | 45 | 63 |
| 14, `train-12.jsonl` | 5% | 45 | 67 |
| 28, `replay-24.jsonl` | 10% | 45 | 65 |
| 70, `train-60.jsonl` | 22% | 45 | 71 |
| 70, second seed | 22% | 45 | 72 |

The expectation is wrong. The new behavior does not change with the share, but the two smaller files keep only part of the earlier behavior. The difference between them, two conversations, says nothing with one run each. Most of the failures leave out the carrier's date: 4 of 5 with 14 rows and 5 of 7 with 28.

The published shares are small parts of much larger sets, so they still contain hundreds of examples. Here the 14 rows have two conversations of each kind, the 28 rows four and the 70 rows ten. These runs cannot show whether the share or the number of examples matters, because both grow together.

## Part 2, second experiment: the better reply is not good enough to copy

In the first experiment the chosen replies follow every rule, and further SFT solves the task as well as DPO does. That is the easy case. Often a team can only say which of two replies is better, and the better one still has a fault. This experiment uses such pairs. It asks two questions:

1. Can SFT still solve the task when no reply in the file follows every rule?
2. In the first experiment the SFT term on the chosen reply helped DPO. What does it do when the chosen reply has a fault?

### Data

The customers and questions are the ones of the first experiment. The base model answers them again under two instructions that ask for a full explanation, and one of the two also asks for the answer first. The rubric keeps the accurate replies with more than 30 words. The chosen reply starts with the correct verdict. The rejected reply starts with the shipment and gives the verdict later or not at all. So both break the length rule, and they differ in where the answer is. Each pair joins the two replies that are closest in length. The base model often answers "it will not arrive", which the rubric counts as a promise, so the customers whose answer is No were sampled four more times to keep the three verdicts balanced. As in the first experiment, one more pair per prompt rejects the chosen reply with the wrong verdict.

| File | Use |
| --- | --- |
| `*-flawed-prompts*.jsonl`, `*-flawed-replies*.jsonl` | The two instructions, and the replies sampled with them |
| `*-flawed-pairs.jsonl`, `*-flawed-pairs-contrast.jsonl` | The pairs, without and with the wrong verdicts |
| `*-flawed-chosen.jsonl`, `train-flawed-chosen-replay.jsonl` | Only the chosen replies, for SFT, without and with the 70 part 1 conversations |
| `fresh.jsonl` | 60 new test questions. No customer, order or item occurs in any other set |

### Expectations, written before the runs

All runs start from the part 1 model, train a rank-8 adapter for two epochs and replay the 70 part 1 training conversations. SFT uses the learning rate 2e-5 and DPO 5e-6, the values of the first experiment. DPO runs with three weights of the SFT term: 0, 0.2 and 1.0. No run is selected: all of them are reported on the 60 new questions. Three runs of the first experiment, with replay and good chosen replies, answer the same questions for comparison.

1. SFT copies the chosen replies. It answers first, its replies are longer than 30 words on average, and at most 6 of 60 follow every rule.
2. DPO without the SFT term learns to answer first and does not learn the length, because both sides of a pair share it. At least 30 more replies than with SFT follow every rule.
3. The SFT term teaches the length. With a larger weight the replies get longer, and fewer of them follow every rule.

### Outcome: these pairs do not change the replies

Validation, 45 questions:

| Run | Follows every rule | Answers first | Over 30 words | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Starting model | 0 | 0 | 0 | 15.8 |
| SFT on the chosen replies | 0 | 44 | 45 | 44.1 |
| DPO without the SFT term | 0 | 0 | 1 | 16.4 |
| DPO with an SFT term of 0.2 | 2 | 42 | 42 | 41.9 |

The first expectation is right: SFT copied the chosen replies, their length included.

The second one is wrong. By its training record, DPO without the SFT term went well: the validation loss fell from 0.693 to 0.05, and in 99% of the held-out pairs the chosen reply ranked first. But the model still writes its old replies, and 32 of 45 are identical to those of the starting model.

The reason is in the data. The base model wrote the replies under an instruction that asks for a long explanation, and the starting model would almost never write any of them. These are the average log-probabilities on the validation questions:

| Reply | Before DPO | After DPO |
| --- | ---: | ---: |
| Chosen reply of the pair | -130 | -154 |
| Rejected reply of the pair | -110 | -299 |
| The starting model's own reply, in no pair | -0.3 | -1.3 |

DPO moved the two unlikely replies away from each other. The model's own reply is in no pair, so it stayed by far the most probable one. Pairs change what a model writes only if their replies resemble what it writes now. The first experiment met this condition, because one rejected reply per prompt was the starting model's own reply.

With the SFT term, the same pairs did change the replies. The term taught everything the chosen replies have in common, which is the answer at the start and also the length: 42 of 45 replies answer first, and 42 are too long. That answers the third expectation. The run with a weight of 1.0 was left out, because 0.2 already makes almost every reply too long.

### The same question with the model's own replies

The SFT run above gives a natural new start: its model answers first, and only the length is wrong. The corrected experiment continues from there. The merged SFT model answers each of the 90 training questions six times at a temperature of 0.8. `preferences pairs --shorter` pairs the shortest reply to a question with the longest, and the second shortest with the second longest, if they differ by at least five words. Both replies of a pair are correct, answer first and have more than 30 words. So the shorter one is better, and neither is good enough to copy. This gives 134 pairs from 83 customers, with 38 words on average in the chosen reply and 49 in the rejected one. Of the 540 sampled replies, 7 were correct and within the limit. They were left out.

| File | Use |
| --- | --- |
| `*-shorter-replies.jsonl` | The model's own replies, six per training question and four per validation question |
| `*-shorter-pairs.jsonl` | The pairs |
| `*-shorter-chosen.jsonl`, `train-shorter-chosen-replay.jsonl` | Only the shorter replies, for SFT, without and with the 70 part 1 conversations |

#### Expectations, written before the runs

Three methods continue from the same model with the settings from above: SFT on the shorter replies, DPO without the SFT term, and DPO with the term at 0.2. A second seed repeats all three. It replaces the second seed that was planned for the first pairs.

1. SFT makes the replies about as long as those in its file. The average stays above 30 words, and at most 6 of 60 test replies follow every rule.
2. DPO without the SFT term gets shorter than the replies in the file, because the pairs only say that shorter is better. At least 30 of 60 test replies follow every rule.
3. The SFT term holds the length near the chosen replies, so fewer replies follow every rule than without it.

DPO has no end point, so its replies can also become too short and lose facts. The DPO runs keep the adapter of every validation point. The checkpoint with the most replies that follow every rule on the 45 validation questions goes to the test, and with equal counts the earlier one. The second seed uses the same step.

Added when the first seed was validated up to step 201 and the second seed of DPO was not trained yet: the sentence "an estimate is not a guarantee" is in 123 of the 134 rejected replies and in 84 of the 134 chosen ones. It has ten words on average, and no rule asks for it. After one epoch neither DPO run wrote it on the 45 validation questions. At step 201 the run with the SFT term wrote it in 27 replies again and the run without the term in none. The second seed is therefore also validated at step 201 and at the end. Expectation: the sentence comes back in the second epoch with the term, in at least 10 of 45 replies at one of the two points, and stays below 5 without it.

#### Control: the same model with good chosen replies

This control was added before its run and before the second seed was evaluated. The pairs above leave out every good reply on purpose. That includes 7 of the 540 sampled replies and the chosen replies that the first experiment has for 79 of the 83 questions. The pairs stand for a task where nobody can supply a good reply, so a good result for DPO does not mean that DPO is the better choice for these questions.

The control tests this directly. It starts from the same model as the three methods above and runs SFT with the same settings, but on the chosen replies of the first experiment and the 70 part 1 conversations (`train-chosen-replay.jsonl`). Expectation: at least 50 of the 60 new questions get a reply that follows every rule. SFT is then enough for this model too, as soon as good replies exist.

#### Control: the same model with other instructions

This control was added after all runs above. "An estimate is not a guarantee" is also a line of the policy that every model gets as its instructions (`prompts.py`). So why train the model instead of changing the instructions?

Two earlier results say that the line is not the cause. The part 1 model gets the same policy, and it never wrote the sentence in its replies to the 45 validation questions and the 60 new ones. The starting model of this experiment learned the sentence from its SFT file. 120 of the 155 replies there have it, because the instructions for the long replies ask for it (`FLAWED_HINTS` in `preferences.py`).

Five evaluations on the 45 validation questions test this without any training:

| Variant | Instructions |
| --- | --- |
| `no_guarantee` | The policy without the line |
| `rubric` | The policy with the line, and the rules of the rubric with the limit of 30 words |
| `rubric_no_guarantee` | The policy without the line, the rules, and "Do not add that an estimate is not a guarantee" |

All three run on the starting model. The first one also runs on the two DPO models with the SFT term after the second epoch, which wrote the sentence in 16 and 28 replies.

Expectations, written before these evaluations:

1. Without the line, the starting model still writes the sentence in at least 30 of 45 replies. With the line it is 37.
2. With the rules, at most 10 of 45 replies follow all of them. The part 1 model ignored the same rules: none of its 60 test replies followed them.
3. For the instructions that forbid the sentence there is no firm expectation.
4. Without the line, each of the two DPO models still writes the sentence in at least 10 replies.

Added when these five evaluations were done: `rubric_no_guarantee` gave the most good replies, so it also answers the 60 new questions, on both starting models. Expectation: at most 5 good replies from the part 1 model, which ignored the rules before, and 24 to 36 from the model of this experiment.

#### Control: clearer instructions, and the base model

This control was added after the one above, which left two questions open. Its instructions name the three openings, but not when each one applies. And only trained models got them, although the base model wrote almost all chosen replies of the first experiment with such rules in its instructions. So does this behavior need training at all?

The samples of the base model for the 90 training questions show what the instructions leave open. With the wording of the second round, which gave most of the chosen replies, 223 of 360 samples follow every rule. In 64 of the 137 others the model writes "I can't confirm that yet" although the carrier gave a date.

| Variant | Instructions |
| --- | --- |
| `clear_rules` | The policy without the line on guarantees, and the rules in full: when each opening applies, what a reply without an estimate has to say, and no sentence on guarantees |
| `clear_rules_examples` | The same, followed by three training conversations with a good reply, one for each opening |

Three models answer the 45 validation questions with both variants: the base model, the part 1 model and the starting model of this experiment. The base model also gets the policy alone and the two older variants with the rules, and the part 1 model gets `rubric_no_guarantee`. The better of the two new variants is repeated with reasoning on for the base model. For each model, the instructions with the most good replies go to the 60 new questions and to the 60 conversations of the part 1 test. With equal counts the shorter instructions are taken, without reasoning.

Expectations, written before these runs:

1. The base model follows the clear rules better than the two trained models. At least 30 of its 45 validation replies are good, and at least 36 with the examples.
2. The part 1 model keeps its trained style: at most 10 good replies with the clear rules and at most 20 with the examples.
3. The starting model of this experiment is between the two, with 23 to 35 good replies. It had 23 with the older instructions.
4. On the 60 new questions no model reaches 58 good replies with instructions alone. That is the result of SFT on good replies.
5. With its best instructions the base model passes at most 50 of the 60 part 1 conversations. With the policy it passes 44, and the part 1 model passes 60.

If the fourth expectation is wrong, the new behavior alone is no reason to train a model. If the fifth is right, the training of part 1 is still needed, and the question is how to add the new behavior to a model that has had it.

#### Outcome: DPO goes below every reply in its pairs, SFT does not

Validation, 45 questions. One epoch has 134 pairs. The loss and the gains are averages over the held-out pairs.

| Run | Pairs seen | Validation loss | Gain of chosen and rejected | Follows every rule | Answers first | Over 30 words | Mean words | Has the shared sentence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting model |  |  |  | 0 | 44 | 45 | 44.1 | 37 |
| SFT on the shorter replies |  |  |  | 5 | 45 | 40 | 37.6 | 29 |
| DPO | 67 | 0.56 | -1, -4 | 13 | 44 | 32 | 35.6 | 18 |
| DPO | 134 | 0.28 | -23, -39 | 40 | 45 | 0 | 16.6 | 0 |
| DPO | 201 | 0.19 | -65, -117 | 31 | 39 | 5 | 20.5 | 0 |
| DPO | 268 | 0.14 | -91, -161 | 22 | 31 | 2 | 18.2 | 0 |
| DPO with an SFT term of 0.2 | 67 | 0.57 | -1, -4 | 10 | 44 | 35 | 36.2 | 21 |
| DPO with an SFT term of 0.2 | 134 | 0.30 | -12, -26 | 40 | 45 | 4 | 21.8 | 0 |
| DPO with an SFT term of 0.2 | 201 | 0.22 | -11, -37 | 9 | 42 | 33 | 33.1 | 27 |
| DPO with an SFT term of 0.2 | 268 | 0.17 | -18, -56 | 16 | 41 | 25 | 30.9 | 16 |

By the rule above, both DPO runs go to the test with the checkpoint of step 134. Test: 60 new questions, and the 60 conversations of the part 1 test.

| Run | Follows every rule | Answers first | Over 30 words | Factual error | Mean words | Part 1 test, of 60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting model | 3 | 59 | 57 | 1 | 42.2 | 58 |
| SFT on the shorter replies | 2 | 59 | 58 | 1 | 37.9 | 58 |
| SFT, second seed | 2 | 59 | 58 | 1 | 37.2 | not measured |
| DPO | 52 | 59 | 0 | 8 | 16.4 | 58 |
| DPO, second seed | 51 | 58 | 0 | 7 | 16.3 | not measured |
| DPO with an SFT term of 0.2 | 52 | 59 | 6 | 2 | 21.9 | 59 |
| DPO with the SFT term, second seed | 49 | 58 | 8 | 2 | 20.7 | not measured |
| Control: SFT on good replies | 58 | 58 | 0 | 0 | 15.2 | 60 |

1. The first expectation is right. SFT writes what its file shows: 37.6 words on average on the validation questions, against 38 in the file. On the new questions 2 of 60 replies follow every rule (second seed: 2).
2. The second one is right. At step 134 the validation replies have 9 to 25 words, although the shortest chosen reply has 31. On the new questions 52 of 60 follow every rule (second seed: 51). Six of the eight others leave out that the item has shipped, all of them in answer to one of the 20 questions without a delivery estimate. The pairs explain it. For Yes and No questions the status is in 67 of 83 rejected replies and only in 29 of 83 chosen ones, so DPO learned to drop it. In the 51 pairs without an estimate, where the status is required, both replies have it, and the DPO term ignores what both share. No pair rejects a reply for a missing fact.
3. The third one is right only after the first epoch. At step 134 both DPO runs have 40 good validation replies, and the term makes the replies longer: 21.8 words on average against 16.6. On the new questions it is 52 of 60 with the term and without it (second seed: 49 and 51), but the misses differ. Without the term seven of eight leave out a fact, and with it six of eight are too long. The term also protects the shipping status: one reply leaves it out instead of six, with both seeds. At step 201 the run with the term has 9 good validation replies and the run without it 31.

**What the second epoch does.** The validation loss of both runs keeps falling, and the replies of both get worse, each in its own way.

- Without the SFT term the replies stay short, but at the end 14 of 45 no longer answer first. Both replies of every pair do, so the DPO term says nothing about this habit. Seven of the 14 are word for word the replies of the part 1 model, which the replay rows teach.
- With the SFT term the replies get long again, and the sentence "an estimate is not a guarantee" comes back. In 40 pairs only the rejected reply has it, and from these DPO can learn to drop it. In another 83 both replies have it. The DPO term mostly ignores it there, and the SFT term teaches it. 70 of the 84 chosen replies with the sentence would be within the limit without it.

The second seed was checked at two points:

| Second seed | Pairs seen | Validation loss | Gain of chosen and rejected | Follows every rule | Answers first | Over 30 words | Mean words | Has the shared sentence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DPO | 201 | 0.18 | -66, -116 | 12 | 18 | 2 | 16.8 | 0 |
| DPO | 268 | 0.20 | -91, -160 | 11 | 16 | 2 | 17.5 | 1 |
| DPO with an SFT term of 0.2 | 201 | 0.19 | -13, -41 | 11 | 36 | 25 | 29.2 | 14 |
| DPO with an SFT term of 0.2 | 268 | 0.20 | -10, -39 | 8 | 44 | 36 | 34.4 | 28 |

Both expectations hold, and the effects are stronger than with the first seed. With the term the sentence is back in 14 replies at step 201 and in 28 at the end. Without it the sentence is in none and in 1, but at the end 29 of 45 replies no longer answer first. The validation loss rises slightly in the last quarter and is still lower than after the first epoch, where the replies were much better.

**The control.** The expectation holds. SFT from the same starting model on the good replies of the first experiment writes 58 good replies to the 60 new questions, against 2 with SFT on the shorter replies and 52 with DPO. The other two do not answer first. So SFT is enough for this model too when good replies exist, and the DPO result above applies only to a task where nobody can supply them.

**Other instructions.** Validation, 45 questions:

| Model | Instructions | Follows every rule | Answers first | Over 30 words | Mean words | Has the sentence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Starting model | the policy | 0 | 44 | 45 | 44.1 | 37 |
| Starting model | `no_guarantee` | 14 | 43 | 31 | 35.0 | 0 |
| Starting model | `rubric` | 9 | 33 | 27 | 29.6 | 21 |
| Starting model | `rubric_no_guarantee` | 23 | 33 | 1 | 21.2 | 0 |
| DPO with the SFT term, step 268 | the policy | 16 | 41 | 25 | 30.9 | 16 |
| DPO with the SFT term, step 268 | `no_guarantee` | 36 | 39 | 2 | 23.8 | 0 |
| The same, second seed | the policy | 8 | 44 | 36 | 34.4 | 28 |
| The same, second seed | `no_guarantee` | 30 | 45 | 12 | 27.8 | 0 |

The first and the fourth expectation are wrong. Without the line in the policy, no model writes the sentence. So it needs two things: the line in the instructions, and training replies that repeat the line. The part 1 model has only the line and never writes the sentence. The comparison of the DPO runs still holds, because they all have the same instructions and differ only in the SFT term. But to get rid of this sentence, delete the line. That needs no training.

The second expectation is right. With the rules and the line, 9 of 45 replies follow every rule.

Test, 60 new questions:

| Model | Instructions | Follows every rule | Answers first | Over 30 words | Mean words | Has the sentence |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Part 1 model | the policy | 0 | 0 | 0 | 15.5 | 0 |
| Part 1 model | `rubric_no_guarantee` | 7 | 11 | 0 | 15.3 | 0 |
| Starting model | the policy | 3 | 59 | 57 | 42.2 | 47 |
| Starting model | `rubric_no_guarantee` | 30 | 39 | 0 | 20.5 | 0 |

The part 1 model does slightly better than expected (at most 5), and the starting model is inside the expected range (24 to 36). Of its 30 other replies, 21 do not answer first and 9 leave out that the item has shipped. With the old instructions DPO reaches 52 and SFT on good replies 58. Other instructions are the first thing to try. This version is not enough, but the clearer ones below are.

**Clearer instructions, and the base model.** Validation, 45 questions. "Starting model" is the one of this experiment. Its rows with older instructions are in the table above, and the part 1 model gets 0 with the policy and with `rubric`.

| Model | Instructions | Follows every rule | Answers first | Factual error | Mean words |
| --- | --- | ---: | ---: | ---: | ---: |
| Base model | the policy | 15 | 16 | 9 | 22.7 |
| Base model | `rubric` | 6 | 21 | 15 | 14.1 |
| Base model | `rubric_no_guarantee` | 5 | 20 | 15 | 13.4 |
| Base model | `clear_rules` | 42 | 45 | 0 | 16.4 |
| Base model | `clear_rules`, reasoning on | 40 | 45 | 1 | 16.4 |
| Base model | `clear_rules_examples` | 35 | 37 | 10 | 12.1 |
| Part 1 model | `rubric_no_guarantee` | 5 | 7 | 2 | 15.4 |
| Part 1 model | `clear_rules` | 10 | 11 | 2 | 15.0 |
| Part 1 model | `clear_rules_examples` | 45 | 45 | 0 | 12.0 |
| Starting model | `clear_rules` | 43 | 45 | 0 | 23.4 |
| Starting model | `clear_rules_examples` | 45 | 45 | 0 | 12.0 |

1. The first expectation is half right. With the clear rules the base model writes 42 good replies (expected: at least 30). With the examples it writes 35 (expected: at least 36). In the 10 replies with a factual error it called no tool and took its reply from an example, 8 times word for word. The other two combine the answer of one example with the date of another. With the clear rules alone it is better than the part 1 model (10) and not better than the starting model of this experiment (43).
2. The second is half right too. The part 1 model gets 10 with the clear rules (expected: at most 10; one more reply is right but names the day without the month, which the grader does not accept) and 45 with the examples (expected: at most 20).
3. The third is wrong. The starting model of this experiment gets 43 and 45, not 23 to 35.

The short rules do harm on the base model: 5 good replies with `rubric_no_guarantee`, against 15 with the policy alone. It opens 40 of the 45 replies with "I can't confirm that yet", and in 25 of these cases the carrier had given a date. These rules name the three openings and forbid promises, but do not say when each opening applies. Reasoning does not raise the number of good replies: 40 with it and 42 without. One more reply with reasoning is right but names the day without the month.

Test, 60 new questions and the 60 conversations of the part 1 test. Validation chose the new instructions of each model. The rows with the policy are for comparison. The test of the base model with the policy on the new questions was not in the plan, and no choice depends on it.

| Model | Instructions | Follows every rule | Answers first | Factual error | Mean words | Part 1 conversations passed, of 60 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base model | the policy | 20 | 24 | 14 | 23.8 | 44 |
| Base model | `clear_rules` | 54 | 59 | 2 | 16.3 | 35 |
| Part 1 model | the policy | 0 | 0 | 0 | 15.5 | 60 |
| Part 1 model | `clear_rules_examples` | 58 | 58 | 2 | 12.1 | 59 |
| Starting model | the policy | 3 | 59 | 1 | 42.2 | 58 |
| Starting model | `clear_rules_examples` | 59 | 59 | 1 | 12.0 | 59 |

4. The fourth is wrong. With instructions alone the part 1 model writes 58 good replies and the starting model of this experiment 59. SFT on good replies writes 58 from either model. The base model writes 54. Of its 6 other replies, 5 promise the delivery ("Yes, it will arrive by the 12th") and one has a wrong verdict.
5. The fifth is right. With the clear rules the base model passes 35 of the 60 part 1 conversations (expected: at most 50). Without the gap in the date rule it would be 37. Twelve conversations that pass with the policy fail with the clear rules, and three change the other way. In three of the twelve the model repeats a failed lookup until it reaches the limit of six tool calls.

**Wrong verdicts can come from the examples.** The two trained models with examples open 3 of 120 test replies with a wrong Yes or No. Each time the carrier's date is the date of an example, December 14 or 18, the right answer is another one, and the model gives the answer of the example. The validation and test questions contain five such cases, so ten for the two models, and three of the ten replies are wrong. Of the other 200 replies of these models none has a wrong verdict. The failed part 1 conversation of the part 1 model has the same cause: it looks up `ORD-70002`, the order of an example. So examples need data that no real conversation contains, and the test needs questions that look like an example but have another answer. Only this one choice of examples was tested.

So the new behavior alone is no reason to train a model. The training of part 1 is still useful: with the new instructions the part 1 model passes 59 of its 60 conversations and the base model 35. A reason to train that can remain is a wrong verdict. These tests are too small to show whether DPO helps against it. On the two sets of 60 deadline questions, SFT on good replies gave a wrong verdict in 3 of 300 replies. DPO on pairs with good chosen replies, including pairs that reject the wrong verdict, gave one in 2 of 540: 0 of 360 with this lab's loop, and 2 of 180 with TRL and Unsloth MLX. Four of these five replies answer the same question (`te030-yes`, "by the 12th, yes or no?").

The new questions are not a first look at the instructions. The clear rules were written after reading the replies that the two trained models gave to them with `rubric_no_guarantee`. The validation questions show the same two faults, a wrong opening and a missing shipment status.

The counts of the sentence in the plan above were corrected after the runs. The first version counted every reply with the word "guarantee" (125 rejected and 86 chosen ones) and gave the length of the sentence as about eight words.

**Why the first pairs did harm from the start.** The size of the SFT loss depends on who wrote the chosen reply. Before the first step it was 2.0 per token for the replies of the base model and 0.2 for the model's own samples. With a weight of 0.2, that adds 0.40 and 0.04 to a DPO loss of 0.693.

The first pairs on the same 60 questions, as planned above:

| Run | Follows every rule | Answers first | Over 30 words | Factual error | Mean words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Part 1 model | 0 | 0 | 0 | 0 | 15.5 |
| SFT on the chosen replies | 0 | 59 | 60 | 1 | 43.2 |
| DPO without the SFT term | 0 | 0 | 1 | 0 | 16.1 |
| DPO with an SFT term of 0.2 | 1 | 57 | 58 | 3 | 41.9 |

[`run_dpo_flawed.sh`](run_dpo_flawed.sh) repeats this experiment.

### What samples show before training

This check was added after the training runs. It asks whether a few samples of a starting model would have shown which method fits. Both starting models answered the 45 validation questions at a temperature of 0.8. `preferences samples` counts, for every rule, the questions where none, some or all of the replies follow it.

| Starting model | Replies per question | Answers first: none, some, all | Within the word limit: none, some, all | Words between the shortest and the longest reply |
| --- | ---: | ---: | ---: | ---: |
| Part 1 model, `valid-start-samples.jsonl` | 8 | 45, 0, 0 | 0, 1, 44 | 2.1 |
| SFT model with the long replies, `valid-shorter-replies.jsonl` | 4 | 1, 1, 43 | 44, 1, 0 | 10.4 |

The part 1 model never answers first. Comparing its own replies says nothing about that, so the better replies had to come from another source, and SFT on them solved the first experiment. The replies of the second model differ in length, so they give pairs without any new text.
