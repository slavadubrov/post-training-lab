# Post-training lab

Code for the series "Post-training an open language model". It trains a released chat model further and measures whether the result is better than the model you started from.

- It works with any Hugging Face chat model that has a chat template.
- It works with any task. A task is your data in JSON lines, plus an optional Python file that runs your tools and grades answers.
- Parts 1–3 cover supervised fine-tuning (SFT), direct preference optimization (DPO) and group relative policy optimization (GRPO). [Part 3](tasks/order_support/GRPO.md) compares GRPO with more demonstrations on repeat purchases. [A second experiment](tasks/catalog_search/README.md) asks what happens when you know which products are relevant but have no reference search query.

[`tasks/order_support`](tasks/order_support) is the worked example from the series: an assistant that answers delivery questions with two lookup tools. Its data, grader and the saved outputs of every run are in this repository.

![Post-training lab at a glance: you bring examples as JSON lines, a Hugging Face chat model and an optional task file; posttrain checks, trains, evaluates and compares; you get an adapter with its record, graded conversations and a decision](docs/overview.svg)

The series covers four methods. They differ in what the model learns from. All four support LoRA here. SFT and DPO also support full fine-tuning.

![SFT learns from demonstrations, distillation from a teacher, DPO from pairs, and GRPO from rewards on a group of attempts.](docs/methods.svg)

## Train and evaluate on your own data

You need [uv](https://docs.astral.sh/uv/) and a Mac with Apple Silicon or Linux with an NVIDIA GPU. The commands pick the device.

```sh
uv sync

# 1. Three checks before a full run
uv run python -m posttrain check --model MODEL --train train.jsonl

# 2. Train a LoRA adapter. Prints training and validation loss after each epoch.
uv run python -m posttrain sft --model MODEL --train train.jsonl --valid valid.jsonl \
    --rank 8 --out run/sft

# 3. Answer and grade the same cases without and with the adapter
uv run python -m posttrain eval --model MODEL --data valid.jsonl --out run/control
uv run python -m posttrain eval --model MODEL --data valid.jsonl --out run/tuned \
    --adapter run/sft/adapter

# 4. Compare the two runs case by case
uv run python -m posttrain compare --control run/control --candidate run/tuned
```

`check` prints the text the model is trained to write for one example, runs one training step on the longest example, and trains eight steps on a single example to confirm that the loss falls. `eval` writes every conversation with its grade to `traces.jsonl` and the totals to `summary.json`. `compare` counts four outcomes: both pass, fixed, broken, both fail.

To try the commands before you have data, use `Qwen/Qwen3.5-4B`, the files in [`data/order_support`](data/order_support) (`train-60.jsonl`, `valid-chat.jsonl`) and `--template-args '{"enable_thinking": false}'`.

### Data format

Write one JSON object per line. `messages` uses the Hugging Face chat format and ends with the assistant answer you want. `tools` is optional.

```json
{"id": "inv-17", "group": "supplier-acme", "messages": [{"role": "user", "content": "Total on this invoice? ..."}, {"role": "assistant", "content": "EUR 1,240.00"}]}
```

- `group` names the unit that must be new in production: a customer, a supplier, a document. `sft` stops if a group is in both the training and the validation file.
- Training scores only the assistant messages after the last user message. Everything before them is read and not scored. Write a conversation with several user questions as one line per question, each ending at the answer to that question.
- An example longer than `--max-length` (2,048 tokens) stops the run. No command cuts an example.
- At evaluation the model sees the row without its last assistant message and writes that message itself.

![What one training step scores and changes: the system prompt, user message and tool results are read and labelled -100; the assistant's tool calls and reply are scored; the loss is the mean negative log probability of the scored tokens; the gradient changes only the LoRA matrices](docs/sft.svg)

### Another model

Pass any Hugging Face chat model to `--model`, and a commit of its repository to `--revision` if you want the run to be repeatable. The commands use the model's own chat template and its own end-of-turn tokens. `--template-args` passes JSON settings to the template: Qwen3.5 needs `'{"enable_thinking": false}'` to answer without a reasoning block, and most models need nothing.

Tool calls are read with the tokenizer's own response parser when the model ships one (Gemma 4 does). Otherwise the code reads `<tool_call>` blocks with a JSON body or with Qwen3.5's `<function=name>` body. A model with a third format needs a parser added to [`posttrain/rollout.py`](posttrain/rollout.py).

### Your own task: tools and a grader

Without a task, an answer passes when it equals the reference text. That fits extraction and classification. For anything else, write a Python file and pass it with `--task my_task.py` (or a module name such as `tasks.order_support`). Every function is optional.

```python
TOOLS = [...]  # tool definitions in the JSON schema format, shown to the model


def start(row):
    """Messages before the row's first user turn, such as the system prompt."""
    return [{"role": "system", "content": "You answer questions about invoices."}]


def call_tool(row, name, arguments):
    """Run one tool call for this row and return its result."""
    return {"ok": True, "total": row["invoice"]["total"]}


def grade(row, turns):
    """Judge the finished conversation. turns[-1]["reply"] is the model's last answer."""
    return row["invoice"]["total"] in turns[-1]["reply"]
```

With a task, `eval` runs the whole conversation: the model generates, the code runs each tool call through `call_tool`, and this repeats until the model replies. A row can hold `turns`, a list of user messages that are sent one after another. `grade` returns `True` or `False`, or a dictionary with `passed`, `reasons`, `critical` (reasons that must never happen) and `reward` (a number, used by reward-based training).

![How one case is answered, graded and compared: the model generates, call_tool runs each tool call and returns the result, grade judges the finished conversation and returns a verdict; compare sorts the same cases from two runs into both pass, fixed, broken and both fail, then applies the rule](docs/evaluation.svg)

### Decide with a rule

`compare` can apply an acceptance rule that you wrote before the test. Every part must hold.

```sh
uv run python -m posttrain compare --candidate run/test-tuned \
    --control run/test-control run/test-reasoning \
    --min-pass-rate 0.95 --min-gain 3 --no-critical
```

The gain is measured against the better of the controls. The command prints `ACCEPT` or `KEEP THE CONTROL`.

### Train on preference pairs with DPO

DPO learns from two replies to the same prompt, one marked as better. It starts from a model that already does the task, so train with `sft` first.

```sh
# 1. Save the SFT model as one directory. It is the start and the frozen reference of the DPO run.
uv run python -m posttrain merge --model MODEL --adapter run/sft/adapter --out run/sft-model

# 2. Optional: sample several replies to each prompt, as raw material for pairs
uv run python -m posttrain sample --model run/sft-model --data prompts.jsonl \
    --samples 4 --temperature 0.8 --out replies.jsonl

# 3. Train. Prints the validation loss, the two gains and how often the chosen reply ranks first.
uv run python -m posttrain dpo --model run/sft-model --pairs pairs.jsonl --valid valid-pairs.jsonl \
    --rank 8 --beta 0.1 --out run/dpo

# 4. Evaluate complete answers as before, and compare with the starting model
uv run python -m posttrain eval --model run/sft-model --data valid.jsonl --out run/start
uv run python -m posttrain eval --model run/sft-model --data valid.jsonl --out run/dpo-eval \
    --adapter run/dpo/adapter
uv run python -m posttrain compare --control run/start --candidate run/dpo-eval

# 5. Measure what any adapter did to the chosen and the rejected replies of a pair file
uv run python -m posttrain margins --model run/sft-model --adapter run/dpo/adapter \
    --pairs valid-pairs.jsonl --out run/dpo-margins.json
```

A pair row holds the prompt as `messages`, ending before the reply, and the two replies as text. `tools`, `id` and `group` work as in a training row.

```json
{"id": "q-17", "group": "customer-17", "messages": [{"role": "user", "content": "Will my order arrive before the 16th? ..."}], "chosen": "No. The carrier estimates delivery on Friday, December 18.", "rejected": "Your order has shipped. The carrier estimates delivery on Friday, December 18."}
```

- The loss of a pair is `-log sigmoid(beta * margin)`. The margin is the gain of the chosen reply minus the gain of the rejected one, and a gain is a reply's log-probability under the trained model minus its log-probability under the starting model.
- The starting model's log-probabilities are computed once before training, so no second model is held in memory.
- Only the reply is scored. Tool calls in `messages` are part of the prompt.
- The first validation line must show a loss of 0.693 and gains of 0. `--beta` defaults to 0.1; a higher value keeps the model closer to the starting model.
- `margins` works with an adapter from `sft` too. It shows what further SFT on the chosen replies did to the rejected ones.

Two flags change what a DPO run learns:

| Flag | What it adds | Use it when |
| --- | --- | --- |
| `--sft-weight 0.2` | The SFT loss of the chosen reply, times this weight, in every pair step | The wording of the chosen replies matters, or you use `--replay` |
| `--replay old.jsonl` | The rows of an SFT training file, mixed into the shuffled steps and trained with the SFT loss | The model has earlier behavior that the pairs do not cover |

Replay without the SFT term kept the earlier behavior and lost a third of the new one in the task below. Use both together.

### Train on tool results with GRPO

Start with a task whose `grade` can verify each attempt. Use fresh state for each conversation. If a row has `messages`, leave out the target reply or put it last as an assistant message. The rollout omits that last reply. With tools, you can pass just `turns` and the fixture as in the [repeat purchase cases](data/order_support/repeat/dev-cutoff.jsonl).

```sh
uv run python -m posttrain grpo --model run/sft-model --task my_task.py \
    --train development.jsonl --sample-only --out run/probe
uv run python -m posttrain grpo --model run/sft-model --task my_task.py \
    --train training.jsonl --samples 4 --out run/grpo
```

Look at the reward lists in `run/probe/run.json` before training. Equal rewards give no comparison. The trainer skips those groups and saves no adapter if every group ties. It samples four times per question by default and makes one update per mixed group, with no KL penalty or reuse of old samples. The defaults are rank 8, learning rate 1e-5, one epoch and 96 generated tokens per assistant message. Use `eval --adapter run/grpo/adapter` on new questions with the same model, task and generation limit. See the [experiment and saved traces](tasks/order_support/GRPO.md) for a complete example.

If you can grade the results but lack demonstrations, try `--imitate-best` as a supervised control on the same sampling budget. It trains on the highest positive reward in each fresh group, averaging tied winners. Groups without a positive reward give no update. `--imitate-best mixed` also skips ties among all attempts. [The catalog example](tasks/catalog_search/README.md) compares both methods with sending the original request directly to search.

### Settings for SFT and evaluation

| Setting | Default | Meaning |
| --- | --- | --- |
| `--rank` | 16 | Size of the LoRA matrices. Alpha is twice the rank. |
| `--target-modules` | `all-linear` | Layers that get an adapter. Name modules to train fewer. |
| `--learning-rate` | 1e-4 | Constant, with AdamW and gradient clipping at 1.0. |
| `--epochs` | 2 | Passes over the training file, one example per step. |
| `--seed` | 42 | Fixes the adapter's starting values and the order of examples. |
| `--full` | off | Train all weights in 32-bit precision and save a whole model. |
| `--four-bit` | off | Load the base model in 4-bit precision (QLoRA). NVIDIA only. |
| `--gradient-checkpointing` | off | Compute most activations again in the backward pass instead of keeping them. The gradients are the same. A DPO step of the task below then needs 15 GB instead of 40. |
| `--max-new-tokens` | 192 | Limit for one generated message at evaluation. |

Every `sft` and `eval` run writes a record next to its output: the model and its commit, the hash of the chat template, the data file and its hash, the settings, the package versions and the commit of this code.

## Inside the package

![Three trainers share the model loader and data files. GRPO and evaluation also share the tool loop and the task interface.](docs/components.svg)

| Module | What it does |
| --- | --- |
| [`__main__.py`](posttrain/__main__.py) | The commands and the model options they share |
| [`sft.py`](posttrain/sft.py) | The three checks and the training loop, for an adapter or for all weights |
| [`dpo.py`](posttrain/dpo.py) | The DPO loss, its training loop and the `margins` measurement |
| [`grpo.py`](posttrain/grpo.py) | Samples groups of tool trajectories and updates the policy with their relative rewards |
| [`evaluate.py`](posttrain/evaluate.py) | Runs an evaluation, writes totals, pairs two runs and applies the rule; samples replies |
| [`encode.py`](posttrain/encode.py) | Turns a row into token IDs and labels with the model's chat template |
| [`rollout.py`](posttrain/rollout.py) | Generates a message, reads tool calls and runs the tool loop |
| [`tasks.py`](posttrain/tasks.py) | Loads your task file and supplies exact match when it has no grader |
| [`models.py`](posttrain/models.py) | Picks the device, loads the model, adds LoRA, merges an adapter, finds the end-of-turn tokens |
| [`data.py`](posttrain/data.py) | Reads and writes JSON lines and hashes data files |

## Results on the order-support task

![Results on the order-support task: on 72 validation conversations the prompt-only model passes 46 and LoRA adapters pass 71 or 72; on the final test of 60 the adapter passes 60 against 44 and 41; Gemma 4 E4B goes from 38 to 72](docs/results.svg)

Model: `Qwen/Qwen3.5-4B` at commit `851bf6e`, in bf16 on a MacBook Pro with an M5 Max and 64 GB. Every evaluation decodes greedily. [`tasks/order_support/run.sh`](tasks/order_support/run.sh) repeats all of it in about three hours, and the outputs are in [`results/order_support/qwen3.5-4b`](results/order_support/qwen3.5-4b).

Validation, 72 conversations from 70 customers:

| Run | Training conversations | Passed | Conversations with a critical error |
| --- | ---: | ---: | ---: |
| Prompt only | 0 | 46 | 11 |
| Prompt with reasoning | 0 | 44 | 19 |
| LoRA rank 1 | 60 | 71 | 1 |
| LoRA rank 2, 4, 8, 16 | 60 | 72 each | 0 |
| LoRA rank 8 | 12 | 69 | 3 |
| LoRA rank 8 | 240 | 72 | 0 |

No adapter trained on 60 conversations failed a conversation that the prompt-only model passed. Rank 1 is the smallest rank that meets the validation rule, so it went to the final test.

Final test, 60 conversations from 60 new customers:

| Run | Passed | Conversations with a critical error |
| --- | ---: | ---: |
| Prompt only | 44 | 9 |
| Prompt with reasoning | 41 | 10 |
| LoRA rank 1, 60 training conversations | 60 | 0 |

The adapter fixed 16 conversations and broke none against the prompt-only model. The rule in [`tasks/order_support/README.md`](tasks/order_support/README.md) accepts it.

### A second model

[`run_second_model.sh`](tasks/order_support/run_second_model.sh) runs the same commands with `google/gemma-4-E4B-it`, which writes tool calls in another format. No code changed between the two models. Both adapters have rank 8 and 60 training conversations.

| Model | Run | Order task, 72 conversations | Exact match with the reference, 84 rows |
| --- | --- | ---: | ---: |
| Qwen3.5-4B | Prompt only | 46 | 0 |
| Qwen3.5-4B | LoRA rank 8 | 72 | 83 |
| Gemma 4 E4B | Prompt only | 38 | 0 |
| Gemma 4 E4B | LoRA rank 8 | 72 | 84 |

The exact-match column is `eval` without a task. A prompt-only model scores 0 there because a correct answer in other words does not equal the reference. Use exact match for extraction and classification, and write a grader for free text.

## Results of part 2: a preference with DPO

The part 1 adapter reports a shipment correctly and does not answer "will it arrive by the 15th?". Part 2 teaches it to put the verdict first. The rubric, the data and the rules are in [`tasks/order_support/README.md`](tasks/order_support/README.md), and [`run_dpo.sh`](tasks/order_support/run_dpo.sh) repeats every run. All runs start from the part 1 model and train a rank-8 adapter. The outputs are in [`results/order_support/qwen3.5-4b/preference`](results/order_support/qwen3.5-4b/preference): each run directory has its settings and its loss and gains at every validation point, and each evaluation directory has every generated reply in `traces.jsonl`.

Validation: 45 new deadline questions, and the 72 conversations of the part 1 validation set.

| Run directory | Configuration | Preferred replies, of 45 | Part 1 conversations passed, of 72 |
| --- | --- | ---: | ---: |
| `valid-start` | Starting model | 0 | 71 |
| `sft-lr-2e-5` | Further SFT on the chosen replies | 44 | 64 |
| `dpo-beta-0.1-lr-5e-6` | DPO, 168 pairs | 23 | not measured |
| `dpo-contrast-beta-0.1-lr-5e-6` | DPO, 252 pairs that also reject the wrong verdict | 42 | 66 |
| `dpo-contrast-sft-1.0-beta-0.1-lr-5e-6` | + SFT term 1.0 | 45 | 59 |
| `dpo-contrast-sft-0.2-beta-0.1-lr-5e-6` | + SFT term 0.2 | 45 | 63 |
| `dpo-contrast-replay-sft-0.0-beta-0.1-lr-5e-6` | + replay of 70 part 1 conversations, no SFT term | 30 | 71 |
| `dpo-contrast-replay-sft-0.2-beta-0.1-lr-5e-6` | + SFT term 0.2 and replay: the final configuration | 45 | 71 |
| `dpo-contrast-replay-sft-0.2-seed-7` | The final configuration, second seed | 45 | 72 |
| `sft-replay-lr-2e-5` | SFT with replay | 42 | 72 |
| `sft-large-replay-lr-2e-5` | SFT with replay, three times the prompts | 44 | 72 |
| `dpo-large-replay-sft-0.2` | The final configuration, 766 pairs | 45 | 72 |

DPO with a learning rate of 1e-4 or 2e-5 did worse than every row above. The four runs are in the same directory.

Test: 60 new deadline questions and the 60 conversations of the part 1 test. The first five rows are the first test round. The other rows were run after it, and their configurations were designed after reading the replies of the first round.

| Configuration | Preferred replies, of 60 | Wrong verdict | Part 1 conversations passed, of 60 |
| --- | ---: | ---: | ---: |
| Starting model | 0 | 0 | 60 |
| Starting model, rubric in the prompt | 0 | 0 | 56 |
| Further SFT on the chosen replies | 59 | 1 | 55 |
| DPO, 168 pairs | 28 | 31 | not measured |
| DPO, 252 pairs that also reject the wrong verdict | 52 | 0 | 58 |
| SFT with replay | 58 | 2 | 60 |
| Final configuration: DPO + SFT term 0.2 + replay | 59 | 0 | 59 |
| Final configuration, second seed | 60 | 0 | 60 |
| SFT with replay, three times the prompts | 60 | 0 | 60 |
| Final configuration, 766 pairs | 59 | 0 | 60 |

What the runs show:

- With replay, SFT and DPO both learn the new replies and keep the earlier conversations. SFT with replay trains in 11 minutes and the final DPO configuration in 40.
- Every SFT run on the first 85 prompts wrote one or two wrong verdicts. No DPO run with wrong verdicts on the rejected side wrote any. SFT reached zero with three times the prompts.
- The rejected side decides what DPO avoids. The run on 168 pairs ranked the chosen reply first in 98% of validation pairs and wrote a wrong "Yes" in 31 of 60 test replies, because no pair rejected a wrong verdict.
- Replay rows train toward the earlier replies directly. DPO needs the SFT term on the chosen reply to hold the new behavior against them.

### The same pairs in TRL and Unsloth MLX

[`frameworks/`](frameworks) trains the same 252 pairs with two libraries: [Hugging Face TRL](frameworks/trl/README.md) 1.19 on PyTorch MPS and [Unsloth's MLX trainer](frameworks/unsloth_mlx/README.md). All rows use the same model, rank-8 adapter, β 0.1, learning rate 5e-6, seed and 504 steps. Time and peak memory come from `/usr/bin/time -l` on a MacBook Pro M5 Max with 64 GB and include loading, the reference scores, training and pair validation. The records and every generated reply are in [`results/order_support/qwen3.5-4b/frameworks`](results/order_support/qwen3.5-4b/frameworks).

| Trainer | Loss | Minutes | Peak memory, GB | Preferred, of 45 / of 60 | Part 1 passed, of 72 / of 60 |
| --- | --- | ---: | ---: | ---: | ---: |
| TRL | DPO | 39.5 | 58.0 | 43 / 58 | 64 / 53 |
| Unsloth MLX | DPO | 16.6 | 48.7 | 42 / 57 | 64 / 56 |
| This lab | DPO | 38.3 | 39.7 | 42 / 52 | 66 / 58 |
| TRL | DPO + SFT term 0.2 | 37.7 | 54.3 | 45 / 60 | 62 / 53 |
| This lab | DPO + SFT term 0.2 + replay | 40.0 | 39.6 | 45 / 59 | 71 / 59 |

The quality columns of the two lab rows come from the runs in the tables above, which use the same settings. In each pair of numbers the first is validation and the second is the test.

- The three trainers agree on plain DPO within the noise of this test: validation differs by one reply, and each library wrote one wrong verdict on each set.
- MLX is 2.3 times faster than the two PyTorch trainers, which take the same time.
- TRL has the SFT term (`loss_type=["sigmoid", "sft"]`, here `--sft-weight 0.2`). Unsloth's MLX trainer does not, in `unsloth-zoo` 2026.11.13 (used here) or 2026.12.5. With the term TRL wrote 45 of 45 and 60 of 60 preferred replies, the best new-behavior result of the library runs. Neither library mixes replay rows into a DPO run, so neither keeps the part 1 conversations: 62 to 64 of 72 against 71 with replay.
- TRL needs 54 to 58 GB here. With Docker holding memory on the same machine the first TRL run wrote memory to disk and took 8 hours for the same adapter; that record is `trl-dpo/time-with-docker-running.txt`. Close other large programs before a TRL run on a 64 GB Mac.

Which one to use: on a Mac, Unsloth MLX for a plain DPO run. TRL when the run needs the SFT term, or will move to an NVIDIA GPU. A loop of your own, like [`posttrain/dpo.py`](posttrain/dpo.py), when the model must keep earlier behavior and you need replay rows inside the DPO run.

## Results of part 3 on repeat purchases

The same SFT checkpoint now has to select an order by purchase date, recognize an ambiguous request and distinguish a missing estimate from a missing lookup. [The comparison](tasks/order_support/GRPO.md) includes prompt changes, further SFT, GRPO, a repeat with another seed and a check on the earlier task.

On 90 new questions, the original model passed 61. Continued SFT passed 85 and 84 with two seeds. GRPO passed 65 with both seeds, cost 11 to 12 times as much training time, and failed all 15 ambiguous requests both times. On the earlier 60 conversations, both GRPO models and the first SFT model kept all 60 correct. The second SFT model missed two. No run met the target of 86/90 with no premature reads and no losses on the earlier task.

## Results of part 3 on product search

The [catalog experiment](tasks/catalog_search/README.md) starts from the same weights. Each request has relevance judgments but no example query. Both methods generate four query attempts per training request. The starting prompt scored 0.4434 nDCG@10 on 160 unseen requests. Allowing any of the original words to match scored 0.6666 without a model, above every learned rewriter.

GRPO beat the prompt on all ten training seeds. Against SFT on the best of four attempts it won five times. On the [seven additional pairs](tasks/catalog_search/README.md#seven-more-seeds-on-the-same-requests), GRPO averaged 0.5204 and SFT 0.5014. The difference varied across seeds and requests. The mean fit took 332 seconds for GRPO and 276 seconds for SFT. Retrying only when the original query found nothing gave nearly identical scores for the two methods.

## Limits

- Tested on Apple Silicon only. The NVIDIA path uses the same code. `--four-bit` and `--full` have unit tests on a small random model and no run on a real one.
- The trainers use a constant learning rate. Each step uses one demonstration, one pair or one group of attempts. They run sequentially.
- Part 2 used its test set in two rounds, and the differences between its final configurations are one or two replies out of 60.
- The order-support data is synthetic. No person has reviewed the full set. Repeated question templates limit what these results say about real customers.

## What the next part adds

The lab already supports answer-level distillation. Use a larger model to answer your questions, keep the conversations that pass your grader and train the smaller model on them.

```sh
# Distillation: a larger model answers your cases, and its passing answers train the small one
uv run python -m posttrain answers --model TEACHER --task my_task.py --data cases.jsonl --out run/teacher
uv run python -m posttrain sft --model STUDENT --train run/teacher/rows.jsonl --out run/student
```
