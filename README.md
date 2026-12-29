# Post-training lab

Code for the series "Post-training an open language model". It trains a released chat model further and measures whether the result is better than the model you started from.

- It works with any Hugging Face chat model that has a chat template.
- It works with any task. A task is your data in JSON lines, plus an optional Python file that runs your tools and grades answers.
- Part 1 of the series, supervised fine-tuning (SFT), is implemented. DPO, GRPO and distillation are the next parts, and [the last section](#what-the-next-parts-add) says where they attach.

[`tasks/order_support`](tasks/order_support) is the worked example from the series: an assistant that answers delivery questions with two lookup tools. Its data, grader and the saved outputs of every run are in this repository.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/wrong-item.dark.svg">
  <img alt="A customer asks about a wine fridge, but the account holds only a rain gauge. With the prompt only, the model gives the order number, the status and the date of the rain gauge for the wine fridge. With the trained adapter it says that there is no order for a wine fridge. In the final test 44 of 60 conversations pass with the prompt and all 60 with the adapter." src="docs/diagrams/wrong-item.svg" width="840">
</picture>

The series covers four methods. They differ in what the model learns from, and each one can train a LoRA adapter or all weights.

![Four post-training methods: SFT learns from reference answers and is implemented; distillation learns from a teacher's answers and works with the answers and sft commands; DPO learns from a chosen and a rejected answer and GRPO from a reward per sample, both planned; each can train a LoRA adapter or all weights](docs/methods.svg)

## Train and evaluate on your own data

You need [uv](https://docs.astral.sh/uv/) and a Mac with Apple Silicon or Linux with an NVIDIA GPU. The commands pick the device. `make check` runs the code checks and the tests; it needs no GPU and no model.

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

To try the commands before you have data, use `Qwen/Qwen3.5-4B`, the files in [`data/order_support`](data/order_support) (`train-60.jsonl`, `valid-chat.jsonl`) and `--template-args '{"enable_thinking": false}'`. The first command downloads the model, 9.3 GB. `check` then reports 74 scored tokens of 697.

### Data format

Write one JSON object per line. `messages` uses the Hugging Face chat format and ends with the assistant answer you want. `tools` is optional.

```json
{"id": "inv-17", "group": "supplier-acme", "messages": [{"role": "user", "content": "Total on this invoice? ..."}, {"role": "assistant", "content": "EUR 1,240.00"}]}
```

- `group` names the unit that must be new in production: a customer, a supplier, a document. `sft` stops if a group is in both the training and the validation file. A row without `group` counts as a group of its own, so then this check finds nothing.
- Training scores only the assistant messages after the last user message. Everything before them is read and not scored. Write a conversation with several user questions as one line per question, each ending at the answer to that question.
- An example longer than `--max-length` (2,048 tokens) stops the run. No command cuts an example.
- At evaluation the model sees the row without its last assistant message and writes that message itself.

![What one training step scores and changes: the system prompt, user message and tool results are read and labelled -100; the assistant's tool calls and reply are scored; the loss is the mean negative log probability of the scored tokens; the gradient changes only the LoRA matrices](docs/sft.svg)

### Another model

Pass any Hugging Face chat model to `--model`, and a commit of its repository to `--revision` if you want the run to be repeatable. The commands use the model's own chat template and its own end-of-turn tokens. `--template-args` passes JSON settings to the template: Qwen3.5 needs `'{"enable_thinking": false}'` to answer without a reasoning block, and most models need nothing.

Tool calls are read with the tokenizer's own response parser when the model ships one (Gemma 4 does). Otherwise the code reads `<tool_call>` blocks with a JSON body or with Qwen3.5's `<function=name>` body. A model with a third format needs a parser added to [`posttrain/rollout.py`](posttrain/rollout.py).

### Your own task: tools and a grader

Without a task, an answer passes when it equals the reference text. That fits extraction and classification. For anything else, write a Python file and pass it with `--task my_task.py` (or a module name such as `tasks.order_support`). The command runs this file, so pass only files that you trust. Every function is optional.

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

`compare` can apply an acceptance rule that you wrote before the test. Every part must hold. This is the rule of the worked example on its saved outputs. It needs no model and takes a second; `make compare` runs the same command.

```sh
RUNS=results/order_support/qwen3.5-4b
uv run python -m posttrain compare --candidate $RUNS/test-60-rank-1 \
    --control $RUNS/test-control $RUNS/test-reasoning \
    --min-pass-rate 0.95 --min-gain 3 --no-critical
```

The gain is measured against the better of the controls. The command prints `ACCEPT` or `KEEP THE CONTROL`.

### Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `--rank` | 16 | Size of the LoRA matrices. Alpha is twice the rank. |
| `--target-modules` | `all-linear` | Layers that get an adapter. Name modules to train fewer. |
| `--learning-rate` | 1e-4 | Constant, with AdamW and gradient clipping at 1.0. |
| `--epochs` | 2 | Passes over the training file, one example per step. |
| `--seed` | 42 | Fixes the adapter's starting values and the order of examples. |
| `--full` | off | Train all weights in 32-bit precision and save a whole model. |
| `--four-bit` | off | Load the base model in 4-bit precision (QLoRA). NVIDIA only. |
| `--max-new-tokens` | 192 | Limit for one generated message at evaluation. |

Every `sft` and `eval` run writes a record next to its output: the model and its commit, the hash of the chat template, the data file and its hash, the settings, the package versions and the commit of this code.

## Inside the package

![Component view of the posttrain package: __main__.py parses five commands; sft.py trains and uses encode.py for labels; evaluate.py uses rollout.py for generation and tasks.py for your task file; models.py loads the model and data.py reads and writes files](docs/components.svg)

| Module | What it does |
| --- | --- |
| [`__main__.py`](posttrain/__main__.py) | The five commands and the model options they share |
| [`sft.py`](posttrain/sft.py) | The three checks and the training loop, for an adapter or for all weights |
| [`evaluate.py`](posttrain/evaluate.py) | Runs an evaluation, writes totals, pairs two runs and applies the rule |
| [`encode.py`](posttrain/encode.py) | Turns a row into token IDs and labels with the model's chat template |
| [`rollout.py`](posttrain/rollout.py) | Generates a message, reads tool calls and runs the tool loop |
| [`tasks.py`](posttrain/tasks.py) | Loads your task file and supplies exact match when it has no grader |
| [`models.py`](posttrain/models.py) | Picks the device, loads the model, adds LoRA, finds the end-of-turn tokens |
| [`data.py`](posttrain/data.py) | Reads and writes JSON lines and hashes data files |

## Results on the order-support task

Model: `Qwen/Qwen3.5-4B` at commit `851bf6e`, in bf16 on a MacBook Pro with an M5 Max and 64 GB. Every evaluation decodes greedily. The outputs are in [`results/order_support/qwen3.5-4b`](results/order_support/qwen3.5-4b). To repeat all of it in about three hours, write to a new folder:

```sh
OUT=run/order-support sh tasks/order_support/run.sh
```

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

The grader is a set of text rules, and it makes mistakes. In 3 of the 16 fixed conversations the reply of the prompt-only model was good. Of the 9 conversations that it marks with a critical error, 3 contain one: the delivery date of an item that the customer did not ask about, as in the figure at the top. It missed a fourth.

### A second model

[`run_second_model.sh`](tasks/order_support/run_second_model.sh) runs the same commands with `google/gemma-4-E4B-it`, which writes tool calls in another format. No code changed between the two models. Both adapters have rank 8 and 60 training conversations.

| Model | Run | Order task, 72 conversations | Exact match with the reference, 84 rows |
| --- | --- | ---: | ---: |
| Qwen3.5-4B | Prompt only | 46 | 0 |
| Qwen3.5-4B | LoRA rank 8 | 72 | 83 |
| Gemma 4 E4B | Prompt only | 38 | 0 |
| Gemma 4 E4B | LoRA rank 8 | 72 | 84 |

The exact-match column is `eval` without a task. A prompt-only model scores 0 there because a correct answer in other words does not equal the reference. Use exact match for extraction and classification, and write a grader for free text.

## Limits

- Tested on Apple Silicon only. The NVIDIA path uses the same code. `--four-bit` and `--full` have unit tests on a small random model and no run on a real one.
- Training uses one example per step and a constant learning rate. That is enough for a few hundred examples and slow for many thousands.
- The order-support data is synthetic, and no person has reviewed the full set. The adapters pass every validation and test conversation, so this task cannot show a gain from a later method. The next parts need harder cases.

## What the next parts add

Only SFT is implemented. The other three methods need the parts below, and each one reuses what is already here.

| Method | Learns from | Already here | Still to add |
| --- | --- | --- | --- |
| Distillation | Answers of a larger model | `answers` runs any model on your cases and writes the conversations that pass the grader as training rows for `sft` | Nothing for answer-level distillation |
| DPO | A preferred and a rejected answer to the same prompt | `encode.py` builds the prompt and scores an answer; `eval` traces hold passing and failing answers to the same case | A pair file format and a training step with the DPO loss and a frozen reference model |
| GRPO | A numeric reward for sampled answers | `grade` returns `reward`; `rollout.responder` takes a `temperature` and returns the generated token IDs | Sampling a group of answers per case and a policy-gradient training step |

```sh
# Distillation: a larger model answers your cases, and its passing answers train the small one
uv run python -m posttrain answers --model TEACHER --task my_task.py --data cases.jsonl --out run/teacher
uv run python -m posttrain sft --model STUDENT --train run/teacher/rows.jsonl --out run/student
```

License: [MIT](LICENSE).
