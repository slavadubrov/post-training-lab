# Order support

An assistant answers questions such as "Will my order get here on Friday?" for a signed-in customer. It has two read-only tools. `list_orders()` returns the customer's orders. `get_shipment(order_id)` returns the shipment status, the carrier's delivery estimate and its weekday, which can be empty.

One field changes the correct answer: with the same question and the same order, remove the carrier's estimate and the assistant must stop giving a date. That makes every answer easy to check against the records.

All customers, orders and conversations are synthetic. A coding agent wrote them, and no person has reviewed the full set.

## Files

| File | What it is |
| --- | --- |
| [`__init__.py`](__init__.py) | The task interface `posttrain` reads: `TOOLS`, `start`, `call_tool`, `grade` |
| [`cases.py`](cases.py) | The tools and the code that writes a reference conversation for a case |
| [`grading.py`](grading.py) | The grader |
| [`prompts.py`](prompts.py) | Three prompt variants: `default`, `explicit` (the one used everywhere else), `few_shot` |
| [`build.py`](build.py) | Writes the data files from the source packs: `python -m tasks.order_support.build` |
| [`run.sh`](run.sh) | Repeats the whole experiment |
| [`run_second_model.sh`](run_second_model.sh) | Runs the same commands with Gemma 4 E4B |
| [`generate/`](generate) | The scripts that wrote the second-round source packs |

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

The source packs are in `data/order_support/source`. `study-v2.json` holds the 60 training conversations and the validation set. `study-v3.json` adds 150 training customers. `final-test-b.json` holds the test set. `roots.json` holds the prompt-comparison sets and the two few-shot examples. `final-test.json` is the test set of the first round, whose 60 customers are now part of the validation set.

## The grader

The grader checks every customer turn against the evidence the assistant had at that point: which order it looked up, whether it asked which order the customer meant, which dates it stated, and whether it turned an estimate into a promise. It uses English phrase rules. They can miss an unusual wording or misread a complex reply, so read the saved conversations before you trust a total.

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

The first round of this experiment failed its final test, with 44 of 60. Every delivery date in its training data fell within five days, and the model learned those few pairs of date and weekday. The second round widened the dates and made the tool return the weekday. The first-round records are in [`results/order_support/first-runs`](../../results/order_support/first-runs).
