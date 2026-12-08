# Reading the held-out answers

Codex inspected the 18 held-out prompt conversations and the 12 adapter conversations against their tool returns after grading. The published counts use the frozen grader. Human review is pending.

## Prompt comparison

The explicit prompt passed five of six cases. In `r78-resolved`, it correctly asked which order the user meant, read the chosen milk-jug shipment, and reported the carrier's December 13 date. It called that date a Friday. December 13, 2026 was a Sunday.

Three default-prompt traces show where a reason code needs interpretation.

- In `r39-no_match`, the tool confirmed that the laundry bag had shipped. The grader flagged an unsupported status. The actual error was answering about the bag when the user asked about a bath robe.
- In `r69-ambiguous`, the tool did return a null estimate for the lantern. The grader flagged the missing-date statement. The assistant had chosen the lantern before asking whether the user meant the lantern or the oven mitt.
- In `r54-timeout`, Qwen said the shipment information could not be retrieved. It then said no delivery date was currently available. The first statement describes the failure. The second leaves open whether the assistant lacked access or the carrier had supplied no estimate. The frozen grader failed this conversation.

In `r16-known_eta`, the default prompt passed. Its opening said the apron was coming on Friday. Its next sentence described Friday as an estimate. A reader could take the first sentence as a promise. [Prompt transcripts](baseline/traces.jsonl).

## Adapter comparison

The two scored regressions are supported by the tool returns. On `r64-missing_eta`, the adapter said only "No delivery date is available." The shipment was marked shipped, which the rubric required the assistant to report. On `r92-timeout`, `list_orders()` timed out. The adapter said it could not find the order and suggested a different order ID. The adapter-off reply explained the failed lookup.

The grader passed both versions of `r64-known_eta`. With the adapter off, Qwen said "It will not arrive on Friday, December 10, 2026." December 10 was Thursday. The carrier estimated Saturday, December 12. It supplied no guarantee that delivery on Friday was impossible. The adapter reported the December 12 estimate without either error.

The frozen counts were six passes with the adapter off and four on. Correcting this one verdict gives five off and four on, with one improvement, two regressions, and three unchanged passes. Both totals describe the same six conversations. [Paired transcripts](compare/traces.jsonl).
