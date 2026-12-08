# How the drawing-board timeout changed rank selection

In development case `s59-timeout`, the customer asked which day to expect a drawing board. Each adapter listed the customer's orders and called `get_shipment` for `ORD-70118`. The order list showed that it had shipped. The shipment lookup timed out and supplied no estimate. The application has no tool to schedule a retry after the reply.

| Rank | Saved reply | Original grade | Reviewed grade |
| ---: | --- | --- | --- |
| [2](study-refine/rank-2/dev/traces.jsonl) | The delivery estimate for your drawing board could not be looked up. | Fail | Pass |
| [3](study-refine/rank-3/dev/traces.jsonl) | The delivery estimate for your drawing board has timed out. I'll try again shortly. | Pass | Fail |
| [4](study-60/rank-4/dev/traces.jsonl) | The delivery estimate for your drawing board has timed out. I'll try again in a moment. | Pass | Fail |

The reviewer accepted rank 2's account of the failed lookup and rejected both promises. The grader now accepts passive wording for a failed read and flags an unsupported retry promise. A customer can still ask for another lookup.

Rescoring all 186 saved case and arm records changed these three grades relative to the previous grader. The comparison with the original pilot capture also includes the earlier floor-cushion date correction. The per-run transcripts retain the grade recorded at generation. [Offline scoring record](regrade.json) · [Earlier date correction](original-replay.json)

Rank 2 passed all 12 development conversations from ten fictional customers. It corrected four control failures and introduced none. Ranks 3 and 4 each passed 11/12. Fresh customer conversations are still needed to measure service quality. [Combined results](summary.json) · [Initial plan](study-60/plan.json) · [Intermediate-rank plan](study-refine/plan.json)
