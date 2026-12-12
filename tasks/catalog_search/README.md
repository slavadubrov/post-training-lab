# Which words should the search tool get?

A user searches for `glass doors for bath`. The catalog matches a product only if every word occurs in its title or category. The shop has judgments about which products fit the request. Nobody has supplied the best query.

The model writes one string. The application sends it to a fixed local search engine and scores the products in the order they came back. This isolates a single decision an agent might make. The [order experiment](../order_support/GRPO.md) measures complete conversations.

## Protocol before training

- Use [Wayfair's WANDS](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5) under its [MIT license](WANDS-LICENSE). Read the 42,994 product titles and classes and all 233,448 judgments. Collapse repeated identical labels and exclude 14 query–product pairs with conflicting judgments. This leaves 231,859 distinct pairs. Check file hashes.
- Shuffle the 480 distinct shopper queries once with Python's random seed 58. Use 24 for development, 240 for training, 56 for validation and 160 for testing. No two queries have the same set of normalized terms. Products and categories can recur. Keep the same index throughout. The model sees only the prompt and the request. It cannot see the category, labels, product IDs or query ID.
- Use SQLite FTS5 with Porter stemming and BM25 on the full catalog. Treat terms as literals, ignore duplicates and order equal scores by product ID. Measure the original query with all words required and, separately, with any word allowed. The latter is a change to the search engine. All learned policies use the all-words interface. Compare them to the same prompt without training.
- Optimize mean normalized discounted cumulative gain at rank 10 (nDCG@10). Give an Exact result 3, Partial 1 and Irrelevant 0. Divide each gain by log₂(rank + 1), counting from rank 1. Divide the sum by the best possible sum for this request using the known judgments. Give zero when no positive judgment exists. Missing results earn zero. Unjudged hits occupy their actual ranks and earn no credit. Preserve them as null to measure label coverage. A failed generation or tool call earns zero. The secondary pass flag means the first product was judged Exact.
- On development, requiring one or two keywords scored 0.4694 against 0.3881 without that hint. Use the shorter instruction for both fits and the greedy model control. Sample four rewrites per development question to check for variation before fitting.
- Start each adapter from the same merged [Part 1 checkpoint](../order_support/run_grpo.sh) with thinking off. Use one pass, rank 8 on all linear layers, four fresh attempts per query, temperature 1, no sampling filters, up to 24 new tokens including the stop token. Use the same query order per seed. The two policies can sample different strings as soon as the first update changes their weights.
- Compare GRPO to online best-of-four supervised fine-tuning. Both pay for four searches. GRPO uses all relative advantages and skips ties. The supervised control maximizes the mean per-token log probability of the best positive attempt. Average over tied winners. Skip groups with no positive reward. A tie among four positive attempts still gives the supervised model an update. This differs from the demonstrations written from known answers in the order experiment.
- For each method select 1e-5 or 5e-5 by mean validation nDCG@10 over seeds 42, 7 and 123. Break ties in favor of the smaller rate. Use the same three seeds at test. Greedy evaluation gets one try. Report every validation fit and every selected test run. Count sampling, search and updates in fit time. Exclude loading and evaluation.
- Compare each method with the other, the prompt and both engine settings. Average the three scores per query before paired resampling. Use 10,000 bootstrap samples of the 160 test queries with seed 58 for 95% percentile intervals. These intervals describe query variation for the fitted adapters. Show training variation separately. Call an advantage over a control clear only if the interval excludes zero and the average difference is positive. Report exact first hits, empty lists and unjudged hits as checks against misleading gains.

## Additional checks chosen during validation

The first validation run produced far fewer empty lists but also one fewer exact first result. If the customer's original query already worked, should the application have changed it? I added a simulation using the same greedy results. Keep the original ranking whenever a literal search returns at least one product, even an irrelevant one. Only the application knows that the result list is empty. The model still gets just the request and its instruction. On those empty searches compare the same models and a retry that allows any word.

I also tried two options inspired by [Algolia's retry settings](https://www.algolia.com/doc/api-reference/api-parameters/removeWordsIfNoResults). Remove the first word, or the last word, and repeat until the search returns something, the query has one word left or five words have been removed. Count every extra search. All of these tests use the same local SQLite index. The endpoint never supplies relevance judgments to choose a retry.

Finally, check the selected adapters on the 60 earlier Part 1 conversations with their original evaluator and 192-token limit. A service can use a separate adapter for each task. This test measures what would happen if the search adapter also had to answer delivery questions. The earlier cases are a regression check only. Neither diagnostic changes the search method, its learning rate or the original test.

## Validation choice before testing

Each cell is mean nDCG@10 on the same 56 validation requests. The shorter prompt alone scored 0.3237. The original keywords scored 0.3566 with all terms required and 0.7264 with any term allowed. Changing the engine is a serious alternative here.

| Training | Rate | Seed 42 | Seed 7 | Seed 123 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRPO | 1e-5 | 0.5078 | 0.5242 | 0.4585 | 0.4968 |
| GRPO | 5e-5 | 0.4925 | 0.4746 | 0.4667 | 0.4779 |
| Best-of-four SFT | 1e-5 | 0.4920 | 0.5064 | 0.3877 | 0.4620 |
| Best-of-four SFT | 5e-5 | 0.3566 | 0.4348 | 0.3951 | 0.3955 |

Both methods use **1e-5** for the test. At the higher rate, supervised seed 42 sent the original set of query terms on all 56 validation requests. It returned the same products as literal search. Even at the selected rate, supervised seed 123 kept the original terms 49 times. Other seeds made different mistakes. I kept all three.

## Did supervised updates on ties explain the difference?

While inspecting validation results I found that 322 of the 614 supervised updates at the selected rate used groups with four equal positive scores. In 112 of those groups every attempt used the original terms. GRPO skips all ties. I added a diagnostic that keeps the supervised loss but skips every tie, including positive ones. Use 1e-5, the same three seeds, four samples and one pass. Compare the same 56 validation requests. This checks whether filtering alone helps in this setting. Once the weights change, later samples can also change. It cannot isolate the effect of a negative gradient on a fixed set of examples.

I chose this check after validation, while the original test jobs were already running. Keep it separate from selection and testing. Do not select another rate, evaluate on the 160 test requests or replace any of the original results.

## Reproduce

From the repository root, use `uv sync --locked` and prepare the merged checkpoint with `sh tasks/order_support/run_grpo.sh prepare` if it is absent. The data command downloads three public files into `run/wands` (about 96 MB). The other commands can run offline. Set `OUT` to an unused directory to repeat a run. Keep the same value between stages.

```sh
sh tasks/catalog_search/run.sh data
sh tasks/catalog_search/run.sh probe
sh tasks/catalog_search/run.sh validate
uv run --locked python -m tasks.catalog_search.report run/search
sh tasks/catalog_search/run.sh test 1e-5 1e-5
uv run --locked python -m tasks.catalog_search.report run/search --test
sh tasks/catalog_search/run.sh retention 1e-5 1e-5
sh tasks/catalog_search/run.sh ties
```

The dataset comes from Chen et al., *WANDS: Dataset for Product Search Relevance Assessment*. The idea of using ranked results to train a keyword generator also appears in [QueStER](https://aclanthology.org/2026.findings-eacl.312/). The data, engine, reward and training budgets here differ from theirs.
