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

## Reproduce

From the repository root, use `uv sync --locked` and prepare the merged checkpoint with `sh tasks/order_support/run_grpo.sh prepare` if it is absent. The data command downloads three public files into `run/wands` (about 96 MB). The other commands can run offline. Set `OUT` to an unused directory to repeat a run. Keep the same value between stages.

```sh
sh tasks/catalog_search/run.sh data
sh tasks/catalog_search/run.sh probe
sh tasks/catalog_search/run.sh validate
```

The dataset comes from Chen et al., *WANDS: Dataset for Product Search Relevance Assessment*. The idea of using ranked results to train a keyword generator also appears in [QueStER](https://aclanthology.org/2026.findings-eacl.312/). The data, engine, reward and training budgets here differ from theirs.
