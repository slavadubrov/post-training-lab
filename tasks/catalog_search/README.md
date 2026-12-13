# Which words should the search tool get?

A user searches for `glass doors for bath`. The catalog matches a product only if every word occurs in its title or category. The shop has judgments about which products fit the request. Nobody has supplied the best query.

The model writes one string. The application sends it to a fixed local search engine and scores the products in the order they came back. This isolates a single decision an agent might make. The [order experiment](../order_support/GRPO.md) measures complete conversations.

**What I would try first.** Allow any of the original words to match if I can change the engine. With a fixed interface I would compare a simple retry with a learned query. GRPO improved the ranking over the same prompt in all ten fits at the chosen rate. It won five of ten pairs against supervised training from the best of four attempts. The [seven additional pairs](#seven-more-seeds-on-the-same-requests) tested how much the first comparison depended on one weak training run.

[Check the saved results or train a model](#reproduce).

## First three seeds on 160 unseen requests

Each model gets one greedy query. First counts lists that start with an Exact hit. Top ten counts lists containing at least one Exact hit. Empty means the search returned no products. Unjudged counts returned results with no label. The three seeds see the same requests. The two learned methods always start from the Part 1 SFT model.

| Query | Seed | nDCG@10 | First | Top ten | Empty | Unjudged / returned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, all words | — | 0.28781 | 62 | 64 | 82 | 13 / 418 |
| Prompt | — | 0.44336 | 46 | 60 | 38 | 114 / 981 |
| Best-of-four SFT | 42 | 0.53870 | 39 | 67 | 8 | 245 / 1435 |
| Best-of-four SFT | 7 | 0.54921 | 41 | 68 | 11 | 181 / 1376 |
| Best-of-four SFT | 123 | 0.31733 | 60 | 65 | 73 | 23 / 505 |
| GRPO | 42 | 0.55095 | 43 | 70 | 11 | 184 / 1381 |
| GRPO | 7 | 0.47751 | 42 | 68 | 25 | 142 / 1164 |
| GRPO | 123 | 0.49017 | 43 | 62 | 27 | 111 / 1143 |
| Original, any word | — | 0.66660 | 68 | 97 | 0 | 203 / 1600 |

The [protocol before fitting](https://github.com/slavadubrov/post-training-lab/blob/cf7573419ffda1de03b96c3618ab9790e7f7a2b2/tasks/catalog_search/README.md) and [validation choice before testing](https://github.com/slavadubrov/post-training-lab/blob/4799b8416fac252d3a777bfefc2a6ea19d16fe42/tasks/catalog_search/README.md) record the comparison. The [full report](../../results/catalog_search/qwen3.5-4b/scores.txt) compares each method to each control. GRPO averaged 0.50621 and imitation 0.46841. The mean paired difference was +0.03779, with a 95% query bootstrap interval of +0.01048 to +0.06654. The difference from the prompt was +0.06285 (+0.02086 to +0.10509). Differences use unrounded scores.

The intervals describe these fitted models. Paired by seed, GRPO minus imitation was +0.01225, −0.07171 and +0.17284. The supervised model kept all original terms on 142 of 160 requests with seed 123, compared with 27 and 32 with the other seeds. Excluding that seed would favor SFT by 0.02973. Keeping all seeds is the planned comparison. As an exploratory check, resampling both the three pairs of seeds and the 160 requests gives a much wider interval, −0.07044 to +0.16523. Three pairs say little about the distribution of training outcomes.

The behavior of seed 123 changed during [supervised training](../../results/catalog_search/qwen3.5-4b/imitate-1e-5-123/traces.jsonl). Split the 960 attempts into four consecutive blocks of 240. The model kept the same set of words as the request 32, 68, 118 and 196 times. [GRPO](../../results/catalog_search/qwen3.5-4b/grpo-1e-5-123/traces.jsonl) saw the same requests in the same order and kept the words 40, 65, 75 and 67 times. The request mix changes between blocks. This comparison cannot establish why that supervised run changed.

### What the ranking score misses

Look at [the first GRPO test file](../../results/catalog_search/qwen3.5-4b/test-grpo-1e-5-42/traces.jsonl). Row numbers start at one. These examples illustrate successes and failures after evaluation.

- Row 15. `outdoor privacy wall` found nothing. With `privacy wall` the first match was partial, the second unjudged and the next three exact.
- Row 30. `laundry basket with wheels` found six exact matches. With `laundry basket` the first exact match was sixth. nDCG fell from 0.7273 to 0.3856.
- Row 67. `pastel pink desk chair` found nothing. With `desk chair`, eight partial matches and two unjudged results scored 0.8522. WANDS has 207 partial and four irrelevant judgments for this request, and none marked exact. Dropping the color costs no points if all known matches are partial and the replacement list fills the same positions with partial matches.

There were 41 requests with no known exact match, one with no positive judgment at all. Across the 480 lists for each method, both found an exact product in the top ten 200 times. GRPO placed one first 128 times, against 140 for imitation. If only the first result is displayed, use its quality to make the decision. Missing judgments may penalize good products outside the original candidate pools. The metric does not measure customer satisfaction.

All six selected search adapters still passed all 60 earlier order conversations. This checks the same synthetic examples as Part 1. It does not show whether other skills changed.

### Only retry an empty search

Keeping the first list when it contains anything avoids 78 of 160 model calls. The rankings below are a replay of saved outputs. The model never reads a product list. Exact first hits and empty lists are ranges across seeds for learned methods. Count calls over all 160 requests.

| Retry rule | Extra searches | Model calls | nDCG@10 | First | Empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0 | 0 | 0.28781 | 62 | 82 |
| First word | 82 | 0 | 0.33070 | 62 | 13 |
| Last word | 82 | 0 | 0.40653 | 63 | 0 |
| First two words | 82 | 0 | 0.35006 | 65 | 41 |
| Last two words | 82 | 0 | 0.47087 | 67 | 25 |
| Drop words from the end | 178 | 0 | 0.37780 | 68 | 15 |
| Drop words from the front | 145 | 0 | 0.51884 | 69 | 1 |
| Allow any word | 82 | 0 | 0.56835 | 69 | 0 |
| Prompt | 82 | 82 | 0.45765 | 66 | 34 |
| Best-of-four SFT | 82 | 82 | 0.45120 | 63–67 | 8–73 |
| GRPO | 82 | 82 | 0.49124 | 68–69 | 11–26 |

With all terms required and only one retry, GRPO gained 0.03359 over the prompt and 0.04004 over imitation. I checked the four rules that keep one or two terms after seeing the original results. Keeping the last two words scored highest among those four on both validation and test. The gap between GRPO and that simple rule was +0.02036 (−0.01609 to +0.05878). This evidence alone would not justify paying for a model. Removing words from the front scored slightly higher than GRPO with 63 more searches. The paired interval for GRPO minus front removal spans zero (−0.06292 to +0.00768). If searches are cheap, test the simple rules first.

### What the training cost

Each selected run generated 960 attempts. In the first six selected training runs, one GRPO attempt reached the token limit and got zero without a search. Timings are seconds inside the training loop on an M5 Max with 64 GB, PyTorch 2.15.0 on MPS, bfloat16, SQLite 3.53.1. Sampling includes the local searches. Total time also includes gradients, optimization, logging and memory management. Training time can vary for the same amount of work on a shared Mac. I did not measure power or price external searches.

| Method | Seed | Updates | Equal positive rewards | Tokens | Sampling | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best-of-four SFT | 42 | 209 | 115 | 3490 | 175.5 | 280.3 |
| Best-of-four SFT | 7 | 210 | 115 | 3775 | 190.6 | 291.0 |
| Best-of-four SFT | 123 | 195 | 92 | 4142 | 276.3 | 429.2 |
| GRPO | 42 | 142 | 67 | 3913 | 189.5 | 332.6 |
| GRPO | 7 | 137 | 72 | 3886 | 191.7 | 339.8 |
| GRPO | 123 | 139 | 72 | 3941 | 235.6 | 450.9 |

The means are 374.4 seconds for GRPO and 333.5 for best-of-four SFT. Each method spent over 200 seconds per fit on average generating and scoring attempts. GRPO took 1.12 times as long overall. The largest MPS driver allocation observed at group boundaries in these six runs was 11.4 GiB. Sampling at those boundaries can miss a higher peak during an update. In the [order comparison](../order_support/GRPO.md) SFT had a demonstration per question without generating candidates. There GRPO cost 11 to 12 times as much. These are elapsed times on two tasks with different lengths and outputs. The twelve search fits used for selection generated 46,888 tokens in 11,520 attempts, taking 4,033 seconds in total.

## Seven more seeds on the same requests

[The plan for the repeat](https://github.com/slavadubrov/post-training-lab/blob/2208988b9a5254f9c8801c602ce7493b7c80b45d/tasks/catalog_search/README.md#does-the-lead-depend-on-one-training-seed) fixed the number of fits, both methods and the comparison before the new runs. I kept all seven pairs. These fits use the same test requests and new training seeds. They measure variation across training runs on one catalog.

| Seed | Best-of-four SFT | GRPO | GRPO minus SFT |
| ---: | ---: | ---: | ---: |
| 0 | 0.56257 | 0.54149 | −0.02109 |
| 1 | 0.50103 | 0.50891 | +0.00788 |
| 2 | 0.52002 | 0.51872 | −0.00131 |
| 3 | 0.40077 | 0.52103 | +0.12026 |
| 4 | 0.43486 | 0.49888 | +0.06401 |
| 5 | 0.55293 | 0.52598 | −0.02696 |
| 6 | 0.53730 | 0.52746 | −0.00984 |
| Mean | 0.50136 | 0.52035 | +0.01899 |

GRPO led on three seeds, SFT on four. Resampling requests with these models fixed gave a 95% interval of −0.00392 to +0.04166 for the difference in nDCG@10. Resampling both training seed pairs and requests gave **−0.02188 to +0.06812**. Neither interval establishes a lead over best-of-four SFT. The sample standard deviation over the seven scores was 0.01369 for GRPO and 0.06136 for SFT. Seven pairs give a limited picture of training variability.

The two lowest supervised scores came from a different behavior than the earlier weak run. With seeds 3 and 4, SFT wrote a single word for 126 and 105 of 160 requests. With seed 3, twelve requests became `chair`. For [request 80](../../results/catalog_search/qwen3.5-4b/test-imitate-1e-5-3/traces.jsonl#L80), `kids chair` had ten exact matches. The new list had four partial, six irrelevant and no exact matches. [GRPO with seed 3](../../results/catalog_search/qwen3.5-4b/test-grpo-1e-5-3/traces.jsonl#L80) kept both terms. The two supervised runs returned only one and two empty lists, but just 21 and 24 exact first hits.

Across the seven runs per method, GRPO placed an exact match first 289 times and SFT 247 times out of 1,120. That reverses the order on the first three seeds. In the top ten the counts were 466 and 425. For GRPO, 1,329 of 9,171 products had no judgment. For SFT, 1,994 of 9,745 had none. Missing labels make it hard to distinguish irrelevant results from relevant ones outside the judged set.

The retry comparison changed too. Keeping every nonempty first list and allowing one more search gave 0.50376 for GRPO and 0.50416 for SFT. The difference was −0.00040, with an interval of −0.02694 to +0.02673 after resampling training seeds and requests. Keeping the last two words on a retry scored 0.47087 without any model calls.

Each of the 14 new fits generated 960 attempts. Three attempts per method hit the token limit and got zero without a search. GRPO took 331.6 seconds per fit on average, SFT 275.6. They spent 181.9 and 175.0 seconds on sampling and scoring. Together the new runs generated 52,150 tokens and took 4,250 seconds. The earlier order regression check covers the first six selected adapters only.

Across all ten pairs, each method won five. GRPO beat the prompt alone on all ten runs. Best-of-four SFT did so on seven. Both used the same Part 1 model. Changing the search operator beat all 20 adapters. I would try that change first. If I could only use the all-words interface, I would check for a repeatable gain over a simple retry before adding a model.

## Protocol before training

- Use [Wayfair's WANDS](https://github.com/wayfair/WANDS/tree/3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5) under its [MIT license](WANDS-LICENSE). Read the 42,994 product titles and classes and all 233,448 judgments. Collapse repeated identical labels and exclude 14 query–product pairs with conflicting judgments. This leaves 231,859 distinct pairs. Check file hashes.
- Shuffle the 480 distinct shopper queries once with Python's random seed 58. Use 24 for development, 240 for training, 56 for validation and 160 for testing. No two queries have the same set of normalized terms. Products and categories can recur. Keep the same index throughout. The model sees only the prompt and the request. It cannot see the category, labels, product IDs or query ID.
- Use SQLite FTS5 with Porter stemming and BM25 on the full catalog. Treat terms as literals, ignore duplicates and order equal scores by product ID. Measure the original query with all words required and, separately, with any word allowed. The latter is a change to the search engine. All learned policies use the all-words interface. Compare them to the same prompt without training.
- Optimize mean normalized discounted cumulative gain at rank 10 (nDCG@10). Give an Exact result 3, Partial 1 and Irrelevant 0. Divide each gain by log₂(rank + 1), counting from rank 1. Divide the sum by the best possible sum for this request using the known judgments. Give zero when no positive judgment exists. Missing results earn zero. Unjudged hits occupy their actual ranks and earn no credit. Preserve them as null to measure label coverage. A failed generation or tool call earns zero. The secondary pass flag means the first product was judged Exact.
- On development, requiring one or two keywords scored 0.4694 against 0.3881 without that hint. Use the shorter instruction for both fits and the greedy model control. Sample four rewrites per development question to check for variation before fitting. Seventeen of 24 groups had more than one score. See [four searches for a fire table](../../results/catalog_search/qwen3.5-4b/probe/traces.jsonl#L29-L32).
- Start each adapter from the same merged [Part 1 checkpoint](../order_support/run_grpo.sh) with thinking off. Use one pass, rank 8 on all linear layers, four fresh attempts per query, temperature 1, no sampling filters, up to 24 new tokens including the stop token. Use the same query order per seed. The two policies can sample different strings as soon as the first update changes their weights.
- Compare GRPO to online best-of-four supervised fine-tuning. Each gets four query attempts per request. GRPO uses all relative advantages and skips ties. The supervised control maximizes the mean per-token log probability of the best positive attempt. Average over tied winners. Skip groups with no positive reward. A tie among four positive attempts still gives the supervised model an update. This differs from the demonstrations written from known answers in the order experiment.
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

[The diagnostic](https://github.com/slavadubrov/post-training-lab/blob/cc88d149671b2768c639264570c818f9ea691d82/tasks/catalog_search/README.md) used 419 supervised updates instead of 614. It took 753 seconds across the three fits. Values are validation nDCG@10.

| Treatment | Seed 42 | Seed 7 | Seed 123 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Imitate positive winners | 0.4920 | 0.5064 | 0.3877 | 0.4620 |
| Also skip tied groups | 0.4948 | 0.4695 | 0.4982 | 0.4875 |
| GRPO | 0.5078 | 0.5242 | 0.4585 | 0.4968 |

With seed 123, the number of validation queries that kept the original terms fell from 49 to 26. The score for seed 7 fell. The mean advantage of GRPO over the supervised control on validation shrank from 0.0348 to 0.0093. The models saw the same sampled token IDs through the first positive tie for each seed. Their first different samples appeared at groups 7, 13 and 18, respectively. Filtering the training examples changed the later examples too. There is no test score for this diagnostic.

## Does the lead depend on one training seed?

With seeds 42, 7 and 123, GRPO led by 0.03779 on average. If I had run only the first two, best-of-four SFT would have led by 0.02973. Neither number establishes whether GRPO will win on another training run. I decided to repeat the comparison after seeing the test scores.

Use seven additional paired seeds, 0 through 6. Keep the model, starting weights, splits, prompt, optimizer, 1e-5 rate for each method, one pass, four attempts, generation limit and scorer unchanged. Run the original best-of-four control with positive ties included. Do not use the ties diagnostic to change the training. Give each new adapter one greedy attempt per test request. Stop after these seven pairs regardless of the result. No more rate selection, sampling changes or attempts on the original adapters.

The primary comparison for the repeat is mean nDCG@10 on the **seven new pairs** when rewriting every request. Show all the seed differences, the number favoring each method and the cost. Resample whole pairs of seeds and whole requests independently with replacement. Keep the same request draw for every drawn seed and both methods. Report the middle 95% of 10,000 resampled differences, using seed 58. These are new fits on the same data. The interval cannot measure a change of catalog or compensate for the small number of training seeds.

Replay the retry rule separately. After seeing the initial test I also added four simple comparisons with the same one-retry budget. Keep just the first or last one or two terms when the original list is empty. Report all four as exploratory checks. Each gets one more search per miss, even if it repeats the original words.

## Reproduce

To check the [saved scores](../../results/catalog_search/qwen3.5-4b/scores.txt) without the model, run the data command below. Then run `uv run --locked python -m tasks.catalog_search.report results/catalog_search/qwen3.5-4b --test`. It reruns each saved evaluation query on the catalog, checks the product IDs and labels, and recomputes the scores and paired differences.

From the repository root, use `uv sync --locked` and prepare the merged checkpoint with `sh tasks/order_support/run_grpo.sh prepare` if it is absent. The data command downloads three public files into `run/wands` (about 96 MB). After setup, the other commands can run offline. The search scorer uses the SQLite library that comes with Python and needs FTS5 with the Porter tokenizer. Set `OUT` to an unused directory to repeat a run. Keep the same value between stages.

```sh
sh tasks/catalog_search/run.sh data
sh tasks/catalog_search/run.sh probe
sh tasks/catalog_search/run.sh validate
uv run --locked python -m tasks.catalog_search.report run/search
sh tasks/catalog_search/run.sh test 1e-5 1e-5
uv run --locked python -m tasks.catalog_search.report run/search --test
sh tasks/catalog_search/run.sh retention 1e-5 1e-5
sh tasks/catalog_search/run.sh ties
sh tasks/catalog_search/run.sh repeat
uv run --locked python -m tasks.catalog_search.report run/search --test
```

Across all 29 search fits, including both rates and the validation diagnostic, the model generated 110,536 tokens in 27,840 attempts. Ten generations reached the limit of 24 tokens. The training loops took 9,036 seconds in total. The [recorded runs](../../results/catalog_search/qwen3.5-4b) contain another 4,400 search attempts from development, validation and testing, plus the 360 earlier order conversations. The timing excludes these checks. All test rewrites finished within the token limit. Raw catalog files and weights stay local.

The dataset comes from Chen et al., *WANDS: Dataset for Product Search Relevance Assessment*. The idea of using ranked results to train a keyword generator also appears in [QueStER](https://aclanthology.org/2026.findings-eacl.312/). The data, engine, reward and training budgets here differ from theirs.
