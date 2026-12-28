# Evaluation protocol

## Information boundary

Preparation operates on the original MQuAKE-Remastered files. It enumerates the edited triples, keeps first-occurrence order, and constructs the visibility mask prescribed by the benchmark. The offline mask builder consults the edited reference path to identify conflicting updates belonging to other cases. This is a benchmark-specific assumption and should be reported.

The engine receives two arrays. A fact contains a subject, relation and object ID and their renderable fields. A case contains only its ID, the three questions and a list of hidden fact indices. The full reference path, answer aliases and edit count are not supplied as inference fields. The retrieval and graph views both apply the mask. Scoring opens the reference files separately.

| Split | Cases | Wordings | Unique edits | Cases with masked entries | Masked entries | Edit groups |
|---|---:|---:|---:|---:|---:|---:|
| CF-RM | 3,000 | 9,000 | 2,791 | 1,003 | 1,406 | 892 |
| T-RM | 1,864 | 5,592 | 96 | 1 | 1 | 96 |

## Inference

The reader starts with an entity and a plan. Each step resolves the subquestion using earlier results. The selector can bind a fact's object for the next step, answer at the last planned step or defer to the reader. DEFER leaves the reader free to use available facts. It does not certify that the reader ignored them.

The postprocessor uses the masked graph and recorded trace to propose changes. A graph decision that takes ownership of the answer can prevent a competing local repair. A change of intermediate entity can invalidate downstream reads. The system can issue new queries for the affected suffix within the per-wording budget. The original reader limits are 20 sequences, 32,768 input tokens and 1,024 output tokens. Extra scoring passes and search steps are accounted for separately in the efficiency results.

## Controlled removals

Run a configuration with the mode column, for example:

~~~bash
python -m rehop run --split trm --reader qwen --mode no_graph --seed 17
python -m rehop run --split trm --reader qwen --mode no_both
~~~

| Mode | Entity anchoring | Selector | Graph resolution | Suffix repair | Runs per split |
|---|:---:|:---:|:---:|:---:|---:|
| full | yes | yes | yes | yes | 3 |
| no_anchor | — | yes | yes | yes | 3 |
| no_selector | yes | — | yes | yes | 1 |
| no_graph | yes | yes | — | yes | 3 |
| no_suffix | yes | yes | yes | — | 3 |
| no_repair | yes | yes | — | — | 3 |
| no_both | yes | — | — | — | 1 |

* **no_anchor** removes the strict anchoring path, its intermediate subject check and terminal subject review. It retains the ordinary terminal retry and the reader's own entity handling.
* **no_selector** suppresses selector inference. The compatible trace records DEFER. Reader execution and repair remain enabled.
* **no_graph** disables direct graph resolution. It recomputes candidate repairs for all wordings, including those previously protected by a graph answer. Other operations can still consult visible facts.
* **no_suffix** retains graph ownership and the endpoint safeguards. It disables local repair, conflict trials, terminal subject search and suffix recomputation together.
* **no_repair** retains the front and endpoint safeguards only. **no_both** additionally removes the selector. Subject review and the ordinary terminal retry are mutually exclusive on these paths.

The archived ablations use Qwen2.5-7B. The new launcher creates a fresh front for each run. Some archived runs reused an identical frozen front or cached prefix. The release runner does not depend on private caches.

## Scoring

The result file is a JSON array in original case order, using zero-based wording indices. Each record has fields `c`, `i` and `final`. When present, question strings must agree with the data. Missing, repeated and misordered records are rejected. Failures and empty strings count as incorrect. Matching uses the edited answer and aliases after Unicode case folding, whitespace normalization and removal of trailing periods.

* SCA is the percentage of cases with all three wordings correct.
* LCA is the percentage with at least one wording correct.
* QAcc is the percentage of individual wordings correct.

Paired changes are computed on the same cases. A rescue changes failure to success, and a harm changes success to failure for the specified metric. The bootstrap uses 4,000 draws with seed 42 and resamples connected components of cases sharing a subject–relation edit key. Resampling preserves all wordings and method pairs. With multiple runs, within-case differences are averaged over seeds before resampling. Reported rescue and harm counts are then averages across seeds. Across-seed sample standard deviations and the 95% intervals over edit groups describe different sources of variation.

## Efficiency

The file [profile.csv](../results/efficiency/profile.csv) contains 14 measured profiles for seven methods on two datasets. Run the samples command to verify the matched selection. Each split uses 30 cases sampled without replacement with seed 42, all 90 wordings in original order, the original pool and its masks.

~~~bash
python -m rehop samples
python -m rehop benchmark --split cf --gpu 0
python -m rehop benchmark --split trm --gpu 0
~~~

The benchmark launcher re-runs **ReHop only** with the original seed 42 adapter. The other six rows per split are archived measurements. The original environment used two 24 GiB RTX 3090s, one method at a time per GPU, with separate CPU affinity. GPU identity is retained in the CSV. Small timing differences can reflect machine load.

Online time excludes initial model loading, index setup and warm-up. Warm-up generates four tokens and timing uses CUDA synchronization. Per-wording time divides the full online time by 90, including failures and early exits. Logical generation requests are counted before merging or cache hits. Reader and selector requests are also reported separately. Output tokens include selector generations. Scoring inputs, search steps and classifier calls are separate columns. Peak GPU memory is the maximum reserved by PyTorch, with allocated memory recorded separately.
