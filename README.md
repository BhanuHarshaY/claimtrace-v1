# claimtrace

Passage-level patent search with filters, and a fine-tuning and evaluation pipeline for its dense encoder.

Walkthrough video: [Video Explanation link - click to watch](https://drive.google.com/file/d/1vxgtkXdz-1sfyf8vrxQ_gBxmbOrltc96/view?usp=sharing)

## Problem

An examiner has one claim or a short description. They need earlier publications in the same technology area that disclose it, and the exact passage to cite. For Part 3 I chose evaluation and training, because without a measured baseline there is no way to know if an encoder change helps.

## Results

Proxy task: the query is the first claim item of a held-out patent and the target is that patent. It measures claim-to-own-patent matching, not prior-art relevance (`results/vehicles_en/metrics.md`).

| system | Hit@1 | Hit@10 | Hit@30 | MRR@10 |
|---|---|---|---|---|
| bm25 | 0.918 | 1.000 | 1.000 | 0.953 |
| dense-base | 0.726 | 0.941 | 0.963 | 0.800 |
| hybrid-base | 0.867 | 0.978 | 1.000 | 0.905 |
| dense-ft | 0.904 | 0.985 | 0.993 | 0.940 |
| hybrid-ft | 0.918 | 0.993 | 1.000 | 0.952 |

| system | baseline | n | ΔMRR@10 | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| dense-ft | dense-base | 135 | +0.139 | [+0.087, +0.190] | 32 / 3 / 100 |
| hybrid-ft | hybrid-base | 135 | +0.046 | [+0.015, +0.083] | 12 / 3 / 120 |

Same-CPC slice (134 queries): every metric is within 0.013 of the overall value. BM25-miss slice: empty after the parser fix (n=0).

**Fine-tuning raised dense MRR@10 from 0.800 to 0.940.** Paired bootstrap 95% CIs exclude zero on the held-out proxy; they do not cover training-seed variability. Hybrid-ft improved over hybrid-base and matches BM25 on MRR@10 (0.952 vs 0.953, not tested); BM25 has a higher Hit@10 (1.000 vs 0.993). BM25 is at the ceiling of this proxy, so the result shows that the training pipeline works, not that prior-art search improved.

## Quick start

Prerequisites: Python 3.12, about 2 GB of free disk, network access on the first run (to download MiniLM from Hugging Face). No GPU or API key needed.

**Setup**

```bash
git clone https://github.com/BhanuHarshaY/claimtrace-v1.git && cd claimtrace-v1
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Unzip the provided data so the 64 patents_ipa*.json files are in data/patent_data_small/
```

**Part 1: build the index and search** (build takes about 1 minute)

```bash
python -m claimtrace build
python -m claimtrace search "reduce tire cavity noise with a sound absorbing member inside the tire"
python -m claimtrace search "spoke that connects the hub to the rim" --cpc B60B --kw wheel
python -m claimtrace search --patent 20250121634   # prior art for a patent in the corpus
python -m claimtrace search --help                 # all filters and options
python -m claimtrace bench                         # writes results/vehicles_en/bench.json
```

**Part 2: proof of concept**

```bash
python poc/index_swap.py demo
```

**Part 3: train and evaluate** (about 1.5 minutes on the first run)

```bash
python -m claimtrace eval      # trains if needed; writes results/vehicles_en/eval.json, metrics.md, runs/
python -m claimtrace errors    # writes results/vehicles_en/error_cases.md
```

Re-running overwrites `results/vehicles_en/`. Use `git diff results/vehicles_en/` to compare with the committed results. Timings and the fine-tuned numbers may differ slightly on other hardware.

**Tests**

```bash
python -m pytest -q
```

## Part 1: Search engine

Input is a text query, or `--patent DOC`, which uses that patent's first claim item. Output is the top k patents, each with one evidence passage and its reference (`claim 3`, `para 12`).

A passage is a title plus abstract, one claim item, or one description paragraph. A patent scores the maximum over its passages, so the evidence is the passage an examiner would cite. The default rank is RRF (k=60) of the BM25 and dense patent rankings, because their scores have different scales and RRF needs no calibration.

Naming: the task's "hybrid searching" is what I call filters; "hybrid" here means BM25 and dense fusion. Filters (CPC prefix, title or abstract keywords, exact title, published before) build a patent mask before any scoring.

Data decisions:

- I keep a patent with a document number and any text: all 640. 613 have claim items that lost their opening words in extraction and 119 have no description (`results/vehicles_en/build.json`). I flag these and never rebuild text. The encoder reads 256 tokens of a passage; BM25 reads all of it.
- The file-name date is the publication week. `--patent` defaults to a cutoff at the query's publication date, an upper bound: the real cutoff is the priority date, which the data lacks. This is a search heuristic from the available metadata, not a legal prior-art determination.
- The single CPC code has no group separator (`B60C1112FI`), so prefixes longer than 4 characters are ambiguous. Titles repeat: TIRE matches 47 patents.

```mermaid
flowchart LR
  F[64 weekly files] --> L[load: missing-data policy, publication date]
  L --> P[passages: title+abstract, claim items, paragraphs]
  P --> B[BM25]
  P --> E[MiniLM embeddings]
  Q[query text or first claim item] --> M[filter mask: CPC, keywords, title, published before]
  M --> B
  M --> E
  B --> R[max per patent, RRF]
  E --> R
  R --> O[patents + evidence passage]
  L --> S[split groups: title + abstract prefix]
  S --> T[train pairs: first claim item to title+abstract]
  T --> FT[fine-tuned encoder]
  FT --> E
  S --> V[eval: first claim item of test patents]
```

Timing (hybrid, k=10, median over 8 queries of 5-run medians, encoding excluded, `results/vehicles_en/bench.json`). Post-filter ranks everything, then drops patents that fail the filters.

| filter | candidate patents | pre-filter ms | mask ms | post-filter ms | post / pre | top-10 overlap |
|---|---|---|---|---|---|---|
| none | 640 | 6.47 | 0.07 | 6.61 | 1.02 | 10.00 |
| cpc B60D | 20 | 0.36 | 0.14 | 7.39 | 20.76 | 9.62 |
| cpc B60C | 318 | 3.65 | 0.18 | 6.43 | 1.76 | 9.38 |
| keyword rim | 94 | 4.14 | 3.23 | 6.81 | 1.64 | 9.62 |
| title TIRE | 47 | 0.73 | 0.25 | 6.41 | 8.78 | 9.25 |
| cpc B60B + keyword spoke | 29 | 1.88 | 1.65 | 7.01 | 3.73 | 9.50 |
| before 2024-10-01 | 330 | 2.88 | 0.07 | 6.17 | 2.14 | 9.75 |

Pre-filtering is faster with every filter because dense scoring covers only allowed passages, but the gain is a few milliseconds, close to encoding one query (4.87 ms). It also matters for correctness. I rank among eligible patents only. A post-filter ranks against excluded patents too, which changes the RRF order, and a truncated post-filtered list can miss eligible patents. The top-10 overlap below 10 shows the order change. bm25s scores every passage before the mask, at about 0.02 ms. The keyword mask is slowest because it scans every title and abstract with a regular expression; at scale it needs an inverted index.

## Part 2: Implementation at scale

[docs/design.md](docs/design.md) describes a 10M-patent design with Postgres, OpenSearch for BM25 and Qdrant for vectors, filters pushed into both engines, versioned indexes, and a cost estimate derived from `results/vehicles_en/build.json`. The costs are partial: they use measured laptop throughput and assumed GPU and RAM prices, and exclude replicas and other services. The proof of concept in [poc/](poc/README.md) shows an atomic index switch, a refusal of a mismatched query encoder, and a rollback: `python poc/index_swap.py demo`.

## Part 3: Evaluation and training

**Problem.** With no labeled prior-art pairs, I needed a measurable task to compare encoders.

**Hypothesis.** Fine-tuning MiniLM on (first claim item, title and abstract) pairs raises dense MRR@10 on held-out patents.

**Data.** Each query's label is its own patent. I grouped patents by title plus the first 100 characters of the abstract, because a title alone groups 47 unrelated TIRE patents. The 618 groups (17 with more than one patent) split 80/20 with seed 13: 505 train, 135 test (`results/vehicles_en/split.json`). Queries are each test patent's first claim item; 128 are headless. The corpus is abstract and description passages of all 640 patents, without claims, so a query cannot match its own text.

**Method.** MultipleNegativesRankingLoss with a no-duplicates batch sampler; batch 16, learning rate 2e-5, 3 epochs, 10% warmup, max sequence length 256, seed 13. All settings were fixed in `config.py` before any test-set run. Training took 96 steps and 36.5 s on Apple MPS (`results/vehicles_en/train_log.json`).

**Metrics.** Hit@1, Hit@10, Hit@30 and MRR@10, with a paired bootstrap (1,000 resamples) for the CI. Slices: same-CPC (subclasses with at least 100 patents) and BM25-miss.

**Results.** See [Results](#results). `results/vehicles_en/runs/*.jsonl` holds the per-query ranks behind every number.

**Analysis.** The proxy is at its ceiling. The highest share of a query's BM25 tokens found in one passage of its own patent has median 0.778 and 10th percentile 0.437, and 45 of 135 queries reach 0.9 (`results/vehicles_en/eval.json`). Claims restate the abstract, so BM25 reaches Hit@10 1.000. Training loss went from 0.2166 to 0.0011: in-batch pairs were easy to separate before training. Same-CPC matches overall because the subclass restriction removes only weak competitors. 26 queries (19.3%) exceed 256 tokens.

Error analysis found two cancelled-claim markers the parser missed (one test query, one training pair). I fixed the parser and re-ran all systems. Pre-fix results are in the commit history.

Error cases (`results/vehicles_en/error_cases.md`):

1. 20240286439, hybrid-ft rank 19 (BM25 3, dense-ft 48). The headless query is a "wherein" clause that lists rubbers and parts by weight, and the top 3 are other tire patents whose description paragraphs list the same rubbers. Likely cause: a headless generic materials list that dense ranks low.
2. 20250100329, hybrid-ft rank 7 (BM25 6, dense-ft 20). The headless query lists steps that join two elastomer components by friction, and the top 3 are tire patents with generic elastomer paragraphs; the first 200 characters of the target abstract do not mention these steps. Likely cause: headless generic process steps.
3. 20240181809, hybrid-ft rank 3, the same in all five systems. Ranks 1 and 2 are 20240181807 and 20240181808, which have the same title and abstract opening as the target, and the query repeats that abstract. Likely cause: sibling filings with the same title and abstract.
4. 20240217271, dense-ft rank 2 (dense-base 1, hybrid-ft 1). Dense-ft ranks 20250050683 (NON-PNEUMATIC TIRE) first; the target's evidence is para 15, and the sibling 20250100329, with the same title and the same para 15 opening, is at rank 3. Likely cause: a one-rank drop, with a sibling filing close behind.
5. 20240270016, dense-ft rank 2 (dense-base 1, BM25 2). The query is an intact claim about mating surfaces of a spoke section and a barrel section, and rank 1 (20240066917) has a description paragraph about the same mating surfaces. Likely cause: a one-rank drop to a patent that describes the same parts.

Pattern: in all five cases, the patents ranked above the target have passages that use the query's specific terms (rubber and elastomer lists in 1 and 2, sibling filings in 3 and 4, spoke and barrel mating surfaces in 5).

MPS training is not deterministic, so a retrain can shift fine-tuned numbers slightly; the split and baselines are deterministic.

**Conclusion.** The pipeline works end to end, and fine-tuning gives a measured gain on claim-to-own-patent matching, not evidence of better prior-art search.

**Prior-art eval (Phase 1, in progress).** [docs/eval_protocol.md](docs/eval_protocol.md) predeclares an eval on examiner citations from [prior-art-bench-v1](https://huggingface.co/datasets/patentmechanics/prior-art-bench-v1) (Patent Mechanics, CC BY 4.0). It also uses the ultra-balanced test split of [PatentMatch](https://hpi.de/naumann/s/patentmatch) (Risch, Alder, Hewel and Krestel, CC BY 4.0).

## Limitations and next steps

- Labels come from self-retrieval, not prior art.
- There is no validation set. The 3 epochs were fixed in advance, not tuned.
- The fine-tuned results come from a single MPS training run.
- The effect of fine-tuning on plain-text queries is untested.

Next steps:

1. Re-extract claims from the source XML, so that queries and claim passages are complete.
2. Build an eval from examiner citations in office actions, so that the targets are real prior art.
3. MRR by word-overlap quartile, to test whether fine-tuning helps when queries share fewer words with their patent.

## Time spent

I spent 1hour on part 1&2 and then I spent the reamining 1hour5min on part 3 & recording!

Built with Claude Code. The design decisions and analysis are mine.
