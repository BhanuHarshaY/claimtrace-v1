# claimtrace at 10M patents

The scaled system keeps the Part 1 strategy: passages, filters before scoring, max over passages, RRF. Approximate vector search and a bounded candidate list trade some accuracy for lower query cost.

## Components

| Component | Choice | Holds |
|---|---|---|
| Object storage | S3 | Raw weekly files, never modified |
| Ingest workers | Containers on a queue | Parse, missing-data policy, passages, embeddings |
| Postgres | Primary and replica | `patents`, `passages`, `jobs`, `index_versions`, active-version pointer |
| BM25 engine | OpenSearch | Passage text, filter fields `cpc`, `pub_date`, `title_norm` |
| Vector index | Qdrant | Passage vectors, same filter fields as payload indexes |
| Search service | Stateless HTTP | Reads the active version once per query |

Postgres is the source of truth. The two engines are rebuildable copies. The passage ID is `doc_number:kind:ref`, so all writes are upserts and retries cannot create duplicates. I kept vectors in a separate engine because they are bound by RAM and the text index is not.

## Pipelines

**Initial load.** One job per weekly file. A worker parses it, writes Postgres, and cuts passages into batches of 10,000. GPU workers embed each batch into a new Qdrant collection, and a loader writes the same batch to a new OpenSearch index. The `index_versions` row records the encoder checkpoint, the OpenSearch index and the Qdrant collection. When all batches finish, a validation step compares counts across the three stores and runs the eval set. Activation is one update of the active-version pointer in Postgres.

**Weekly ingest.** A Thursday job copies the new USPTO file to S3 and runs the same steps against the active version.

**Query path.** Read the active-version pointer once, then use that version's encoder, OpenSearch index and Qdrant collection for the whole query. Send BM25 and vector queries in parallel, each with the filters, so each engine searches only eligible passages. Take the top 1,000 passages from each, reduce to patents by max, fuse with RRF, and fetch evidence from Postgres.

Pre-filtering keeps the intended semantics: RRF ranks patents among eligible candidates. A post-filter ranks against the whole corpus and can reorder results. In the benchmark, post-filter top-10 lists shared 9.25 to 9.75 patents with pre-filter lists (`results/vehicles_en/bench.json`).

Keyword filters need an inverted index. The benchmark keyword scan took 3.24 ms for 640 patents. Scaled linearly to 10M, that is an estimated 50.5 s per query (3.24 ms × 15,625). In OpenSearch it is a term lookup.

**Encoder change.** Build a new version beside the old one. Replay the weekly updates received during the rebuild, run the eval set, then move the pointer. Keep the old version 7 days. Before rolling back, replay the updates received since activation into the old version, then move the pointer back.

## Cost

Inputs from `results/vehicles_en/build.json`: 50.425 passages per patent (32,272 / 640) and 781.4 passages/s embedding on Apple MPS (32,272 / 41.3 s).

| Item | Arithmetic | Result | Label |
|---|---|---|---|
| Passages | 50.425 × 10M | 504.25M | Extrapolated from 640 patents |
| Vectors, float32 | 504.25M × 384 × 4 bytes | 774.5 GB | Single-copy estimate |
| Vectors, int8 | 504.25M × 384 × 1 byte | 193.6 GB | Single-copy estimate |
| HNSW links | 504.25M × 128 bytes (assumption: M=16) | 64.5 GB | Single-copy estimate |
| BM25 index, no stored text | 504.25M × 319.4 bytes (bm25s per passage) | 161.1 GB | Extrapolated from local bm25s |
| Embedding, measured rate | 504.25M / 781.4 per s | 179.3 hours | Measured laptop throughput |
| Embedding, GPU | 504.25M / 5,000 per s (assumption), $1 per GPU-hour (assumption) | 28.0 hours, $28 | Assumed GPU throughput |
| Vector RAM: int8 vectors plus HNSW links in RAM, float32 on disk | (193.6 + 64.5) = 258.1 GB × $5 per GB-month (assumption) | $1,290 per month | Single-copy estimate |
| Weekly ingest | 7,000 patents (assumption) × 50.425 / 781.4 per s | 7.5 minutes | Assumed weekly volume |

The estimates cover selected resources only; replicas, backups, Postgres, OpenSearch, S3 and workers are excluded.

## Errors and status

- A failed batch retries 3 times with backoff, then goes to a dead-letter queue with its error and input file.
- The `jobs` table has one row per batch: file, index version, status, attempts, and counts read, kept, dropped, flagged, embedded, indexed. A status page reads it.
- Nightly: compare counts across the three stores, and rerun the Part 3 eval set. It is a known-item benchmark, so it detects regression against the activation baseline, not prior-art relevance. Alert if Hit@10 falls below the value recorded at activation.

## Challenges

**Filtered ANN recall.** A narrow filter like B60D (20 of 640 patents) leaves few eligible HNSW nodes, and recall drops. First answer: below 50,000 eligible passages (assumption), scan them exactly, as Part 1 does. Weakness: the threshold needs tuning, and mid-selectivity filters can still lose recall.

**Re-embedding cost.** Each encoder change re-embeds 504.25M passages, and vector RAM doubles during the switch. First answer: test new encoders on a 1% sample index first. Weakness: a sample can miss regressions in rare CPC areas.

**Duplicate and defective records.** Here, 613 of 640 patents have headless claim items and 119 have no description (`results/vehicles_en/build.json`). Corrections and family members add near-duplicates. First answer: `doc_number` is the key, the latest publication wins, defects get flags, and text is never rebuilt. Weakness: family members have different numbers, so related results repeat until family IDs are added.

**Candidate truncation.** Long patents fill many of the top 1,000 passages, so the list can hold far fewer than 1,000 distinct patents. Measure patent-level recall against exact search when choosing the limit.

## Build order

1. Postgres schema and the loader for one weekly file.
2. The OpenSearch index with filter fields.
3. The Qdrant collection with payload filters.
4. The search service with the active-version pointer.
5. The encoder-change pipeline with eval gating.
