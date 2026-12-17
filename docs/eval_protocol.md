# Evaluation protocol

The self-retrieval eval (`python -m claimtrace eval`) measures whether a claim finds its own patent. It stays as a regression check. This protocol adds tests of two things: whether a system finds the prior art an examiner cited for a claim, and how far those citations agree with a careful reader.

This file is the predeclaration. I committed it before any T1b, T2, T2b or T3 result existed; T1a is the exception explained in its section. Every later change is listed under Amendments.

## Protocol at a glance

| Tier | Measures | Does not measure |
|---|---|---|
| T0 | whether a change broke self-retrieval | prior-art relevance |
| T1a, T1b | how results fall as word overlap with the target falls, or when the highest-overlap passages are removed | which system finds prior art better |
| T2 | the share of examiner-cited US references for claim 1 found in the top 30, on B60 office-action queries | recall in the full US corpus, foreign or non-patent references, legal anticipation |
| T2b | whether a novelty-destroying (X) paragraph ranks above a background (A) paragraph for the same EP claim | vehicle-specific performance, US anticipation |
| T3 | how far my grades agree with examiner labels, misses and unlabeled top results | legal findings, system precision |

**Headline metric:** T2 Recall@30, averaged over queries. Pooled Recall@30 is reported but not compared.

**Success criterion:** a system beats another only if the paired bootstrap 95% CI of the difference in the tier's primary metric excludes zero. Otherwise the result is inconclusive. Slices never support a win.

**Leakage:** no T2 query, T2 cited family or PatentMatch claim may overlap the 505 vehicles_en training patents by family membership, split group key, or at least half of its word 8-grams. Any overlap stops the build.

Nothing is tuned on any tier.

## Tiers

| Tier | Question | Queries | Corpus | Labels | Primary metric |
|---|---|---|---|---|---|
| T0 | Did a change break search? | 135 first claim items, vehicles_en test split | vehicles_en, abstract and description passages | own patent | `eval --check` gate |
| T1a | Does performance fall as word overlap with the target falls? | the same 135 | the same | own patent | MRR@10 per overlap quartile |
| T1b | Can a system find the target without the passages that share the most words with the claim? | 103 of the 135 | the same, minus each target's abstract and 3 highest-overlap paragraphs | own patent | MRR@10 |
| T2 | Does a system find the references an examiner applied against claim 1? | 197 claim-1 queries, B60 office actions | at most 29,459 patent families | first-action X and Y citations against claim 1 | Recall@30, mean over queries |
| T2b | Does a system rank a novelty-destroying paragraph above a background paragraph for the same claim? | 2,534 EP claims | 2,976 cited paragraphs | EPO search report X vs A | pairwise accuracy |
| T3 | How far do examiner citations agree with a careful reader? | 30 query and candidate pairs from T2, up to 50 | none | my grades | share graded relevant, per stratum |

T0 and T1a counts come from committed results files. The T1b, T2 and T2b counts are pre-build estimates, counted on 2026-12-04:

- T1b from the vehicles_en data and `results/vehicles_en/split.json`;
- T2 from prior-art-bench-v1 at revision `856ada40cd3db8b32ce35a5f9900d79d6b12f6ca`;
- T2b from the PatentMatch ultra-balanced test zip, sha256 `267e85f2ebd306c3a52d0d2eb9640777a3855dd7e78b75978d0dda0109ab440a`.

Each build measures exact counts into its manifest. If they differ from these estimates, the manifest is the record, and the difference goes under Amendments.

## Rules for every tier

**Systems.** The five systems of `EVAL_SYSTEMS`: bm25, dense-base, hybrid-base, dense-ft, hybrid-ft. The ft encoder is the one trained on the vehicles_en train split (`models/vehicles_en/claimtrace-ft`). T2 and T2b use it outside its training data.

**Fixed settings.** Every setting and threshold in this file goes into `config.py` before the first run of its tier. Nothing is tuned on any tier. I develop and debug each pipeline on data outside the reported queries (named per tier), then run the reported queries once. A re-run after a data or code bug is allowed only if the bug, the fix and the old numbers are listed under Amendments.

**Comparisons.** Per tier, on the primary metric, paired over the same queries:

| System | Baseline | Question |
|---|---|---|
| dense-ft | dense-base | Does fine-tuning help the dense ranker? |
| hybrid-ft | hybrid-base | Does fine-tuning help the default ranker? |
| hybrid-base | bm25 | Does fusion beat BM25 alone? |
| hybrid-base | dense-base | Does fusion beat dense alone? |

These are four comparisons per tier, without a multiple-comparison correction.

**Success criterion.** A system beats another on a tier only if the paired bootstrap 95% CI of the difference in that tier's primary metric excludes zero; for T2 that is ΔRecall@30. Otherwise the comparison is inconclusive, whatever the point estimate. No slice supports a "beats" claim.

**Intervals.** Paired bootstrap, 1,000 resamples (`BOOTSTRAP_RESAMPLES`), seed 13, 95% percentile intervals. The resampling unit is the query. T2b is the exception: there the unit is the EP application, because claims of one application are not independent. T3 and the T2 validation use Wilson intervals. A slice with fewer than 30 queries is reported as n and metric only, without an interval, and no conclusion is drawn from it.

**Unlabeled results.** Citation labels are incomplete: an examiner cites what is enough for a rejection, not every relevant document. An unlabeled document in the top k is not counted as an error. I report recall, MRR and nDCG, which reward labeled documents only. I do not report precision@k or false-positive rates from citation labels. MRR and nDCG are therefore lower bounds when the labels miss relevant documents. T3 measures how often an unlabeled top-10 result is relevant.

**Reporting.** Every metric and slice in this file is reported for every system, including empty slices (n=0) and results that look bad. Each tier writes a JSON file, a markdown table and per-query runs to `results/<corpus>/`.

**Leakage.** No eval query, cited family or eval claim may overlap the 505 vehicles_en training patents, the only patents any of my encoders was trained on. T1 uses the T0 split, whose existing check already asserts this. For T2 and T2b, each build runs the checks below and stops with an error that lists every overlap. It does not drop items silently. If a build stops, I decide what to do and record it under Amendments before any run.

- **Family:** a T2 query family or a T2 cited family has a member whose publication number is a vehicles_en training publication.
- **Group key:** a T2 query or the representative publication of a T2 cited family has the same normalized title plus first 100 abstract characters as a vehicles_en training patent. This is the split rule of T0. It catches the same document under a family ID that the family check does not link.
- **Text:** a T2 query claim or a PatentMatch claim shares at least half of its word 8-grams with one claim item or abstract of a vehicles_en training patent.
  - Before comparison, text is lowercased, every character that is not a letter or digit becomes a space, and runs of whitespace collapse to one space. Punctuation is removed because PatentMatch text has none.
  - A claim shorter than 8 words overlaps only on an exact normalized match.
  - For each checked claim, the build records its highest share over all training claim items and abstracts. The manifest reports the distribution of these shares for each checked set (T2 query claims, PatentMatch claims): counts in 0.1-wide bins, the 50th, 90th and 99th percentiles, and the maximum. This shows how close the claims come to the 0.5 threshold.

I do not control the base MiniLM's pretraining data, and I do not know whether it contains patent text.

## T0: self-retrieval regression check

Unchanged. `python -m claimtrace eval --check` re-runs the five systems on the 135 test queries. It fails if MRR@10 or Hit@10 of any system on a gated slice moves by more than `CHECK_TOLERANCE` (0.005). It detects regressions; it does not measure prior-art relevance.

## T1: stress tests on vehicles_en

Corpus, split, queries, passage kinds and systems are those of T0. Each query has one target, so Hit@k is the recall at k. T1 results are stress tests that show where systems fail. They are not headline numbers.

### T1a: word-overlap quartiles

A query's overlap is the value `overlap_stats` already computes: the highest share of the query's BM25 tokens found in one abstract or description passage of its target. The quartile boundaries are the 25th, 50th and 75th percentiles (NumPy default method) of the 135 test-query overlaps. Q1 holds overlaps at or below the 25th percentile; Q4 holds overlaps above the 75th.

Metrics: Hit@1, Hit@10, Hit@30 and MRR@10 per quartile and system, and the four comparisons per quartile on MRR@10.

The per-query ranks behind T1a are already committed (`results/vehicles_en/runs/*.jsonl`), and the median and 10th percentile of overlap are published. T1a fixes the slice before anyone computes per-quartile metrics, but it is not blind. With about 34 queries per quartile, per-quartile comparisons will likely be inconclusive. The finding to look for is the trend from Q1 to Q4.

### T1b: masked evidence

Claims restate the abstract, so self-retrieval mostly rewards word matching. T1b removes the target passages that share the most words with the claim and asks whether a system still finds the patent through its other paragraphs. It also tests whether the ft gain depends on the claim-to-abstract match it was trained on.

The masked passages are chosen by word overlap, so by design T1b stresses lexical matching. It favors systems that do not rely on shared words, and it is expected to hurt bm25 most. It shows how much each system depends on word overlap. It does not show which system finds prior art better.

Queries: test-split queries whose target has at least 4 description paragraphs, 103 of 135. 25 test patents have no description.

Masking, per query: remove the target's abstract passage and its 3 description paragraphs with the highest overlap with the query. Ties go to the earlier paragraph. Every other patent keeps all its passages. Corpus kinds stay abstract and description.

Metrics: Hit@1, Hit@10, Hit@30, Hit@100 and MRR@10, and the four comparisons on MRR@10. I also report the median best overlap before and after masking, to show how much masking lowers it.

Development: train-split patents.

## T2: examiner citations against claim 1

### Source

prior-art-bench-v1 by Patent Mechanics, released 2026-11-20 on Hugging Face (`patentmechanics/prior-art-bench-v1`), pinned at revision `856ada40cd3db8b32ce35a5f9900d79d6b12f6ca`. The revision is recorded in the manifest, and every download uses it. The dataset is built from USPTO data. An office-action query's labels are the references cited in its first office action:

- category X (grade 3): relevant alone;
- category Y (grade 2): relevant in combination.

Each label lists the claim numbers it was applied against (`rel_claims`). Labels are at patent-family level and cover US documents only. Labels and splits are CC BY 4.0; the patent text is USPTO publication text.

I chose it because one pinned download gives claim-level examiner labels, intact numbered claims, description paragraphs, priority dates and families. The dataset was two weeks old when I wrote this, and it has one publisher. So a validation against the USPTO record comes before the main download, and T3 audits the labels after the run.

### Validation before the build

Before downloading the corpus, I check the labels of 10 queries, or 20 if the first 10 are close to a threshold, against the public USPTO record in Patent Center.

1. **Sample.** Draw an ordered list of 20 queries uniformly from the T2 queries, seed 13. I check the first 10, and the next 10 only under the decision rule below. This needs only `queries`, `qrels` and `cpc-members`, 47.3 MiB.
2. **Record.** For each query, open the first office action on the merits in Patent Center. That is the first action that rejects or allows claims; a restriction requirement does not count. Record:
   - each reference applied against claim 1, with its number;
   - the statute: 102, or 103;
   - whether it is applied alone or in combination.

   Applied alone (102, or 103 over one reference) maps to X; combined maps to Y. Foreign references and non-patent literature are recorded and counted separately, because the benchmark cannot hold them. So is any US reference published on or after the query's priority date, which the T2 date rule removes.
3. **Match.** A recorded US reference matches a benchmark label if its publication number is a member of the label's family (`cpc-members`).
4. **Measures.** Each measure is reported per query and pooled over the checked queries. A per-query share with an empty denominator is reported as empty. The decision uses the pooled values.
   - Label precision: the share of the benchmark's claim-1 labels that the record shows applied against claim 1.
   - Label recall: the share of the record's US references against claim 1, that pass the date rule, that are benchmark claim-1 labels.
   - Category agreement: among matched references, the share whose recorded code (X or Y) appears in the benchmark's `category` for that family.
5. **Decision.**
   - After the first 10 queries: if label precision is from 0.85 to 0.95, or label recall is from 0.75 to 0.85 (5 points either side of its threshold, bounds included), I check the next 10 queries of the list and recompute every measure over all 20. There is no third round.
   - Pass if label precision is at least 0.90 and label recall is at least 0.80.
   - If either is lower, I stop. T2 moves to the fallback source (PatentsView examiner citations), which needs a protocol amendment before any further download.
   - If category agreement is below 0.75, T2 still runs, but nDCG@10 and the grade slice are reported as based on categories that failed validation.

Precision has the higher bar because a wrong label puts a document that was not cited for claim 1 into the gold set. A missed label only shrinks the gold set, and the benchmark already leaves out foreign references by design. The estimated 1.96 claim-1 labels per query (387 / 197) give about 20 labels for 10 queries, so one label moves a share by about 0.05. A value within 5 points of its threshold is therefore about one label from the other side, which is why it triggers 10 more queries. The check catches gross errors only.

Results go to `results/pab_b60/validation.json`, with application numbers, office action dates, references, per-reference matches and per-query measures. USPTO office action records are US government works. Every checked validation query is left out of T3 sampling, because I will have seen its labels.

### Queries

1. `source` is `us_oa`. PTAB queries are left out: their labels come from petitions against granted claims, which is a different task.
2. At least one code in `cpc_current` or `cpc_printed` starts with B60.
3. The query text is claim 1 of the published application. This is the T0 rule (first claim item); here claims are intact. A query without claim 1 is dropped and counted.
4. At least one label remains after the rules below, with claim 1 in `rel_claims`.

Estimate (2026-12-04, revision 856ada40):
- 248 B60 office-action queries (118 dev, 130 test).
- 235 have at least one label that passes the benchmark's `keep` and `date_ok` flags.
- 197 have such a label applied against claim 1.

I use both of the benchmark's dev and test splits, because I tune nothing.

Most of these queries are vehicle control and electrics: among the 248, B60W 61, B60R 48, B60L 42 and B60K 29. A query can carry several codes. Only B60C 15, B60B 5 and B60D 2 match the vehicles_en subclasses.

### Labels

Labels have `keep` and `date_ok` true and 1 in `rel_claims`. Estimate: 387 labels for 197 queries. Labels applied only against other claims are not used.

Grades follow the benchmark: X = 3, Y = 2. A family's grade covers all the claims it was cited against. So a family used as X against claim 5 and Y against claim 1 has grade 3 here; for claim 1, the grade can overstate.

### Corpus

The unit is the patent family. The benchmark's representative publication (`corpus-pool-v2`) stands for each family. The corpus holds:

- every family that is a label (`keep` and `date_ok`) of any benchmark query, an estimated 18,080 families, so being a cited document carries no signal;
- every pool family with a B60 code in `cpc_current`, an estimated 11,379 families, as same-domain distractors.

That is at most 29,459 families; overlap between the two groups makes it fewer.

Passages follow the vehicles_en rules: title plus abstract, one passage per claim item (cancelled items dropped), and one per non-empty description paragraph. All three kinds are searched, because no query comes from a corpus document.

For each query:
- The `before` filter is the query's `priority_date`, applied to each family's `family_earliest_publication_date`. vehicles_en uses the publication date because it has no priority date; T2 has priority dates.
- The query's own family is excluded.
- A label whose family fails either rule is dropped from that query. The benchmark's `date_ok` flag should already do this; I check it again and report any difference.
- A query left with no label is dropped and counted.

The base and ft indexes are built and evaluated one at a time. Only one index is in memory at any point.

### Leakage

The benchmark keeps its evaluation families out of its training split, and I do not train on benchmark data in this phase. The build runs the checks from "Rules for every tier": family and group key on every T2 query and every cited family, and text on every T2 query claim. It stops on any overlap. Cited families get no text check, because the ft encoder was trained on first claim items and abstracts, and a cited family that repeats one of those documents is caught by the family or group-key check.

Estimate: none of the 640 vehicles_en publications is a benchmark query, and 14 are members of pool families. A pool family that is a distractor, not a label, is not an overlap. The build reports how many there are and whether the date filter removes them from every candidate list.

Development: non-B60 office-action queries from the benchmark's dev split, run against the same corpus. Their labels are in it, because the corpus holds every label family. B60 queries run once.

### Metrics

For each query, the targets are its labels after the rules above.

- Recall@k: the share of targets in the top k, for k = 10, 30 and 100.
- Primary metric: Recall@30 averaged over queries, so each claim counts once. In words: the mean share of a claim's examiner-cited references found in the top 30.
- Pooled Recall@30: all targets found in the top 30 of all queries, divided by all targets. Reported, not compared.
- MRR@10 of the first target.
- nDCG@10: gain equals grade (X = 3, Y = 2), log2 discount, and unlabeled documents count as 0.

### Slices

These slices get counts and metrics but no comparisons:

- **Grade:** Recall@30 over X targets, and Recall@30 over Y targets. Each covers the queries that have at least one target of that kind.
- **Target domain:** Recall@30 over targets with a B60 code, and Recall@30 over targets without one.
- **Query subclass:** queries with a B60B, B60C or B60D code, against the rest. The first group has at most 22 queries. It is reported with its n and metrics, and no conclusion is drawn from it.
- **Overlap quartile:** the highest share of the query's BM25 tokens found in one passage of any of its targets. Quartiles are taken over the T2 queries.
- **Long query:** claim 1 longer than 256 MiniLM tokens, which the encoder truncates, against the rest.

### Limits of T2

- Recall in a pool of at most 29,459 families overstates recall in the full US corpus, because the pool has fewer distractors per target. The benchmark's card says the same about its 250,367-family pool.
- Only US references count. Examiner citations of JP, CN, EP, DE and KR documents and of non-patent literature are not labels.
- My numbers are not comparable with the benchmark's published results. The benchmark encodes title, abstract and all claims as the query and searches a different pool.
- An examiner citation is not a legal finding of anticipation.

## T2b: X versus A for the same claim

### Source

PatentMatch (Risch, Alder, Hewel and Krestel, 2020) pairs claims from EP applications with paragraphs that EPO search reports cite. X means the document alone destroys novelty or inventive step. A means background, not prejudicial to novelty or inventive step. The paper states CC BY 4.0.

I use the ultra-balanced test split, from the download linked on the project page. The zip's sha256 must be `267e85f2ebd306c3a52d0d2eb9640777a3855dd7e78b75978d0dda0109ab440a`; the build refuses any other file. It contains `patentmatch_test_ultrabalanced.tsv`.

Estimate (2026-12-04):
- 5,068 rows: 2,534 X and 2,534 A.
- 300 applications and 675 cited documents.
- 2,976 distinct paragraphs.
- `date` values from 2017-03-08 to 2018-01-31.
- Grouped by (application, claim text), 2,534 claims, each with exactly one X and one A paragraph.

The text is English with punctuation removed, and some claims are dependent claims.

`claim_id` ends with the label in every row. I group by (application, claim text) and never read `claim_id`.

### Method

The corpus is the 2,976 distinct paragraphs. Each paragraph is its own document, with no patent aggregation. The query is the claim text, and each system ranks the whole corpus for each claim.

- Primary metric: pairwise accuracy, the share of claims whose X paragraph ranks above their A paragraph. A tie counts 0.5, and a paragraph that gets no score takes the last rank.
- Also reported: Recall@10, Recall@30 and Recall@100 of the X paragraph, and MRR@10.
- Comparisons: the four standard comparisons on pairwise accuracy, with the bootstrap resampling applications.

Slices:

- **Lexical trap:** claims whose A paragraph has an overlap at least as high as their X paragraph's. A ranker that follows word overlap fails these.
- **Dependent claim:** claims whose text contains "claim" followed by a number, against the rest.

Leakage: the text check from "Rules for every tier" runs on every claim. The file has no family data that links EP applications to US publications.

Development: unit tests on in-memory examples. The test file runs once.

### Limits of T2b

- The documents are EP documents from all technology fields. The file has no classification, so its B60 share is unknown.
- X covers inventive step as well as novelty, so it is not the same as a US 102 anticipation.

## T3: label audit

I grade the pairs myself. I am a careful technical reader, not a patent attorney or examiner. The grades are my technical judgment of what a document discloses, not legal findings.

### Sampling

Pairs are drawn after the T2 run, from its per-query results. The checked validation queries are left out.

| Stratum | First round | Extension | Rule |
|---|---|---|---|
| found | 10 | up to +10 | a label that hybrid-base ranks in the top 30 |
| missed | 10 | up to +10 | a label that hybrid-base ranks below 100 |
| unlabeled top | 10 | up to +10 | a family in the top 10 of any system that has no label row for the query |

Each stratum has at most one pair per query. I draw the full ordered list of 20 pairs per stratum at once: queries, then pairs, uniformly with seed 13. The first round is the first 10 of each stratum. If a stratum has fewer eligible pairs, I take all of them and report the shortfall.

After the first round, I apply two rules to each stratum, in this order.

1. **Unclear rubric.** More than 2 "cannot tell" grades in a stratum means the rubric is unclear for that kind of pair. Adding pairs does not fix that, so I revise the rubric and regrade every pair graded so far, in all strata, under the revised rubric. Every reported audit number then uses one rubric. Under Amendments I record the old rubric text and the new text. The first-pass grades stay in the audit file. The regrade is not blind to the first grades. The rubric is revised at most once. If a stratum still has more than 2 "cannot tell" after the regrade, it is reported with no conclusion and gets no extension.
2. **Ambiguous share.** If the share graded anticipates or related is from 0.3 to 0.7 inclusive, that stratum gets up to 10 more pairs, the next pairs of its ordered list. Other strata get none. The total stays at 50 or fewer: one or two ambiguous strata get 10 each, and if all three are ambiguous they get 7, 7 and 6, in table order.

At n = 10, a share of 0.5 has a Wilson interval of about ±0.26, so a share in that range cannot separate "mostly relevant" from "mostly not". Results of the first round are reported either way.

### Grading rubric

For each query, before reading any candidate, I split claim 1 into elements: the preamble, then each limitation, at semicolons and at "wherein" clauses. I write the element list once per query.

For each pair:

1. For each element, I mark it disclosed, partly disclosed or not found, and note the paragraph or claim number where I found it.
2. I assign one grade:

| Grade | Rule |
|---|---|
| anticipates | Every element is disclosed in this one document, explicitly or in the text describing a figure, and arranged as the claim requires. No second document and no "obvious variation" is needed. |
| related | At least one element beyond the preamble is disclosed, but not all. Or the document solves the same problem with a similar structure, so an examiner would plausibly combine it with another document. |
| unrelated | Only the technical field or preamble words are shared (for example "a vehicle comprising"), or nothing. |
| cannot tell | The text is garbled or truncated, the decision depends on a drawing I cannot see, or 15 minutes pass without a decision. |

3. Between two grades, I take the lower one.
4. I record the grade, the count of disclosed elements out of all elements, the supporting paragraph, and the minutes spent.

### Procedure

Pairs are graded in random order (seed 13). For each pair I see the claim, and the candidate's title, abstract, claims and description with paragraph numbers. I do not see the stratum, the label, the rank or the system.

Ten graded pairs, drawn with seed 13, are graded a second time at least 7 days later, and I report the raw agreement.

### Measures

All shares get Wilson 95% intervals. Pairs graded "cannot tell" are left out of each share's denominator and reported as a separate count. The same definition is used by the ambiguity rule.

- Label agreement: the share of found and missed pairs graded anticipates or related.
- Miss validity: the same share for missed pairs only. It answers whether a miss is a real miss.
- Unlabeled relevance: the share of unlabeled-top pairs graded anticipates or related.

T3 never changes T2 labels or metrics. Grades go to `results/pab_b60/audit/grades.jsonl`, with query ID, family ID, grade, element counts, paragraph number and minutes, and the first-pass grade if the rubric was revised. No patent text is quoted.

## Sample sizes

A 95% CI half-width is about 1.96 × s / √n for a mean over n independent queries. The spread s is unknown before the runs, so the values below are assumptions. Each report states the observed s.

| Tier | n (estimate) | Assumed s | Half-width (estimate) |
|---|---|---|---|
| T1a, per quartile | about 34 | 0.4 | 0.13 |
| T1b | 103 | 0.4 | 0.077 |
| T2, primary | 197 | 0.4 | 0.056 |
| T2, paired difference | 197 | 0.3 | 0.042 |
| T2b | 2,534 claims in 300 applications | 0.5 | between 0.020 (claims independent) and 0.057 (one value per application) |
| T3, per stratum | 10, or up to 20 after extension | p = 0.5 | 0.26 (n=10) to 0.20 (n=20), Wilson |
| T2 validation | about 20 labels (10 queries), about 40 if extended (20 queries) | | one label moves a share by about 0.05, or 0.025 if extended |

If exclusions bring T2 below 150 queries, the half-width at s = 0.4 exceeds 0.064. I then report T2 as underpowered and keep the same label set.

## Data handling

Raw files go in `data/eval/<source>/<version>/` and are never committed (`data/` is ignored).

Corpora (names provisional, as `CORPORA` entries):

| Corpus | Tiers | Raw source |
|---|---|---|
| vehicles_en | T0, T1 | take-home files |
| pab_b60 | T2, T3 | prior-art-bench-v1 at revision 856ada40 |
| patentmatch_ub | T2b | PatentMatch ultra-balanced test, zip sha256 267e85f2 |

Committed in `results/<corpus>/`:
- the dataset manifest;
- derived ID lists: queries, labels with grades, corpus family IDs;
- T2 validation records and T3 grades.

No patent text is committed. Both external datasets are CC BY 4.0. The commit that first adds files derived from a dataset also adds one line to README.md, where the README introduces that dataset, with the licence and a link. README.md gets no acknowledgments section. The full attribution, with authors and the changes I made, is in the Attribution section of this file.

Each corpus build writes a manifest:

| Field | Content |
|---|---|
| `dataset` | corpus name |
| `sources` | per source: name, URL, pinned revision or download date, licence and licence URL |
| `files` | per raw file: path relative to the repo, bytes, sha256 |
| `counts` | rows read, then rows kept after each rule, in the order applied |
| `leakage` | each check, items checked, overlaps found (the build stops if any), and for the text check the distribution of highest shares |
| `settings` | every config value the build used |
| `command` | the exact command line |
| `code_commit` | git commit of the code, and whether the working tree had changes |
| `created` | UTC time |

A build stops with an error if a raw file's sha256 differs from the committed manifest, or if the downloaded revision is not the pinned one. Re-measuring needs an explicit flag, and the change is listed under Amendments.

## Order of work

1. Commit and tag this protocol.
2. T2 validation: download 47.3 MiB, check 10 queries in Patent Center (20 if the decision rule calls for it), write `validation.json`. Stop if it fails.
3. Download the T2 corpus files (5,147.0 MiB) and the T2b zip (1.6 MB). Build both corpora with manifests and leakage checks.
4. Build and evaluate one index at a time: base, then ft. Run development queries, then the reported queries once.
5. T1a and T1b on vehicles_en.
6. T3 first round, and the extension if the rule calls for it.

## Resource estimates

Inputs:
- Measured on this machine (16 GiB RAM, Apple MPS): 781.4 passages/s for embedding (32,272 passages in 41.3 s, `results/vehicles_en/build.json`).
- 556 characters per description paragraph and 16.3 claim items per patent (vehicles_en, counted 2026-12-04).
- 319.4 bytes of BM25 index per passage (`docs/design.md`).
- 6.47 ms per unfiltered hybrid query over 32,272 passages (`results/vehicles_en/bench.json`).
- Benchmark file sizes from the Hugging Face API at revision 856ada40, and the 37.1K-character mean description length from the benchmark card.

| Tier | Download | Disk | Build | Run |
|---|---|---|---|---|
| T1a | none | none | none | seconds, from stored runs |
| T1b | none | none | none | under 1 minute (estimate) |
| T2 validation | 47.3 MiB | under 0.1 GB | none | 1.7 to 2.5 hours in Patent Center for 10 queries, 3.3 to 5 hours for 20 (10 to 15 minutes per query, assumption) |
| T2 | 5,147.0 MiB more | about 16 GB (estimate) | about 1.8 hours (estimate) | about 8 minutes (estimate) |
| T2b | 1.6 MB | under 50 MB | under 1 minute | under 1 minute |
| T3 | none | none | none | 2.5 to 7.5 hours of grading for 30 pairs, up to 12.5 hours for 50, plus 2.5 to 7.5 hours if the rubric is revised and the 30 first-round pairs are regraded (5 to 15 minutes per pair, assumption) |

T2 arithmetic (estimates):

- Validation download: queries 28.0 + cpc-members 19.0 + qrels 0.3 = 47.3 MiB.
- Corpus download: corpus-pool-v2 4,968.4 + family-members 178.6 = 5,147.0 MiB. Total with validation: 5,194.3 MiB, 5.07 GiB.
- Passages per family: 37.1K / 556 = 66.7 paragraphs, + 16.3 claim items + 1 = 84.
- Passages: at most 29,459 × 84 = 2.47M.
- Embedding: 2.47M / 781.4 per s = 53 minutes per encoder, 106 minutes for base and ft.
- Vectors: 2.47M × 384 × 4 bytes = 3.8 GB per encoder, 7.6 GB on disk for both.
- BM25: 2.47M × 319.4 bytes = 0.79 GB per index, 1.6 GB for both.
- Search: 6.47 ms × 2.47M / 32,272 = 0.50 s per query and system; 197 queries × 5 systems = 8.1 minutes.
- Memory: one index at a time holds 3.8 GB of vectors, plus BM25 and passage text.

## Sources considered

| Source | Labels | Why not used |
|---|---|---|
| PatentsView (USPTO Open Data Portal) | "cited by examiner" per granted patent, from 2002 | Fallback if the T2 validation fails. Labels per patent, not per claim, with no X/Y/A. The full text needs yearly text tables; descriptions alone could reach 237 GiB for 2001 to 2025 (upper bound: 25 years × 9.5 GiB, the 2024 grant plus application sizes). |
| USPTO office-action APIs (Enriched Citation v3, Rejections v2) | X/Y/A, claim numbers and passage locations, office actions from 2017-10 | API key with ID.me identity verification. Not checked live. |
| USPTO Office Action Research Dataset | 102/103 per claim, office actions 2008 to mid-2017 | No CPC; not updated; full text still needed. |
| PANORAMA (NeurIPS 2025) | 102/103 per claim | CC BY-NC 4.0; 18 records in B60B, B60C or B60D. |
| CLEF-IP 2012 and 2013 | Passage-level X and Y qrels, no A | EP and WO documents from before about 2002; CC BY-NC-SA 3.0; one B60C topic. |
| DAPFAM | Citation network, no categories | CC BY-NC-SA 4.0; relevance is any citation. |

## Not comparable

The Thinkstruct homepage (www.thinkstruct.com, read 2026-12-04) states "98 percent of relevant patents found within the first 30 results". The page does not say how relevance was labeled or what corpus was searched. T2 Recall@30 has the same form but different labels, queries and corpus, so the two numbers are not comparable.

## Amendments

1. 2026-12-09. T2 query count, measured when the validation sample was drawn (`results/pab_b60/validation/queries.json`): 192 queries and 380 claim-1 labels, against the estimated 197 and 387. The estimate split `rel_claims` on commas only, but the field also separates claim lists with `|`; it also did not apply query rule 3. No rule changed. `rel_claims` uses an undocumented `|` separator; it is read as a list separator, and claim 1 is in the first part for all 380 claim-1 labels, so either reading gives the same label set.
2. 2026-12-09. The manifest's dirty flag checks the paths that produce data (`claimtrace/`, `requirements.txt`), listed in the manifest as `paths_checked`, not the whole working tree. A whole-tree check marks the record dirty whenever the manifest itself is being regenerated.
3. 2026-12-16. T1 readings, fixed before any T1 result. No predeclared rule changed.
   - Counts measured before the run match the estimates: 135 queries, quartiles of 34, 34, 33 and 34 queries, and 103 T1b queries. T1b leaves out 25 targets with no description and 7 with 1 to 3 paragraphs. All 103 targets have an abstract passage.
   - Q1 holds overlaps at or below the 25th percentile, Q2 above it and at or below the 50th, Q3 above the 50th and at or below the 75th, and Q4 above the 75th.
   - T1a reads the stored T0 ranks. `t1.json` records their sha256, and the base and ft index identity from the index manifests.
   - The overlap that picks the masked paragraphs is the T1a measure applied to one paragraph: the share of the query's BM25 tokens found in it.
   - Masked passages are hidden at scoring time, the way T0 hides claim passages. BM25 term statistics stay those of the full index, so masked passages still count toward document frequencies. The effect is small: 4 of 32,272 indexed passages per query.
   - The best overlap before masking is the T1a overlap. After masking, it is the highest share among the target's remaining description paragraphs.
   - The four comparisons are those of "Rules for every tier" (`TIER_COMPARISONS`). T0 keeps its two, so `eval.json` does not change.
   - An empty slice is reported with n = 0 and no comparison values.
   - Code fix found while writing T1: the wins, losses and ties count put an unscored target at rank "number of queries + 1", which can be better than a real rank. An unscored target now ranks below every scored target, and two unscored targets tie. No stored T0 result changes: no T0 run has an unscored target, and the T0 comparisons recomputed from the stored runs equal `eval.json`.
   - I ran T1b development once on the train-split queries (373 of 505 eligible). It wrote nothing.
   - Results go to `results/vehicles_en/t1/`: `t1.json`, `metrics.md`, `queries.jsonl` and `runs/`.
4. 2026-12-16. T2b readings and choices, fixed before any T2b result.
   - Source: the project page's only dataset link is a HiDrive share that holds every split. `t2b --fetch` requests a public share token and downloads `patentmatch_test_ultrabalanced.zip` (1,646,064 bytes) by path. The pinned sha256 decides whether the bytes are kept. A zip already on disk with that sha256 is not downloaded again, so a manual download is the fallback.
   - Labels: label 1 is X and label 0 is A, from the authors' `pipeline/7_createDatasets.py` (`positives["label"]="1"`, `negatives["label"]="0"`). The paper calls X the positive sample but gives no numbers.
   - Label check, before any scoring: I read 3 claims drawn with seed 13 (EP3184780A1:301826845c77, EP3188209A1:2900332143de, EP3174314A1:9f0a8f021e4c), each with its label-1 and label-0 paragraph. In all three, the label-1 paragraph matches the claimed structure and the label-0 paragraph is related background, which fits 1 = X. This check guards against a full label inversion, not against individual label errors.
   - Chance is 0.5 pairwise accuracy. Each system's pairwise accuracy gets a 95% percentile interval from the application-level bootstrap. A system is above chance only if its interval excludes 0.5. Only the overall result gets this statement, not the slices.
   - Ties: a claim whose X and A paragraphs get equal scores gets 0.5 credit. A paragraph that gets no score ranks last: it loses to a scored paragraph, and two unscored paragraphs tie.
   - A paragraph is its exact text, without surrounding whitespace. Its ID is the first 12 hex characters of the text's sha256, and the corpus is sorted by ID, so the order that breaks rank ties carries no label information. A claim is (application, exact text), with ID `application:hash`. No text is committed.
   - Paragraphs have no publication date. Each one is a dateless one-paragraph document in the same index and search code as T0.
   - Encoders: the base and ft encoders named in the vehicles_en index manifests, with their weights sha256 checked on load. BM25 (English stopwords) and the embeddings of the paragraphs are built in memory for each run. Nothing is saved in `index/`.
   - Recall@k of the X paragraph equals Hit@k, because each claim has one X paragraph.
   - The lexical-trap slice uses the T1 overlap share.
   - The application-level bootstrap draws applications with replacement. A resample's statistic is the mean over all claims of the drawn applications.
   - The build stops on a label value other than 1 or 0, on a row with an empty claim or paragraph, and on a claim without exactly one X row and one A row.
   - Dependent-claim slice, changed before any T2b result: a claim is dependent if its text contains the word "claim" or "claims", case-insensitive. The predeclared rule ("claim" followed by a number) left 377 of its 811 "independent" claims referring to other claims without a number, for example "according to any of the preceding claims" (128 "of the preceding claims", 90 "of any preceding claim"). I counted this on the pinned file before scoring anything. Under the new rule, 2,100 claims are dependent and 434 are independent.
   - One claim (EP3238811A1) has the same paragraph text as its X and its A paragraph. It stays in. The tie rule gives it 0.5 credit in every system, so it adds zero to every paired difference and moves any accuracy by at most 0.0002. The manifest lists it under `notes`.
   - Leakage training texts are the parsed claim items (8,190) and the "title. abstract" passages (505) of the 505 vehicles_en train-split patents, the texts the ft encoder was trained on. 8-grams are counted once each. The file has no family data, so only the text check applies.
   - The run refuses a manifest written from uncommitted code, a manifest that lists a leakage overlap, and a file whose counts differ from the manifest.
   - Counts measured by `t2b --fetch` at commit 843a597 (`results/patentmatch_ub/dataset_manifest.json`) equal every estimate: 5,068 rows (2,534 X and 2,534 A), 2,534 claims, 300 applications, 675 cited documents, 2,976 distinct paragraphs, and `date` values from 2017-03-08 to 2018-01-31. Leakage: none of the 2,534 claims reaches the 0.5 share. The highest share is 0.2222 and the 99th percentile is 0.0714.
   - Results go to `results/patentmatch_ub/`: `dataset_manifest.json`, `t2b.json`, `metrics.md`, `claims.jsonl` and `runs/`.

## Attribution

- prior-art-bench-v1, Patent Mechanics LLC, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). https://huggingface.co/datasets/patentmechanics/prior-art-bench-v1, revision 856ada40cd3db8b32ce35a5f9900d79d6b12f6ca. Paper: https://doi.org/10.5281/zenodo.24394100. I use a subset: B60 office-action queries, claim-1 labels, and a sub-pool.
- PatentMatch, Julian Risch, Nicolas Alder, Christoph Hewel and Ralf Krestel, CC BY 4.0 as stated in the paper. https://arxiv.org/abs/2012.13919, data https://hpi.de/naumann/s/patentmatch. I use the ultra-balanced test split, regrouped by application and claim text.
- Patent text: United States Patent and Trademark Office.
