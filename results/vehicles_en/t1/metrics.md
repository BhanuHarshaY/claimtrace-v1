### Queries

| T0 test queries | T1b queries | left out: no description | left out: 1 to 3 paragraphs |
|---|---|---|---|
| 135 | 103 | 25 | 7 |

### T1a: metrics per word-overlap quartile (stored T0 ranks)

| quartile | overlap | system | n | Hit@1 | Hit@10 | Hit@30 | MRR@10 |
|---|---|---|---|---|---|---|---|
| Q1 | ≤ 0.587 | bm25 | 34 | 0.765 | 1.000 | 1.000 | 0.858 |
| Q1 | ≤ 0.587 | dense-base | 34 | 0.500 | 0.824 | 0.882 | 0.590 |
| Q1 | ≤ 0.587 | hybrid-base | 34 | 0.706 | 0.912 | 1.000 | 0.762 |
| Q1 | ≤ 0.587 | dense-ft | 34 | 0.794 | 0.941 | 0.971 | 0.853 |
| Q1 | ≤ 0.587 | hybrid-ft | 34 | 0.765 | 0.971 | 1.000 | 0.852 |
| Q2 | (0.587, 0.778] | bm25 | 34 | 0.941 | 1.000 | 1.000 | 0.971 |
| Q2 | (0.587, 0.778] | dense-base | 34 | 0.765 | 0.971 | 0.971 | 0.851 |
| Q2 | (0.587, 0.778] | hybrid-base | 34 | 0.912 | 1.000 | 1.000 | 0.944 |
| Q2 | (0.587, 0.778] | dense-ft | 34 | 0.853 | 1.000 | 1.000 | 0.922 |
| Q2 | (0.587, 0.778] | hybrid-ft | 34 | 0.941 | 1.000 | 1.000 | 0.971 |
| Q3 | (0.778, 0.943] | bm25 | 33 | 0.970 | 1.000 | 1.000 | 0.985 |
| Q3 | (0.778, 0.943] | dense-base | 33 | 0.727 | 0.970 | 1.000 | 0.828 |
| Q3 | (0.778, 0.943] | hybrid-base | 33 | 0.879 | 1.000 | 1.000 | 0.930 |
| Q3 | (0.778, 0.943] | dense-ft | 33 | 0.970 | 1.000 | 1.000 | 0.985 |
| Q3 | (0.778, 0.943] | hybrid-ft | 33 | 0.970 | 1.000 | 1.000 | 0.985 |
| Q4 | > 0.943 | bm25 | 34 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q4 | > 0.943 | dense-base | 34 | 0.912 | 1.000 | 1.000 | 0.933 |
| Q4 | > 0.943 | hybrid-base | 34 | 0.971 | 1.000 | 1.000 | 0.985 |
| Q4 | > 0.943 | dense-ft | 34 | 1.000 | 1.000 | 1.000 | 1.000 |
| Q4 | > 0.943 | hybrid-ft | 34 | 1.000 | 1.000 | 1.000 | 1.000 |

### T1a: comparisons on MRR@10 per quartile

| quartile | system | baseline | n | ΔMRR@10 | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|---|
| Q1 | dense-ft | dense-base | 34 | +0.263 | [+0.130, +0.398] | 15 / 2 / 17 |
| Q1 | hybrid-ft | hybrid-base | 34 | +0.090 | [-0.011, +0.198] | 7 / 3 / 24 |
| Q1 | hybrid-base | bm25 | 34 | -0.096 | [-0.212, +0.016] | 3 / 7 / 24 |
| Q1 | hybrid-base | dense-base | 34 | +0.172 | [+0.082, +0.274] | 16 / 0 / 18 |
| Q2 | dense-ft | dense-base | 34 | +0.071 | [-0.003, +0.154] | 6 / 1 / 27 |
| Q2 | hybrid-ft | hybrid-base | 34 | +0.026 | [+0.000, +0.078] | 1 / 0 / 33 |
| Q2 | hybrid-base | bm25 | 34 | -0.026 | [-0.078, +0.000] | 0 / 1 / 33 |
| Q2 | hybrid-base | dense-base | 34 | +0.094 | [+0.033, +0.175] | 6 / 0 / 28 |
| Q3 | dense-ft | dense-base | 33 | +0.157 | [+0.066, +0.253] | 8 / 0 / 25 |
| Q3 | hybrid-ft | hybrid-base | 33 | +0.054 | [+0.000, +0.124] | 3 / 0 / 30 |
| Q3 | hybrid-base | bm25 | 33 | -0.054 | [-0.124, +0.000] | 0 / 3 / 30 |
| Q3 | hybrid-base | dense-base | 33 | +0.102 | [+0.035, +0.173] | 7 / 0 / 26 |
| Q4 | dense-ft | dense-base | 34 | +0.067 | [+0.000, +0.157] | 3 / 0 / 31 |
| Q4 | hybrid-ft | hybrid-base | 34 | +0.015 | [+0.000, +0.044] | 1 / 0 / 33 |
| Q4 | hybrid-base | bm25 | 34 | -0.015 | [-0.044, +0.000] | 0 / 1 / 33 |
| Q4 | hybrid-base | dense-base | 34 | +0.052 | [+0.000, +0.122] | 3 / 0 / 31 |

### T1b: masked evidence (a stress test of lexical matching, not a headline number)

| system | n | Hit@1 | Hit@10 | Hit@30 | Hit@100 | MRR@10 |
|---|---|---|---|---|---|---|
| bm25 | 103 | 0.515 | 0.903 | 0.922 | 0.952 | 0.654 |
| dense-base | 103 | 0.388 | 0.806 | 0.913 | 0.961 | 0.515 |
| hybrid-base | 103 | 0.563 | 0.903 | 0.952 | 0.971 | 0.671 |
| dense-ft | 103 | 0.631 | 0.932 | 0.952 | 0.971 | 0.737 |
| hybrid-ft | 103 | 0.602 | 0.922 | 0.952 | 0.971 | 0.713 |

### T1b: comparisons on MRR@10

| system | baseline | n | ΔMRR@10 | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|
| dense-ft | dense-base | 103 | +0.222 | [+0.159, +0.299] | 46 / 9 / 48 |
| hybrid-ft | hybrid-base | 103 | +0.042 | [+0.004, +0.083] | 23 / 11 / 69 |
| hybrid-base | bm25 | 103 | +0.018 | [-0.032, +0.067] | 26 / 21 / 56 |
| hybrid-base | dense-base | 103 | +0.156 | [+0.094, +0.219] | 40 / 13 / 50 |

### T1b: target's best overlap with the query, median over T1b queries

| before masking | after masking |
|---|---|
| 0.805 | 0.321 |
