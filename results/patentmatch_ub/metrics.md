### Data

| claims | applications | paragraphs | dependent claims | lexical-trap claims |
|---|---|---|---|---|
| 2534 | 300 | 2976 | 2100 | 1419 |

### Pairwise accuracy: X paragraph scored above A paragraph (chance 0.5)

| system | n | pairwise accuracy | 95% CI (applications) | vs chance | Recall@10 (X) | Recall@30 (X) | Recall@100 (X) | MRR@10 (X) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 2534 | 0.518 | [0.484, 0.551] | inconclusive | 0.245 | 0.379 | 0.541 | 0.101 |
| dense-base | 2534 | 0.534 | [0.502, 0.564] | above | 0.293 | 0.450 | 0.621 | 0.116 |
| hybrid-base | 2534 | 0.532 | [0.498, 0.562] | inconclusive | 0.319 | 0.483 | 0.656 | 0.127 |
| dense-ft | 2534 | 0.525 | [0.495, 0.557] | inconclusive | 0.313 | 0.474 | 0.661 | 0.124 |
| hybrid-ft | 2534 | 0.514 | [0.481, 0.544] | inconclusive | 0.324 | 0.493 | 0.663 | 0.125 |

### Slices (counts and metrics only, no intervals or comparisons)

| slice | system | n | pairwise accuracy | Recall@10 (X) | Recall@30 (X) | Recall@100 (X) | MRR@10 (X) |
|---|---|---|---|---|---|---|---|
| lexical_trap | bm25 | 1419 | 0.232 | 0.130 | 0.228 | 0.378 | 0.044 |
| lexical_trap | dense-base | 1419 | 0.376 | 0.216 | 0.343 | 0.519 | 0.078 |
| lexical_trap | hybrid-base | 1419 | 0.286 | 0.197 | 0.331 | 0.514 | 0.068 |
| lexical_trap | dense-ft | 1419 | 0.355 | 0.221 | 0.356 | 0.563 | 0.078 |
| lexical_trap | hybrid-ft | 1419 | 0.266 | 0.197 | 0.335 | 0.525 | 0.064 |
| dependent | bm25 | 2100 | 0.524 | 0.218 | 0.349 | 0.510 | 0.090 |
| dependent | dense-base | 2100 | 0.528 | 0.274 | 0.426 | 0.600 | 0.111 |
| dependent | hybrid-base | 2100 | 0.531 | 0.290 | 0.459 | 0.629 | 0.115 |
| dependent | dense-ft | 2100 | 0.528 | 0.281 | 0.442 | 0.631 | 0.113 |
| dependent | hybrid-ft | 2100 | 0.518 | 0.296 | 0.460 | 0.631 | 0.114 |
| independent | bm25 | 434 | 0.486 | 0.378 | 0.521 | 0.689 | 0.152 |
| independent | dense-base | 434 | 0.565 | 0.387 | 0.565 | 0.724 | 0.142 |
| independent | hybrid-base | 434 | 0.538 | 0.454 | 0.604 | 0.788 | 0.185 |
| independent | dense-ft | 434 | 0.511 | 0.468 | 0.629 | 0.802 | 0.177 |
| independent | hybrid-ft | 434 | 0.492 | 0.459 | 0.652 | 0.820 | 0.181 |

### Comparisons on pairwise accuracy (paired per claim, bootstrap over applications)

| system | baseline | claims | applications | Δ accuracy | 95% CI | CI excludes 0 | wins / losses / ties |
|---|---|---|---|---|---|---|---|
| dense-ft | dense-base | 2534 | 300 | -0.009 | [-0.023, +0.006] | no | 133 / 156 / 2245 |
| hybrid-ft | hybrid-base | 2534 | 300 | -0.018 | [-0.029, -0.006] | yes | 80 / 127 / 2327 |
| hybrid-base | bm25 | 2534 | 300 | +0.014 | [-0.005, +0.034] | no | 232 / 201 / 2101 |
| hybrid-base | dense-base | 2534 | 300 | -0.003 | [-0.023, +0.017] | no | 191 / 197 / 2146 |
