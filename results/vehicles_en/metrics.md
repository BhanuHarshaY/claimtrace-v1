| system | slice | n | Hit@1 | Hit@10 | Hit@30 | MRR@10 |
|---|---|---|---|---|---|---|
| bm25 | overall | 135 | 0.918 | 1.000 | 1.000 | 0.953 |
| bm25 | same_cpc | 134 | 0.918 | 1.000 | 1.000 | 0.953 |
| bm25 | bm25_miss | 0 | n/a | n/a | n/a | n/a |
| dense-base | overall | 135 | 0.726 | 0.941 | 0.963 | 0.800 |
| dense-base | same_cpc | 134 | 0.739 | 0.940 | 0.963 | 0.808 |
| dense-base | bm25_miss | 0 | n/a | n/a | n/a | n/a |
| hybrid-base | overall | 135 | 0.867 | 0.978 | 1.000 | 0.905 |
| hybrid-base | same_cpc | 134 | 0.873 | 0.978 | 1.000 | 0.908 |
| hybrid-base | bm25_miss | 0 | n/a | n/a | n/a | n/a |
| dense-ft | overall | 135 | 0.904 | 0.985 | 0.993 | 0.940 |
| dense-ft | same_cpc | 134 | 0.903 | 0.985 | 0.993 | 0.939 |
| dense-ft | bm25_miss | 0 | n/a | n/a | n/a | n/a |
| hybrid-ft | overall | 135 | 0.918 | 0.993 | 1.000 | 0.952 |
| hybrid-ft | same_cpc | 134 | 0.918 | 0.993 | 1.000 | 0.951 |
| hybrid-ft | bm25_miss | 0 | n/a | n/a | n/a | n/a |

| system | baseline | slice | n | ΔMRR@10 | 95% CI | wins / losses / ties |
|---|---|---|---|---|---|---|
| dense-ft | dense-base | overall | 135 | +0.139 | [+0.087, +0.190] | 32 / 3 / 100 |
| dense-ft | dense-base | same_cpc | 134 | +0.131 | [+0.082, +0.183] | 29 / 4 / 101 |
| hybrid-ft | hybrid-base | overall | 135 | +0.046 | [+0.015, +0.083] | 12 / 3 / 120 |
| hybrid-ft | hybrid-base | same_cpc | 134 | +0.043 | [+0.013, +0.077] | 11 / 3 / 120 |
