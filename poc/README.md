# Proof of concept: index versioning

A model update changes the embedding space, so the query encoder and the stored vectors must come from the same model version.

Builds versioned indexes from the first 2 weekly files, switches between them atomically, refuses a query encoder that does not match the active version, and rolls back. It reuses the claimtrace build and search code. Outputs go to `index/vehicles_en/poc/`.

```
python poc/index_swap.py demo                       # all steps below, printed in order
python poc/index_swap.py build --version v1 --weeks 1
python poc/index_swap.py build --version v2 --weeks 2
python poc/index_swap.py switch --version v2
python poc/index_swap.py search "reduce tire cavity noise with sound absorbers"
python poc/index_swap.py search "tire noise" --model sentence-transformers/all-mpnet-base-v2   # refused
python poc/index_swap.py switch --version v1        # rollback
```

v1 holds week 1 and v2 holds weeks 1 and 2, so the switch shows a new patent (20240059105) at rank 1 and the rollback removes it.

The `current` file plays the role of the active-version pointer in [docs/design.md](../docs/design.md): queries read the version name from it, and `os.replace` changes it in one atomic step. A version gets its manifest last, so an unfinished build cannot become active; an existing version is never rebuilt in place, and old versions stay on disk for rollback. The encoder check is the same rule the search service follows at scale: a query is encoded only with the model that the active version's manifest names.

Both demo versions use the same encoder with different data. The PoC shows version switching and the encoder check, not a full model migration or distributed coordination.
