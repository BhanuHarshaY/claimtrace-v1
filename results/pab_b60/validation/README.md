# Filling the validation worksheet

For each query in `worksheet.csv`:

1. In Patent Center, open the `app_number` and its documents list.
2. Open the first office action on the merits: the first rejection or allowance. A restriction requirement does not count. Enter `oa_type` and `oa_date` (YYYY-MM-DD) on each row of the query.
3. Read the rejection headings for claim 1. For each row:
   - `applied_claim1`: yes if a rejection of claim 1 uses this family's reference.
   - If yes: `recorded_number` (copy it from `family_members`), `basis` (102 or 103), and `alone`: yes if a claim-1 rejection uses it as the only reference.
   - `on_pto892`: yes if the reference is on the PTO-892. Information only.
4. In `extra_refs.csv`, add every other reference applied against claim 1, with `kind` US, foreign or NPL. For US, `earliest_pub_date` is its first publication date.
5. Run `python -m claimtrace validate`.
