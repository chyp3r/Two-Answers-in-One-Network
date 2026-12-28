# SSCR analysis

The seven submission scripts and eleven result tables in this directory were
supplied with the final SSCR source package. Their checksums are recorded in
[the source manifest](evidence/supplied_analysis_manifest.json). The outer
package and its nested submission package contain identical analysis files.
`reproduce.py` runs these scripts in a separate output directory and compares
the regenerated CSVs with the supplied tables.

**Run from the repository root**

```bash
python -m pip install -r requirements.txt
python -m analysis.reproduce --figures
```

This runs 100 shuffles for each phase, frequency-scale/partition combination
and activity-stratum design. It writes logs, regenerated tables, figures and
`analysis_verification.json` under `output/sscr_analysis/`. The submitted
tables in `analysis/results/` remain available as comparison references.
The runner checks table values with relative tolerance 1e-8 and absolute
tolerance 1e-10. Each script's existing internal assertions also run.

For a shorter check of the deterministic quantities, use

```bash
python -m analysis.reproduce --descriptive-only --output output/sscr_descriptive
```

This command uses the supplied descriptive and placebo summaries. The JSON
report lists which tables were inputs and which were regenerated.

| Script | Outputs and manuscript use |
| --- | --- |
| `sscr_checks.py` | Descriptive quantities, positive frequency baseline, activity-stratified placebo, Supplement S4 |
| `exact_quantities.py` | Weight reassignment and reciprocal versus one-way similarity contrasts, Table 5 and Supplement S2/S4 |
| `community_quantities.py` | Community weight shares and within/between similarity, Table 5 and Supplement S8/S9 |
| `two_answers.py` | Separate contact/text answers and their mixture, Table 4 and Supplement Table S9 |
| `closed_form_audit.py` | Analytical checks from the descriptive summaries, Supplement S2 |
| `audit_hybrid_weights.py` | Reusable audit for supplied directed tie lists |
| `make_figures.py` | Main Figures 1/2 and Supplement Figures S1-S9 |

The main decomposition in Table 3 uses the existing
`semantic_decomposition/` implementation and `materials/results/` files.
See [the repository reproduction guide](../docs/semantic-decomposition.md)
for rebuilding its 1,000 shuffles and other previously deposited analyses.

**Standalone audit**

```bash
python analysis/audit_hybrid_weights.py ties.csv --gamma 0.5 --unrelated 0.57
```

Use one row per directed tie, with `source`, `target`, `similarity` and
either `count` or `frequency`. Optional `source_group` and `target_group`
columns give fixed group labels. `--unrelated` supplies a candidate
between-group lower bound whose condition is checked when labels are given.
The audit reports component and combined reciprocity, weight shares,
isolation gaps, effective mixture shares and score-placement bounds.

**Embedding provenance**

[Embedding settings](EMBEDDING_SETTINGS.md) documents minimum text length,
truncation, pooling, normalization and their evidence. Machine-readable
settings are in [embedding_settings.json](embedding_settings.json).
`embedding/` contains the archived preparation, Qwen/E5/BGE embedding and
agent-aggregation scripts. Their original source checksums are recorded in
[the embedding source manifest](evidence/embedding_source_manifest.json).

The archived arrays are required for the following check. `--archive` points
to the folder containing `moltbook_qwen_embeddings/`.

```bash
python -m analysis.verify_embeddings --archive /path/to/archive
```

This recomputes every deposited Qwen edge cosine and reconstructs 16 agent
vectors per phase from their text vectors. Selected agents span the archived
text-count distribution. It checks phase counts, sampled text normalization
and the phase-to-text-run file references. The sanitized verification report
is deposited in [evidence/embedding_verification.json](evidence/embedding_verification.json).

**Activity strata**

Both endpoints of each unordered connected pair contribute to the activity
quantiles. Duplicate cut points are removed. Values equal to a cut point
enter the higher group (`searchsorted(..., side="right")`). Pairs are grouped
by the unordered combination of their endpoint groups. Community contrasts
use directed ties, and reciprocity contrasts use unordered pairs. Both use
overlap weights `k_h * (n_h - k_h) / n_h`. These conventions reproduce the
supplied scripts and Supplement S4.
