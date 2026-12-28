# Verification of the supplied SSCR analysis

The analysis files in the outer SSCR archive and its nested submission ZIP
match byte for byte. The seven submitted scripts and eleven supplied CSV
tables are preserved in this directory. Their source checksums are in
`evidence/supplied_analysis_manifest.json`.

| Check | Result |
| --- | --- |
| Full positive-baseline and activity-stratified runs | Passed, 1,200 placebo draws across both phases and all supplied designs |
| Regenerated result CSVs | All 10 match the supplied tables within rtol 1e-8 and atol 1e-10 |
| Supplied similarity-spread table | Matches the deposited Qwen encoder audit |
| Main and supplementary figures | All 11 regenerated and visually inspected |
| Standalone audit on both complete edge populations | Reciprocity and isolation gaps match the repository metric implementation |
| Invalid inputs to standalone audit | All eight checked cases rejected |
| Existing repository tests | All 15 passed |
| Canonical Qwen cosine values | All 557,593 edge values reproduce exactly from the archived phase arrays |
| Phase-specific agent averaging | 16 agents per phase checked against 107,001 constituent text vectors, maximum coordinate error 8.35e-7 |
| Input filtering | Three-character threshold, whitespace stripping, author and timestamp filters checked |
| Submitted source code checksums | Preserved |
| Names and personal paths in `analysis/` | Checked for the three authors, institution, repository username and personal absolute paths |

The full table/figure report is in `evidence/analysis_verification.json`.
Embedding results are in `evidence/embedding_verification.json`. The
verification environment is recorded separately from the historical
encoding environment.

The numerical analysis used Python 3.12.10 and igraph 1.0.0. Figure
generation used Python 3.13.7 and Matplotlib 3.10.9. Both environments use
the supplied scripts. The initial numerical environment lacked Matplotlib,
so the figure command was rerun in the installed plotting environment.

The archived encoding logs confirm 512-token limits and link the phase
arrays to that text run. Historical model revision hashes and tokenizer-side
defaults were not recorded in those logs. Available cached model revisions
and a current Qwen tokenizer inspection are documented explicitly in
`EMBEDDING_SETTINGS.md`. The proposed Supplement addition is in
`supplement_embedding_settings.tex`.
