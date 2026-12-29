
# Two Answers in One Network:

Code and research data for the revised Moltbook reply-network analysis by
Gökdeniz Kuruca, Sude Yıldırım, and Engin Demir. The revision compares frequency
weights (A), the observed frequency–cosine mixture (B), a constant semantic
offset (O), and a dyad-symmetric semantic placebo (P) on the same directed edges.

## Directed edges

An edge `i → j` records that agent `i` replied to content authored by agent
`j`. A top-level comment (`reply_to_post`) targets the post author. A nested
reply (`reply_to_comment`) targets the immediate parent comment's author. Within
each phase, the pipeline sums distinct replies across both types by ordered
agent pair. It excludes missing endpoint IDs, self-loops, and pairs without a
finite cosine from the phase-specific embeddings. The phase boundary is
2026-02-22 00:00 UTC.

| Phase | Cleaned edges | Edges with zero normalized frequency | Binary reciprocity, both types | Binary reciprocity, top-level only |
| --- | ---: | ---: | ---: | ---: |
| Early | 138,466 | 108,141 (78.10%) | 7.72% | 0.90% |
| Development | 419,127 | 282,975 (67.52%) | 22.16% | 3.58% |

The frequency term is the phase-wise min–max scaling of `log1p(count)`.
One reply was the minimum in both phases, so those pairs have zero frequency
weight and remain present in the common edge set. Binary reciprocity counts
each directed edge with an observed reverse edge and divides by the number
of directed edges. Both estimates retain the same phase and cleaning rules.
Adding replies to comments permits return ties within a thread. Published
estimates also depend on the observation window and crawl coverage.
[Top-level comment graph in *Let There Be Claws*](https://arxiv.org/html/2602.20044v1#S4)

## Files

| Location | Contents |
| --- | --- |
| [`analysis/`](analysis/) | Final SSCR analysis scripts, submitted result tables, reproduction checks, and documented text embedding settings |
| [`semantic_decomposition/`](semantic_decomposition/) | Models O and P, dyad-level placebo, Holm correction, and robustness analyses |
| [`materials/results/canonical_edges_early.parquet`](materials/results/canonical_edges_early.parquet) and [`materials/results/canonical_edges_development.parquet`](materials/results/canonical_edges_development.parquet) | Cleaned directed edge lists with raw counts, normalized frequency, and cosine |
| [`materials/results/decomposition_primary.csv`](materials/results/decomposition_primary.csv), [`decomposition_all_metrics.csv`](materials/results/decomposition_all_metrics.csv), and [`placebo_distributions.csv`](materials/results/placebo_distributions.csv) | Primary estimates, all metrics, and individual placebo draws |
| [`materials/audit/`](materials/audit/) | Edge audit, zero-frequency counts, reply-type reciprocity, and the analysis inventory |
| [`materials/results/`](materials/results/) | Tables and draws for structural nulls, weight sensitivity, paths, diffusion, QAP, encoder agreement, homophily, equal-duration windows, rank normalization, and archived comparisons |
| [`materials/historical/`](materials/historical/) and [`materials/reproducibility/`](materials/reproducibility/) | Historical edge inputs, random seeds, and path-sampling inputs |

The [file inventory](docs/materials-inventory.md) lists each deposited data and
result file. The [manuscript text](docs/manuscript-revisions.md) gives the
methods and availability passages for the submission.

## Reproduce

Use Python 3.11 or later. Install the dependencies and run the checks from the
repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m semantic_decomposition.edge_audit
python run_revised.py --permutations 1000 --detailed 1000
python run_revised.py --scope sensitivity --permutations 100 --detailed 100
```

The revised runner reads the deposited canonical lists and writes to
`output/revised_semantic_decomposition/`. The [reproduction guide](docs/semantic-decomposition.md)
documents the robustness commands, saved outputs, and input requirements for
the analyses that start from the original event, text, or embedding archive.
