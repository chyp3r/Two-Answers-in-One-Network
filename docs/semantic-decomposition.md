# Reproducing the revised Moltbook analysis

Install `requirements.txt` and run commands from the repository root. The
deposited results use Python 3.13.7, igraph 1.0.0, NumPy 2.4.5, pandas 3.0.3,
SciPy 1.17.1, and PyArrow 24.0.0. Use a fresh `MOLTBOOK_OUTPUT_DIR` when changing
the input snapshot or implementation so that checkpoints match the analysis.

## Main comparison and sensitivity sweep

`canonical_edges_early.parquet` and `canonical_edges_development.parquet`
contain one row per phase and directed agent pair. Each row has the phase,
source and target agent IDs, raw reply count, normalized frequency, and cosine.
The revised runner uses the deposited lists in `materials/results/` by
default. A new audit can rebuild the lists under the output directory, where
the runner will read them on subsequent runs.

```bash
python -m semantic_decomposition.edge_audit
python run_revised.py --permutations 1000 --detailed 1000
python run_revised.py --scope sensitivity --permutations 100 --detailed 100
```

Model A uses `f`. Model B uses `(1 − gamma) f + gamma S`. Model O uses the
same mixture with the directed-edge mean of `S` as a constant. For each Model
P draw, the score vector is shuffled across unordered dyads and each dyad
shares its assigned score across its observed directions. The main comparison
uses `gamma = 0.5`. Its inclusive two-sided permutation tests use 1,000
draws per phase. Holm adjustment covers the eight tests for weighted
reciprocity, fixed-partition modularity, fixed-partition isolation gap, and
exact strength core across the two phases. The adjusted values are in the
`p_holm_primary` column of `decomposition_primary.csv`.

## Runs using the deposited edge files

Run the following PowerShell loop. The original runner also uses the deposited
historical edge inputs and can be run with `python run_experiments.py`. Set
`MOLTBOOK_DATA_DIR` to use a different historical edge directory.

```powershell
foreach ($phase in @('early', 'development')) {
    python -m semantic_decomposition.supplementary diffusion --phase $phase --draws 25 --trials 400
    python -m semantic_decomposition.supplementary paths --phase $phase --draws 100 --sources 64
    foreach ($offset in @(100, 400, 700)) {
        python -m semantic_decomposition.supplementary paths --phase $phase --draws 300 --sources 64 --start $offset
    }
    python -m semantic_decomposition.supplementary qap --phase $phase --draws 10000
    python -m semantic_decomposition.supplementary ranks --phase $phase --draws 100
    foreach ($analysis in @('topology', 'paths', 'qap')) {
        python -m semantic_decomposition.historical $analysis --phase $phase
    }
    foreach ($offset in @(0, 125, 250, 375)) {
        python -m semantic_decomposition.structural_null --phase $phase --draws 125 --start $offset
    }
}
python -m semantic_decomposition.structural_null
```

### Render figures from saved results

```powershell
$env:MOLTBOOK_OUTPUT_DIR = Join-Path (Get-Location) 'output/from-deposited-results'
New-Item -ItemType Directory -Force $env:MOLTBOOK_OUTPUT_DIR | Out-Null
Copy-Item materials/audit,materials/results,materials/reproducibility -Destination $env:MOLTBOOK_OUTPUT_DIR -Recurse -Force
python -m semantic_decomposition.figures
python -m semantic_decomposition.reporting
```

## Runs using the source archive

The deposited CSVs contain results from these analyses. Rebuilding them takes
additional inputs from the study archive. Set `MOLTBOOK_ARCHIVE_DIR` to the
directory containing `data/`, `moltbook_qwen_embeddings/`,
`moltbook_e5_embeddings/`, and `moltbook_bge_m3_embeddings/`. The repository
deposit starts at cleaned edges and derived outputs. The event-level archive,
raw post and comment text, and complete embedding arrays remain in the
original study archive.

| Analysis | Additional inputs |
| --- | --- |
| Edge rebuild and reply-type audit | Phase `data/temporal_splits/<phase>/interactions.parquet`; edge rebuild also uses Qwen3 phase agent embeddings and archived Qwen3 semantic-edge reference tables |
| Encoder robustness and homophily | Qwen3, E5 and BGE-M3 phase agent embedding matrices and their index Parquets for encoder robustness; Qwen3 phase embeddings for homophily |
| Equal-duration windows | Phase interactions, Qwen3 text embeddings and partitioned index, and archived Qwen3 phase semantic-edge reference tables |
| Archived temporal directional score | Qwen3 agent embeddings for both phases |
| Archived bridge-content probe | Original bridge input edge snapshot and the archive's phase interaction and content Parquets |

```powershell
$env:MOLTBOOK_ARCHIVE_DIR = '<path to archived moltbook_project>'
Remove-Item Env:MOLTBOOK_OUTPUT_DIR -ErrorAction SilentlyContinue
python -m semantic_decomposition.data
python -m semantic_decomposition.edge_audit --reply-types
foreach ($phase in @('early', 'development')) {
    foreach ($analysis in @('encoders', 'homophily', 'windows')) {
        python -m semantic_decomposition.supplementary $analysis --phase $phase
    }
}
python -m semantic_decomposition.diagnostics --hash
python scripts/run_bridge_content_probe.py --edge-dir '<original bridge edge snapshot>' --data-dir "$env:MOLTBOOK_ARCHIVE_DIR/data"
```

The diagnostics command expects the phase QAP results from the previous
section. The archived bridge comparisons and temporal proxy are exploratory.
The historical Sybil implementation in `models/sybil_attack.py` is retained.
Exact Scenario A–E reproduction remains unverified because the archived
scenario definitions and run settings could not be matched. See the
[`experiment_inventory.csv`](../materials/audit/experiment_inventory.csv) for
the status of each analysis.
