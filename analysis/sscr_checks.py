"""Two checks added for the SSCR version, run on the deposited cleaned edge lists.

1. Strictly positive frequency baseline: f+ = log(1+c) / log(1+c_max).
2. Placebo that permutes similarity only among pairs with comparable endpoint activity.

Usage:  python sscr_checks.py PATH_TO_REPOSITORY [OUTPUT_FOLDER]
The metric code, partitions and placebo seeds are the repository's own
(semantic_decomposition.metrics / .run). Requires numpy, pandas, scipy, igraph, pyarrow, psutil.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))

from semantic_decomposition.data import KEYS                      # noqa: E402
from semantic_decomposition.metrics import Network                # noqa: E402
from semantic_decomposition.run import PRIMARY, placebo_seed      # noqa: E402

DRAWS = 100
STRATA_SEED = 20261227
PHASES = ("early", "development")
# Mean similarity of uniformly sampled non-edges, from homophily_results.csv
nonedge = (pd.read_csv(REPO / "materials/results/homophily_results.csv")
           .query("population == 'uniform_non_edges'").set_index("phase").non_edge_mean)


def shares(obs, placebo):
    for k in PRIMARY:
        a, b, o = (obs[m][k] for m in "ABO")
        mean, sd = placebo[k].mean(), placebo[k].std(ddof=1)
        yield dict(metric=k, frequency=a, hybrid=b, offset=o, placebo_mean=mean, placebo_sd=sd,
                   total_change=b - a, offset_share=(o - a) / (b - a), residual=b - mean,
                   residual_share=(b - mean) / (b - a), residual_over_sd=(b - mean) / sd,
                   placebo_draws=len(placebo))


descriptive, positive, stratified = [], [], []
for phase in PHASES:
    edges = (pd.read_parquet(REPO / f"materials/results/canonical_edges_{phase}.parquet")
             .sort_values(KEYS).reset_index(drop=True))
    net = Network(edges)
    m = len(edges)
    log_count = np.log1p(edges["count"].to_numpy(float))
    main = {k: net.metrics(net.weights(k), rank=False) for k in "ABO"}

    f, s = net.frequency.mean(), np.average(net.semantic, weights=net.counts)
    excess = s - nonedge[phase]
    reciprocal = net.counts[net.dyad] == 2
    descriptive.append(dict(
        phase=phase, agents=net.n, directed_edges=m, zero_frequency_share=(net.frequency == 0).mean(),
        mean_frequency_weight=f, mean_similarity=s, offset_to_frequency_ratio=s / f,
        offset_path_position=s / (s + f), offset_path_position_excess_similarity=excess / (excess + f),
        binary_reciprocity=reciprocal.mean(), mean_similarity_reciprocal=net.semantic[net.dyad][reciprocal].mean(),
        mean_similarity_one_way=net.semantic[net.dyad][~reciprocal].mean(), max_reply_count=int(edges["count"].max())))

    # 1. strictly positive baseline
    edges_pos = edges.copy()
    edges_pos["frequency"] = log_count / log_count.max()
    pos = Network(edges_pos)
    for partition in ("redetected_on_positive_baseline", "main_analysis_partition"):
        if partition == "main_analysis_partition":
            pos.reference, pos.reference_within = net.reference, net.reference_within
        obs = {k: pos.metrics(pos.weights(k), rank=False) for k in "ABO"}
        placebo = pd.DataFrame([pos.metrics(pos.weights("P", .5, placebo_seed(phase, d)), rank=False)
                                for d in range(DRAWS)])
        for row in shares(obs, placebo):
            k = row["metric"]
            positive.append(dict(phase=phase, partition=partition,
                                 baseline_floor=np.log(2) / log_count.max(), **row,
                                 minmax_frequency=main["A"][k], minmax_hybrid=main["B"][k],
                                 share_of_main_change_from_baseline_alone=
                                 (obs["A"][k] - main["A"][k]) / (main["B"][k] - main["A"][k])))

    # 2. activity-stratified placebo
    activity = {
        "degree": np.bincount(net.u_src, minlength=net.n) + np.bincount(net.u_dst, minlength=net.n),
        "replies_written": np.bincount(net.src, edges["count"].to_numpy(float), minlength=net.n)}
    for name, x in activity.items():
        for bins in (10, 20):
            ends = np.concatenate([x[net.u_src], x[net.u_dst]])
            cuts = np.unique(np.quantile(ends, np.linspace(0, 1, bins + 1)[1:-1]))
            i, j = (np.searchsorted(cuts, x[v], side="right") for v in (net.u_src, net.u_dst))
            stratum = np.minimum(i, j) * 100 + np.maximum(i, j)
            order = np.argsort(stratum, kind="stable")
            draws = []
            for d in range(DRAWS):
                key = np.random.default_rng([STRATA_SEED, d, bins]).random(len(stratum))
                scores = np.empty_like(net.semantic)
                scores[order] = net.semantic[np.lexsort((key, stratum))]
                draws.append(net.metrics(net.weights("B", scores=scores), rank=False))
            for row in shares(main, pd.DataFrame(draws)):
                stratified.append(dict(phase=phase, activity=name, bins=bins,
                                       strata=len(np.unique(stratum)), **row))

for name, rows in (("descriptive", descriptive), ("positive_baseline", positive),
                   ("activity_stratified_placebo", stratified)):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print(name, len(rows))
