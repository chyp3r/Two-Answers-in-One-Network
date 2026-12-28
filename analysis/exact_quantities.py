"""Exact descriptive quantities reported in the paper. No shuffles, no simulation and no tests.

1. Share of total weight reassigned from Frequency to Offset and from Offset to Hybrid (Supplement S2).
2. Difference in mean similarity between reciprocated and one-way ties: overall, averaged
   within activity groups (Table 5), and in excess of its exact expectation under shuffling
   within those groups (Supplement S4, Proposition 8).

Usage:  python exact_quantities.py PATH_TO_REPOSITORY
Reads   REPOSITORY/materials/results/canonical_edges_*.parquet. Requires numpy, pandas, pyarrow.
Activity groups are formed exactly as in sscr_checks.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]).resolve() / "materials/results"
OUT = Path(__file__).resolve().parent / "results"
GAMMA = 0.5
weights, contrasts = [], []
for phase in ("early", "development"):
    e = pd.read_parquet(REPO / f"canonical_edges_{phase}.parquet")
    names = pd.Index(pd.unique(e[["source_agent", "target_agent"]].to_numpy().ravel()))
    n_agents = len(names)
    src, dst = names.get_indexer(e.source_agent), names.get_indexer(e.target_agent)
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    code, inverse, count = np.unique(lo.astype(np.int64) * n_agents + hi, return_inverse=True, return_counts=True)
    u, v = code // n_agents, code % n_agents
    s = np.bincount(inverse, e.semantic.to_numpy(float)) / count      # one score per unordered pair
    reciprocated = count == 2
    n, k = len(s), reciprocated.sum()
    sd = s[inverse].std()                                             # over directed ties

    f, sim = e.frequency.to_numpy(float), s[inverse]
    p_f, p_s, p_u = f / f.sum(), sim / sim.sum(), 1 / len(f)
    lam = GAMMA * sim.mean() / ((1 - GAMMA) * f.mean() + GAMMA * sim.mean())
    level, placement = lam * np.abs(p_f - p_u).sum() / 2, lam * np.abs(p_s - p_u).sum() / 2
    a = np.log(2) / np.log(1 + e["count"].max())
    position = a / (a + (1 - a) * f.mean())
    weights.append(dict(phase=phase, reassigned_by_level=level, reassigned_by_placement=placement,
                        ratio=placement / level, ratio_on_positive_scale=placement / level / (1 - position)))

    raw = s[reciprocated].mean() - s[~reciprocated].mean()
    contrasts.append(dict(phase=phase, matched_on="none", groups=0, difference=raw, difference_in_sd=raw / sd,
                          excess_over_expectation=raw, excess_share=1.0))
    activity = {"connections": np.bincount(u, minlength=n_agents) + np.bincount(v, minlength=n_agents),
                "replies_written": np.bincount(src, e["count"].to_numpy(float), minlength=n_agents)}
    for name, x in activity.items():
        for bins in (10, 20):
            ends = np.concatenate([x[u], x[v]])
            cuts = np.unique(np.quantile(ends, np.linspace(0, 1, bins + 1)[1:-1]))
            i, j = (np.searchsorted(cuts, x[w], side="right") for w in (u, v))
            _, h = np.unique(np.minimum(i, j) * 100 + np.maximum(i, j), return_inverse=True)
            n_h, k_h, sum_h = np.bincount(h), np.bincount(h, reciprocated), np.bincount(h, s)
            expected = (k_h * sum_h / n_h).sum()
            above = s[reciprocated].sum() - expected                  # sum over groups of w_h * D_h
            w = k_h * (n_h - k_h) / n_h                               # overlap weights
            within = above / w.sum()
            excess = above * n / (k * (n - k))
            contrasts.append(dict(phase=phase, matched_on=name, groups=bins, difference=within,
                                  difference_in_sd=within / sd,
                                  excess_over_expectation=excess, excess_share=excess / raw,
                                  reciprocated_pairs_in_groups_with_both_types=k_h[(k_h > 0) & (k_h < n_h)].sum() / k))
for frame, name in ((weights, "weight_reassignment"), (contrasts, "conditional_similarity_difference")):
    frame = pd.DataFrame(frame)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(frame.to_string(index=False), "\n")
