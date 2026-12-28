"""Exact descriptive quantities for communities (Table 5, Figure 2, Tables S8 and S9).

No shuffles, no simulation, no tests and no new communities: the communities are those already used
in the paper, reproduced with the repository's own code and seed.

1. Share of weight on ties between communities in the Frequency, Offset and Hybrid networks (an earlier form of Table S9; see two_answers.py):
   for the main communities, for the main communities without single-agent communities, and for the
   communities detected on the positive frequency scale (those of Table S6).
2. Mean similarity of ties within and between communities, overall and within activity groups.

Usage:  python community_quantities.py PATH_TO_REPOSITORY
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path(__file__).resolve().parent)]
from audit_hybrid_weights import audit                            # noqa: E402
from semantic_decomposition.data import KEYS                      # noqa: E402
from semantic_decomposition.metrics import Network                # noqa: E402

RESULTS = Path(sys.argv[1]).resolve() / "materials/results"
OUT = Path(__file__).resolve().parent / "results"
published = pd.read_csv(RESULTS / "decomposition_primary.csv").query("metric == 'isolation_common'").set_index("phase")
shares, contrasts = [], []
for phase in ("early", "development"):
    edges = pd.read_parquet(RESULTS / f"canonical_edges_{phase}.parquet").sort_values(KEYS).reset_index(drop=True)
    net = Network(edges)
    across = ~net.reference_within
    s = net.semantic[net.dyad]
    ties = pd.DataFrame(dict(source=net.src, target=net.dst, count=edges["count"], similarity=s,
                             source_group=net.reference[net.src], target_group=net.reference[net.dst]))
    size = np.bincount(net.reference)[net.reference]
    x = np.log1p(edges["count"].to_numpy(float))
    positive = net.partition(x / x.max())
    strength = sum(np.bincount(v, net.frequency, minlength=net.n) for v in (net.src, net.dst))
    agents = dict(agents=net.n, agents_without_any_weight=int((strength == 0).sum()),
                  single_agent_communities=int((size == 1).sum()), largest_count=int(edges["count"].max()))
    versions = (("main", net.reference, np.full(len(s), True), net.frequency),
                ("main, communities of two or more agents", net.reference, (size[net.src] > 1) & (size[net.dst] > 1), net.frequency),
                ("detected on the positive scale", positive, np.full(len(s), True), x / x.max()))
    for name, group, keep, frequency in versions:
        a = audit(ties.assign(source_group=group[net.src], target_group=group[net.dst], frequency=frequency)
                  .drop(columns="count")[keep])
        row = dict(phase=phase, communities=name, ties=int(keep.sum()), ties_between=a["share of ties across groups"],
                   replies_between=edges["count"].to_numpy(float)[keep & (group[net.src] != group[net.dst])].sum()
                   / edges["count"].to_numpy(float)[keep].sum(),
                   **{f"weight_between_{m}": a[f"share of weight across groups, {m}"] for m in ("frequency", "offset", "hybrid")},
                   similarity_within_minus_between=a["similarity, within minus across groups"],
                   strongest_to_weakest_offset=a["strongest tie relative to weakest, frequency plus average"], **agents)
        if name == "main":                                        # must give the isolation gaps of Table 3
            b = row["ties_between"]
            for m, column in (("frequency", "A"), ("offset", "O"), ("hybrid", "B")):
                w = row[f"weight_between_{m}"]
                assert np.isclose((1 - w) / (1 - b) / (w / b), published.loc[phase, column], rtol=1e-9)
        shares.append(row)

    sd, raw = s.std(), s[~across].mean() - s[across].mean()
    contrasts.append(dict(phase=phase, matched_on="none", groups=0, within=s[~across].mean(), between=s[across].mean(),
                          difference=raw, difference_in_sd=raw / sd))
    activity = {"connections": np.bincount(net.u_src, minlength=net.n) + np.bincount(net.u_dst, minlength=net.n),
                "replies_written": np.bincount(net.src, edges["count"].to_numpy(float), minlength=net.n)}
    for name, x in activity.items():
        for bins in (10, 20):
            ends = np.concatenate([x[net.u_src], x[net.u_dst]])
            cuts = np.unique(np.quantile(ends, np.linspace(0, 1, bins + 1)[1:-1]))
            i, j = (np.searchsorted(cuts, x[v], side="right") for v in (net.src, net.dst))
            _, h = np.unique(np.minimum(i, j) * 100 + np.maximum(i, j), return_inverse=True)
            n_h, k_h, sum_h = np.bincount(h), np.bincount(h, ~across), np.bincount(h, s)
            inside = np.bincount(h, s * ~across)
            overlap = k_h * (n_h - k_h) / n_h
            within = (inside - k_h * sum_h / n_h).sum() / overlap.sum()
            contrasts.append(dict(phase=phase, matched_on=name, groups=bins, difference=within, difference_in_sd=within / sd))
for frame, name in ((shares, "weight_between_communities"), (contrasts, "similarity_within_communities")):
    frame = pd.DataFrame(frame)
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(frame.T.to_string() if name.startswith("weight") else frame.to_string(index=False), "\n")
