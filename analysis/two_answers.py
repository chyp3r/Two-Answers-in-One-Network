"""Each combined measure as an average of its value for contact and its value for text (Table 4, Table S9).

No shuffles, no simulation, no tests and no new communities. The communities are those already used in
the paper, reproduced with the repository's own code and seed.

Usage:  python two_answers.py PATH_TO_REPOSITORY
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from semantic_decomposition.data import KEYS                      # noqa: E402
from semantic_decomposition.metrics import Network                # noqa: E402

RESULTS = Path(sys.argv[1]).resolve() / "materials/results"
OUT = Path(__file__).resolve().parent / "results"
primary = pd.read_csv(RESULTS / "decomposition_primary.csv").set_index(["phase", "metric"])
unrelated = (pd.read_csv(RESULTS / "homophily_results.csv").query("population == 'uniform_non_edges'")
             .set_index("phase").non_edge_mean)
rows, general = [], []
for phase in ("early", "development"):
    edges = pd.read_parquet(RESULTS / f"canonical_edges_{phase}.parquet").sort_values(KEYS).reset_index(drop=True)
    net = Network(edges)
    s, f, replies = net.semantic[net.dyad], net.frequency, edges["count"].to_numpy(float)
    x = np.log1p(replies)
    positive = x / x.max()
    size = np.bincount(net.reference)[net.reference]
    everything = np.full(len(s), True)
    several = (size[net.src] > 1) & (size[net.dst] > 1)
    sets = (("main", net.reference, everything, f),
            ("main, communities of two or more agents", net.reference, several, f),
            ("detected on the positive scale", net.partition(positive), everything, positive))

    def reciprocity(w):
        return 2 * np.minimum(w[net.reciprocal_forward], w[net.reciprocal_reverse]).sum() / w.sum()

    for name, label, keep, contact in sets:
        between = (label[net.src] != label[net.dst])[keep]
        c, t, r = contact[keep], s[keep], replies[keep]
        share = t.mean() / (c.mean() + t.mean())                      # effective share of text at equal nominal weights
        row = dict(phase=phase, communities=name, effective_share_of_text=share)
        for kind, w in (("contact", c), ("text", t), ("combined", (c + t) / 2), ("equal", np.ones(len(c))), ("replies", r)):
            row[f"between_{kind}"] = w[between].sum() / w.sum()
            row[f"ratio_{kind}"] = w[~between].mean() / w[between].mean()
        assert np.isclose(row["between_combined"], (1 - share) * row["between_contact"] + share * row["between_text"], rtol=1e-12)
        assert min(row["ratio_contact"], row["ratio_text"]) <= row["ratio_combined"] <= max(row["ratio_contact"], row["ratio_text"])
        row["similarity_within_minus_between"] = t[~between].mean() - t[between].mean()
        if name == "main":
            assert np.isclose(row["ratio_combined"], primary.loc[(phase, "isolation_common"), "B"], rtol=1e-9)
            for kind, w in (("contact", f), ("text", s), ("combined", (f + s) / 2), ("equal", np.ones(len(s))), ("replies", replies)):
                row[f"reciprocity_{kind}"] = reciprocity(w)
            assert np.isclose(row["reciprocity_combined"], primary.loc[(phase, "reciprocity"), "B"], rtol=1e-9)
            assert np.isclose(row["reciprocity_combined"],
                              (1 - share) * row["reciprocity_contact"] + share * row["reciprocity_text"], rtol=1e-9)
        rows.append(row)
    general.append(dict(phase=phase, mean_contact=f.mean(), mean_text=s.mean(),
                        largest_departure_of_text_for_any_grouping=np.abs(s / s.sum() - 1 / len(s)).sum() / 2,
                        similarity_of_unrelated_pairs=unrelated[phase], ceiling_on_text_ratio=1 / unrelated[phase]))
for table, name in ((rows, "two_answers"), (general, "limits_of_text")):
    table = pd.DataFrame(table)
    table.to_csv(OUT / f"{name}.csv", index=False)
    print(table.round(4).T.to_string(), "\n")
