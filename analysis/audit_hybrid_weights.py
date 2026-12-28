"""Audit a combined tie weight W = (1 - g) * f + g * S on a list of observed ties.

f is the log reply count rescaled to 0-1 (or a contact weight that you supply) and S is a non-negative,
symmetric similarity score. For each measure that is a share of weight, the script reports the value for
contact alone, for similarity alone, for the combined weight, and for a constant in place of similarity.
The combined value is an average of the first two, with the effective share of similarity as its weight.

The script describes the ties it is given. It does not shuffle, detect communities, match on activity,
sample unconnected pairs or assess prediction. Requires Python, numpy and pandas.

Usage
    python audit_hybrid_weights.py ties.csv [--gamma 0.5] [--unrelated 0.57]

Columns of ties.csv (one row per directed tie)
    source, target, similarity          required
    count  or  frequency                one is required; frequency takes precedence
    source_group, target_group          optional fixed group labels; adds measures of division

--unrelated is the mean similarity of unconnected pairs. With it, the script reports a conditional reference ceiling 1 / unrelated, valid only if mean between-group similarity
is at least that reference; with labels, reports whether the observed grouping satisfies it.
"""
import argparse

import numpy as np
import pandas as pd


def audit(ties, gamma=0.5, unrelated=None):
    """Return the audit as a dictionary. `ties` is a data frame with the columns above."""
    required = {"source", "target", "similarity"}
    if not required <= set(ties.columns) or not ({"count", "frequency"} & set(ties.columns)):
        raise ValueError("Required: source, target, similarity and count or frequency")
    if ties.empty or ties[["source", "target"]].isna().any().any():
        raise ValueError("Nonempty directed tie list with nonmissing endpoints required")
    if not 0 < gamma <= 1:
        raise ValueError("gamma must be above 0 and at most 1")
    if unrelated is not None and not 0 < unrelated <= 1:
        raise ValueError("unrelated must be above 0 and at most 1")
    if (ties.source == ties.target).any() or ties.duplicated(["source", "target"]).any():
        raise ValueError("Remove self-ties and keep one row per directed tie")
    s = ties.similarity.to_numpy(float)
    if "frequency" in ties:
        f = ties.frequency.to_numpy(float)
    else:
        counts = ties["count"].to_numpy(float)
        if not np.isfinite(counts).all() or (counts <= 0).any() or (counts != np.floor(counts)).any():
            raise ValueError("Observed counts must be positive finite integers")
        x = np.log1p(counts)
        if x.max() == x.min():
            raise ValueError("Min-max scaling is undefined for constant counts; supply a justified frequency scale")
        f = (x - x.min()) / (x.max() - x.min())
    if not (np.isfinite(f).all() and np.isfinite(s).all()) or (f < 0).any() or (s < 0).any() or (s > 1).any():
        raise ValueError("Weights must be finite and non-negative; similarity must be in [0, 1]")

    if not np.isfinite(f.sum()) or not np.isfinite(s.sum()) or f.sum() <= 0 or s.sum() <= 0:
        raise ValueError("Both component totals must be finite and positive")

    # match each tie with its reverse
    names = pd.Index(pd.unique(pd.concat([ties.source, ties.target])))
    i, j, n = names.get_indexer(ties.source), names.get_indexer(ties.target), len(names)
    code, reverse = i.astype(np.int64) * n + j, j.astype(np.int64) * n + i
    order = np.argsort(code)
    place = np.minimum(np.searchsorted(code[order], reverse), len(code) - 1)
    returned = code[order][place] == reverse
    partner = np.where(returned, order[place], 0)
    if not np.allclose(s[returned], s[partner[returned]], atol=2e-6, rtol=0):
        raise ValueError("Similarity must be the same in both directions of a pair")

    networks = {"frequency": f, "similarity": s, "offset": (1 - gamma) * f + gamma * s.mean(), "hybrid": (1 - gamma) * f + gamma * s}
    share = gamma * s.mean() / ((1 - gamma) * f.mean() + gamma * s.mean())
    uniform = 1 / len(f)
    level = np.abs(f / f.sum() - uniform).sum() / 2
    placement = np.abs(s / s.sum() - uniform).sum() / 2
    # Count endpoints without positive frequency strength; isolated nodes not in the tie list are not counted.
    strength = np.bincount(i, weights=f, minlength=n) + np.bincount(j, weights=f, minlength=n)
    def difference(mask):
        return float(s[mask].mean() - s[~mask].mean()) if mask.any() and (~mask).any() else float("nan")

    out = {
        "directed ties": len(f),
        "accounts on observed ties": n,
        "accounts without positive frequency strength": int((strength == 0).sum()),
        "share of accounts without positive frequency strength": (strength == 0).mean(),
        "share of ties at zero frequency": (f == 0).mean(),
        "mean frequency weight": f.mean(),
        "standard deviation of frequency weight": f.std(),
        "mean similarity": s.mean(),
        "standard deviation of similarity": s.std(),
        "nominal weight of similarity": gamma,
        "effective share of similarity": share,
        "nominal weight that gives equal shares": f.mean() / (f.mean() + s.mean()),
        "weight moved by the average": share * level,
        "weight then moved by the actual scores": share * placement,
        "largest departure of similarity from equal ties, any grouping": placement,
        "placement-to-offset redistribution ratio": placement / level if level > 0 else float("nan"),
        "strongest tie relative to weakest, frequency plus average": networks["offset"].max() / networks["offset"].min(),
        "share of ties returned": returned.mean(),
        "similarity, returned minus one-way ties": difference(returned),
    }
    for name, w in networks.items():
        out[f"weighted reciprocity, {name}"] = np.minimum(w, w[partner])[returned].sum() / w.sum()
    group_cols = {"source_group", "target_group"}
    if group_cols & set(ties.columns) and not group_cols <= set(ties.columns):
        raise ValueError("Supply both group columns or neither")
    if group_cols <= set(ties.columns):
        if ties[["source_group", "target_group"]].isna().any().any():
            raise ValueError("Group labels cannot be missing")
        labels = pd.concat([ties[["source", "source_group"]].set_axis(["node", "group"], axis=1),
                            ties[["target", "target_group"]].set_axis(["node", "group"], axis=1)])
        if (labels.groupby("node", sort=False)["group"].nunique() > 1).any():
            raise ValueError("Each node must have a single fixed group label")
        across = (ties.source_group != ties.target_group).to_numpy()
        out["share of ties across groups"] = across.mean()
        out["similarity, within minus across groups"] = difference(~across)
        for name, w in networks.items():
            out[f"share of weight across groups, {name}"] = w[across].sum() / w.sum()
            out[f"within-to-between ratio, {name}"] = (w[~across].mean() / w[across].mean()
                                                       if across.any() and (~across).any() and w[across].sum() > 0 else float("nan"))
        bf = out["share of weight across groups, frequency"]
        for name, endpoint in (("offset", across.mean()), ("hybrid", s[across].sum() / s.sum())):
            # NaN means there is no strict interior crossing of the 50% threshold.
            crossing = (0.5 - bf) / (endpoint - bf) if min(bf, endpoint) < 0.5 < max(bf, endpoint) else float("nan")
            out[f"effective share at E-I zero, {name}"] = crossing
            out[f"nominal gamma at E-I zero, {name}"] = crossing * f.mean() / ((1 - crossing) * s.mean() + crossing * f.mean())
        if "count" in ties:
            counts = ties["count"].to_numpy(float)
            if not np.isfinite(counts).all() or (counts <= 0).any() or (counts != np.floor(counts)).any():
                raise ValueError("Observed counts must be positive finite integers")
            out["share of raw replies across groups"] = counts[across].sum() / counts.sum()
    if unrelated is not None:
        out["conditional reference ceiling (requires between-group mean >= reference)"] = 1 / unrelated
        if group_cols <= set(ties.columns):
            out["between-group similarity mean"] = s[across].mean() if across.any() else float("nan")
            out["ceiling condition met (1=yes, 0=no)"] = int(s[across].mean() >= unrelated) if across.any() and (~across).any() else float("nan")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ties")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--unrelated", type=float)
    args = parser.parse_args()
    for key, value in audit(pd.read_csv(args.ties), args.gamma, args.unrelated).items():
        print(f"{key:<66}{value:>12.4g}")
