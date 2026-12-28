"""Figures for the SSCR manuscript and supplement, drawn from deposited result tables.

Usage:  python make_figures.py PATH_TO_REPOSITORY
Reads   REPOSITORY/materials/results/*.csv and analysis/results/*.csv (from sscr_checks.py).
Writes  ../figures/*.pdf and ../supplement_figures/*.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]).resolve() / "materials/results"
OWN = HERE / "results"
MAIN, SUPP = HERE.parent / "figures", HERE.parent / "supplement_figures"
for folder in (MAIN, SUPP):
    folder.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
    "lines.linewidth": 1.4, "mathtext.default": "regular"})
PHASES = {"early": "Early", "development": "Development"}
# Dark/mid/light steps plus distinct markers, so the figures survive greyscale printing.
BLUE, ORANGE, GREY, BLACK = "#1F5A8A", "#C8651B", "#7A7A7A", "#222222"
STYLE = {"early": dict(color=BLUE, marker="o", ls="-"), "development": dict(color=ORANGE, marker="s", ls="--")}
MODELS = {"A": "Frequency", "B": "Hybrid", "O": "Offset", "P": "Placebo"}
METRICS = {"reciprocity": "Weighted reciprocity", "modularity_common": "Modularity",
           "isolation_common": "Isolation gap", "s_core_exact": "Strength core"}


def table(name):
    return pd.read_csv(R / f"{name}.csv")


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    if "--png" in sys.argv:
        (HERE / "preview").mkdir(exist_ok=True)
        fig.savefig(HERE / "preview" / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=130)
    plt.close(fig)


sweep, everything = table("sensitivity_sweep"), table("decomposition_all_metrics")
desc = pd.read_csv(OWN / "descriptive.csv").set_index("phase")
pos = pd.read_csv(OWN / "positive_baseline.csv")


def figure_1_average():
    """Isolation gap of the combined network, computed from the gaps of its two ingredients."""
    answers = pd.read_csv(OWN / "two_answers.csv").query("communities == 'main'").set_index("phase")
    limits = pd.read_csv(OWN / "limits_of_text.csv").set_index("phase")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained", sharey=True)
    g = np.linspace(0, 1, 401)
    for ax, (phase, title) in zip(axes, PHASES.items()):
        a, m = answers.loc[phase], limits.loc[phase]
        share = g * m.mean_text / ((1 - g) * m.mean_contact + g * m.mean_text)
        b = a.between_equal
        between = (1 - share) * a.between_contact + share * a.between_text
        gap = (1 - between) / (1 - b) / (between / b)
        ax.axhspan(.9, m.ceiling_on_text_ratio, color="#E9EDF1", zorder=0)
        ax.axhline(m.ceiling_on_text_ratio, color=GREY, lw=1, ls=":")
        ax.plot(g, gap, color=BLUE)
        ax.plot([0], [a.ratio_contact], ls="none", marker="o", ms=6, color=BLUE, clip_on=False, zorder=4)
        ax.plot([.5], [a.ratio_combined], ls="none", marker="D", ms=6, color=ORANGE, zorder=4)
        ax.plot([1], [a.ratio_text], ls="none", marker="s", ms=6, color=BLACK, clip_on=False, zorder=4)
        ax.annotate("Contact alone", (0, a.ratio_contact), xytext=(8, -2), textcoords="offset points", fontsize=8, va="center")
        ax.annotate("Equal mixture", (.5, a.ratio_combined), xytext=(0, 9), textcoords="offset points", fontsize=8, ha="center")
        ax.annotate("Text alone", (1, a.ratio_text), xytext=(-2, 9), textcoords="offset points", fontsize=8, ha="right")
        ax.text(.98, m.ceiling_on_text_ratio + .04, "Conditional ceiling", fontsize=8, ha="right", va="bottom", color="#555555")
        ax.set(title=title, xlabel="Nominal weight of similarity, γ", xlim=(-.02, 1.02), ylim=(.9, 2.8))
        ax.set_xticks([0, .25, .5, .75, 1])
    axes[0].set_ylabel("Isolation gap")
    save(fig, MAIN, "Figure1_average_of_two")


def figure_3_residuals():
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.35), layout="constrained")
    for ax, (metric, title) in zip(axes, METRICS.items()):
        for phase, name in PHASES.items():
            g = sweep.query("metric == @metric and phase == @phase and gamma > 0").sort_values("gamma")
            band = np.vstack([g.B - g.P_mean - (g.B - g.reference_q975), (g.B - g.reference_q025) - (g.B - g.P_mean)])
            shift = -.02 if phase == "early" else .02
            ax.errorbar(g.gamma + shift, g.B - g.P_mean, yerr=np.abs(band), ms=4, capsize=2, elinewidth=.9,
                        label=name, **STYLE[phase])
        ax.axhline(0, color=BLACK, lw=.8)
        ax.set_title(title)
        ax.set_xticks([.25, .5, .75, 1], [".25", ".50", ".75", "1"])
        ax.set_xlim(.15, 1.1)
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[0].set_ylabel("Hybrid minus placebo mean")
    fig.supxlabel("Nominal weight of similarity, $\\gamma$", fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=2)
    save(fig, SUPP, "FigureS2_mixture_weights")


def points(ax, metric, xlabels=True):
    for phase, name in PHASES.items():
        row = everything.query("metric == @metric and phase == @phase").iloc[0]
        dx = -.1 if phase == "early" else .1
        st = {k: v for k, v in STYLE[phase].items() if k != "ls"}
        ax.plot(np.arange(4) + dx, [row.A, row.B, row.O, row.P_mean], ls="none", ms=5, label=name, **st)
        ax.vlines(3 + dx, row.reference_q025, row.reference_q975, color=st["color"], lw=1.6)
    ax.set_xticks(range(4), list(MODELS.values()))
    ax.set_xlim(-.45, 3.45)


def grid(metrics, titles, folder, name, cols=2, height=2.2):
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.5, height * rows + .3), layout="constrained", squeeze=False)
    for ax, m, t in zip(axes.flat, metrics, titles):
        points(ax, m)
        ax.set_title(t)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=2)
    save(fig, folder, name)


def communities():
    """Shares of weight between communities, and the differences in similarity themselves."""
    share = pd.read_csv(OWN / "two_answers.csv").query("communities == 'main'").set_index("phase")
    within = pd.read_csv(OWN / "similarity_within_communities.csv")
    returned = pd.read_csv(OWN / "conditional_similarity_difference.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained", width_ratios=(1.15, 1.25))
    rows = [("none", "all ties"), ("connections", "similar connections"), ("replies_written", "similar replies written")]
    heights = [6.2, 5.2, 4.2, 2.2, 1.2, .2]
    for phase, name in PHASES.items():
        st = {k: v for k, v in STYLE[phase].items() if k != "ls"}
        dx = -.08 if phase == "early" else .08
        left.plot(np.arange(4) + dx, [100 * share.loc[phase, f"between_{m}"] for m in ("contact", "text", "combined", "equal")],
                  ls="none", ms=6, label=name, **st)
        x = [d.query("phase == @phase and matched_on == @r and groups in (0, 10)").difference.iloc[0]
             for d in (within, returned) for r, _ in rows]
        right.plot(x, np.array(heights) - 2 * dx, ls="none", ms=6, **st)
    left.set(xlim=(-.5, 3.5), ylim=(30, 70), ylabel="Weight between communities (%)")
    left.set_xticks(range(4), ["Frequency", "Text", "Hybrid", "Equal\nties"])
    left.set_title("a  Two answers and their mixture")
    right.axvline(0, color=BLACK, lw=.8)
    right.set(xlim=(-.004, .072), ylim=(-.6, 7.7), xlabel="Difference in mean cosine similarity")
    right.set_yticks(heights, [r for _, r in rows] * 2)
    right.text(0.001, 7.15, "Within minus between communities", fontsize=8, fontweight="bold", va="center")
    right.text(0.001, 3.15, "Reciprocated minus one-way ties", fontsize=8, fontweight="bold", va="center")
    right.set_title("b  Similarity compared directly")
    h, l = left.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=2)
    save(fig, MAIN, "Figure2_communities_and_similarity")


def degrees():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), layout="constrained", sharey=True)
    for phase, name in PHASES.items():
        d = table(f"degree_distributions_{phase}").query("population == 'historical'")
        for ax, col, title in zip(axes, ("in_degree", "out_degree"), ("In-degree", "Out-degree")):
            v = np.sort(d[col].to_numpy())
            v = v[v > 0]
            x, first = np.unique(v, return_index=True)
            ax.plot(x, (len(v) - first) / len(d), ls="none", ms=2.5, label=name,
                    **{k: s for k, s in STYLE[phase].items() if k != "ls"})
            ax.set(xscale="log", yscale="log", xlabel=f"{title} k")
            ax.set_title(title)
    axes[0].set_ylabel("Share of agents with degree ≥ k")
    axes[0].legend(markerscale=2)
    save(fig, SUPP, "FigureS1_degree_distributions")


def windows():
    d = table("equal_window_robustness")
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.5), layout="constrained")
    for ax, (metric, title) in zip(axes, METRICS.items()):
        g = d.loc[d.metric.eq(metric)].set_index("phase").reindex(list(PHASES))
        for i, (part, name, c, hatch) in enumerate((("total_change", "Total change", "#BDBDBD", ""),
                                                    ("offset_component", "Offset", ORANGE, ""),
                                                    ("assignment_residual", "Assignment residual", BLUE, "///"))):
            ax.bar(np.arange(2) + (i - 1) * .27, g[part], .26, color=c, hatch=hatch, edgecolor="white", label=name, lw=0)
        ax.axhline(0, color=BLACK, lw=.8)
        ax.set_xticks([0, 1], ["Early", "Dev."])
        ax.set_title(title)
    axes[0].set_ylabel("Change from Frequency")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3)
    save(fig, SUPP, "FigureS3_matched_windows")


def diffusion():
    d = table("diffusion_comparisons").query("design == 'corrected'")
    order = {"uniform": "Uniform", "A": "Frequency", "O": "Offset", "P": "Placebo", "B": "Hybrid"}
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.7), layout="constrained")
    for ax, (phase, metric) in zip(axes.flat, [(p, m) for p in PHASES for m in ("depth", "reach")]):
        k = 100 if metric == "reach" else 1
        for i, (policy, g) in enumerate(d.query("phase == @phase and metric == @metric").groupby("seed_policy")):
            g = g.set_index("model").reindex(list(order))
            x, c = np.arange(5) + (i - .5) * .2, (BLUE, ORANGE)[i]
            ax.vlines(x, g.trial_q025 * k, g.trial_q975 * k, color=c, lw=1.2)
            ax.plot(x, g["mean"] * k, ls="none", marker="os"[i], ms=5, color=c, label="Seeds by " + {
                "frequency_strength": "frequency strength", "unweighted_out_degree": "unweighted out-degree"}.get(
                policy, policy.replace("_", " ")))
        ax.set_xticks(range(5), list(order.values()))
        ax.set_title(f"{PHASES[phase]}: " + ("reach (% of agents)" if metric == "reach" else "depth (rounds)"))
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=2)
    save(fig, SUPP, "FigureS7_diffusion")


def structural_null():
    s = table("null_model_statistics").query("policy == 'independent_weight_shuffle'")
    names = {"reciprocity": "Weighted reciprocity", "modularity_common": "Modularity (fixed)",
             "rich_club_historical_mean": "Mean rich-club weight"}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.9), layout="constrained", sharex=True, sharey=True)
    for ax, (phase, title) in zip(axes, PHASES.items()):
        g = s.loc[s.phase.eq(phase)].set_index("metric").reindex(list(names)[::-1])
        ax.barh(list(names.values())[::-1], g.z, color=BLUE, height=.55)
        ax.set_title(title)
        ax.set_xlabel("Standardised effect vs. structural null")
    save(fig, SUPP, "FigureS8_structural_null")


def paths():
    d = table("path_comparisons")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), layout="constrained")
    for ax, metric, title in zip(axes, ("weighted_average_path", "weighted_path_scaled"),
                                 ("All edges, regularised distance", "Positive-frequency edges, rescaled")):
        for phase, name in PHASES.items():
            r = d.query("phase == @phase and metric == @metric").iloc[0]
            dx = -.1 if phase == "early" else .1
            st = {k: v for k, v in STYLE[phase].items() if k != "ls"}
            ax.plot(np.arange(4) + dx, [r.A, r.B, r.O, r.P_mean], ls="none", ms=5, label=name, **st)
            ax.vlines(3 + dx, r.reference_q025, r.reference_q975, color=st["color"], lw=1.6)
        ax.set_xticks(range(4), list(MODELS.values()))
        ax.set_title(title)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean weighted distance")
    axes[0].legend(loc="upper right")
    save(fig, SUPP, "FigureS9_weighted_paths")


if __name__ == "__main__":
    figure_1_average()
    figure_3_residuals()
    grid(["modularity_common", "modularity_independent", "isolation_common", "isolation_independent"],
         ["Modularity, partition fixed", "Modularity, partition re-detected",
          "Isolation gap, partition fixed", "Isolation gap, partition re-detected"], SUPP, "FigureS4_partition_design")
    communities()
    degrees()
    grid(["pagerank_tau", "eigenvector_tau"], ["PageRank", "Eigenvector centrality"], SUPP, "FigureS5_centrality_agreement")
    grid(["clustering", "s_core_exact"], ["Weighted clustering", "Exact strength core"], SUPP, "FigureS6_clustering_core")
    windows()
    diffusion()
    structural_null()
    paths()
