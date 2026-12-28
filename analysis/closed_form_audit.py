"""Closed-form quantities reported in the paper (Tables 4 and 5, Supplement S2).

No resampling and no text or network data: only arithmetic on the summary values in results/.
similarity_spread.csv is copied from the repository table encoder_anisotropy.csv.
Usage: python closed_form_audit.py
"""
from pathlib import Path
import math
import pandas as pd

RES = Path(__file__).resolve().parent / "results"
desc = pd.read_csv(RES / "descriptive.csv").set_index("phase")
spread = pd.read_csv(RES / "similarity_spread.csv").set_index("phase")
GAMMA = 0.5
rows = []
for phase, x in desc.iterrows():
    f, s, r = x.mean_frequency_weight, x.mean_similarity, x.binary_reciprocity
    diff = x.mean_similarity_reciprocal - x.mean_similarity_one_way
    sd = spread.matched_edge_sd[phase]
    a = math.log(2) / math.log(1 + x.max_reply_count)   # weight of a single reply on the positive scale
    f_pos = a + (1 - a) * f
    w, w_pos = (1 - GAMMA) * f + GAMMA * s, (1 - GAMMA) * f_pos + GAMMA * s
    lam = GAMMA * s / w
    rows.append(dict(phase=phase, effective_share=lam, gamma_for_equal_shares=f / (f + s),
                     positive_scale_position=a / f_pos, similarity_difference=diff, difference_in_sd=diff / sd,
                     r_times_one_minus_r=r * (1 - r),
                     hybrid_minus_offset_minmax=GAMMA / w * r * (1 - r) * diff,
                     hybrid_minus_offset_positive=GAMMA / w_pos * r * (1 - r) * diff,
                     weight_moved_by_offset_at_least=lam * x.zero_frequency_share,
                     weight_moved_by_placement_at_most=lam * sd / (2 * s)))
out = pd.DataFrame(rows).set_index("phase").T
out.to_csv(RES / "closed_form_audit.csv")
print(out.round(4).to_string())
