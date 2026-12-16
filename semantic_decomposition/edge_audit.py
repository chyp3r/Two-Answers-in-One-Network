"""Count zero-frequency edges and compare binary reply-graph definitions."""
import argparse

import numpy as np
import pandas as pd

from .data import ARCHIVE, KEYS, PHASES, aggregate, read_canonical_edges, write_table

POST = "reply_to_post"
COMMENT = "reply_to_comment"


def binary_reciprocity(phase, definition, edges):
    directed = pd.MultiIndex.from_frame(edges[KEYS])
    reverse = pd.MultiIndex.from_arrays([directed.get_level_values(1), directed.get_level_values(0)])
    reciprocal_edges = int(directed.isin(reverse).sum())
    return dict(
        phase=phase,
        definition=definition,
        directed_edges=len(directed),
        reciprocal_directed_edges=reciprocal_edges,
        binary_reciprocity_percent=100 * reciprocal_edges / len(directed) if len(directed) else np.nan,
    )


def reply_type_comparison(phase, edges):
    event_file = ARCHIVE / "data" / "temporal_splits" / PHASES[phase] / "interactions.parquet"
    events = pd.read_parquet(event_file, columns=[*KEYS, "interaction_type"])
    if not events.interaction_type.isin([POST, COMMENT]).all():
        raise ValueError(f"Unexpected interaction types in {event_file}")
    kept = events.merge(edges[KEYS], on=KEYS, validate="many_to_one")
    counts = kept.groupby([*KEYS, "interaction_type"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[POST, COMMENT], fill_value=0)
    expected = edges.set_index(KEYS)["count"].reindex(counts.index)
    if len(counts) != len(edges) or not np.array_equal(counts.sum(axis=1), expected):
        raise ValueError(f"Reply counts do not reproduce the canonical edges for {phase}")

    post_only = aggregate(kept.loc[kept.interaction_type.eq(POST)])
    return [
        dict(**binary_reciprocity(phase, "all_direct_replies", edges),
             reply_to_post_events=int(counts[POST].sum()), reply_to_comment_events=int(counts[COMMENT].sum())),
        dict(**binary_reciprocity(phase, "top_level_post_comments_only", post_only),
             reply_to_post_events=int(counts[POST].sum()), reply_to_comment_events=0),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reply-types", action="store_true",
                        help="also compare reply definitions using the archived per-phase events")
    args = parser.parse_args()
    floor_rows, comparison_rows = [], []
    for phase in PHASES:
        edges = read_canonical_edges(phase)
        if edges.empty or not np.isfinite(edges.frequency).all():
            raise ValueError(f"Expected a nonempty, finite frequency series for {phase}")
        zeros = int(edges.frequency.eq(0).sum())
        floor_rows.append(dict(phase=phase, directed_edges=len(edges), zero_frequency_edges=zeros,
                               zero_frequency_percent=100 * zeros / len(edges),
                               minimum_raw_reply_count=int(edges["count"].min())))
        if args.reply_types:
            comparison_rows.extend(reply_type_comparison(phase, edges))

    write_table(floor_rows, "audit", "zero_frequency_edges")
    print(pd.DataFrame(floor_rows).to_string(index=False))
    if args.reply_types:
        write_table(comparison_rows, "audit", "binary_reciprocity_by_reply_type")
        print(pd.DataFrame(comparison_rows).to_string(index=False))


if __name__ == "__main__":
    main()
