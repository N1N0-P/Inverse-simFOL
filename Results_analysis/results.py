import pandas as pd
import numpy as np
from pprint import pprint

from utils import *

dataset_path = "path/to/a/FOL/dataset"  # (either Gemma/Qwen/Llama dataset.pkl)
dataset = pd.read_pickle(dataset_path)
dataset = dataset.rename({"Unnamed: 0": "index"}, axis=1)

results_path = "path/to/a/results/dir"  # (either Gemma/Qwen/Llama dataset.pkl)
df = load_all_pickles(results_path)


df = df.merge(
    dataset[
        [
            "index",
            "sentence1",
            "sentence2",
            "score",
            "split",
            "sentence1_fol",
            "sentence2_fol",
            "clauses1",
            "predicates1",
            "constants1",
            "clauses2",
            "predicates2",
            "constants2",
        ]
    ],
    on="index",
)


print(df.shape)


df["n_solutions"] = df["solutions"].apply(lambda x: len(x))


df["filtered_solutions"] = df.apply(filter_row, axis=1)

df["n_filtered_solutions"] = df["filtered_solutions"].apply(lambda x: len(x))

df["n_filtered_solutions"].describe(), df.query("n_filtered_solutions == 0").shape


df["hierarchical_stats_filtered"] = df.apply(
    lambda row: compute_stats(
        row, row["filtered_solutions"] if len(row["filtered_solutions"]) > 0 else []
    ),
    axis=1,
)


df["hierarchical_stats_raw"] = df.apply(
    lambda row: compute_stats(
        row, row["solutions"] if len(row["filtered_solutions"]) > 0 else []
    ),
    axis=1,
)


df["hierarchical_stats_wo_coherence"] = df.apply(
    lambda row: compute_stats(
        row, row["solutions"] if len(row["filtered_solutions"]) == 0 else []
    ),
    axis=1,
)


raw_df = df[df["hierarchical_stats_raw"].notna()]

filtered_df = df[df["hierarchical_stats_filtered"].notna()]

wo_coherence_df = df[df["hierarchical_stats_wo_coherence"].notna()]


raw_summary = aggregate_mean_stats(raw_df, "hierarchical_stats_raw")

filtered_summary = aggregate_mean_stats(filtered_df, "hierarchical_stats_filtered")

wo_coherence_summary = aggregate_mean_stats(
    wo_coherence_df, "hierarchical_stats_wo_coherence"
)


print("Without Coherence filter:")

pprint(raw_summary, sort_dicts=False)


print("\nWith Coherence filter:")

pprint(filtered_summary, sort_dicts=False)


print("\nFOL pairs without coherent solutions:")

pprint(wo_coherence_summary, sort_dicts=False)
