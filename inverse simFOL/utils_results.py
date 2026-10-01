import pandas as pd
import glob
import os
import re
import numpy as np
from collections import defaultdict


def load_all_pickles(folder_path):

    files = glob.glob(os.path.join(folder_path, "*.pkl"))

    dfs = []

    for f in files:

        try:

            dfs.append(pd.read_pickle(f))

        except Exception as e:

            print(f"Error with {f}: {e}")

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def detect_mode(offsets):

    return "argument" if any("_prem" in k for k in offsets) else "sentence"


def get_block(x, offsets, key, mode):

    if mode == "sentence":

        s, e = offsets[key]

        return x[s:e]

    elif mode == "argument":

        values = []

        for side in ["prem"]:

            s, e = offsets[f"{key}_{side}"]

            values.extend(x[s:e])

        return values


def dominant_indices(values):

    m = len(values)

    if m == 0:

        return set()

    threshold = 1.5 / m

    return {i for i, v in enumerate(values) if v > threshold}


def dominance_score(values):

    m = len(values)

    if m == 0:

        return 0.0

    threshold = 1.5 / m

    return sum(v for v in values if v > threshold)


def high_signature(values):

    return tuple(sorted(dominant_indices(values)))


def symbol_in_clause(symbol, clause):

    return re.search(rf"\b{re.escape(symbol)}\b", clause) is not None


def build_symbol_to_clause_mapping(clauses, predicates, constants):

    symbols = list(predicates) + list(constants)

    mapping = {}

    for i, sym in enumerate(symbols):

        mapping[i] = [j for j, c in enumerate(clauses) if symbol_in_clause(sym, c)]

    return mapping


def violates_symbol_clause(c_block, u_block, mapping):

    dom_clauses = dominant_indices(c_block)

    dom_symbols = dominant_indices(u_block)

    for s in dom_symbols:

        if not any(c in dom_clauses for c in mapping.get(s, [])):

            return True

    return False


def is_valid_solution(x, row):

    offsets = row["offsets"]

    mode = detect_mode(offsets)

    marker = "_prem" if mode == "argument" else ""

    for group in [1, 2]:

        c = get_block(x, offsets, f"c{group}", mode)

        u = get_block(x, offsets, f"u{group}", mode)

        clauses = row[f"clauses{str(group)+marker}"]

        predicates = row[f"predicates{str(group)+marker}"]

        constants = row[f"constants{str(group)+marker}"]

        mapping = build_symbol_to_clause_mapping(clauses, predicates, constants)

        if violates_symbol_clause(c, u, mapping):

            return False

    return True


def filter_row(row):

    return [sol for sol in row["solutions"] if is_valid_solution(sol["x"], row)]


def compute_dominance(x, offsets, mode):

    c1 = get_block(x, offsets, "c1", mode)

    c2 = get_block(x, offsets, "c2", mode)

    u1 = get_block(x, offsets, "u1", mode)

    u2 = get_block(x, offsets, "u2", mode)

    clause_score = dominance_score(c1) + dominance_score(c2)

    symbol_score = dominance_score(u1) + dominance_score(u2)

    n_clauses = len(c1) + len(c2)

    n_symbols = len(u1) + len(u2)

    if n_clauses > 0:

        symbol_score *= n_symbols / n_clauses

    if clause_score > symbol_score:

        return "clause"

    elif symbol_score > clause_score:

        return "symbol"

    return "neutral"


def cluster_by_blocks(population, offsets, block_keys, mode):

    clusters = defaultdict(list)

    for x in population:

        sig = tuple(
            high_signature(get_block(x, offsets, key, mode)) for key in block_keys
        )

        clusters[sig].append(x)

    return clusters


def hierarchical_clustering(population, offsets):

    mode = detect_mode(offsets)

    groups = {"clause": [], "symbol": [], "neutral": []}

    for x in population:

        d = compute_dominance(x, offsets, mode)

        groups[d].append(x)

    final_clusters = []

    def build_clusters(primary_keys, secondary_keys, group_name):

        lvl1 = cluster_by_blocks(groups[group_name], offsets, primary_keys, mode)

        for sig1, sols1 in lvl1.items():

            lvl2 = cluster_by_blocks(sols1, offsets, secondary_keys, mode)

            for sig2, sols2 in lvl2.items():

                final_clusters.append(
                    {
                        "type": group_name,
                        "primary": sig1,
                        "secondary": sig2,
                        "solutions": sols2,
                        "count": len(sols2),
                    }
                )

    build_clusters(["c1", "c2"], ["u1", "u2"], "clause")

    build_clusters(["u1", "u2"], ["c1", "c2"], "symbol")

    for primary, secondary, name in [
        (["c1", "c2"], ["u1", "u2"], "neutral_c_then_s"),
        (["u1", "u2"], ["c1", "c2"], "neutral_s_then_c"),
    ]:

        lvl1 = cluster_by_blocks(groups["neutral"], offsets, primary, mode)

        for sig1, sols1 in lvl1.items():

            lvl2 = cluster_by_blocks(sols1, offsets, secondary, mode)

            for sig2, sols2 in lvl2.items():

                final_clusters.append(
                    {
                        "type": name,
                        "primary": sig1,
                        "secondary": sig2,
                        "solutions": sols2,
                        "count": len(sols2),
                    }
                )

    return final_clusters


def compute_clusters(row, population):

    if not population:

        return None

    return hierarchical_clustering([sol["x"] for sol in population], row["offsets"])


def hierarchical_stats(clusters, solutions_with_scores):

    score_map = {tuple(sol["x"]): sol["score"] for sol in solutions_with_scores}

    stats = {}

    by_type = defaultdict(list)

    for c in clusters:

        by_type[c["type"]].append(c)

    for t, cls in by_type.items():

        all_solutions = [tuple(x) for c in cls for x in c["solutions"]]

        scores = [score_map[x] for x in all_solutions]

        lvl1 = defaultdict(list)

        for c in cls:

            lvl1[c["primary"]].extend(c["solutions"])

        stats[t] = {
            "n_solutions": len(all_solutions),
            "score_mean": float(np.mean(scores)),
            "lvl1": {
                "n_clusters": len(lvl1),
                "size_mean": float(np.mean([len(v) for v in lvl1.values()])),
            },
            "lvl2": {
                "n_clusters": len(cls),
                "size_mean": float(np.mean([c["count"] for c in cls])),
            },
        }

    return stats


def compute_stats(row, population):

    if not population:

        return None

    offsets = row["offsets"]

    clusters = hierarchical_clustering([sol["x"] for sol in population], offsets)

    return hierarchical_stats(clusters, population)


def aggregate_mean_stats(df, col, round_digits=2):

    agg = defaultdict(lambda: defaultdict(list))

    ALL_TYPES = [
        "clause",
        "symbol",
        "neutral_c_then_s",
        "neutral_s_then_c",
    ]

    for row_stats in df[col]:

        if row_stats is None:

            for t in ALL_TYPES:

                agg[t]["n_solutions"].append(0.0)

            continue

        for t in ALL_TYPES:

            s = row_stats.get(t)

            if s is None:

                agg[t]["n_solutions"].append(0.0)

                continue

            agg[t]["n_solutions"].append(s["n_solutions"])

            agg[t]["lvl1_n_clusters"].append(s["lvl1"]["n_clusters"])

            agg[t]["lvl1_size_mean"].append(s["lvl1"]["size_mean"])

            agg[t]["lvl2_n_clusters"].append(s["lvl2"]["n_clusters"])

            agg[t]["lvl2_size_mean"].append(s["lvl2"]["size_mean"])

    result = {}

    for t, values in agg.items():

        result[t] = {
            k: float(round(np.mean(v), round_digits)) for k, v in values.items()
        }

    return result


def explain_cluster(cluster, row, marker="_prem"):

    if cluster["type"] == "clause":

        c1_sig, c2_sig = cluster["primary"]

        u1_sig, u2_sig = cluster["secondary"]

    else:

        u1_sig, u2_sig = cluster["primary"]

        c1_sig, c2_sig = cluster["secondary"]

    clauses1 = [row[f"clauses1{marker}"][i] for i in c1_sig]

    clauses2 = [row[f"clauses2{marker}"][i] for i in c2_sig]

    symbols1 = row[f"predicates1{marker}"] + row[f"constants1{marker}"]

    symbols2 = row[f"predicates2{marker}"] + row[f"constants2{marker}"]

    predicates_constants1 = [symbols1[i] for i in u1_sig]

    predicates_constants2 = [symbols2[i] for i in u2_sig]

    return {
        "dominant_clauses1": clauses1,
        "dominant_clauses2": clauses2,
        "dominant_symbols1": predicates_constants1,
        "dominant_symbols2": predicates_constants2,
    }


def explain_cluster(cluster, row):

    explained = []

    for sol in cluster["solutions"]:

        idx = next(
            i for i, s in enumerate(row["solutions"]) if np.allclose(s["x"], sol)
        )

        exp = explain_solution(sol, row)

        exp["solution_index"] = idx

        exp["score"] = row["solutions"][idx]["score"]

        explained.append(exp)

    return {
        "type": cluster["type"],
        "count": cluster["count"],
        "primary": cluster["primary"],
        "secondary": cluster["secondary"],
        "solutions": explained,
    }


def explain_solution(solution, row):

    offsets = row["offsets"]

    mode = detect_mode(offsets)

    c1 = [round(x, 2) for x in get_block(solution, offsets, "c1", mode)]

    c2 = [round(x, 2) for x in get_block(solution, offsets, "c2", mode)]

    u1 = [round(x, 2) for x in get_block(solution, offsets, "u1", mode)]

    u2 = [round(x, 2) for x in get_block(solution, offsets, "u2", mode)]

    symbols1 = row["predicates1_prem"] + row["constants1_prem"]

    symbols2 = row["predicates2_prem"] + row["constants2_prem"]

    return {
        "clauses1": list(zip(row["clauses1_prem"], c1)),
        "clauses2": list(zip(row["clauses2_prem"], c2)),
        "symbols1": list(zip(symbols1, u1)),
        "symbols2": list(zip(symbols2, u2)),
    }


def explain_cluster_weights(cluster, row):

    return {
        "type": cluster["type"],
        "count": cluster["count"],
        "primary": cluster["primary"],
        "secondary": cluster["secondary"],
        "solutions": [explain_solution(sol, row) for sol in cluster["solutions"]],
    }


def alpha_stats(cluster):

    alphas = [sol[-1] for sol in cluster["solutions"]]

    return {
        "mean": round(np.mean(alphas), 2),
        "std": round(np.std(alphas), 2),
        "min": round(np.min(alphas), 2),
        "max": round(np.max(alphas), 2),
        "values": [round(a, 2) for a in alphas],
    }
