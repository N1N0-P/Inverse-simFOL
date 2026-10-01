import argparse
import time
import random
import pandas as pd
import torch

from genetic_funcs import *
from utils_results import *


def serialize_solution(sol):

    x, score = sol

    return {"x": x.tolist(), "score": float(score)}


def serialize_offsets(offsets):

    return {k: (int(s), int(e)) for k, (s, e) in offsets.items()}


def set_seed(seed):

    random.seed(seed)

    torch.manual_seed(seed)


class DummyLambda:

    def postional_lambda(self):

        return 0.8


MODE = "sentence"


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chunk-id", type=int, default=0, help="Index of the chunk to be processed"
    )

    parser.add_argument(
        "--n-chunks", type=int, default=1, help="Total number of chunks"
    )

    args = parser.parse_args()

    if MODE == "sentence":

        dataset_path = "path/to/a/sentence/dataset(gemma,qwen or llama)"

        df = pd.read_pickle(dataset_path)

        df = df.rename({"Unnamed: 0": "index"}, axis=1)

        def make_result(row, s, o, t1):

            return {
                "index": row.index,
                "solutions": [serialize_solution(sol) for sol in s],
                "execution_time_min": (time.time() - t1) / 60,
                "offsets": serialize_offsets(o),
            }

    elif MODE == "argument":

        dataset_path = "path/to/genetic_results_argument_example.pkl"

        df = pd.read_pickle(dataset_path)

        def make_result(row, s, o, t1):

            return {
                "index": row.index,
                "solutions": [serialize_solution(sol) for sol in s],
                "execution_time_min": (time.time() - t1) / 60,
                "offsets": serialize_offsets(o),
                "clauses1_prem": row.clauses1_prem,
                "clauses2_prem": row.clauses2_prem,
                "predicates1_prem": row.predicates1_prem,
                "predicates2_prem": row.predicates2_prem,
                "constants1_prem": row.constants1_prem,
                "constants2_prem": row.constants2_prem,
            }

    else:

        raise ValueError("MODE must be 'sentence' or 'argument'")

    n_rows = len(df)

    start = args.chunk_id * n_rows // args.n_chunks

    end = (args.chunk_id + 1) * n_rows // args.n_chunks

    df = df.iloc[start:end]

    model_lambdas = DummyLambda()

    device = torch.device("cpu")

    set_seed(42)

    results = []

    for i, row in enumerate(df.itertuples(index=False), start=1):

        print(f"[Chunk {args.chunk_id}] " f"{i}/{len(df)} " f"(index={row.index})")

        t1 = time.time()

        s, p, o = genetic_algorithm(
            row,
            model_lambdas,
            device,
            N=100,
            ETAPE_MAX=30,
            PR=0.7,
            PM=0.3,
            TR=0.2,
            epsilon=0.05,
            mode=MODE,
        )

        results.append(make_result(row, s, o, t1))

        if i % 5 == 0:

            pd.DataFrame(results).to_pickle(
                f"ResultsGemma\\results_{args.chunk_id:03d}.pkl"
            )

    pd.DataFrame(results).to_pickle(f"ResultsGemma\\results_{args.chunk_id:03d}.pkl")

    print(f"Chunk {args.chunk_id} done.")
