from utils import *


def build_offsets(row):

    predicates1 = unique(row.predicates1)

    predicates2 = unique(row.predicates2)

    constants1 = unique(row.constants1)

    constants2 = unique(row.constants2)

    union1 = [("pred", p) for p in predicates1] + [("const", c) for c in constants1]

    union2 = [("pred", p) for p in predicates2] + [("const", c) for c in constants2]

    sizes = {
        "c1": len(row.clauses1),
        "c2": len(row.clauses2),
        "u1": len(union1),
        "u2": len(union2),
    }

    offsets = {}

    start = 0

    for key, size in sizes.items():

        offsets[key] = (start, start + size)

        start += size

    metadata = {
        "predicates1": predicates1,
        "predicates2": predicates2,
        "constants1": constants1,
        "constants2": constants2,
        "union1": union1,
        "union2": union2,
    }

    return offsets, metadata


def build_metadata_for_suffix(row, suffix):

    predicates1 = getattr(row, f"predicates1{suffix}")

    predicates2 = getattr(row, f"predicates2{suffix}")

    constants1 = getattr(row, f"constants1{suffix}")

    constants2 = getattr(row, f"constants2{suffix}")

    union1 = [("pred", p) for p in predicates1] + [("const", c) for c in constants1]

    union2 = [("pred", p) for p in predicates2] + [("const", c) for c in constants2]

    return {
        "predicates1": predicates1,
        "predicates2": predicates2,
        "constants1": constants1,
        "constants2": constants2,
        "union1": union1,
        "union2": union2,
    }


def build_offsets_argument(row):

    offsets = {}

    metadata = {}

    start = 0

    sizes_prem = {
        "c1_prem": len(row.clauses1_prem),
        "c2_prem": len(row.clauses2_prem),
        "u1_prem": len(row.predicates1_prem) + len(row.constants1_prem),
        "u2_prem": len(row.predicates2_prem) + len(row.constants2_prem),
    }

    metadata["prem"] = build_metadata_for_suffix(row, "_prem")

    for key, size in sizes_prem.items():

        offsets[key] = (start, start + size)

        start += size

    sizes_claim = {
        "c1_claim": len(row.clauses1_claim),
        "c2_claim": len(row.clauses2_claim),
        "u1_claim": len(row.predicates1_claim) + len(row.constants1_claim),
        "u2_claim": len(row.predicates2_claim) + len(row.constants2_claim),
    }

    metadata["claim"] = build_metadata_for_suffix(row, "_claim")

    for key, size in sizes_claim.items():

        offsets[key] = (start, start + size)

        start += size

    offsets["alpha"] = (start, start + 1)

    return offsets, metadata


def extract_weights(x, row, offsets, metadata):

    clause_weights1 = dict(zip(row.clauses1, get_block(x, "c1", offsets)))

    clause_weights2 = dict(zip(row.clauses2, get_block(x, "c2", offsets)))

    union_block1 = get_block(x, "u1", offsets)

    union_block2 = get_block(x, "u2", offsets)

    union1 = metadata["union1"]

    union2 = metadata["union2"]

    weights_union1 = dict(zip(union1, union_block1))

    weights_union2 = dict(zip(union2, union_block2))

    predicate_weights1 = {
        k: weights_union1[("pred", k)] for k in metadata["predicates1"]
    }

    predicate_weights2 = {
        k: weights_union2[("pred", k)] for k in metadata["predicates2"]
    }

    constant_weights1 = {
        k: weights_union1[("const", k)] for k in metadata["constants1"]
    }

    constant_weights2 = {
        k: weights_union2[("const", k)] for k in metadata["constants2"]
    }

    return (
        clause_weights1,
        clause_weights2,
        predicate_weights1,
        predicate_weights2,
        constant_weights1,
        constant_weights2,
    )


def extract_weights_argument(x, row, offsets, metadata, suffix):

    clause_weights1 = dict(
        zip(getattr(row, f"clauses1_{suffix}"), get_block(x, f"c1_{suffix}", offsets))
    )

    clause_weights2 = dict(
        zip(getattr(row, f"clauses2_{suffix}"), get_block(x, f"c2_{suffix}", offsets))
    )

    union_block1 = get_block(x, f"u1_{suffix}", offsets)

    union_block2 = get_block(x, f"u2_{suffix}", offsets)

    weights_union1 = dict(zip(metadata["union1"], union_block1))

    weights_union2 = dict(zip(metadata["union2"], union_block2))

    predicate_weights1 = {
        k: weights_union1[("pred", k)] for k in metadata["predicates1"]
    }

    predicate_weights2 = {
        k: weights_union2[("pred", k)] for k in metadata["predicates2"]
    }

    constant_weights1 = {
        k: weights_union1[("const", k)] for k in metadata["constants1"]
    }

    constant_weights2 = {
        k: weights_union2[("const", k)] for k in metadata["constants2"]
    }

    return (
        clause_weights1,
        clause_weights2,
        predicate_weights1,
        predicate_weights2,
        constant_weights1,
        constant_weights2,
    )


def build_union_weights(predicate_weights, constant_weights):

    return [("predicate", k, v) for k, v in predicate_weights.items()] + [
        ("constant", k, v) for k, v in constant_weights.items()
    ]
