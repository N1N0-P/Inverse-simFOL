import torch
import re
import random
import torch.nn.functional as F

device = torch.device("cpu")


def parse_literal(literal):

    match = re.match(r"([A-Za-z0-9_]+)\(([^()]*)\)", literal)

    if not match:

        raise ValueError(f"Invalid literal: {literal}")

    predicate = match.group(1)

    args = tuple(a.strip() for a in match.group(2).split(","))

    return (predicate, args)


def build_instances(clauses):

    instances = set()

    for c in clauses:

        literal = parse_literal(c)

        clause = frozenset({literal})

        instances.add(clause)

    return frozenset(instances)


def convert_clause_weights(clause_weights):

    new_weights = {}

    for clause_str, weight in clause_weights.items():

        literal = parse_literal(clause_str)

        clause = frozenset({literal})

        new_weights[clause] = weight

    return new_weights


def split_union_weights(union_weights):

    predicate_weights = []

    constant_weights = []

    for typ, key, value in union_weights:

        if typ == "predicate":

            predicate_weights.append((key, value))

        elif typ == "constant":

            constant_weights.append((key, value))

    return predicate_weights, constant_weights


def build_weighted_structure(
    clauses, clause_weights, union_weights, predicates, constants
):

    instances = build_instances(clauses)

    clause_weights = convert_clause_weights(clause_weights)

    predicate_weights, constant_weights = split_union_weights(union_weights)

    predicate_weights = {key: value for key, value in predicate_weights}

    constant_weights = {key: value for key, value in constant_weights}

    return {
        "instances": instances,
        "clause_weights": clause_weights,
        "predicate_weights": predicate_weights,
        "constant_weights": constant_weights,
    }


def build_embeddings_lookup(row):

    embeddings = {}

    for c, e in zip(row.clauses1, row.embeddings_clauses1):

        embeddings[c] = e

    for c, e in zip(row.clauses2, row.embeddings_clauses2):

        embeddings[c] = e

    for p, e in zip(row.predicates1, row.embeddings_predicates1):

        embeddings[p] = e

    for p, e in zip(row.predicates2, row.embeddings_predicates2):

        embeddings[p] = e

    for c, e in zip(row.constants1, row.embeddings_constants1):

        embeddings[c] = e

    for c, e in zip(row.constants2, row.embeddings_constants2):

        embeddings[c] = e

    return embeddings


def build_similarity_matrix(row, device):

    embeddings_lookup = build_embeddings_lookup(row)

    symbols = sorted(
        list(set(row.predicates1 + row.predicates2 + row.constants1 + row.constants2))
    )

    symbol_to_idx = {s: i for i, s in enumerate(symbols)}

    E = torch.stack([embeddings_lookup[s].to(device) for s in symbols])

    E = F.normalize(E, dim=1)

    Sim = E @ E.T

    return Sim, symbol_to_idx


def build_embeddings_lookup_argument(row, suffix):

    embeddings = {}

    for c, e in zip(
        getattr(row, f"clauses1{suffix}"), getattr(row, f"embeddings_clauses1{suffix}")
    ):

        embeddings[c] = e

    for c, e in zip(
        getattr(row, f"clauses2{suffix}"), getattr(row, f"embeddings_clauses2{suffix}")
    ):

        embeddings[c] = e

    for p, e in zip(
        getattr(row, f"predicates1{suffix}"),
        getattr(row, f"embeddings_predicates1{suffix}"),
    ):

        embeddings[p] = e

    for p, e in zip(
        getattr(row, f"predicates2{suffix}"),
        getattr(row, f"embeddings_predicates2{suffix}"),
    ):

        embeddings[p] = e

    for c, e in zip(
        getattr(row, f"constants1{suffix}"),
        getattr(row, f"embeddings_constants1{suffix}"),
    ):

        embeddings[c] = e

    for c, e in zip(
        getattr(row, f"constants2{suffix}"),
        getattr(row, f"embeddings_constants2{suffix}"),
    ):

        embeddings[c] = e

    return embeddings


def build_similarity_matrix_argument(row, device, suffix):

    embeddings_lookup = build_embeddings_lookup_argument(row, suffix)

    symbols = sorted(
        list(
            set(
                getattr(row, f"predicates1{suffix}")
                + getattr(row, f"predicates2{suffix}")
                + getattr(row, f"constants1{suffix}")
                + getattr(row, f"constants2{suffix}")
            )
        )
    )

    symbol_to_idx = {s: i for i, s in enumerate(symbols)}

    E = torch.stack([embeddings_lookup[s].to(device) for s in symbols])

    E = F.normalize(E, dim=1)

    Sim = E @ E.T

    return Sim, symbol_to_idx
