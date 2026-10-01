import torch
import random
import time

from utils import *
from utils_similarity_funcs import *
from individual_encodings import *
from simFOL_funcs import *
from init_top3 import *


def fitness_individual(x, row, model_lambdas, device, unique_symbols, offsets):

    (
        clause_weights1,
        clause_weights2,
        predicate_weights1,
        predicate_weights2,
        constant_weights1,
        constant_weights2,
    ) = extract_weights(x, row, offsets, unique_symbols)

    union_weights1 = build_union_weights(predicate_weights1, constant_weights1)

    union_weights2 = build_union_weights(predicate_weights2, constant_weights2)

    Sim, symbol_to_idx = build_similarity_matrix(row, device)

    weighted_T1 = build_weighted_structure(
        row.clauses1,
        clause_weights1,
        union_weights1,
        row.predicates1,
        row.constants1,
    )

    weighted_T2 = build_weighted_structure(
        row.clauses2,
        clause_weights2,
        union_weights2,
        row.predicates2,
        row.constants2,
    )

    pred = simFormulaSet(
        F1=weighted_T1["instances"],
        F2=weighted_T2["instances"],
        clause_weights1=weighted_T1["clause_weights"],
        clause_weights2=weighted_T2["clause_weights"],
        predicate_weights1=weighted_T1["predicate_weights"],
        predicate_weights2=weighted_T2["predicate_weights"],
        constant_weights1=weighted_T1["constant_weights"],
        constant_weights2=weighted_T2["constant_weights"],
        Sim=Sim,
        symbol_to_idx=symbol_to_idx,
        model_lambdas=model_lambdas,
    )

    return torch.abs(pred - row.score)


def compute_similarity_part(
    row,
    clause_weights1,
    clause_weights2,
    predicate_weights1,
    predicate_weights2,
    constant_weights1,
    constant_weights2,
    model_lambdas,
    device,
    suffix,
):

    union_weights1 = build_union_weights(predicate_weights1, constant_weights1)

    union_weights2 = build_union_weights(predicate_weights2, constant_weights2)

    Sim, symbol_to_idx = build_similarity_matrix_argument(row, device, suffix)

    weighted_T1 = build_weighted_structure(
        clauses=getattr(row, f"clauses1{suffix}"),
        clause_weights=clause_weights1,
        union_weights=union_weights1,
        predicates=getattr(row, f"predicates1{suffix}"),
        constants=getattr(row, f"constants1{suffix}"),
    )

    weighted_T2 = build_weighted_structure(
        clauses=getattr(row, f"clauses2{suffix}"),
        clause_weights=clause_weights2,
        union_weights=union_weights2,
        predicates=getattr(row, f"predicates2{suffix}"),
        constants=getattr(row, f"constants2{suffix}"),
    )

    sim = simFormulaSet(
        F1=weighted_T1["instances"],
        F2=weighted_T2["instances"],
        clause_weights1=weighted_T1["clause_weights"],
        clause_weights2=weighted_T2["clause_weights"],
        predicate_weights1=weighted_T1["predicate_weights"],
        predicate_weights2=weighted_T2["predicate_weights"],
        constant_weights1=weighted_T1["constant_weights"],
        constant_weights2=weighted_T2["constant_weights"],
        Sim=Sim,
        symbol_to_idx=symbol_to_idx,
        model_lambdas=model_lambdas,
    )

    return sim


def fitness_argument(x, row, model_lambdas, device, offsets, meta_prem, meta_claim):

    (
        c1_prem,
        c2_prem,
        p1_prem,
        p2_prem,
        k1_prem,
        k2_prem,
    ) = extract_weights_argument(x, row, offsets, meta_prem, suffix="prem")

    (
        c1_claim,
        c2_claim,
        p1_claim,
        p2_claim,
        k1_claim,
        k2_claim,
    ) = extract_weights_argument(x, row, offsets, meta_claim, suffix="claim")

    s, e = offsets["alpha"]

    alpha = x[s].item()

    alpha = max(0.0, min(1.0, alpha))

    sim_p = compute_similarity_part(
        row,
        c1_prem,
        c2_prem,
        p1_prem,
        p2_prem,
        k1_prem,
        k2_prem,
        model_lambdas,
        device,
        suffix="_prem",
    )

    sim_c = compute_similarity_part(
        row,
        c1_claim,
        c2_claim,
        p1_claim,
        p2_claim,
        k1_claim,
        k2_claim,
        model_lambdas,
        device,
        suffix="_claim",
    )

    pred = alpha * sim_p + (1 - alpha) * sim_c

    return torch.abs(pred - row.score)


def mutate_block(block, step=0.05):

    size = len(block)

    if size <= 1:

        return block

    valid_moves = [
        (i, j)
        for i in range(size)
        if block[i] >= step
        for j in range(size)
        if i != j and block[j] <= 1.0 - step
    ]

    if not valid_moves:

        return block

    i, j = random.choice(valid_moves)

    new_block = block.clone()

    new_block[i] -= step

    new_block[j] += step

    return new_block


def mutate_alpha(alpha, step=0.05):

    delta = random.choice([-step, step])

    new_alpha = alpha + delta

    return torch.clamp(new_alpha, 0.0, 1.0)


def mutate(x, offsets, pm=0.3):

    x = x.clone()

    for key in offsets.keys():

        if random.random() >= pm:

            continue

        if key == "alpha":

            s, e = offsets[key]

            x[s] = mutate_alpha(x[s])

            continue

        block = get_block(x, key, offsets)

        new_block = mutate_block(block)

        set_block(x, offsets, key, new_block)

    return x


def crossover(p1, p2, offsets):

    child = p1.clone()

    for key in offsets.keys():

        if random.random() < 0.5:

            block = get_block(
                p2,
                key,
                offsets,
            )

            set_block(child, offsets, key, block)

    return child


def generate_children(parents, offsets, N_children, PR, PM):

    children = []

    while len(children) < N_children:

        if random.random() < PR:

            p1, p2 = random.sample(parents, 2)

            child = crossover(p1, p2, offsets)

        else:

            child = random.choice(parents).clone()

        child = mutate(child, offsets, pm=PM)

        children.append(child)

    return children


def tournament_selection(population, fitnesses, k):

    selected = []

    N = len(population)

    indices = list(range(N))

    random.shuffle(indices)

    for i in range(0, N, k):

        group = indices[i : i + k]

        best = min(group, key=lambda idx: fitnesses[idx])

        selected.append(population[best])

    return selected


def replacement(population, fitnesses, children, children_fitnesses):

    combined = list(zip(population, fitnesses)) + list(
        zip(children, children_fitnesses)
    )

    combined.sort(key=lambda x: x[1])

    new_pop = [x for x, _ in combined[: len(population)]]

    new_fit = [f for _, f in combined[: len(population)]]

    return new_pop, new_fit


def filter_and_replace_solutions(
    population, fitnesses, offsets, device, epsilon, solutions
):

    new_population = []

    new_fitnesses = []

    for x, f in zip(population, fitnesses):

        if f <= epsilon:

            solutions.append((x.clone(), f.item()))

        else:

            new_population.append(x)

            new_fitnesses.append(f)

    missing = len(population) - len(new_population)

    if missing > 0:

        new_individuals = init_population_structured(missing, offsets, device)

        new_population.extend(new_individuals)

        new_fitnesses.extend([None] * missing)

    return new_population, new_fitnesses, solutions


def genetic_algorithm(
    row,
    model_lambdas,
    device,
    N=100,
    ETAPE_MAX=100,
    PR=0.7,
    PM=0.3,
    TR=0.25,
    epsilon=0.05,
    mode="sentence",
):

    if mode == "sentence":

        offsets, metadata = build_offsets(row)

        def fitness_fn(x):

            return fitness_individual(x, row, model_lambdas, device, metadata, offsets)

    elif mode == "argument":

        offsets = build_offsets_argument(row)[0]

        meta_prem = build_metadata_for_suffix(row, "_prem")

        meta_claim = build_metadata_for_suffix(row, "_claim")

        def fitness_fn(x):

            return fitness_argument(
                x,
                row,
                model_lambdas,
                device,
                offsets,
                meta_prem,
                meta_claim,
            )

    else:

        raise ValueError("mode must be 'sentence' or 'argument'")

    population = init_population_structured(
        N=N,
        offsets=offsets,
        device=device,
        step=0.05,
        full_switch_n=5,
        pool_size=5,
        diversify_final=True,
    )

    if mode == "argument":

        s, e = offsets["alpha"]

        for x in population:

            x[s] = random.choice(torch.linspace(0, 1, 21)).item()

    solutions = []

    for step in range(ETAPE_MAX):

        fitnesses = [fitness_fn(x) for x in population]

        population, fitnesses, solutions = filter_and_replace_solutions(
            population, fitnesses, offsets, device, epsilon, solutions
        )

        fitnesses = [
            f if f is not None else fitness_fn(x) for x, f in zip(population, fitnesses)
        ]

        for x, f in zip(population, fitnesses):

            if f <= epsilon:

                solutions.append((x.clone(), f.item()))

        k_tournament = int(1 / TR)

        parents = tournament_selection(population, fitnesses, k_tournament)

        N_children = int(N * TR)

        children = generate_children(parents, offsets, N_children, PR, PM)

        children_fitnesses = [fitness_fn(x) for x in children]

        population, fitnesses = replacement(
            population, fitnesses, children, children_fitnesses
        )

        if step % 10 == 0:

            print(f"[{step}] best = {min(fitnesses).item():.4f}")

    return solutions, population, offsets
