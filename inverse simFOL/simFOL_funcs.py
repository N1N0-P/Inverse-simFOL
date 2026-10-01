import torch
import torch.nn.functional as F
from typing import Tuple, List, FrozenSet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def safe_sort_clause(c: FrozenSet[Tuple[str, Tuple[str, ...]]]) -> List:

    return sorted(list(c), key=lambda lit: (lit[0], lit[1]))


def sim_sbert_normalized(e1, e2):

    return F.cosine_similarity(e1, e2, dim=0)


def sim_symbol(s1, s2, Sim, symbol_to_idx):

    return Sim[symbol_to_idx[s1], symbol_to_idx[s2]]


def pointwise_similarity_flat(
    args1,
    args2,
    Sim,
    symbol_to_idx,
    model_lambdas,
):

    device = Sim.device

    if len(args1) == 0 or len(args2) == 0:

        return torch.tensor(0.0, device=device)

    try:

        idx1 = torch.tensor([symbol_to_idx[a] for a in args1], device=device)

        idx2 = torch.tensor([symbol_to_idx[a] for a in args2], device=device)

    except:

        raise ValueError

    Sim_sub = Sim[idx1][:, idx2]

    min_len = min(len(args1), len(args2))

    sim_pos = Sim_sub.diagonal()[:min_len].mean()

    best_row = torch.max(Sim_sub, dim=1).values

    best_col = torch.max(Sim_sub, dim=0).values

    sim_unordered = torch.cat([best_row, best_col]).mean()

    return (
        model_lambdas.postional_lambda() * sim_pos
        + (1 - model_lambdas.postional_lambda()) * sim_unordered
    )


def pointwise_similarity_weighted(
    args1,
    args2,
    weights1,
    weights2,
    Sim,
    symbol_to_idx,
    model_lambdas,
):

    device = Sim.device

    if len(args1) == 0 or len(args2) == 0:

        return torch.tensor(0.0, device=device)

    idx1 = torch.tensor([symbol_to_idx[a] for a in args1], device=device)

    idx2 = torch.tensor([symbol_to_idx[a] for a in args2], device=device)

    Sim_sub = Sim[idx1][:, idx2]

    w1 = torch.stack([weights1.get(a, torch.tensor(0.0, device=device)) for a in args1])

    w2 = torch.stack([weights2.get(a, torch.tensor(0.0, device=device)) for a in args2])

    importance = w1[:, None] * w2[None, :]

    min_len = min(len(args1), len(args2))

    pos_sim = Sim_sub.diagonal()[:min_len]

    pos_imp = importance.diagonal()[:min_len]

    if pos_imp.sum() > 0:

        sim_pos = (pos_sim * pos_imp).sum() / pos_imp.sum()

    else:

        sim_pos = torch.tensor(0.0, device=device)

    best_idx = torch.argmax(Sim_sub, dim=1)

    best_sim = Sim_sub[torch.arange(len(args1)), best_idx]

    best_imp = importance[torch.arange(len(args1)), best_idx]

    sim_u1 = best_sim * best_imp

    w_u1 = best_imp

    best_idx = torch.argmax(Sim_sub, dim=0)

    best_sim = Sim_sub[best_idx, torch.arange(len(args2))]

    best_imp = importance[best_idx, torch.arange(len(args2))]

    sim_u2 = best_sim * best_imp

    w_u2 = best_imp

    sim_unordered = torch.cat([sim_u1, sim_u2])

    weights_unordered = torch.cat([w_u1, w_u2])

    if weights_unordered.sum() > 0:

        sim_unordered = sim_unordered.sum() / weights_unordered.sum()

    else:

        sim_unordered = torch.tensor(0.0, device=device)

    return (
        model_lambdas.postional_lambda() * sim_pos
        + (1 - model_lambdas.postional_lambda()) * sim_unordered
    )


def simLiteral_flat(
    obj1,
    obj2,
    Sim,
    symbol_to_idx,
    model_lambdas,
):

    pred1, args1 = obj1

    pred2, args2 = obj2

    sim_pred = Sim[
        symbol_to_idx[pred1],
        symbol_to_idx[pred2],
    ]

    try:

        sim_args = pointwise_similarity_flat(
            list(args1),
            list(args2),
            Sim,
            symbol_to_idx,
            model_lambdas,
        )

    except:

        raise ValueError

    score = 0.5 * sim_pred + 0.5 * sim_args

    return score


def simLiteral(
    obj1,
    obj2,
    predicate_weights1,
    predicate_weights2,
    constant_weights1,
    constant_weights2,
    Sim,
    symbol_to_idx,
    model_lambdas,
):

    device = Sim.device

    pred1, args1 = obj1

    pred2, args2 = obj2

    idx_pred1 = symbol_to_idx[pred1]

    idx_pred2 = symbol_to_idx[pred2]

    sim_pred = Sim[idx_pred1, idx_pred2]

    w_pred1 = predicate_weights1.get(pred1, torch.tensor(0.0, device=device))

    w_pred2 = predicate_weights2.get(pred2, torch.tensor(0.0, device=device))

    imp_pred = w_pred1 * w_pred2

    num = sim_pred * imp_pred

    denom = imp_pred

    sim_args = pointwise_similarity_weighted(
        args1,
        args2,
        constant_weights1,
        constant_weights2,
        Sim,
        symbol_to_idx,
        model_lambdas,
    )

    if len(args1) == 0 or len(args2) == 0:

        total_weight_pos = torch.tensor(0.0, device=device)

        total_weight_unordered = torch.tensor(0.0, device=device)

    else:

        idx1 = torch.tensor([symbol_to_idx[a] for a in args1], device=device)

        idx2 = torch.tensor([symbol_to_idx[a] for a in args2], device=device)

        Sim_sub = Sim[idx1][:, idx2]

        w1 = torch.stack(
            [constant_weights1.get(a, torch.tensor(0.0, device=device)) for a in args1]
        )

        w2 = torch.stack(
            [constant_weights2.get(a, torch.tensor(0.0, device=device)) for a in args2]
        )

        importance = w1[:, None] * w2[None, :]

        min_len = min(len(args1), len(args2))

        pos_imp = importance.diagonal()[:min_len]

        total_weight_pos = pos_imp.sum()

        best_idx1 = torch.argmax(Sim_sub, dim=1)

        best_imp1 = importance[torch.arange(len(args1)), best_idx1]

        best_idx2 = torch.argmax(Sim_sub, dim=0)

        best_imp2 = importance[best_idx2, torch.arange(len(args2))]

        total_weight_unordered = best_imp1.sum() + best_imp2.sum()

    total_weight_param = (
        model_lambdas.postional_lambda() * total_weight_pos
        + (1 - model_lambdas.postional_lambda()) * total_weight_unordered
    )

    num = num + sim_args * total_weight_param

    denom = denom + total_weight_param

    if denom > 0:

        return num / denom

    else:

        return torch.tensor(0.0, device=device)


def generalized_tversky_similarity(
    X, Y, sim, alpha=0.5, beta=0.5, p=1.0, agg=torch.max
):

    if len(X) == 0 or len(Y) == 0:

        return torch.tensor(0.0, device=device)

    match_X = []

    for x in X:

        sims = torch.stack([sim(x, y) ** p for y in Y])

        match_X.append(agg(sims))

    match_Y = []

    for y in Y:

        sims = torch.stack([sim(x, y) ** p for x in X])

        match_Y.append(agg(sims))

    match_X = torch.stack(match_X)

    match_Y = torch.stack(match_Y)

    A = (match_X.sum() + match_Y.sum()) / 2

    B = (1 - match_X).sum()

    C = (1 - match_Y).sum()

    denom = A + alpha * B + beta * C

    return A / denom if denom > 0 else torch.tensor(0.0, device=device)


def simFormulaSet(
    F1,
    F2,
    clause_weights1,
    clause_weights2,
    predicate_weights1,
    predicate_weights2,
    constant_weights1,
    constant_weights2,
    Sim,
    symbol_to_idx,
    model_lambdas,
):

    sum_preds = (
        torch.stack(list(predicate_weights1.values())).sum()
        + torch.stack(list(predicate_weights2.values())).sum()
    )

    sum_consts = (
        torch.stack(list(constant_weights1.values())).sum()
        + torch.stack(list(constant_weights2.values())).sum()
    )

    diff = 2 - sum_preds - sum_consts

    epsilon = 1e-4

    diff = 0.0 if abs(diff) < epsilon else diff

    all_clauses1 = sorted(F1, key=safe_sort_clause)

    all_clauses2 = sorted(F2, key=safe_sort_clause)

    flat_similarities = {}

    for c1 in all_clauses1:

        for c2 in all_clauses2:

            sim = generalized_tversky_similarity(
                c1,
                c2,
                sim=lambda l1, l2: simLiteral_flat(
                    l1, l2, Sim, symbol_to_idx, model_lambdas
                ),
                alpha=0.5,
                beta=0.5,
                p=1.0,
                agg=torch.max,
            )

            flat_similarities[(c1, c2)] = sim

    best_matches = []

    for c1 in all_clauses1:

        sims = torch.stack([flat_similarities[(c1, c2)] for c2 in all_clauses2])

        idx = torch.argmax(sims)

        best_c2 = all_clauses2[idx]

        best_matches.append((c1, best_c2, sims[idx]))

    for c2 in all_clauses2:

        sims = torch.stack([flat_similarities[(c1, c2)] for c1 in all_clauses1])

        idx = torch.argmax(sims)

        best_c1 = all_clauses1[idx]

        best_matches.append((best_c1, c2, sims[idx]))

    weighted_scores = []

    for c1, c2, _ in best_matches:

        sim = generalized_tversky_similarity(
            c1,
            c2,
            sim=lambda l1, l2: simLiteral(
                l1,
                l2,
                predicate_weights1=predicate_weights1,
                predicate_weights2=predicate_weights2,
                constant_weights1=constant_weights1,
                constant_weights2=constant_weights2,
                Sim=Sim,
                symbol_to_idx=symbol_to_idx,
                model_lambdas=model_lambdas,
            ),
            agg=torch.max,
        )

        try:

            w1 = clause_weights1[c1]

            w2 = clause_weights2[c2]

        except:

            print("Clause weights1 : ", clause_weights1)

            print("Clause weights2 : ", clause_weights2)

            print("Best matches : ", best_matches)

            print("All clauses1 : ", all_clauses1)

            print("All clauses2 : ", all_clauses2)

            raise ValueError

        weight = (w1 + w2) / 2

        weighted_scores.append((sim, weight))

        sims = torch.stack([s for s, _ in weighted_scores])

        weights = torch.stack([w for _, w in weighted_scores])

        final_score = (
            (sims * weights).sum() / weights.sum()
            if weights.sum() > 0
            else torch.tensor(0.0, device=device)
        )

    return final_score
