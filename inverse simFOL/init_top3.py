import itertools
import math
import random
import torch


def block_sizes_from_offsets(offsets):

    return {key: end - start for key, (start, end) in offsets.items()}


def ordered_offset_keys(offsets):

    return list(offsets.keys())


def sample_composition(total, parts):

    if parts <= 0:

        raise ValueError("parts must be >= 1")

    if total < 0:

        raise ValueError("total must be >= 0")

    if parts == 1:

        return [total]

    cuts = sorted(random.sample(range(total + parts - 1), parts - 1))

    vals = []

    prev = -1

    for c in cuts:

        vals.append(c - prev - 1)

        prev = c

    vals.append(total + parts - 1 - prev - 1)

    return vals


def random_discrete_simplex(size, step=0.0025):

    total_units = int(round(1 / step))

    units = sample_composition(total_units, size)

    return torch.tensor(units, dtype=torch.float32) * step


def generate_full_rankings(size):

    return list(itertools.permutations(range(size), size))


def generate_all_top3(size):

    return list(itertools.permutations(range(size), 3))


def spread_order_offsets(size):

    offsets = []

    left, right = 1, size - 1

    while left <= right:

        offsets.append(left)

        if right != left:

            offsets.append(right)

        left += 1

        right -= 1

    return offsets


def generate_diverse_top3_streaming(size, max_clusters):

    out = []

    seen = set()

    offsets = spread_order_offsets(size)

    for d1 in offsets:

        for d2 in offsets:

            if d1 == d2:

                continue

            for a in range(size):

                b = (a + d1) % size

                c = (a + d2) % size

                if len({a, b, c}) < 3:

                    continue

                triple = (a, b, c)

                if triple in seen:

                    continue

                seen.add(triple)

                out.append(triple)

                if len(out) >= max_clusters:

                    return out

    return out


def get_block_clusters(size, max_clusters=500, full_switch_n=5):

    if size <= 0:

        raise ValueError("Block size must be > 0.")

    if size == 1:

        return "degenerate", [tuple([0])]

    if size <= full_switch_n:

        return "full", generate_full_rankings(size)

    total_top3 = size * (size - 1) * (size - 2)

    if total_top3 <= max_clusters:

        return "top3", generate_all_top3(size)

    else:

        return "top3", generate_diverse_top3_streaming(size, max_clusters)


def full_ranking_feasible(size, total_units):

    return total_units >= size * (size - 1) // 2


def top3_feasible(total_units):

    return total_units >= 6


def sample_block_full_ranking(size, cluster, step=0.0025):

    total_units = int(round(1 / step))

    min_sum = size * (size - 1) // 2

    if not full_ranking_feasible(size, total_units):

        raise ValueError(
            f"Full ranking infeasible for block size={size}, step={step}. "
            f"Need total_units >= {min_sum}, got {total_units}."
        )

    baseline = [size - 1 - i for i in range(size)]

    remaining = total_units - min_sum

    extra = sample_composition(remaining, size)

    vals = [baseline[i] + extra[i] for i in range(size)]

    vals.sort(reverse=True)

    block_units = [0] * size

    for rank_pos, idx in enumerate(cluster):

        block_units[idx] = vals[rank_pos]

    return torch.tensor(block_units, dtype=torch.float32) * step


def sample_block_top3(size, cluster, step=0.0025):

    total_units = int(round(1 / step))

    if not top3_feasible(total_units):

        raise ValueError(
            f"Top-3 infeasible for block size={size}, step={step}. "
            f"Need total_units >= 6, got {total_units}."
        )

    a, b, c = cluster

    rest = [i for i in range(size) if i not in cluster]

    units = [0] * size

    units[a] = 3

    units[b] = 2

    units[c] = 1

    remaining = total_units - 6

    for _ in range(remaining):

        rest_max = max((units[r] for r in rest), default=0)

        allowed = [a]

        if units[b] + 1 < units[a]:

            allowed.append(b)

        if (units[c] + 1 < units[b]) and (units[c] + 1 > rest_max):

            allowed.append(c)

        for r in rest:

            if units[r] + 1 < units[c]:

                allowed.append(r)

        chosen = random.choice(allowed)

        units[chosen] += 1

    return torch.tensor(units, dtype=torch.float32) * step


def sample_block_degenerate(size, step=0.0025):

    if size != 1:

        raise ValueError("Degenerate block only valid for size == 1.")

    return torch.tensor([1.0], dtype=torch.float32)


def sample_block_from_cluster(size, mode, cluster, step=0.0025):

    if mode == "degenerate":

        return sample_block_degenerate(size, step=step)

    if mode == "full":

        return sample_block_full_ranking(size, cluster, step=step)

    if mode == "top3":

        return sample_block_top3(size, cluster, step=step)

    raise ValueError(f"Unknown mode: {mode}")


def distance(x1, x2):

    return torch.sum(torch.abs(x1 - x2))


def prepare_block_cluster_pools(offsets, max_clusters=500, full_switch_n=5):

    sizes = block_sizes_from_offsets(offsets)

    pools = {}

    for key in ordered_offset_keys(offsets):

        size = sizes[key]

        mode, clusters = get_block_clusters(
            size=size,
            max_clusters=max_clusters,
            full_switch_n=full_switch_n,
        )

        pools[key] = {
            "size": size,
            "mode": mode,
            "clusters": clusters,
        }

    return pools


def choose_cluster_for_index(clusters, i):

    return clusters[i % len(clusters)]


def init_individual_structured(
    offsets, block_pools, device, individual_index=0, step=0.0025
):

    blocks = []

    for key in ordered_offset_keys(offsets):

        pool = block_pools[key]

        size = pool["size"]

        mode = pool["mode"]

        clusters = pool["clusters"]

        cluster = choose_cluster_for_index(clusters, individual_index)

        block = sample_block_from_cluster(
            size=size, mode=mode, cluster=cluster, step=step
        )

        blocks.append(block)

    x = torch.cat(blocks).to(device)

    return x


def init_population_structured(
    N,
    offsets,
    device,
    step=0.0025,
    full_switch_n=5,
    pool_size=5,
    diversify_final=True,
):

    block_pools = prepare_block_cluster_pools(
        offsets=offsets,
        max_clusters=N * pool_size,
        full_switch_n=full_switch_n,
    )

    candidate_count = N * pool_size

    pool = [
        init_individual_structured(
            offsets=offsets,
            block_pools=block_pools,
            device=device,
            individual_index=i,
            step=step,
        )
        for i in range(candidate_count)
    ]

    if not diversify_final:

        return pool[:N]

    selected = [pool.pop(random.randint(0, len(pool) - 1))]

    while len(selected) < N and pool:

        best_candidate = None

        best_distance = -1

        for candidate in pool:

            d = min(distance(candidate, s) for s in selected)

            if d > best_distance:

                best_distance = d

                best_candidate = candidate

        selected.append(best_candidate)

        new_pool = []

        for t in pool:

            if not torch.allclose(t, best_candidate):

                new_pool.append(t)

        pool = new_pool

    return selected


def verify_block_simplex(block, step=0.0025, tol=1e-6):

    if abs(float(block.sum().item()) - 1.0) > tol:

        return False

    units = block / step

    return torch.allclose(units, units.round(), atol=tol)


def verify_individual_blocks(x, offsets, step=0.0025, tol=1e-6):

    for key in ordered_offset_keys(offsets):

        start, end = offsets[key]

        block = x[start:end]

        if not verify_block_simplex(block, step=step, tol=tol):

            return False

    return True
