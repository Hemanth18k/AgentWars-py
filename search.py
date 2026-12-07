
import time

from functools import lru_cache
from client.types import DIR_DELTAS
from adaptive import get_strategy


WIN = 100000
INF = 1000000

TIME_LIMIT = 0.80
MAX_DEPTH = 11
MAX_CACHE = 100000


class SearchTimeout(Exception):
    pass


def check_deadline(deadline):

    if time.perf_counter() >= deadline:
        raise SearchTimeout()


# Precompute board neighbours
@lru_cache(maxsize=16)
def build_masks(size):

    masks = []

    for r in range(size):

        for c in range(size):

            mask = 0

            for dr, dc in DIR_DELTAS.values():

                nr, nc = r + dr, c + dc

                if 0 <= nr < size and 0 <= nc < size:

                    mask |= 1 << (nr * size + nc)

            masks.append(mask)

    return tuple(masks)


def index(pos, size):

    return pos[0] * size + pos[1]


def to_mask(cells, size):

    mask = 0

    for cell in cells:

        mask |= 1 << index(cell, size)

    return mask


def bits(mask):

    while mask:

        bit = mask & -mask

        yield bit.bit_length() - 1

        mask ^= bit


# Generate legal movements
def legal_moves(pos, opponent, blocked, masks):

    return list(bits(
        masks[pos]
        & ~blocked
        & ~(1 << opponent)
    ))


# Calculate reachable territory
def reachable(
    pos,
    blocked,
    masks,
    deadline=float("inf")
):

    visited = 1 << pos
    frontier = visited

    while frontier:

        check_deadline(deadline)

        expanded = 0

        for cell in bits(frontier):

            expanded |= masks[cell]

        frontier = (
            expanded & ~blocked & ~visited
        )

        visited |= frontier

    return visited.bit_count()


# Calculate shortest distances
def distances(
    pos,
    blocked,
    masks,
    deadline=float("inf")
):

    result = {pos: 0}

    frontier = 1 << pos
    visited = frontier
    depth = 0

    while frontier:

        check_deadline(deadline)

        expanded = 0

        for cell in bits(frontier):

            expanded |= masks[cell]

        frontier = (
            expanded & ~blocked & ~visited
        )

        visited |= frontier

        depth += 1

        for cell in bits(frontier):

            result[cell] = depth

    return result


# Estimate longest survival route
def survival_length(
    pos,
    blocked,
    masks,
    deadline=float("inf")
):

    visited = blocked | (1 << pos)

    current = pos
    length = 1

    while True:

        check_deadline(deadline)

        options = list(bits(
            masks[current] & ~visited
        ))

        if not options:
            break

        # Visit constrained cells first
        current = min(
            options,
            key=lambda cell: (
                masks[cell] & ~visited
            ).bit_count()
        )

        visited |= 1 << current

        length += 1

    return length


# Evaluate escape opportunities
def escape_quality(
    pos,
    opponent,
    blocked,
    masks
):

    options = legal_moves(
        pos,
        opponent,
        blocked,
        masks
    )

    if not options:
        return -1000

    future_blocked = (
        blocked
        | (1 << pos)
        | (1 << opponent)
    )

    best_mobility = 0
    safe_exits = 0

    for nxt in options:

        mobility = (
            masks[nxt] & ~future_blocked
        ).bit_count()

        best_mobility = max(
            best_mobility,
            mobility
        )

        if mobility >= 2:

            safe_exits += 1

    score = (
        len(options) * 8
        + best_mobility * 5
        + safe_exits * 10
    )

    if len(options) == 1:

        score -= 60

    elif len(options) == 2:

        score -= 20

    return score


# NEW: Adaptive position evaluation
def evaluate(
    a,
    b,
    blocked,
    masks,
    deadline=float("inf"),
    weights=None
):

    check_deadline(deadline)

    weights = weights or get_strategy("BALANCED")

    moves_a = legal_moves(
        a, b, blocked, masks
    )

    moves_b = legal_moves(
        b, a, blocked, masks
    )

    # Terminal conditions always have priority
    if not moves_a and not moves_b:
        return 0

    if not moves_a:
        return -WIN

    if not moves_b:
        return WIN

    blocked_a = blocked | (1 << b)
    blocked_b = blocked | (1 << a)

    # Reachable territory
    area_a = reachable(
        a,
        blocked_a,
        masks,
        deadline
    )

    area_b = reachable(
        b,
        blocked_b,
        masks,
        deadline
    )

    # Voronoi territory calculation
    dist_a = distances(
        a,
        blocked_a,
        masks,
        deadline
    )

    dist_b = distances(
        b,
        blocked_b,
        masks,
        deadline
    )

    territory = 0

    for cell in dist_a.keys() | dist_b.keys():

        da = dist_a.get(cell, 999)
        db = dist_b.get(cell, 999)

        if da < db:

            territory += 1

        elif db < da:

            territory -= 1

    check_deadline(deadline)

    # Estimate remaining survival
    survival_a = survival_length(
        a,
        blocked_a,
        masks,
        deadline
    )

    survival_b = survival_length(
        b,
        blocked_b,
        masks,
        deadline
    )

    check_deadline(deadline)

    # Evaluate escape routes
    escape_a = escape_quality(
        a, b, blocked, masks
    )

    escape_b = escape_quality(
        b, a, blocked, masks
    )

    # NEW: Adaptive evaluation weights
    score = (

        10 * territory
        * weights.territory

        + 6 * (area_a - area_b)
        * weights.territory

        + 12 * (survival_a - survival_b)
        * weights.survival

        + 8 * (len(moves_a) - len(moves_b))
        * weights.mobility

        + (escape_a - escape_b)
        * weights.escape
    )

    # Additional opponent restriction
    if len(moves_b) == 1:

        score += 30 * weights.aggression

    elif len(moves_b) == 2:

        score += 10 * weights.aggression

    # Additional self-survival protection
    if len(moves_a) == 1:

        score -= 30 * weights.risk

    elif len(moves_a) == 2:

        score -= 10 * weights.risk

    check_deadline(deadline)

    return score


# Resolve simultaneous movements
def resolve(
    a,
    b,
    next_a,
    next_b,
    blocked
):

    # Both players choose the same destination
    if next_a == next_b:

        return (
            a,
            b,
            blocked | (1 << next_a)
        )

    # Successful movement creates trails
    return (
        next_a,
        next_b,
        blocked | (1 << a) | (1 << b)
    )


# NEW: Adaptive move ordering
def order_moves(
    pos,
    opponent,
    moves,
    blocked,
    masks,
    weights=None
):

    weights = weights or get_strategy("BALANCED")

    future_blocked = (
        blocked
        | (1 << pos)
        | (1 << opponent)
    )

    def move_score(nxt):

        mobility = (
            masks[nxt] & ~future_blocked
        ).bit_count()

        opponent_mobility = (
            masks[opponent]
            & ~future_blocked
            & ~(1 << nxt)
        ).bit_count()

        score = (
            mobility * 10 * weights.mobility

            - opponent_mobility
            * 3 * weights.aggression
        )

        if mobility == 0:

            score -= 1000

        elif mobility == 1:

            score -= 30 * weights.escape

        return score

    return sorted(
        moves,
        key=move_score,
        reverse=True
    )


# Adaptive simultaneous-movement minimax
def minimax(
    a,
    b,
    blocked,
    depth,
    masks,
    deadline,
    cache,
    weights=None
):

    check_deadline(deadline)

    weights = weights or get_strategy("BALANCED")

    key = (
        a,
        b,
        blocked,
        depth,
        weights
    )

    if key in cache:

        return cache[key]

    moves_a = legal_moves(
        a, b, blocked, masks
    )

    moves_b = legal_moves(
        b, a, blocked, masks
    )

    # Terminal conditions
    if not moves_a and not moves_b:
        return 0

    if not moves_a:
        return -WIN - depth

    if not moves_b:
        return WIN + depth

    # Evaluate leaf positions
    if depth == 0:

        value = evaluate(
            a,
            b,
            blocked,
            masks,
            deadline,
            weights
        )

        if len(cache) < MAX_CACHE:

            cache[key] = value

        return value

    # Order our movements using adaptive strategy
    moves_a = order_moves(
        a,
        b,
        moves_a,
        blocked,
        masks,
        weights
    )

    # Opponent uses neutral move ordering
    moves_b = order_moves(
        b,
        a,
        moves_b,
        blocked,
        masks,
        get_strategy("BALANCED")
    )

    best = -INF

    for next_a in moves_a:

        check_deadline(deadline)

        worst = INF

        for next_b in moves_b:

            check_deadline(deadline)

            na, nb, new_blocked = resolve(
                a,
                b,
                next_a,
                next_b,
                blocked
            )

            value = minimax(
                na,
                nb,
                new_blocked,
                depth - 1,
                masks,
                deadline,
                cache,
                weights
            )

            worst = min(worst, value)

            # Prune inferior movements
            if worst <= best:

                break

        best = max(best, worst)

    # Cache completed search results
    if len(cache) < MAX_CACHE:

        cache[key] = best

    return best


# Main adaptive advanced search
def search_move(
    state,
    fallback,
    time_limit=TIME_LIMIT,
    timer=None,
    weights=None
):

    board = state.board

    weights = weights or get_strategy("BALANCED")

    # Use survival heuristic when opponent is hidden
    if board.opp is None:

        return fallback

    # Movement-only minimax cannot simulate bomb actions
    if state.placed is not None or state.has_bomb:

        return fallback

    # Respect shared execution deadline
    if timer is not None:

        if not timer.can_run(0.02):

            return fallback

        deadline = timer.sub_deadline(
            min(time_limit, TIME_LIMIT)
        )

    else:

        deadline = (
            time.perf_counter()
            + min(time_limit, TIME_LIMIT)
        )

    size = board.size

    masks = build_masks(size)

    a = index(board.pos, size)
    b = index(board.opp, size)

    blocked = to_mask(
        board.obstacles | board.trails,
        size
    )

    candidates = {}

    for direction in board.legal_moves():

        target = board.simulate_move(direction)

        if target is not None:

            candidates[direction] = index(
                target, size
            )

    opponent_moves = legal_moves(
        b, a, blocked, masks
    )

    if not candidates or not opponent_moves:

        return fallback

    if len(candidates) == 1:

        return next(iter(candidates))

    best_direction = (
        fallback
        if fallback in candidates
        else next(iter(candidates))
    )

    cache = {}

    opponent_moves = order_moves(
        b,
        a,
        opponent_moves,
        blocked,
        masks,
        get_strategy("BALANCED")
    )

    # Iterative deepening
    try:

        for depth in range(1, MAX_DEPTH + 1):

            check_deadline(deadline)

            best_score = -INF

            current_best = best_direction

            # Adaptive root move ordering
            ranked_targets = order_moves(
                a,
                b,
                list(candidates.values()),
                blocked,
                masks,
                weights
            )

            target_rank = {
                target: rank
                for rank, target in enumerate(
                    ranked_targets
                )
            }

            # Search previous best movement first
            ordered = sorted(
                candidates,
                key=lambda direction: (
                    direction != best_direction,
                    target_rank[candidates[direction]]
                )
            )

            for direction in ordered:

                check_deadline(deadline)

                worst = INF

                for next_b in opponent_moves:

                    check_deadline(deadline)

                    na, nb, new_blocked = resolve(
                        a,
                        b,
                        candidates[direction],
                        next_b,
                        blocked
                    )

                    value = minimax(
                        na,
                        nb,
                        new_blocked,
                        depth - 1,
                        masks,
                        deadline,
                        cache,
                        weights
                    )

                    worst = min(worst, value)

                    if worst <= best_score:

                        break

                if worst > best_score:

                    best_score = worst
                    current_best = direction

            check_deadline(deadline)

            # Preserve only completed search depths
            best_direction = current_best

            # Forced winning position found
            if best_score >= WIN:

                break

    except SearchTimeout:

        # Preserve best completed search result
        pass

    finally:

        cache.clear()

    return best_direction
