
import time
from functools import lru_cache
from client.types import DIR_DELTAS

WIN = 100000
INF = 1000000
TIME_LIMIT = 0.80

class SearchTimeout(Exception):
    pass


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


def legal_moves(pos, opponent, blocked, masks):
    return list(bits(
        masks[pos] & ~blocked & ~(1 << opponent)
    ))


def reachable(pos, blocked, masks):
    visited = 1 << pos
    frontier = visited

    while frontier:
        expanded = 0

        for cell in bits(frontier):
            expanded |= masks[cell]

        frontier = expanded & ~blocked & ~visited
        visited |= frontier

    return visited.bit_count()


def distances(pos, blocked, masks):
    result = {pos: 0}
    frontier = 1 << pos
    visited = frontier
    depth = 0

    while frontier:
        expanded = 0

        for cell in bits(frontier):
            expanded |= masks[cell]

        frontier = expanded & ~blocked & ~visited
        visited |= frontier
        depth += 1

        for cell in bits(frontier):
            result[cell] = depth

    return result


def evaluate(a, b, blocked, masks):

    moves_a = legal_moves(a, b, blocked, masks)
    moves_b = legal_moves(b, a, blocked, masks)

    if not moves_a and not moves_b:
        return 0

    if not moves_a:
        return -WIN

    if not moves_b:
        return WIN

    area_a = reachable(
        a, blocked | (1 << b), masks
    )

    area_b = reachable(
        b, blocked | (1 << a), masks
    )

    dist_a = distances(
        a, blocked | (1 << b), masks
    )

    dist_b = distances(
        b, blocked | (1 << a), masks
    )

    territory = 0

    for cell in dist_a.keys() | dist_b.keys():

        da = dist_a.get(cell, 999)
        db = dist_b.get(cell, 999)

        if da < db:
            territory += 1

        elif db < da:
            territory -= 1

    return (
        8 * territory
        + 4 * (area_a - area_b)
        + 6 * (len(moves_a) - len(moves_b))
    )


def resolve(a, b, next_a, next_b, blocked):

    # Simultaneous collision
    if next_a == next_b:
        return a, b, blocked | (1 << next_a)

    # Successful movement leaves trails
    return (
        next_a,
        next_b,
        blocked | (1 << a) | (1 << b)
    )


def minimax(a, b, blocked, depth, masks,
            deadline, cache):

    if time.perf_counter() >= deadline:
        raise SearchTimeout

    key = (a, b, blocked, depth)

    if key in cache:
        return cache[key]

    moves_a = legal_moves(a, b, blocked, masks)
    moves_b = legal_moves(b, a, blocked, masks)

    if not moves_a and not moves_b:
        return 0

    if not moves_a:
        return -WIN - depth

    if not moves_b:
        return WIN + depth

    if depth == 0:
        value = evaluate(a, b, blocked, masks)
        cache[key] = value
        return value

    best = -INF

    for next_a in moves_a:

        worst = INF

        for next_b in moves_b:

            na, nb, new_blocked = resolve(
                a, b, next_a, next_b, blocked
            )

            value = minimax(
                na, nb, new_blocked,
                depth - 1, masks,
                deadline, cache
            )

            worst = min(worst, value)

            if worst <= best:
                break

        best = max(best, worst)

    cache[key] = best

    return best


def search_move(state, fallback,
                time_limit=TIME_LIMIT):

    board = state.board

    # Use heuristic when opponent is hidden
    if board.opp is None:
        return fallback

    # Bomb handling is implemented separately
    if state.placed or state.pickup or state.has_bomb:
        return fallback

    deadline = time.perf_counter() + time_limit

    size = board.size
    masks = build_masks(size)

    a = index(board.pos, size)
    b = index(board.opp, size)

    blocked = to_mask(
        board.obstacles | board.trails, size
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

    best_direction = fallback
    cache = {}

    # Iterative deepening
    for depth in range(1, 12):

        try:
            best_score = -INF
            current_best = best_direction

            ordered = sorted(
                candidates,
                key=lambda d: d != best_direction
            )

            for direction in ordered:

                worst = INF

                for next_b in opponent_moves:

                    na, nb, new_blocked = resolve(
                        a, b,
                        candidates[direction],
                        next_b,
                        blocked
                    )

                    value = minimax(
                        na, nb, new_blocked,
                        depth - 1,
                        masks, deadline, cache
                    )

                    worst = min(worst, value)

                    if worst <= best_score:
                        break

                if worst > best_score:
                    best_score = worst
                    current_best = direction

            best_direction = current_best

            if best_score >= WIN:
                break

        except SearchTimeout:
            break

    return best_direction
