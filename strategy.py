

import time
from opponent import opponent_risk
from search import search_move
from collections import deque
from functools import lru_cache

DIRECTIONS = [
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1)
]

CENTER = (4, 4)

BEAM_WIDTH = 12
BEAM_DEPTH = 10
BEAM_TIME = 0.25


# Precompute neighbours
@lru_cache(maxsize=1024)
def adjacent(pos, size):

    r, c = pos

    return tuple(
        (r + dr, c + dc)
        for dr, dc in DIRECTIONS
        if 0 <= r + dr < size
        and 0 <= c + dc < size
    )


def neighbours(pos, blocked, size):

    for cell in adjacent(pos, size):

        if cell not in blocked:
            yield cell


def distance(a, b):

    return max(
        abs(a[0] - b[0]),
        abs(a[1] - b[1])
    )


# BFS distance calculation
def bfs(start, blocked, size):

    distances = {start: 0}
    queue = deque([start])

    while queue:

        current = queue.popleft()

        for nxt in neighbours(
            current, blocked, size
        ):

            if nxt not in distances:

                distances[nxt] = (
                    distances[current] + 1
                )

                queue.append(nxt)

    return distances


# Accessible territory
def flood_fill(start, blocked, size):

    return len(bfs(start, blocked, size))


# Voronoi territory control
def voronoi(my_pos, opp_pos, blocked, size):

    mine = bfs(
        my_pos, blocked | {opp_pos}, size
    )

    theirs = bfs(
        opp_pos, blocked | {my_pos}, size
    )

    score = 0

    for cell in mine.keys() | theirs.keys():

        a = mine.get(cell, 999)
        b = theirs.get(cell, 999)

        if a < b:
            score += 1

        elif b < a:
            score -= 1

    return score


# Greedy survival path estimation
def survival_path(start, blocked, size):

    visited = set(blocked)
    current = start
    length = 1

    while True:

        visited.add(current)

        options = list(
            neighbours(current, visited, size)
        )

        if not options:
            break

        current = min(
            options,
            key=lambda p: (
                len(list(
                    neighbours(p, visited, size)
                )),
                p
            )
        )

        length += 1

    return length


# NEW: Articulation point detection
def articulation_points(start, blocked, size):

    discovery = {}
    low = {}
    parent = {}
    critical = set()

    timer = 0

    def dfs(node):

        nonlocal timer

        discovery[node] = timer
        low[node] = timer

        timer += 1
        children = 0

        for nxt in neighbours(
            node, blocked, size
        ):

            if nxt not in discovery:

                parent[nxt] = node
                children += 1

                dfs(nxt)

                low[node] = min(
                    low[node], low[nxt]
                )

                if node not in parent:

                    if children > 1:
                        critical.add(node)

                elif low[nxt] >= discovery[node]:

                    critical.add(node)

            elif parent.get(node) != nxt:

                low[node] = min(
                    low[node],
                    discovery[nxt]
                )

    dfs(start)

    return critical


# NEW: Detect territory lost after leaving a cell
def articulation_penalty(pos, blocked, size):

    options = list(
        neighbours(pos, blocked, size)
    )

    if not options:
        return 100000

    critical = articulation_points(
        pos, blocked, size
    )

    if pos not in critical:
        return 0

    total_area = flood_fill(
        pos, blocked, size
    )

    next_blocked = blocked | {pos}

    largest_region = max(
        flood_fill(nxt, next_blocked, size)
        for nxt in options
    )

    lost_area = max(
        0, total_area - largest_region - 1
    )

    return lost_area * 15


# Evaluate future mobility
def future_mobility(pos, blocked, size):

    options = list(
        neighbours(pos, blocked, size)
    )

    if not options:
        return -10000

    best = 0

    for nxt in options:

        future_blocked = blocked | {pos}

        count = len(list(
            neighbours(
                nxt, future_blocked, size
            )
        ))

        best = max(best, count)

    return len(options) * 4 + best * 3


# NEW: Multi-step beam search
def beam_survival(
    start, blocked, size, deadline
):

    initial_blocked = frozenset(blocked)

    initial_area = flood_fill(
        start, initial_blocked, size
    )

    best_score = survival_path(
        start, initial_blocked, size
    )

    # State: position, blocked cells, moves
    beam = [
        (start, initial_blocked, 0)
    ]

    for depth in range(BEAM_DEPTH):

        if time.perf_counter() >= deadline:
            break

        expanded = []
        seen = set()

        for pos, visited, moves in beam:

            if time.perf_counter() >= deadline:
                return best_score

            options = list(
                neighbours(pos, visited, size)
            )

            if not options:
                continue

            new_blocked = visited | {pos}

            for nxt in options:

                if time.perf_counter() >= deadline:
                    return best_score

                key = (nxt, new_blocked)

                if key in seen:
                    continue

                seen.add(key)

                area = flood_fill(
                    nxt, new_blocked, size
                )

                mobility = len(list(
                    neighbours(
                        nxt, new_blocked, size
                    )
                ))

                remaining_path = survival_path(
                    nxt, new_blocked, size
                )

                estimated_survival = (
                    moves + 1 + remaining_path
                )

                best_score = max(
                    best_score,
                    estimated_survival
                )

                rank = (
                    estimated_survival * 15
                    + area * 4
                    + mobility * 3
                )

                expanded.append((
                    rank,
                    nxt,
                    new_blocked,
                    moves + 1
                ))

                # A complete route has been found
                if best_score >= initial_area:
                    return best_score

        if not expanded:
            break

        expanded.sort(
            key=lambda item: item[0],
            reverse=True
        )

        beam = [
            (pos, visited, moves)
            for _, pos, visited, moves
            in expanded[:BEAM_WIDTH]
        ]

    return best_score


# Improved candidate evaluation
def evaluate_position(pos, blocked, size):

    options = list(
        neighbours(pos, blocked, size)
    )

    mobility = len(options)

    if mobility == 0:
        return -100000

    area = flood_fill(
        pos, blocked, size
    )

    path = survival_path(
        pos, blocked, size
    )

    next_areas = [
        flood_fill(
            nxt, blocked | {pos}, size
        )
        for nxt in options
    ]

    best_future_area = max(next_areas)

    safe_exits = sum(
        1 for value in next_areas
        if value >= max(1, area * 0.6)
    )

    score = (
        area * 5
        + path * 12
        + mobility * 8
        + best_future_area * 5
        + safe_exits * 10
        + future_mobility(
            pos, blocked, size
        )
    )

    if mobility == 1:
        score -= 60

    elif mobility == 2:
        score -= 20

    territory_loss = (
        area - best_future_area - 1
    )

    score -= max(0, territory_loss) * 10

    # NEW: Penalize critical territory splits
    score -= articulation_penalty(
        pos, blocked, size
    )

    return score


# Main decision-making function
def choose_move(state, possible_opponents=None):

    board = state.board
    size = board.size

    legal = board.legal_moves()

    if not legal:
        return "N"

    blocked = (
        set(board.obstacles)
        | set(board.trails)
    )

    # Avoid active bomb positions
    if state.placed is not None:

        blocked.add(state.placed.pos)

    candidates = {}

    for direction in legal:

        target = board.simulate_move(direction)

        if target is not None and target not in blocked:

            candidates[direction] = target

    if not candidates:
        return legal[0]

    if len(candidates) == 1:
        return next(iter(candidates))

    scores = {}
    candidate_blocks = {}

    # First evaluate all legal moves
    for direction, target in candidates.items():

        new_blocked = blocked | {board.pos}

        if board.opp is not None:

            new_blocked.add(board.opp)

        candidate_blocks[direction] = new_blocked

        score = evaluate_position(
            target, new_blocked, size
        )

        # Visible opponent territory control
        if board.opp is not None:

            opponent = board.opp

            score += 4 * voronoi(
                target,
                opponent,
                blocked | {board.pos},
                size
            )

            opponent_options = list(
                neighbours(
                    opponent,
                    new_blocked | {target},
                    size
                )
            )

            score -= len(opponent_options) * 5

            if distance(target, opponent) == 1:
                score -= 45

            if opponent_options:

                worst_territory = min(
                    flood_fill(
                        target,
                        new_blocked | {opp_next},
                        size
                    )
                    for opp_next in opponent_options
                )

                score += worst_territory * 2

        # Bomb collection preference
        if state.pickup:

            if target == CENTER:
                score += 50

            else:
                score -= distance(
                    target, CENTER
                ) * 3

        # Active bomb avoidance
        if state.placed is not None:

            if distance(
                target, state.placed.pos
            ) <= 1:

                score -= 1000

        # Hidden opponent risk
        if board.opp is None and possible_opponents:

            score -= opponent_risk(
                target, possible_opponents
            )

        scores[direction] = score

    # NEW: Beam search when opponent is hidden
    # or movement-only minimax is unavailable
    if (
        state.placed is None
        and (
            board.opp is None
            or state.has_bomb
        )
    ):

        deadline = (
            time.perf_counter() + BEAM_TIME
        )

        ordered = sorted(
            candidates,
            key=lambda d: scores[d],
            reverse=True
        )

        for i, direction in enumerate(ordered):

            remaining = (
                deadline - time.perf_counter()
            )

            if remaining <= 0:
                break

            # Share the remaining budget fairly
            move_deadline = (
                time.perf_counter()
                + remaining / (len(ordered) - i)
            )

            target = candidates[direction]

            new_blocked = candidate_blocks[
                direction
            ]

            greedy = survival_path(
                target, new_blocked, size
            )

            beam_path = beam_survival(
                target,
                new_blocked,
                size,
                move_deadline
            )

            improvement = max(
                0, beam_path - greedy
            )

            scores[direction] += improvement * 18

    best_move = max(
        scores, key=scores.get
    )

    # Advanced minimax when available
    return search_move(state, best_move)
