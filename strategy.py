
from opponent import opponent_risk
from search import search_move
from collections import deque
from functools import lru_cache

DIRECTIONS = [
    (-1, 0), (-1, 1), (0, 1), (1, 1),
    (1, 0), (1, -1), (0, -1), (-1, -1)
]

CENTER = (4, 4)


# Precompute neighbours
@lru_cache(maxsize=None)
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

        for nxt in neighbours(current, blocked, size):

            if nxt not in distances:

                distances[nxt] = distances[current] + 1
                queue.append(nxt)

    return distances


# Accessible territory
def flood_fill(start, blocked, size):

    return len(bfs(start, blocked, size))


# Compare territory ownership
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


# Estimate survival path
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
            neighbours(nxt, future_blocked, size)
        ))

        best = max(best, count)

    return len(options) * 4 + best * 3


# Evaluate candidate positions

def evaluate_position(pos, blocked, size):

    area = flood_fill(pos, blocked, size)

    path = survival_path(pos, blocked, size)

    options = list(neighbours(pos, blocked, size))

    mobility = len(options)

    if mobility == 0:
        return -100000

    # Evaluate territory after the next move
    next_areas = [
        flood_fill(nxt, blocked | {pos}, size)
        for nxt in options
    ]

    best_future_area = max(next_areas)

    # Count moves that preserve accessible territory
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
        + future_mobility(pos, blocked, size)
    )

    # Penalize restricted escape routes
    if mobility == 1:
        score -= 60

    elif mobility == 2:
        score -= 20

    # Penalize losing accessible territory
    territory_loss = area - best_future_area - 1

    score -= max(0, territory_loss) * 10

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

    candidates = [
        d for d in legal
        if board.simulate_move(d) is not None
        and board.simulate_move(d) not in blocked
    ]

    if not candidates:
        return legal[0]

    best_move = candidates[0]
    best_score = float("-inf")

    for direction in candidates:

        target = board.simulate_move(direction)

        if target is None:
            continue

        new_blocked = blocked | {board.pos}

        if board.opp is not None:
            new_blocked.add(board.opp)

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

            # Restrict opponent mobility
            score -= len(opponent_options) * 5

            # Avoid possible collisions
            if distance(target, opponent) == 1:
                score -= 45

            # Predict opponent responses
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
                score -= distance(target, CENTER) * 3

        # Conservative bomb avoidance
        if state.placed is not None:

            if distance(target, state.placed.pos) <= 1:
                score -= 1000

        # NEW: Hidden opponent tracking
        if board.opp is None and possible_opponents:

            score -= opponent_risk(
                target,
                possible_opponents
            )

        # Select the best candidate
        if score > best_score:

            best_score = score
            best_move = direction

    # Advanced minimax search
    return search_move(state, best_move)
