
import time
from time_manager import SearchTimeout
from adaptive import select_strategy, get_strategy
from opponent import opponent_risk
from search import search_move
from collections import deque
from functools import lru_cache
from contextvars import ContextVar


_active_deadline = ContextVar(
    "strategy_deadline", default=None
)


def check_deadline():
    deadline = _active_deadline.get()

    if deadline is not None and time.perf_counter() >= deadline:
        raise SearchTimeout()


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

        check_deadline()

        current = queue.popleft()

        for nxt in neighbours(current, blocked, size):

            if nxt not in distances:

                distances[nxt] = distances[current] + 1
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

        check_deadline()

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


# Articulation point detection
def articulation_points(start, blocked, size):

    discovery = {}
    low = {}
    parent = {}
    critical = set()

    timer = 0

    def dfs(node):

        nonlocal timer

        check_deadline()

        discovery[node] = timer
        low[node] = timer

        timer += 1
        children = 0

        for nxt in neighbours(node, blocked, size):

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


# Detect territory lost after leaving a cell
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


# Adaptive multi-step beam search
def beam_survival(
    start,
    blocked,
    size,
    deadline,
    weights=None
):

    weights = weights or get_strategy("BALANCED")

    initial_blocked = frozenset(blocked)

    initial_area = flood_fill(
        start, initial_blocked, size
    )

    best_score = survival_path(
        start, initial_blocked, size
    )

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

                # Adaptive beam scoring
                rank = (
                    estimated_survival
                    * 15 * weights.survival

                    + area
                    * 4 * weights.territory

                    + mobility
                    * 3 * weights.mobility
                )

                expanded.append((
                    rank,
                    nxt,
                    new_blocked,
                    moves + 1
                ))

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


# Adaptive candidate evaluation
def evaluate_position(
    pos,
    blocked,
    size,
    weights=None
):

    weights = weights or get_strategy("BALANCED")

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

    # Dynamic evaluation weights
    score = (
        area * 5 * weights.territory

        + path * 12 * weights.survival

        + mobility * 8 * weights.mobility

        + best_future_area
        * 5 * weights.territory

        + safe_exits
        * 10 * weights.escape

        + weights.mobility * future_mobility(
            pos, blocked, size
        )
    )

    if mobility == 1:

        score -= 60 * weights.escape

    elif mobility == 2:

        score -= 20 * weights.escape

    territory_loss = (
        area - best_future_area - 1
    )

    score -= (
        max(0, territory_loss)
        * 10
        * weights.escape
    )

    # Penalize critical territory splits
    score -= (
        weights.escape
        * articulation_penalty(
            pos, blocked, size
        )
    )

    return score


# Main adaptive decision-making function
def _choose_move(
    state,
    possible_opponents=None,
    timer=None
):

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

    # Select adaptive strategy
    try:

        my_blocked = blocked | (
            {board.opp}
            if board.opp is not None
            else set()
        )

        my_area = flood_fill(
            board.pos,
            my_blocked,
            size
        )

        opponent_area = None

        if board.opp is not None:

            # Estimate territory using Voronoi ownership
            mine = bfs(
                board.pos,
                blocked | {board.opp},
                size
            )

            theirs = bfs(
                board.opp,
                blocked | {board.pos},
                size
            )

            all_cells = mine.keys() | theirs.keys()

            my_control = sum(
                mine.get(c, 999) < theirs.get(c, 999)
                for c in all_cells
            )

            opponent_area = sum(
                theirs.get(c, 999) < mine.get(c, 999)
                for c in all_cells
            )

            advantage = my_control - opponent_area

            weights = select_strategy(
                state,
                my_area,
                my_area - advantage,
                len(candidates)
            )

        else:

            weights = select_strategy(
                state,
                my_area,
                None,
                len(candidates)
            )

    except SearchTimeout:

        from safety import emergency_move

        return emergency_move(state)

    scores = {}
    candidate_blocks = {}

    # Evaluate all legal movements
    for direction, target in candidates.items():

        if timer is not None and timer.expired():
            break

        try:

            new_blocked = blocked | {board.pos}

            if board.opp is not None:

                new_blocked.add(board.opp)

            candidate_blocks[direction] = new_blocked

            score = evaluate_position(
                target,
                new_blocked,
                size,
                weights
            )

            # Visible opponent territory control
            if board.opp is not None:

                opponent = board.opp

                score += (
                    4 * weights.territory
                    * voronoi(
                        target,
                        opponent,
                        blocked | {board.pos},
                        size
                    )
                )

                opponent_options = list(
                    neighbours(
                        opponent,
                        new_blocked | {target},
                        size
                    )
                )

                # Adaptive aggression
                score -= (
                    len(opponent_options)
                    * 5
                    * weights.aggression
                )

                # Adaptive risk avoidance
                if distance(target, opponent) == 1:

                    score -= 45 * weights.risk

                if opponent_options:

                    worst_territory = min(
                        flood_fill(
                            target,
                            new_blocked | {opp_next},
                            size
                        )
                        for opp_next in opponent_options
                    )

                    score += (
                        worst_territory
                        * 2
                        * weights.escape
                    )

            # Adaptive bomb collection preference
            if state.pickup:

                if target == CENTER:

                    score += 50 * weights.bomb

                else:

                    score -= (
                        distance(target, CENTER)
                        * 3
                        * weights.bomb
                    )

            # Active bomb avoidance
            if state.placed is not None:

                if distance(
                    target, state.placed.pos
                ) <= 1:

                    score -= 1000

            # Adaptive hidden opponent risk
            if board.opp is None and possible_opponents:

                score -= (
                    weights.risk
                    * opponent_risk(
                        target,
                        possible_opponents,
                        timer=timer
                    )
                )

            scores[direction] = score

        except SearchTimeout:

            break

    # Emergency fallback
    if not scores:

        from safety import emergency_move

        return emergency_move(state)

    # Preserve completed candidate evaluation
    if len(scores) != len(candidates):

        return max(scores, key=scores.get)

    # Adaptive beam search
    if (
        state.placed is None
        and (
            board.opp is None
            or state.has_bomb
        )
    ):

        deadline = (
            timer.sub_deadline(BEAM_TIME)
            if timer is not None
            else time.perf_counter() + BEAM_TIME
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

            # Share remaining budget across candidates
            move_deadline = (
                time.perf_counter()
                + remaining / (len(ordered) - i)
            )

            target = candidates[direction]

            new_blocked = candidate_blocks[direction]

            token = _active_deadline.set(
                move_deadline
            )

            try:

                greedy = survival_path(
                    target,
                    new_blocked,
                    size
                )

                beam_path = beam_survival(
                    target,
                    new_blocked,
                    size,
                    move_deadline,
                    weights
                )

            except SearchTimeout:

                continue

            finally:

                _active_deadline.reset(token)

            improvement = max(
                0, beam_path - greedy
            )

            scores[direction] += (
                improvement
                * 18
                * weights.survival
            )

    # Select highest scoring movement
    best_move = max(
        scores,
        key=scores.get
    )

    # Respect global deadline
    if timer is not None and timer.expired():

        return best_move

    # Advanced minimax search
    return search_move(
        state,
        best_move,
        timer=timer
    )


# Public strategy interface
def choose_move(
    state,
    possible_opponents=None,
    timer=None
):

    deadline = (
        timer.sub_deadline(timer.remaining())
        if timer is not None
        else None
    )

    token = _active_deadline.set(deadline)

    try:

        return _choose_move(
            state,
            possible_opponents,
            timer
        )

    finally:

        _active_deadline.reset(token)
