
import time

from functools import lru_cache
from client.types import DIR_DELTAS
from time_manager import SearchTimeout


TIME_LIMIT = 0.35
MAX_EXACT_CELLS = 22
MAX_CACHE = 100000


# NEW: Calculate shared execution deadline
def get_deadline(timer=None):

    if timer is not None:
        return timer.sub_deadline(TIME_LIMIT)

    return time.perf_counter() + TIME_LIMIT


# NEW: Deadline checkpoint
def check_deadline(deadline):

    if time.perf_counter() >= deadline:
        raise SearchTimeout()


def neighbours(pos, blocked, size):

    for dr, dc in DIR_DELTAS.values():

        r = pos[0] + dr
        c = pos[1] + dc

        if (
            0 <= r < size
            and 0 <= c < size
            and (r, c) not in blocked
        ):
            yield (r, c)


# Deadline-aware reachable territory
def reachable(
    start,
    blocked,
    size,
    deadline=float("inf")
):

    visited = {start}
    stack = [start]

    while stack:

        check_deadline(deadline)

        current = stack.pop()

        for nxt in neighbours(
            current, blocked, size
        ):

            if nxt not in visited:

                visited.add(nxt)
                stack.append(nxt)

    return visited


# Main endgame optimization
def choose_endgame(
    state,
    possible_opponents=None,
    timer=None
):

    # Avoid endgame search during bomb activity
    if state.placed is not None:
        return None

    if state.pickup or state.has_bomb:
        return None

    # Future bomb spawn could reconnect territories
    if state.t <= 12:
        return None

    # NEW: Skip when insufficient time remains
    if timer is not None:

        if not timer.can_run(0.05):
            return None

    deadline = get_deadline(timer)

    board = state.board
    size = board.size

    best_move = None
    best_score = -1

    blocked = (
        set(board.obstacles)
        | set(board.trails)
    )

    try:

        check_deadline(deadline)

        my_area = reachable(
            board.pos,
            blocked,
            size,
            deadline
        )

        # Check visible and hidden opponent positions
        if board.opp is not None:

            opponents = {board.opp}

        else:

            opponents = set(
                possible_opponents or []
            )

        if not opponents:
            return None

        # Search only when territories appear separated
        if my_area & opponents:
            return None

        if len(my_area) > MAX_EXACT_CELLS:
            return None

        check_deadline(deadline)

    except SearchTimeout:

        return None

    # Convert cells into bitmask indices
    cells = {
        cell: i
        for i, cell in enumerate(sorted(my_area))
    }

    start_mask = 1 << cells[board.pos]

    # NEW: Precompute accessible neighbours
    adjacency = {
        cell: tuple(
            nxt for nxt in neighbours(
                cell, blocked, size
            )
            if nxt in cells
        )
        for cell in cells
    }

    # Exact longest survival path
    @lru_cache(maxsize=MAX_CACHE)
    def longest_path(pos, visited):

        check_deadline(deadline)

        best = 0

        remaining = (
            len(cells) - visited.bit_count()
        )

        if remaining == 0:
            return 0

        options = [
            nxt for nxt in adjacency[pos]
            if not visited & (1 << cells[nxt])
        ]

        # Explore constrained cells first
        options.sort(
            key=lambda nxt: sum(
                1 for cell in adjacency[nxt]
                if not visited & (1 << cells[cell])
            )
        )

        for nxt in options:

            check_deadline(deadline)

            bit = 1 << cells[nxt]

            length = 1 + longest_path(
                nxt,
                visited | bit
            )

            best = max(best, length)

            # Stop if all remaining cells are visited
            if best == remaining:
                break

        return best

    try:

        candidates = []

        # Collect valid endgame movements
        for direction in board.legal_moves():

            check_deadline(deadline)

            target = board.simulate_move(direction)

            if target not in cells:
                continue

            mobility = sum(
                1 for nxt in adjacency[target]
                if nxt != board.pos
            )

            candidates.append(
                (mobility, direction, target)
            )

        # Explore constrained routes first
        candidates.sort(
            key=lambda item: item[0]
        )

        for _, direction, target in candidates:

            check_deadline(deadline)

            mask = start_mask | (
                1 << cells[target]
            )

            score = 1 + longest_path(
                target,
                mask
            )

            # Preserve completed candidate
            if score > best_score:

                best_score = score
                best_move = direction

            # Optimal survival route found
            if best_score == len(my_area) - 1:
                break

    except SearchTimeout:

        # Preserve the best completed movement
        pass

    finally:

        longest_path.cache_clear()

    return best_move
