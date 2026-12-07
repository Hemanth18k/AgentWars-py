
import time
from functools import lru_cache
from client.types import DIR_DELTAS

TIME_LIMIT = 0.35
MAX_EXACT_CELLS = 22


def neighbours(pos, blocked, size):

    for dr, dc in DIR_DELTAS.values():

        r = pos[0] + dr
        c = pos[1] + dc

        if 0 <= r < size and 0 <= c < size:

            if (r, c) not in blocked:
                yield (r, c)


def reachable(start, blocked, size):

    visited = {start}
    stack = [start]

    while stack:

        current = stack.pop()

        for nxt in neighbours(
            current, blocked, size
        ):

            if nxt not in visited:

                visited.add(nxt)
                stack.append(nxt)

    return visited


class SearchTimeout(Exception):
    pass


def choose_endgame(state, possible_opponents=None):

    board = state.board
    size = board.size

    # Avoid endgame search during bomb activity
    if state.placed is not None:
        return None

    if state.pickup or state.has_bomb:
        return None

    # A future bomb spawn could reconnect territories
    if state.t <= 12:
        return None

    blocked = (
        set(board.obstacles)
        | set(board.trails)
    )

    my_area = reachable(
        board.pos, blocked, size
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

    # Only search when territories appear separated
    if my_area & opponents:
        return None

    if len(my_area) > MAX_EXACT_CELLS:
        return None

    deadline = time.perf_counter() + TIME_LIMIT

    cells = {
        cell: i
        for i, cell in enumerate(sorted(my_area))
    }

    start_mask = 1 << cells[board.pos]

    best_move = None
    best_score = -1

    @lru_cache(maxsize=100000)
    def longest_path(pos, visited):

        if time.perf_counter() >= deadline:
            raise SearchTimeout()

        best = 0

        options = [
            nxt for nxt in neighbours(
                pos, blocked, size
            )
            if nxt in cells
            and not visited & (1 << cells[nxt])
        ]

        # Explore constrained cells first
        options.sort(
            key=lambda nxt: sum(
                1 for cell in neighbours(
                    nxt, blocked, size
                )
                if cell in cells
                and not visited & (1 << cells[cell])
            )
        )

        for nxt in options:

            bit = 1 << cells[nxt]

            length = 1 + longest_path(
                nxt, visited | bit
            )

            best = max(best, length)

            # Stop if every remaining cell is visited
            remaining = len(cells) - visited.bit_count()

            if best == remaining:
                break

        return best

    try:

        for direction in board.legal_moves():

            target = board.simulate_move(direction)

            if target not in cells:
                continue

            mask = start_mask | (
                1 << cells[target]
            )

            score = 1 + longest_path(
                target, mask
            )

            if score > best_score:

                best_score = score
                best_move = direction

            if best_score == len(my_area) - 1:
                break

    except SearchTimeout:
        pass

    finally:
        longest_path.cache_clear()

    return best_move
