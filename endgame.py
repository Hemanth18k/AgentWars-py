
import time
from functools import lru_cache

from client.types import DIR_DELTAS

TIME_LIMIT = 0.15
MAX_EXACT_CELLS = 18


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


def choose_endgame(state):

    board = state.board

    # Avoid exact search during bomb activity
    if state.placed is not None:
        return None

    if state.pickup or state.has_bomb:
        return None

    # Require confirmed opponent position
    if board.opp is None:
        return None

    blocked = (
        set(board.obstacles)
        | set(board.trails)
    )

    my_area = reachable(
        board.pos, blocked, board.size
    )

    # Only optimize separated territories
    if board.opp in my_area:
        return None

    if len(my_area) > MAX_EXACT_CELLS:
        return None

    deadline = time.perf_counter() + TIME_LIMIT

    cells = {
        cell: i
        for i, cell in enumerate(sorted(my_area))
    }

    @lru_cache(maxsize=None)
    def longest_path(pos, visited):

        if time.perf_counter() >= deadline:
            raise SearchTimeout()

        best = 0

        for nxt in neighbours(
            pos, blocked, board.size
        ):

            if nxt not in cells:
                continue

            bit = 1 << cells[nxt]

            if visited & bit:
                continue

            length = 1 + longest_path(
                nxt, visited | bit
            )

            best = max(best, length)

        return best

    best_move = None
    best_score = -1

    start_mask = 1 << cells[board.pos]

    try:

        for direction in board.legal_moves():

            target = board.simulate_move(direction)

            if target not in cells:
                continue

            mask = start_mask | (1 << cells[target])

            score = 1 + longest_path(target, mask)

            if score > best_score:

                best_score = score
                best_move = direction

            # All reachable cells can be visited
            if best_score == len(my_area) - 1:
                break

    except SearchTimeout:
        pass

    return best_move
