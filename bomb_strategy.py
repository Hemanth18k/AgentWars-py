
from functools import lru_cache
from client.types import DIR_DELTAS
from strategy import distance, flood_fill


def neighbours(pos, blocked, size):

    for dr, dc in DIR_DELTAS.values():

        r = pos[0] + dr
        c = pos[1] + dc

        if 0 <= r < size and 0 <= c < size:

            if (r, c) not in blocked:
                yield (r, c)


# Check a safe route across all possible fuses
@lru_cache(maxsize=20000)
def safe_path(pos, bomb, blocked, size, fuses):

    if not fuses:
        return True

    if 0 in fuses:

        if distance(pos, bomb) <= 1:
            return False

    future_fuses = tuple(
        fuse - 1
        for fuse in fuses
        if fuse > 0
    )

    if not future_fuses:
        return True

    new_blocked = blocked | {pos}

    options = list(
        neighbours(pos, new_blocked, size)
    )

    # Prefer moving away from the explosion
    options.sort(
        key=lambda cell: distance(cell, bomb),
        reverse=True
    )

    for nxt in options:

        if safe_path(
            nxt,
            bomb,
            new_blocked,
            size,
            future_fuses
        ):
            return True

    return False


# Decide whether placing a bomb is beneficial
def choose_bomb(state):

    if not state.has_bomb:
        return None

    if state.placed is not None:
        return None

    safe_path.cache_clear()

    board = state.board
    pos = board.pos
    opp = board.opp
    size = board.size

    blocked = (
        set(board.obstacles)
        | set(board.trails)
    )

    if opp is not None:
        blocked.add(opp)

    blast = {
        (r, c)
        for r in range(size)
        for c in range(size)
        if distance((r, c), pos) <= 1
    }

    cleared_trails = board.trails & blast

    if not cleared_trails:
        return None

    current_area = flood_fill(
        pos, blocked, size
    )

    new_area = flood_fill(
        pos,
        blocked - cleared_trails,
        size
    )

    territory_gain = new_area - current_area

    mobility = len(list(
        neighbours(pos, blocked, size)
    ))

    # Avoid unnecessary bomb usage
    if territory_gain <= 0:
        return None

    if territory_gain < 6 and mobility > 2:
        return None

    # Avoid placing bombs near opponents
    if opp is not None:

        if distance(pos, opp) <= 3:
            return None

    # Choose the shortest safe countdown
    for countdown in (2, 3, 4, 5):

        if safe_path(
            pos,
            pos,
            frozenset(blocked | {pos}),
            size,
            (countdown,)
        ):

            return countdown

    return None


# Calculate possible remaining countdowns
def remaining_fuses(state):

    bomb = state.placed

    if bomb is None:
        return ()

    elapsed = state.t - bomb.pt

    if bomb.cd is not None:

        return (
            max(0, bomb.cd - elapsed),
        )

    possible = tuple(
        fuse - elapsed
        for fuse in (2, 3, 4, 5)
        if fuse >= elapsed
    )

    return possible or (0,)


# Select the safest movement during bomb activity
def safe_bomb_move(state, fallback):

    if state.placed is None:
        return fallback

    safe_path.cache_clear()

    board = state.board
    bomb = state.placed.pos
    size = board.size

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {bomb, board.pos}
    )

    if board.opp is not None:
        blocked.add(board.opp)

    fuses = remaining_fuses(state)

    best_move = None
    best_score = float("-inf")

    for direction in board.legal_moves():

        target = board.simulate_move(direction)

        if target is None:
            continue

        if target in blocked:
            continue

        area = flood_fill(
            target, blocked, size
        )

        mobility = len(list(
            neighbours(target, blocked, size)
        ))

        score = area * 3 + mobility * 5

        outside_blast = (
            distance(target, bomb) > 1
        )

        # Check one route against all possible fuses
        safe = safe_path(
            target,
            bomb,
            frozenset(blocked),
            size,
            fuses
        )

        if not safe:
            score -= 100000

        if 0 in fuses and not outside_blast:
            score -= 1000000

        if outside_blast:
            score += 1000

        if mobility == 0:
            score -= 5000

        if direction == fallback:
            score += 10

        if score > best_score:

            best_score = score
            best_move = direction

    if best_move is not None:
        return best_move

    return fallback
