
import time

from functools import lru_cache
from client.types import DIR_DELTAS
from strategy import distance, flood_fill
from time_manager import SearchTimeout


COUNTDOWNS = (2, 3, 4, 5)
MIN_BOMB_SCORE = 45
BOMB_TIME = 0.25


# NEW: Calculate deadline using shared timer
def get_deadline(timer=None):

    if timer is not None:
        return timer.sub_deadline(BOMB_TIME)

    return time.perf_counter() + BOMB_TIME


# NEW: Check execution deadline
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


def blast_area(pos, size):

    return {
        (r, c)
        for r in range(size)
        for c in range(size)
        if distance((r, c), pos) <= 1
    }


# Deadline-aware recursive escape prediction
@lru_cache(maxsize=20000)
def safe_path(
    pos,
    bomb,
    blocked,
    size,
    fuses,
    deadline=float("inf")
):

    check_deadline(deadline)

    if not fuses:
        return True

    if 0 in fuses and distance(pos, bomb) <= 1:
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

    options.sort(
        key=lambda cell: (
            distance(cell, bomb),
            len(list(
                neighbours(cell, new_blocked, size)
            ))
        ),
        reverse=True
    )

    for nxt in options:

        check_deadline(deadline)

        if safe_path(
            nxt,
            bomb,
            new_blocked,
            size,
            future_fuses,
            deadline
        ):
            return True

    return False


# Predict opponent escape opportunities
def opponent_escape_options(
    opponent,
    bomb,
    blocked,
    size,
    countdown,
    deadline=float("inf")
):

    if opponent is None:
        return None

    options = list(
        neighbours(opponent, blocked, size)
    )

    safe_options = 0

    for nxt in options:

        check_deadline(deadline)

        if safe_path(
            nxt,
            bomb,
            frozenset(blocked | {opponent}),
            size,
            (countdown,),
            deadline
        ):
            safe_options += 1

    return safe_options


# Evaluate territory recovery
def territory_recovery(
    pos,
    blocked,
    trails,
    size,
    deadline=float("inf")
):

    check_deadline(deadline)

    blast = blast_area(pos, size)
    cleared = trails & blast

    if not cleared:
        return 0, 0

    before = flood_fill(
        pos, blocked, size
    )

    check_deadline(deadline)

    after = flood_fill(
        pos,
        blocked - cleared,
        size
    )

    check_deadline(deadline)

    return max(0, after - before), len(cleared)


# Offensive and defensive bomb placement
def choose_bomb(state, timer=None):

    if not state.has_bomb:
        return None

    if state.placed is not None:
        return None

    deadline = get_deadline(timer)

    safe_path.cache_clear()

    best_countdown = None
    best_score = MIN_BOMB_SCORE

    try:

        check_deadline(deadline)

        board = state.board
        pos = board.pos
        opp = board.opp
        size = board.size

        base_blocked = (
            set(board.obstacles)
            | set(board.trails)
        )

        blocked = set(base_blocked)

        if opp is not None:
            blocked.add(opp)

        mobility = len(list(
            neighbours(pos, blocked, size)
        ))

        if mobility == 0:
            return None

        current_area = flood_fill(
            pos, blocked, size
        )

        gain, cleared_count = territory_recovery(
            pos,
            blocked,
            board.trails,
            size,
            deadline
        )

        for countdown in COUNTDOWNS:

            check_deadline(deadline)

            # Mandatory self-survival check
            can_escape = safe_path(
                pos,
                pos,
                frozenset(blocked | {pos}),
                size,
                (countdown,),
                deadline
            )

            if not can_escape:
                continue

            score = (
                gain * 12
                + cleared_count * 2
            )

            score -= countdown * 5

            # Defensive urgency
            if gain > 0:

                if mobility <= 2:
                    score += 25

                if current_area <= 12:
                    score += 20

            # Offensive evaluation
            if opp is not None:

                check_deadline(deadline)

                opponent_distance = distance(
                    pos, opp
                )

                opponent_blocked = (
                    base_blocked | {pos}
                )

                opponent_mobility = len(list(
                    neighbours(
                        opp,
                        opponent_blocked,
                        size
                    )
                ))

                # Opponent is already trapped
                if opponent_mobility == 0:
                    continue

                escape_options = opponent_escape_options(
                    opp,
                    pos,
                    opponent_blocked,
                    size,
                    countdown,
                    deadline
                )

                if opponent_distance <= 2:

                    if escape_options == 0:
                        score += 150

                    elif escape_options == 1:
                        score += 35

                    else:
                        score -= 25

                elif opponent_distance <= 4:

                    if escape_options <= 1:
                        score += 15

                if (
                    opponent_distance <= 2
                    and escape_options > 1
                ):
                    score -= 35

            else:
                score -= 15

            check_deadline(deadline)

            # Preserve fully evaluated countdown
            if score > best_score:

                best_score = score
                best_countdown = countdown

    except SearchTimeout:

        # Return previously evaluated safe countdown
        return best_countdown

    finally:

        safe_path.cache_clear()

    return best_countdown


# Calculate remaining countdown possibilities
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
        for fuse in COUNTDOWNS
        if fuse >= elapsed
    )

    return possible or (0,)


# Deadline-aware active bomb movement
def safe_bomb_move(
    state,
    fallback,
    timer=None
):

    if state.placed is None:
        return fallback

    deadline = get_deadline(timer)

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
    blast = blast_area(bomb, size)

    cleared_trails = board.trails & blast

    # Estimate territory after explosion
    after_blast = (
        blocked - cleared_trails
    ) - {bomb}

    if board.pos in blast:
        after_blast.discard(board.pos)

    after_blast |= set(board.obstacles)

    if board.opp is not None:
        after_blast.add(board.opp)

    candidates = []

    # NEW: Establish a cheap emergency ranking
    for direction in board.legal_moves():

        target = board.simulate_move(direction)

        if target is None or target in blocked:
            continue

        outside_blast = distance(target, bomb) > 1

        mobility = len(list(
            neighbours(target, blocked, size)
        ))

        score = mobility * 10

        if outside_blast:
            score += 1000

        if 0 in fuses and not outside_blast:
            score -= 1000000

        if direction == fallback:
            score += 5

        candidates.append(
            (score, direction, target)
        )

    if not candidates:
        return fallback

    candidates.sort(reverse=True)

    best_move = candidates[0][1]
    best_score = float("-inf")

    try:

        for _, direction, target in candidates:

            check_deadline(deadline)

            outside_blast = (
                distance(target, bomb) > 1
            )

            area = flood_fill(
                target, blocked, size
            )

            check_deadline(deadline)

            mobility = len(list(
                neighbours(target, blocked, size)
            ))

            recovered_area = flood_fill(
                target,
                after_blast,
                size
            )

            score = (
                area * 5
                + mobility * 8
                + recovered_area * 3
            )

            safe = safe_path(
                target,
                bomb,
                frozenset(blocked),
                size,
                fuses,
                deadline
            )

            if not safe:
                score -= 100000

            if 0 in fuses and not outside_blast:
                score -= 1000000

            if outside_blast:
                score += 1000

            if mobility == 0:

                if 0 in fuses:

                    future_mobility = len(list(
                        neighbours(
                            target,
                            after_blast,
                            size
                        )
                    ))

                    if future_mobility == 0:
                        score -= 5000

                else:
                    score -= 5000

            if direction == fallback:
                score += 15

            check_deadline(deadline)

            if score > best_score:

                best_score = score
                best_move = direction

    except SearchTimeout:

        # Preserve the best evaluated movement
        return best_move

    finally:

        safe_path.cache_clear()

    return best_move
