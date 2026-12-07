


from functools import lru_cache
from client.types import DIR_DELTAS
from strategy import distance, flood_fill


COUNTDOWNS = (2, 3, 4, 5)
MIN_BOMB_SCORE = 45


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


# Calculate explosion area
def blast_area(pos, size):

    return {
        (r, c)
        for r in range(size)
        for c in range(size)
        if distance((r, c), pos) <= 1
    }


# Predict safe escape routes
@lru_cache(maxsize=20000)
def safe_path(pos, bomb, blocked, size, fuses):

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

        if safe_path(
            nxt,
            bomb,
            new_blocked,
            size,
            future_fuses
        ):
            return True

    return False


# NEW: Predict opponent escape opportunities
def opponent_escape_options(
    opponent, bomb, blocked, size, countdown
):

    if opponent is None:
        return None

    options = list(
        neighbours(opponent, blocked, size)
    )

    safe_options = 0

    for nxt in options:

        if safe_path(
            nxt,
            bomb,
            frozenset(blocked | {opponent}),
            size,
            (countdown - 1,)
        ):
            safe_options += 1

    return safe_options


# NEW: Evaluate territory recovery
def territory_recovery(pos, blocked, trails, size):

    blast = blast_area(pos, size)

    cleared = trails & blast

    if not cleared:
        return 0, 0

    before = flood_fill(
        pos, blocked, size
    )

    after = flood_fill(
        pos,
        blocked - cleared,
        size
    )

    return max(0, after - before), len(cleared)


# NEW: Evaluate offensive and defensive bomb placement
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
        size
    )

    best_countdown = None
    best_score = MIN_BOMB_SCORE

    for countdown in COUNTDOWNS:

        # Mandatory self-survival check
        can_escape = safe_path(
            pos,
            pos,
            frozenset(blocked | {pos}),
            size,
            (countdown,)
        )

        if not can_escape:
            continue

        # Defensive territory recovery
        score = (
            gain * 12
            + cleared_count * 2
        )

        # Prefer shorter safe countdowns
        score -= countdown * 5

        # Defensive urgency
        if gain > 0:

            if mobility <= 2:
                score += 25

            if current_area <= 12:
                score += 20

        # Offensive evaluation
        if opp is not None:

            opponent_distance = distance(pos, opp)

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

            # Opponent moves on the placement turn
            opponent_options = list(
                neighbours(
                    opp,
                    opponent_blocked,
                    size
                )
            )

            escape_options = 0

            for nxt in opponent_options:

                if safe_path(
                    nxt,
                    pos,
                    frozenset(
                        opponent_blocked | {opp}
                    ),
                    size,
                    (countdown,)
                ):
                    escape_options += 1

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

            # Avoid unnecessary close combat
            if opponent_distance <= 2:

                if escape_options > 1:
                    score -= 35

            # Avoid spending bombs when the opponent
            # is already trapped
            if opponent_mobility == 0:
                continue

        # Hidden opponent: use more conservative scoring
        else:
            score -= 15

        if score > best_score:

            best_score = score
            best_countdown = countdown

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


# Select safest movement during bomb activity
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

    blast = blast_area(bomb, size)

    cleared_trails = board.trails & blast

    best_move = None
    best_score = float("-inf")

    for direction in board.legal_moves():

        target = board.simulate_move(direction)

        if target is None or target in blocked:
            continue

        outside_blast = (
            distance(target, bomb) > 1
        )

        area = flood_fill(
            target, blocked, size
        )

        mobility = len(list(
            neighbours(target, blocked, size)
        ))

        # Estimate accessible territory after explosion
        after_blast = (
            blocked - cleared_trails
        ) - {bomb}

        # Obstacles must remain blocked
        after_blast |= set(board.obstacles)

        if board.opp is not None:
            after_blast.add(board.opp)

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

        # Check route against all possible fuses
        safe = safe_path(
            target,
            bomb,
            frozenset(blocked),
            size,
            fuses
        )

        if not safe:
            score -= 100000

        # Never intentionally enter an immediate blast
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

        # Preserve the original strategic preference
        if direction == fallback:
            score += 15

        if score > best_score:

            best_score = score
            best_move = direction

    if best_move is not None:
        return best_move

    return fallback
