


import time

from client.types import DIR_DELTAS
from time_manager import SearchTimeout


MAX_PREDICTION_STEPS = 9
PREDICTION_TIME = 0.05


# NEW: Shared deadline allocation
def get_deadline(timer=None):

    if timer is not None:
        return timer.sub_deadline(PREDICTION_TIME)

    return time.perf_counter() + PREDICTION_TIME


def check_deadline(deadline):

    if time.perf_counter() >= deadline:
        raise SearchTimeout()


def distance(a, b):

    return max(
        abs(a[0] - b[0]),
        abs(a[1] - b[1])
    )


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


# NEW: Conservative fallback prediction
def fallback_positions(board, state):

    blocked = set(board.obstacles) | {board.pos}

    return {
        (r, c)
        for r in range(board.size)
        for c in range(board.size)
        if (r, c) not in blocked
        and distance((r, c), board.pos) > 2
    }


# Deadline-aware opponent tracking
def update_opponent(
    state,
    match_state,
    timer=None
):

    board = state.board
    size = board.size

    deadline = get_deadline(timer)

    # Exact opponent position is visible
    if board.opp is not None:

        positions = {board.opp}

        match_state["opponent_positions"] = positions
        match_state["opponent_turn"] = state.t
        match_state["opponent_last_position"] = board.opp

        return positions

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {board.pos}
    )

    # An opponent may still occupy a bomb
    # immediately after placing it.
    if state.placed is not None:

        if state.t <= state.placed.pt + 1:
            blocked.discard(state.placed.pos)
        else:
            blocked.add(state.placed.pos)

    try:

        check_deadline(deadline)

        # Retrieve previous possible positions
        previous = set(
            match_state.get(
                "opponent_positions", set()
            )
        )

        if not previous and board.opp_last_seen is not None:

            previous = {board.opp_last_seen}

        last_turn = match_state.get(
            "opponent_turn", state.t - 1
        )

        elapsed = max(
            0, state.t - last_turn
        )

        possible = set(previous)

        # Predict movement through unseen territory
        for _ in range(
            min(elapsed, MAX_PREDICTION_STEPS)
        ):

            check_deadline(deadline)

            expanded = set(possible)

            for pos in possible:

                check_deadline(deadline)

                # Fixed obstacles are permanent.
                # Historical trails may have changed.
                for nxt in neighbours(
                    pos, board.obstacles, size
                ):

                    expanded.add(nxt)

            # Stop when prediction stops expanding
            if expanded == possible:
                break

            possible = expanded

        check_deadline(deadline)

        # Remove impossible current positions
        possible = {
            pos for pos in possible
            if pos not in blocked
            and distance(pos, board.pos) > 2
        }

        # Recover from inconsistent prediction
        if not possible:

            possible = fallback_positions(
                board, state
            )

    except SearchTimeout:

        # Do not rely on incomplete predictions
        possible = fallback_positions(
            board, state
        )

    match_state["opponent_positions"] = possible
    match_state["opponent_turn"] = state.t

    return possible


# NEW: Predefined risk scores
RISK_SCORES = {
    0: 1000,
    1: 150,
    2: 60,
    3: 20,
    4: 5
}


# Deadline-aware hidden opponent risk
def opponent_risk(
    target,
    positions,
    timer=None
):

    if not positions:
        return 0

    deadline = get_deadline(timer)

    total_risk = 0
    maximum_risk = 0

    try:

        for position in positions:

            check_deadline(deadline)

            d = distance(
                target, position
            )

            risk = RISK_SCORES.get(d, 0)

            total_risk += risk

            maximum_risk = max(
                maximum_risk, risk
            )

    except SearchTimeout:

        # Propagate timeout instead of returning
        # a misleading partial risk score.
        raise

    average_risk = (
        total_risk / len(positions)
    )

    # Average danger and worst-case danger
    return (
        average_risk * 0.75
        + maximum_risk * 0.25
    )
