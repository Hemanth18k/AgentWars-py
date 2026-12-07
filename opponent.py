

from client.types import DIR_DELTAS

MAX_PREDICTION_STEPS = 9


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


# Track visible and hidden opponent positions
def update_opponent(state, match_state):

    board = state.board
    size = board.size

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {board.pos}
    )

    if state.placed is not None:
        blocked.add(state.placed.pos)

    # Exact opponent position is visible
    if board.opp is not None:

        positions = {board.opp}

        match_state["opponent_positions"] = positions
        match_state["opponent_turn"] = state.t
        match_state["opponent_last_position"] = board.opp

        return positions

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

        expanded = set(possible)

        for pos in possible:

            # Fixed obstacles are permanent.
            # Historical trails may have changed.
            for nxt in neighbours(
                pos, board.obstacles, size
            ):

                expanded.add(nxt)

        possible = expanded

    # Remove impossible current positions
    possible = {
        pos for pos in possible
        if pos not in blocked
        and distance(pos, board.pos) > 2
    }

    # Recover if prediction becomes inconsistent
    if not possible:

        possible = {
            (r, c)
            for r in range(size)
            for c in range(size)
            if (r, c) not in blocked
            and distance(
                (r, c), board.pos
            ) > 2
        }

    match_state["opponent_positions"] = possible
    match_state["opponent_turn"] = state.t

    return possible


# Predict risk from hidden opponent positions
def opponent_risk(target, positions):

    if not positions:
        return 0

    total_risk = 0
    maximum_risk = 0

    for position in positions:

        d = distance(target, position)

        if d == 0:
            risk = 1000

        elif d == 1:
            risk = 150

        elif d == 2:
            risk = 60

        elif d == 3:
            risk = 20

        elif d == 4:
            risk = 5

        else:
            risk = 0

        total_risk += risk

        maximum_risk = max(
            maximum_risk, risk
        )

    average_risk = (
        total_risk / len(positions)
    )

    # Consider average danger and worst-case danger
    return (
        average_risk * 0.75
        + maximum_risk * 0.25
    )
