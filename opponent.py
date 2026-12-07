
from client.types import DIR_DELTAS


def distance(a, b):

    return max(
        abs(a[0] - b[0]),
        abs(a[1] - b[1])
    )


def update_opponent(state, match_state):

    board = state.board

    # Confirmed opponent position
    if board.opp is not None:

        positions = {board.opp}

        match_state["opponent_positions"] = positions
        match_state["opponent_turn"] = state.t

        return positions

    previous = match_state.get(
        "opponent_positions", set()
    )

    if not previous and board.opp_last_seen is not None:

        previous = {board.opp_last_seen}

    last_turn = match_state.get(
        "opponent_turn", state.t - 1
    )

    elapsed = max(0, state.t - last_turn)

    possible = set(previous)

    # Predict possible opponent movements
    for _ in range(min(elapsed, board.size)):

        expanded = set(possible)

        for r, c in possible:

            for dr, dc in DIR_DELTAS.values():

                nr = r + dr
                nc = c + dc

                if (
                    0 <= nr < board.size
                    and 0 <= nc < board.size
                    and (nr, nc) not in board.obstacles
                ):

                    expanded.add((nr, nc))

        possible = expanded

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {board.pos}
    )

    if state.placed is not None:

        blocked.add(state.placed.pos)

    # Hidden opponent cannot be inside visible area
    possible = {
        cell for cell in possible
        if cell not in blocked
        and distance(cell, board.pos) > 2
    }

    # Recover if previous predictions become invalid
    if not possible:

        possible = {
            (r, c)
            for r in range(board.size)
            for c in range(board.size)
            if (r, c) not in blocked
            and distance((r, c), board.pos) > 2
        }

    match_state["opponent_positions"] = possible
    match_state["opponent_turn"] = state.t

    return possible


def opponent_risk(target, positions):

    if not positions:
        return 0

    risk = 0

    for position in positions:

        d = distance(target, position)

        if d == 0:
            risk += 150

        elif d == 1:
            risk += 60

        elif d == 2:
            risk += 12

        elif d == 3:
            risk += 4

    return risk / len(positions)
