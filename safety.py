
from client.types import DIR_DELTAS


def distance(a, b):
    return max(
        abs(a[0] - b[0]),
        abs(a[1] - b[1])
    )


# Validate legal movement directions
def valid_directions(state):

    board = state.board

    blocked = (
        set(board.obstacles)
        | set(board.trails)
    )

    if board.opp is not None:
        blocked.add(board.opp)

    if state.placed is not None:
        blocked.add(state.placed.pos)

    valid = []

    for direction in board.legal_moves():

        target = board.simulate_move(direction)

        if target is not None:
            if target not in blocked:
                valid.append(direction)

    return valid


# Emergency fallback movement
def emergency_move(state):

    board = state.board
    valid = valid_directions(state)

    if not valid:
        return "N"

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {board.pos}
    )

    if board.opp is not None:
        blocked.add(board.opp)

    if state.placed is not None:
        blocked.add(state.placed.pos)

    best = valid[0]
    best_score = float("-inf")

    for direction in valid:

        target = board.simulate_move(direction)

        mobility = 0

        for dr, dc in DIR_DELTAS.values():

            r = target[0] + dr
            c = target[1] + dc

            if 0 <= r < board.size:
                if 0 <= c < board.size:
                    if (r, c) not in blocked:
                        mobility += 1

        score = mobility * 10

        if mobility == 0:
            score -= 10000

        if state.placed is not None:

            if distance(
                target, state.placed.pos
            ) <= 1:

                score -= 100000

        if score > best_score:
            best_score = score
            best = direction

    return best
