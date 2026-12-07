
import random
import time
from collections import Counter

from client.board import BoardState
from client.types import TurnState, PlacedBomb, DIR_DELTAS
from client import move, place_bomb

from play import on_turn
from strategy import flood_fill, distance

SIZE = 9
MATCHES = 100
TIMEOUT_MS = 3000
CENTER = (4, 4)


# Generate symmetric obstacles
def generate_obstacles(rng):

    obstacles = set()
    count = rng.choice([2, 4, 6])

    reserved = {(4, 3), (4, 4), (4, 5)}

    while len(obstacles) < count:

        r = rng.randrange(SIZE)
        c = rng.randrange(SIZE)

        a = (r, c)
        b = (SIZE - 1 - r, SIZE - 1 - c)

        if a in reserved or b in reserved:
            continue

        obstacles.update([a, b])

    return obstacles


def destination(pos, direction):

    dr, dc = DIR_DELTAS[direction]

    return pos[0] + dr, pos[1] + dc


# Calculate legal moves using the full board
def legal_moves(pos, opp, obstacles, trails, bomb):

    blocked = obstacles | trails | {opp}

    if bomb is not None:
        blocked = blocked | {bomb["pos"]}

    result = []

    for direction in DIR_DELTAS:

        r, c = destination(pos, direction)

        if 0 <= r < SIZE and 0 <= c < SIZE:

            if (r, c) not in blocked:
                result.append(direction)

    return result


# Create partial visibility for each player
def create_state(
    board, player, pos, opp, trails,
    turn, pickup, has_bomb, bomb
):

    visible_opp = (
        opp if distance(pos, opp) <= 2 else None
    )

    visible_trails = {
        cell for cell in trails
        if distance(cell, pos) <= 2
    }

    placed = None

    if bomb is not None:

        placed = PlacedBomb(
            pos=bomb["pos"],
            pt=bomb["pt"],
            cd=(
                bomb["cd"]
                if bomb["owner"] == player
                else None
            )
        )

    board.update_from_turn(
        t=turn,
        pos=pos,
        opp=visible_opp,
        trails=visible_trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0
    )

    return TurnState(
        t=turn,
        pos=pos,
        opp=visible_opp,
        trails=visible_trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=0,
        board=board
    )


# Different opponent strategies
def opponent_action(state, strategy, rng):

    board = state.board

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {board.pos}
    )

    if board.opp is not None:
        blocked.add(board.opp)

    if state.placed is not None:
        blocked.add(state.placed.pos)

    candidates = [
        d for d in board.legal_moves()
        if board.simulate_move(d) not in blocked
    ]

    if not candidates:
        return move("N")

    # Avoid active bombs
    if state.placed is not None:

        safe = [
            d for d in candidates
            if distance(
                board.simulate_move(d),
                state.placed.pos
            ) > 1
        ]

        if safe:
            candidates = safe

    # Bomb-capable opponent
    if strategy == "bomber":

        if state.has_bomb and state.placed is None:

            if rng.random() < 0.25:
                return place_bomb(
                    rng.choice([2, 3, 4, 5])
                )

    if strategy == "random":
        return move(rng.choice(candidates))

    if strategy == "aggressive":

        target = board.opp or board.opp_last_seen

        if target is not None:

            chosen = min(
                candidates,
                key=lambda d: distance(
                    board.simulate_move(d),
                    target
                )
            )

            return move(chosen)

    # Greedy territory opponent
    chosen = max(
        candidates,
        key=lambda d: flood_fill(
            board.simulate_move(d),
            blocked,
            SIZE
        )
    )

    return move(chosen)


# Simulate one complete match
def simulate_match(strategy, seed):

    rng = random.Random(seed)

    obstacles = generate_obstacles(rng)
    trails = set()

    a, b = (4, 3), (4, 5)

    if seed % 2:
        a, b = b, a

    
    board_a = BoardState.from_start(
        size=SIZE,
        you="A",
        pos=a,
        opp_start=b,
        obstacles=obstacles
    )

    board_b = BoardState.from_start(
        size=SIZE,
        you="B",
        pos=b,
        opp_start=a,
        obstacles=obstacles
    )

    match_state = {
        "you": "A",
        "opponent_positions": {b},
        "opponent_turn": 0
    }

    stats = Counter()
    timings = []

    spawn_turn = rng.randint(3, 12)

    spawned = False
    pickup = False

    has_a = False
    has_b = False

    bomb = None

    def finish(result, turn):

        return result, turn, timings, stats

    for turn in range(1, 151):

        # Spawn bomb pickup
        if not spawned and spawn_turn <= turn <= 12:

            if CENTER not in (a, b):

                trails.discard(CENTER)

                pickup = True
                spawned = True
                stats["spawned"] += 1

        # Check legal moves before actions
        legal_a = legal_moves(
            a, b, obstacles, trails, bomb
        )

        legal_b = legal_moves(
            b, a, obstacles, trails, bomb
        )

        if not legal_a and not legal_b:
            return finish("draw", turn)

        if not legal_a:
            return finish("loss", turn)

        if not legal_b:
            return finish("win", turn)

        # Build player-specific observations
        state_a = create_state(
            board_a, "A", a, b, trails,
            turn, pickup, has_a, bomb
        )

        state_b = create_state(
            board_b, "B", b, a, trails,
            turn, pickup, has_b, bomb
        )

        # Execute actual competition agent
        started = time.perf_counter()

        action_a = on_turn(
            state_a, match_state, stats
        )

        elapsed = (
            time.perf_counter() - started
        ) * 1000

        timings.append(elapsed)

        if elapsed >= TIMEOUT_MS:
            return finish("timeout", turn)

        action_b = opponent_action(
            state_b, strategy, rng
        )

        # Validate both actions
        def valid_action(action, legal, held):

            if action.kind == "MOVE":
                return action.dir in legal

            if action.kind == "BOMB":

                return (
                    held
                    and bomb is None
                    and action.cd in (2, 3, 4, 5)
                )

            return False

        if not valid_action(
            action_a, legal_a, has_a
        ):
            return finish("invalid", turn)

        if not valid_action(
            action_b, legal_b, has_b
        ):
            stats["opponent_invalid"] += 1
            return finish("win", turn)

        # Calculate simultaneous destinations
        next_a = (
            destination(a, action_a.dir)
            if action_a.kind == "MOVE"
            else a
        )

        next_b = (
            destination(b, action_b.dir)
            if action_b.kind == "MOVE"
            else b
        )

        # Resolve collisions
        if next_a == next_b:

            trails.add(next_a)

            stats["collisions"] += 1

            if pickup and next_a == CENTER:

                pickup = False
                stats["pickup_destroyed"] += 1

        else:

            if next_a != a:

                trails.add(a)
                a = next_a

                if pickup and a == CENTER:

                    has_a = True
                    pickup = False
                    stats["collected"] += 1

            if next_b != b:

                trails.add(b)
                b = next_b

                if pickup and b == CENTER:

                    has_b = True
                    pickup = False
                    stats["opponent_collected"] += 1

        # Bomb placement
        if action_a.kind == "BOMB":

            bomb = {
                "pos": a,
                "pt": turn,
                "cd": action_a.cd,
                "owner": "A"
            }

            has_a = False
            stats["bombs_placed"] += 1

        elif action_b.kind == "BOMB":

            bomb = {
                "pos": b,
                "pt": turn,
                "cd": action_b.cd,
                "owner": "B"
            }

            has_b = False
            stats["opponent_bombs"] += 1

        # Explosion occurs after movement
        if bomb is not None:

            if turn >= bomb["pt"] + bomb["cd"]:

                blast = bomb["pos"]

                dead_a = distance(a, blast) <= 1
                dead_b = distance(b, blast) <= 1

                removed = {
                    cell for cell in trails
                    if distance(cell, blast) <= 1
                }

                trails.difference_update(removed)

                stats["explosions"] += 1
                stats["trails_cleared"] += len(removed)

                if dead_a:

                    stats["bomb_deaths"] += 1

                    if bomb["owner"] == "A":
                        stats["self_eliminations"] += 1

                if dead_b:
                    stats["opponent_bomb_deaths"] += 1

                bomb = None

                if dead_a and dead_b:
                    return finish("draw", turn)

                if dead_a:
                    return finish("loss", turn)

                if dead_b:
                    return finish("win", turn)

    return finish("turn_limit", 150)


# Run offline tournament
def run_tournament():

    opponents = [
        "random",
        "greedy",
        "aggressive",
        "bomber"
    ]

    total_results = Counter()
    total_stats = Counter()
    all_timings = []

    started = time.perf_counter()

    for strategy in opponents:

        results = Counter()
        combined_stats = Counter()
        timings = []

        print("\n" + "=" * 45)
        print("OPPONENT:", strategy.upper())
        print("=" * 45)

        for seed in range(MATCHES):

            result, turns, times, stats = (
                simulate_match(strategy, seed)
            )

            results[result] += 1
            combined_stats.update(stats)
            timings.extend(times)

            if (seed + 1) % 10 == 0:

                print(
                    f"Progress: {seed + 1}/{MATCHES}",
                    flush=True
                )

        print("Matches:", MATCHES)
        print("Wins:", results["win"])
        print("Losses:", results["loss"])
        print("Draws:", results["draw"])
        print("Invalid:", results["invalid"])
        print("Timeouts:", results["timeout"])
        print("Turn limits:", results["turn_limit"])

        print(
            "Win rate:",
            round(results["win"] / MATCHES * 100, 2),
            "%"
        )

        print("Bombs collected:",
              combined_stats["collected"])

        print("Bombs placed:",
              combined_stats["bombs_placed"])

        print("Self eliminations:",
              combined_stats["self_eliminations"])

        print("Strategy errors:",
              combined_stats["errors"])

        print("Fallbacks:",
              combined_stats["fallbacks"])

        if timings:

            print(
                "Average decision:",
                round(sum(timings) / len(timings), 3),
                "ms"
            )

            print(
                "Maximum decision:",
                round(max(timings), 3),
                "ms"
            )

        total_results.update(results)
        total_stats.update(combined_stats)
        all_timings.extend(timings)

    total = MATCHES * len(opponents)

    print("\n" + "=" * 45)
    print("FINAL TOURNAMENT SUMMARY")
    print("=" * 45)

    print("Total matches:", total)
    print("Total wins:", total_results["win"])
    print("Total losses:", total_results["loss"])
    print("Total draws:", total_results["draw"])
    print("Invalid moves:", total_results["invalid"])
    print("Timeouts:", total_results["timeout"])
    print("Turn limits:", total_results["turn_limit"])

    print(
        "Overall win rate:",
        round(total_results["win"] / total * 100, 2),
        "%"
    )

    print("Bombs collected:", total_stats["collected"])
    print("Bombs placed:", total_stats["bombs_placed"])
    print("Explosions:", total_stats["explosions"])

    print("Self eliminations:",
          total_stats["self_eliminations"])

    print("Strategy errors:", total_stats["errors"])
    print("Fallbacks:", total_stats["fallbacks"])

    if all_timings:

        print(
            "Maximum decision time:",
            round(max(all_timings), 3),
            "ms"
        )

    print(
        "Total testing time:",
        round(time.perf_counter() - started, 2),
        "seconds"
    )


if __name__ == "__main__":
    run_tournament()
