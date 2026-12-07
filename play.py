"""AgentWars Python starter entry point.

Edit `setup_match`, `on_turn`, and `on_match_end` below to implement your bot.
Configure SERVER_URL, TEAM_NAME, TEAM_TOKEN, and VIEWER_PORT via env vars.
Do NOT modify anything inside `client/`.

Available Actions (returned by `on_turn`):

1. `move(direction)`
    Moves your agent 1 tile in the given compass direction:
    `'N'`, `'NE'`, `'E'`, `'SE'`, `'S'`, `'SW'`, `'W'`, or `'NW'`.
    - Leaves a permanent trail on the tile you moved from.
    - Cannot move out of bounds, into obstacles, into existing trails,
      or onto the opponent's current tile (`state.board.legal_moves()` lists valid moves).
    - Stepping onto the center tile `(4, 4)` when `state.pickup` is `True`
      picks up the bomb (`state.has_bomb` becomes `True`).

2. `place_bomb(countdown)`
    Places a bomb on your current tile with a fuse of `2`, `3`, `4`, or `5` turns.
    - Requires `state.has_bomb` to be `True` (otherwise the server rejects it).
    - Consumes your turn: you stay in place and do not leave a new trail.
    - When the countdown reaches `0`, it detonates in a 3x3 blast centered on
      the bomb's tile, destroying trails and obstacles and eliminating any agent
      caught inside (hitting both agents results in a draw).
"""



from __future__ import annotations

import random
from typing import Any

from strategy import choose_move
from bomb_strategy import choose_bomb, safe_bomb_move
from opponent import update_opponent
from safety import valid_directions, emergency_move
from endgame import choose_endgame

from time_manager import TimeManager, SearchTimeout

from client import (
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent
)


TIME_BUDGET = 1.8


# Tournament statistics
tournament_state = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "decisions": 0,
    "fallbacks": 0,
    "errors": 0,
    "timeouts": 0,
    "endgame_moves": 0,
    "bombs_placed": 0,
    "bomb_escape_moves": 0,
    "total_decision_ms": 0.0,
    "max_decision_ms": 0.0,
    "strategy_usage": {}
}


# Safely update statistics
def increment(stats, key, amount=1):

    stats[key] = stats.get(key, 0) + amount


# Record strategy usage
def record_strategy(
    mode,
    match_state,
    tournament_state
):

    match_state["current_strategy"] = mode

    match_usage = match_state.setdefault(
        "strategy_usage", {}
    )

    total_usage = tournament_state.setdefault(
        "strategy_usage", {}
    )

    increment(match_usage, mode)
    increment(total_usage, mode)


# Initialize each match
def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any]
) -> dict[str, Any]:

    return {
        "match_id": start.match_id,
        "you": start.you,
        "rng": random.Random(),
        "opponent_positions": {start.opp_start},
        "opponent_turn": 0,
        "current_strategy": None,
        "strategy_usage": {},
        "decisions": 0,
        "fallbacks": 0,
        "timeouts": 0,
        "errors": 0,
        "total_decision_ms": 0.0,
        "max_decision_ms": 0.0
    }


# Record match and tournament statistics
def record_stat(
    match_state,
    tournament_state,
    key,
    amount=1
):

    increment(match_state, key, amount)
    increment(tournament_state, key, amount)


# Main decision-making function
def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any]
) -> Action:

    # Shared global execution deadline
    timer = TimeManager(TIME_BUDGET)

    fallback = emergency_move(state)
    valid = valid_directions(state)

    chosen = fallback

    mode = "FALLBACK"

    try:

        if not valid:
            mode = "NO_LEGAL_MOVE"
            return move(fallback)

        if fallback not in valid:

            fallback = valid[0]
            chosen = fallback

        timer.check()

        # STEP 1: Active bomb survival
        if state.placed is not None:

            candidate = safe_bomb_move(
                state,
                fallback,
                timer=timer
            )

            if candidate in valid:

                chosen = candidate
                mode = "BOMB_ESCAPE"

                record_stat(
                    match_state,
                    tournament_state,
                    "bomb_escape_moves"
                )

            else:

                record_stat(
                    match_state,
                    tournament_state,
                    "fallbacks"
                )

            timer.check()

            # Maintain opponent tracking
            if timer.can_run(0.05):

                update_opponent(
                    state,
                    match_state,
                    timer=timer
                )

            return move(chosen)

        # STEP 2: Track opponent
        possible_opponents = update_opponent(
            state,
            match_state,
            timer=timer
        )

        timer.check()

        # STEP 3: Bomb placement strategy
        if (
            state.has_bomb
            and timer.can_run(0.15)
        ):

            countdown = choose_bomb(
                state,
                timer=timer
            )

            if countdown in (2, 3, 4, 5):

                mode = "BOMB_PLACEMENT"

                record_stat(
                    match_state,
                    tournament_state,
                    "bombs_placed"
                )

                return place_bomb(countdown)

            timer.check()

        # STEP 4: Exact endgame optimization
        endgame_move = None

        if timer.can_run(0.10):

            endgame_move = choose_endgame(
                state,
                possible_opponents,
                timer=timer
            )

            if endgame_move in valid:

                chosen = endgame_move
                mode = "EXACT_ENDGAME"

                record_stat(
                    match_state,
                    tournament_state,
                    "endgame_moves"
                )

            timer.check()

        # STEP 5: Adaptive main strategy
        if endgame_move not in valid:

            if timer.can_run(0.10):

                strategy_info = {}

                candidate = choose_move(
                    state,
                    possible_opponents,
                    timer=timer,
                    strategy_info=strategy_info
                )

                if candidate in valid:

                    chosen = candidate

                    mode = strategy_info.get(
                        "mode",
                        "ADAPTIVE_UNCLASSIFIED"
                    )

                else:

                    record_stat(
                        match_state,
                        tournament_state,
                        "fallbacks"
                    )

                timer.check()

            else:

                record_stat(
                    match_state,
                    tournament_state,
                    "fallbacks"
                )

        # STEP 6: Final movement validation
        if chosen not in valid:

            record_stat(
                match_state,
                tournament_state,
                "fallbacks"
            )

            chosen = fallback
            mode = "FALLBACK"

        return move(chosen)

    # Global deadline protection
    except SearchTimeout:

        record_stat(
            match_state,
            tournament_state,
            "timeouts"
        )

        record_stat(
            match_state,
            tournament_state,
            "fallbacks"
        )

        return move(
            chosen if chosen in valid else fallback
        )

    # Unexpected error protection
    except Exception as error:

        record_stat(
            match_state,
            tournament_state,
            "errors"
        )

        record_stat(
            match_state,
            tournament_state,
            "fallbacks"
        )

        print("Strategy error:", error)

        return move(
            chosen if chosen in valid else fallback
        )

    finally:

        elapsed_ms = timer.elapsed() * 1000

        record_strategy(
            mode,
            match_state,
            tournament_state
        )

        record_stat(
            match_state,
            tournament_state,
            "decisions"
        )

        record_stat(
            match_state,
            tournament_state,
            "total_decision_ms",
            elapsed_ms
        )

        match_state["max_decision_ms"] = max(
            match_state.get(
                "max_decision_ms", 0.0
            ),
            elapsed_ms
        )

        tournament_state["max_decision_ms"] = max(
            tournament_state.get(
                "max_decision_ms", 0.0
            ),
            elapsed_ms
        )


# Print strategy usage
def print_strategy_usage(usage):

    total = sum(usage.values())

    if not total:
        return

    for mode, count in sorted(
        usage.items(),
        key=lambda item: item[1],
        reverse=True
    ):

        percentage = count / total * 100

        print(
            f"{mode}: "
            f"{count} ({percentage:.1f}%)"
        )


# Update match results
def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any]
):

    increment(tournament_state, "matches")

    if end.is_draw:

        increment(tournament_state, "draws")

        result = "DRAW"

    elif end.is_win:

        increment(tournament_state, "wins")

        result = "VICTORY"

    else:

        increment(tournament_state, "losses")

        result = "DEFEAT"

    matches = tournament_state.get("matches", 0)
    wins = tournament_state.get("wins", 0)
    draws = tournament_state.get("draws", 0)
    losses = tournament_state.get("losses", 0)

    decisions = tournament_state.get(
        "decisions", 0
    )

    match_decisions = match_state.get(
        "decisions", 0
    )

    win_rate = (
        wins / matches * 100
        if matches else 0
    )

    non_loss_rate = (
        (wins + draws) / matches * 100
        if matches else 0
    )

    average_ms = (
        tournament_state.get(
            "total_decision_ms", 0
        ) / decisions
        if decisions else 0
    )

    match_average_ms = (
        match_state.get(
            "total_decision_ms", 0
        ) / match_decisions
        if match_decisions else 0
    )

    # Current match statistics
    print("\n========== MATCH RESULT ==========")

    print("Result:", result)
    print("Reason:", end.reason)
    print("Final turn:", end.t)
    print("Decisions:", match_decisions)

    print(
        "Fallbacks:",
        match_state.get("fallbacks", 0)
    )

    print(
        "Timeouts:",
        match_state.get("timeouts", 0)
    )

    print(
        "Errors:",
        match_state.get("errors", 0)
    )

    print(
        f"Average decision: "
        f"{match_average_ms:.2f} ms"
    )

    print(
        f"Maximum decision: "
        f"{match_state.get('max_decision_ms', 0):.2f} ms"
    )

    print("\n----- MATCH STRATEGY USAGE -----")

    print_strategy_usage(
        match_state.get("strategy_usage", {})
    )

    # Overall tournament statistics
    print("\n========== AGENT STATISTICS ==========")

    print("Matches:", matches)
    print("Wins:", wins)
    print("Draws:", draws)
    print("Losses:", losses)

    print(f"Win rate: {win_rate:.2f}%")
    print(f"Non-loss rate: {non_loss_rate:.2f}%")

    print("Decisions:", decisions)

    print(
        "Fallbacks:",
        tournament_state.get("fallbacks", 0)
    )

    print(
        "Timeouts:",
        tournament_state.get("timeouts", 0)
    )

    print(
        "Errors:",
        tournament_state.get("errors", 0)
    )

    print(
        "Bombs placed:",
        tournament_state.get("bombs_placed", 0)
    )

    print(
        "Bomb escape moves:",
        tournament_state.get("bomb_escape_moves", 0)
    )

    print(
        "Endgame moves:",
        tournament_state.get("endgame_moves", 0)
    )

    print(
        f"Average decision: "
        f"{average_ms:.2f} ms"
    )

    print(
        f"Maximum decision: "
        f"{tournament_state.get('max_decision_ms', 0):.2f} ms"
    )

    print("\n----- TOTAL STRATEGY USAGE -----")

    print_strategy_usage(
        tournament_state.get("strategy_usage", {})
    )

    print("======================================\n")


# Start agent
if __name__ == "__main__":

    run_agent(
        setup_match,
        on_turn,
        on_match_end,
        tournament_state
    )
