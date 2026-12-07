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
import time
from typing import Any

from strategy import choose_move
from bomb_strategy import choose_bomb, safe_bomb_move
from opponent import update_opponent
from safety import valid_directions, emergency_move
from endgame import choose_endgame

from client import (
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)

TIME_BUDGET = 1.8

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "decisions": 0,
    "fallbacks": 0,
    "errors": 0,
    "endgame_moves": 0,
    "max_decision_ms": 0.0,
}


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:

    return {
        "match_id": start.match_id,
        "you": start.you,
        "rng": random.Random(),
        "opponent_positions": {start.opp_start},
        "opponent_turn": 0,
    }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:

    started = time.perf_counter()

    fallback = emergency_move(state)
    valid = valid_directions(state)

    try:

        if not valid:
            return move(fallback)

        # Priority 1: Opponent tracking
        possible_opponents = update_opponent(
            state,
            match_state
        )

        # Priority 2: Active bomb avoidance
        if state.placed is not None:

            chosen = choose_move(
                state,
                possible_opponents
            )

            chosen = safe_bomb_move(
                state,
                chosen
            )

        else:

            # Priority 3: Strategic bomb placement
            if state.has_bomb:

                countdown = choose_bomb(state)

                if countdown in (2, 3, 4, 5):

                    if time.perf_counter() - started < TIME_BUDGET:

                        return place_bomb(countdown)

            # Priority 4: Endgame optimization
            
            endgame_move = choose_endgame(
    state, possible_opponents
)
            if endgame_move in valid:

                chosen = endgame_move

                tournament_state["endgame_moves"] = (
                    tournament_state.get(
                        "endgame_moves", 0
                    ) + 1
                )

            else:

                # Priority 5: Advanced movement
                chosen = choose_move(
                    state,
                    possible_opponents
                )

        # Priority 6: Validate movement
        if chosen not in valid:

            tournament_state["fallbacks"] = (
                tournament_state.get("fallbacks", 0) + 1
            )

            chosen = fallback

        # Priority 7: Time monitoring
        elapsed = time.perf_counter() - started

        if elapsed >= TIME_BUDGET:

            tournament_state["fallbacks"] = (
                tournament_state.get("fallbacks", 0) + 1
            )

            return move(fallback)

        return move(chosen)

    except Exception as error:

        tournament_state["errors"] = (
            tournament_state.get("errors", 0) + 1
        )

        tournament_state["fallbacks"] = (
            tournament_state.get("fallbacks", 0) + 1
        )

        print("Strategy error:", error)

        return move(fallback)

    finally:

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000

        tournament_state["decisions"] = (
            tournament_state.get("decisions", 0) + 1
        )

        tournament_state["max_decision_ms"] = max(
            tournament_state.get(
                "max_decision_ms", 0
            ),
            elapsed_ms
        )


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:

    tournament_state["matches"] += 1

    if end.is_draw:
        tournament_state["draws"] += 1

    elif end.is_win:
        tournament_state["wins"] += 1

    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":

    run_agent(
        setup_match,
        on_turn,
        on_match_end,
        tournament_state
    )
