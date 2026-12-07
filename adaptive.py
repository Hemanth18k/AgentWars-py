
from dataclasses import dataclass


# Dynamic strategy configuration
@dataclass(frozen=True)
class StrategyWeights:

    mode: str
    territory: float
    survival: float
    mobility: float
    escape: float
    aggression: float
    bomb: float
    risk: float


# Define all playing modes
STRATEGIES = {

    "OPENING": StrategyWeights(
        "OPENING",
        1.8, 1.0, 1.5, 1.2, 1.0, 1.2, 0.8
    ),

    "AGGRESSIVE": StrategyWeights(
        "AGGRESSIVE",
        1.6, 1.2, 1.0, 1.0, 1.8, 1.2, 0.8
    ),

    "DEFENSIVE": StrategyWeights(
        "DEFENSIVE",
        1.2, 2.0, 1.6, 1.8, 0.4, 0.8, 1.5
    ),

    "EXPLORATION": StrategyWeights(
        "EXPLORATION",
        1.3, 1.8, 1.4, 1.5, 0.3, 0.8, 1.5
    ),

    "BALANCED": StrategyWeights(
        "BALANCED",
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
    ),

    "SURVIVAL": StrategyWeights(
        "SURVIVAL",
        0.8, 2.5, 1.5, 2.0, 0.2, 0.3, 1.5
    ),

    "ENDGAME": StrategyWeights(
        "ENDGAME",
        1.0, 2.2, 1.4, 1.8, 0.4, 0.4, 1.3
    ),

    "BOMB_ESCAPE": StrategyWeights(
        "BOMB_ESCAPE",
        0.8, 1.5, 1.8, 2.5, 0.0, 0.0, 2.0
    )
}


# Automatically select the best strategy
def select_strategy(
    state,
    my_area,
    opponent_area=None,
    mobility=0
):

    board = state.board
    turn = state.t

    # Priority 1: Escape active bombs
    if state.placed is not None:

        return STRATEGIES["BOMB_ESCAPE"]

    # Priority 2: Immediate survival
    if my_area <= 10 or mobility <= 2:

        return STRATEGIES["SURVIVAL"]

    # Priority 3: Endgame optimization
    if my_area <= 20 or turn >= 25:

        return STRATEGIES["ENDGAME"]

    # Priority 4: Opening territory capture
    if turn <= 5:

        return STRATEGIES["OPENING"]

    # Priority 5: Hidden opponent
    if board.opp is None:

        return STRATEGIES["EXPLORATION"]

    # Priority 6: Territory advantage
    if opponent_area is not None:

        advantage = my_area - opponent_area

        if advantage >= 8:

            return STRATEGIES["AGGRESSIVE"]

        if advantage <= -8:

            return STRATEGIES["DEFENSIVE"]

    # Default strategy
    return STRATEGIES["BALANCED"]


# Retrieve a strategy by name
def get_strategy(mode):

    return STRATEGIES.get(
        mode,
        STRATEGIES["BALANCED"]
    )
