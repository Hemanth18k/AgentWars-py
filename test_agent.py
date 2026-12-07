
import unittest
import time

from client.board import BoardState
from client.types import TurnState, PlacedBomb

from play import on_turn
from safety import valid_directions
from opponent import update_opponent
from bomb_strategy import safe_bomb_move
from endgame import choose_endgame
from strategy import distance, flood_fill
from simulator import simulate_match


# Create a custom game state
def create_state(
    pos=(4, 3),
    opp=(4, 5),
    obstacles=None,
    trails=None,
    pickup=False,
    has_bomb=False,
    placed=None,
    turn=5
):

    obstacles = set(obstacles or [])
    trails = set(trails or [])

    board = BoardState.from_start(
        size=9,
        you="A",
        pos=pos,
        opp_start=opp or (8, 8),
        obstacles=obstacles
    )

    board.update_from_turn(
        t=turn,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0
    )

    return TurnState(
        t=turn,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=0,
        board=board
    )


class TestAgent(unittest.TestCase):

    # Test 1: Distance calculation
    def test_distance(self):

        self.assertEqual(
            distance((0, 0), (3, 4)), 4
        )

    # Test 2: Territory calculation
    def test_flood_fill(self):

        self.assertEqual(
            flood_fill((4, 4), set(), 9),
            81
        )

    # Test 3: Normal movement
    def test_normal_move(self):

        state = create_state()

        action = on_turn(state, {}, {})

        self.assertEqual(action.kind, "MOVE")

        self.assertIn(
            action.dir,
            valid_directions(state)
        )

    # Test 4: Board boundaries
    def test_boundary(self):

        state = create_state(
            pos=(0, 0),
            opp=None
        )

        valid = valid_directions(state)

        self.assertEqual(
            set(valid),
            {"E", "SE", "S"}
        )

    # Test 5: Obstacle avoidance
    def test_obstacle(self):

        state = create_state(
            obstacles={(3, 3)}
        )

        self.assertNotIn(
            "N", valid_directions(state)
        )

    # Test 6: Trail avoidance
    def test_trail(self):

        state = create_state(
            trails={(3, 3)}
        )

        self.assertNotIn(
            "N", valid_directions(state)
        )

    # Test 7: Opponent avoidance
    def test_opponent(self):

        state = create_state(
            pos=(4, 3),
            opp=(4, 4)
        )

        self.assertNotIn(
            "E", valid_directions(state)
        )

    # Test 8: Placed bomb avoidance
    def test_bomb_position(self):

        bomb = PlacedBomb(
            pos=(3, 3),
            pt=3,
            cd=None
        )

        state = create_state(
            placed=bomb
        )

        self.assertNotIn(
            "N", valid_directions(state)
        )

    # Test 9: Immediate explosion escape
    def test_bomb_escape(self):

        bomb = PlacedBomb(
            pos=(4, 4),
            pt=3,
            cd=2
        )

        state = create_state(
            pos=(4, 3),
            opp=None,
            placed=bomb,
            turn=5
        )

        direction = safe_bomb_move(
            state, "N"
        )

        target = state.board.simulate_move(
            direction
        )

        self.assertIsNotNone(target)

        self.assertGreater(
            distance(target, bomb.pos),
            1
        )

    # Test 10: Only one legal move
    def test_single_escape(self):

        state = create_state(
            pos=(0, 0),
            opp=None,
            trails={(0, 1), (1, 1)}
        )

        action = on_turn(state, {}, {})

        self.assertEqual(action.dir, "S")

    # Test 11: Completely trapped
    def test_trapped(self):

        state = create_state(
            pos=(0, 0),
            opp=None,
            trails={
                (0, 1),
                (1, 0),
                (1, 1)
            }
        )

        self.assertEqual(
            valid_directions(state), []
        )

    # Test 12: Visible opponent tracking
    def test_visible_opponent(self):

        state = create_state(
            opp=(4, 5)
        )

        positions = update_opponent(
            state, {}
        )

        self.assertEqual(
            positions, {(4, 5)}
        )

    # Test 13: Hidden opponent tracking
    def test_hidden_opponent(self):

        state = create_state(
            opp=None
        )

        positions = update_opponent(
            state, {}
        )

        self.assertTrue(positions)

        for position in positions:

            self.assertGreater(
                distance(state.pos, position),
                2
            )

    # Test 14: Isolated endgame
    def test_endgame(self):

        state = create_state(
            pos=(0, 0),
            opp=(2, 2),
            trails={
                (0, 2),
                (1, 0),
                (1, 1),
                (1, 2)
            }
        )

        self.assertEqual(
            choose_endgame(state), "E"
        )

    # Test 15: Decision execution time
    def test_execution_time(self):

        state = create_state()

        started = time.perf_counter()

        stats = {}

        on_turn(state, {}, stats)

        elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 2.0)

        self.assertEqual(
            stats.get("errors", 0), 0
        )

    # Test 16: Complete offline matches
    def test_complete_matches(self):

        for opponent in [
            "random",
            "greedy",
            "aggressive",
            "bomber"
        ]:

            with self.subTest(opponent=opponent):

                result, turns, timings, stats = (
                    simulate_match(opponent, 42)
                )

                self.assertIn(
                    result,
                    {"win", "loss", "draw"}
                )

                self.assertEqual(
                    stats.get("errors", 0), 0
                )

                self.assertEqual(
                    stats.get("self_eliminations", 0),
                    0
                )

                if timings:

                    self.assertLess(
                        max(timings), 2000
                    )


if __name__ == "__main__":

    unittest.main(verbosity=2)
