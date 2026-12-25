
# ============================================================
# AI630 - Robot Navigation Project
# M3 - Testing Learning Algorithms
# ============================================================

import math
import unittest
from collections import deque

from random_environment import (
    generate_random_environment,
    get_next_state,
    get_stochastic_next_state,
    START,
    GOAL,
    ACTIONS,
)

from learning import (
    train_q_learning,
    train_monte_carlo,
    extract_learned_policy,
    evaluate_policy,
)


class TestM3(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.environment = generate_random_environment(
            obstacle_count=10,
            seed=42
        )

    # ========================================================
    # 1. ENVIRONMENT TESTS
    # ========================================================

    def test_environment_generation(self):

        env = self.environment

        self.assertEqual(env["start"], START)
        self.assertEqual(env["goal"], GOAL)

        self.assertEqual(len(env["obstacles"]), 10)

        self.assertNotIn(START, env["obstacles"])
        self.assertNotIn(GOAL, env["obstacles"])

        self.assertIn(START, env["states"])
        self.assertIn(GOAL, env["states"])

    def test_environment_has_valid_path(self):

        env = self.environment

        start = env["start"]
        goal = env["goal"]

        obstacles = env["obstacles"]
        rows = env["rows"]
        columns = env["columns"]

        queue = deque([start])
        visited = {start}

        reached_goal = False

        while queue:

            state = queue.popleft()

            if state == goal:
                reached_goal = True
                break

            for movement in ACTIONS.values():

                next_state = (
                    state[0] + movement[0],
                    state[1] + movement[1]
                )

                row, col = next_state

                if not (
                    0 <= row < rows
                    and 0 <= col < columns
                ):
                    continue

                if next_state in obstacles:
                    continue

                if next_state in visited:
                    continue

                visited.add(next_state)
                queue.append(next_state)

        self.assertTrue(
            reached_goal,
            "No valid path exists between START and GOAL."
        )

    def test_environment_states_are_valid(self):

        env = self.environment

        self.assertEqual(
            len(env["states"]),
            env["rows"] * env["columns"] - len(env["obstacles"])
        )

        for state in env["states"]:

            self.assertNotIn(
                state,
                env["obstacles"]
            )

    # ========================================================
    # 2. MOVEMENT TESTS
    # ========================================================

    def test_valid_movement(self):

        env = self.environment

        next_state, reward, event = get_next_state(
            env,
            START,
            "RIGHT"
        )

        self.assertIn(next_state, env["states"])

        self.assertIn(
            event,
            ["normal", "goal", "obstacle", "boundary"]
        )

        self.assertIsInstance(reward, (int, float))

    def test_invalid_action(self):

        with self.assertRaises(ValueError):

            get_next_state(
                self.environment,
                START,
                "INVALID"
            )

    def test_stochastic_movement(self):

        next_state, reward, event, actual_action = (
            get_stochastic_next_state(
                self.environment,
                START,
                "RIGHT"
            )
        )

        self.assertIn(actual_action, ACTIONS)

        self.assertIn(
            next_state,
            self.environment["states"]
        )

        self.assertIsInstance(reward, (int, float))

        self.assertIn(
            event,
            ["normal", "goal", "obstacle", "boundary"]
        )

    # ========================================================
    # 3. Q-LEARNING TESTS
    # ========================================================

    def test_q_learning_training(self):

        q_table, successes = train_q_learning(
            environment=self.environment,
            episodes=500,
            alpha=0.1,
            gamma=0.95,
            epsilon=0.3,
            max_steps=200,
            seed=42
        )

        self.assertIsInstance(q_table, dict)

        self.assertGreaterEqual(successes, 0)
        self.assertLessEqual(successes, 500)

        for state_values in q_table.values():

            for value in state_values.values():

                self.assertTrue(
                    math.isfinite(value),
                    "Q-Table contains a non-finite value."
                )

    # ========================================================
    # 4. MONTE CARLO TESTS
    # ========================================================

    def test_monte_carlo_training(self):

        mc_table, successes = train_monte_carlo(
            environment=self.environment,
            episodes=500,
            gamma=0.95,
            epsilon=0.3,
            max_steps=200,
            seed=42
        )

        self.assertIsInstance(mc_table, dict)

        self.assertGreaterEqual(successes, 0)
        self.assertLessEqual(successes, 500)

        for state_values in mc_table.values():

            for value in state_values.values():

                self.assertTrue(
                    math.isfinite(value),
                    "Monte Carlo table contains a non-finite value."
                )

    # ========================================================
    # 5. LEARNED POLICY TESTS
    # ========================================================

    def test_learned_policy(self):

        q_table, _ = train_q_learning(
            environment=self.environment,
            episodes=500,
            seed=42
        )

        policy = extract_learned_policy(
            q_table,
            self.environment
        )

        self.assertIsInstance(policy, dict)

        for state, action in policy.items():

            self.assertIn(
                state,
                self.environment["states"]
            )

            self.assertIn(
                action,
                ACTIONS
            )

        self.assertNotIn(
            GOAL,
            policy
        )

    # ========================================================
    # 6. POLICY EVALUATION TESTS
    # ========================================================

    def test_policy_evaluation(self):

        q_table, _ = train_q_learning(
            environment=self.environment,
            episodes=1000,
            seed=42
        )

        policy = extract_learned_policy(
            q_table,
            self.environment
        )

        results = evaluate_policy(
            self.environment,
            policy,
            episodes=10
        )

        required_metrics = [
            "success_rate",
            "average_reward",
            "average_path_length",
        ]

        for metric in required_metrics:

            self.assertIn(metric, results)

        self.assertGreaterEqual(
            results["success_rate"],
            0
        )

        self.assertLessEqual(
            results["success_rate"],
            100
        )

        self.assertTrue(
            math.isfinite(results["average_reward"])
        )

        self.assertGreaterEqual(
            results["average_path_length"],
            0
        )


# ============================================================
# RUN TESTS
# ============================================================

if __name__ == "__main__":

    unittest.main(verbosity=2)
