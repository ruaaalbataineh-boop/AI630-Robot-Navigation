

import random
from collections import deque



ROWS = 8
COLUMNS = 8

START = (0, 0)
GOAL = (7, 7)

ACTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1)
}

STEP_REWARD = -1
GOAL_REWARD = 100
OBSTACLE_PENALTY = -10
BOUNDARY_PENALTY = -1

INTENDED_PROBABILITY = 0.8
SIDEWAYS_PROBABILITY = 0.1



def is_inside_grid(state, rows=ROWS, columns=COLUMNS):
    """Return True only when state is a valid grid coordinate."""
    if not isinstance(state, (tuple, list)) or len(state) != 2:
        return False

    row, col = state

    if (
        not isinstance(row, int) or isinstance(row, bool)
        or not isinstance(col, int) or isinstance(col, bool)
    ):
        return False

    return 0 <= row < rows and 0 <= col < columns


def is_valid_state(environment, state):
    """Check that a state belongs to the environment and is not blocked."""
    if not is_inside_grid(
        state, environment["rows"], environment["columns"]
    ):
        return False

    state = tuple(state)
    return state in environment["states"] and state not in environment["obstacles"]


def path_exists(obstacles, start=START, goal=GOAL,
                rows=ROWS, columns=COLUMNS):
    """
    Check map connectivity with BFS.

    BFS is used only to reject an unsolvable generated map.
    It does not create a robot trajectory or control the learning agent.
    """
    obstacles = set(obstacles)

    if (
        not is_inside_grid(start, rows, columns)
        or not is_inside_grid(goal, rows, columns)
        or start in obstacles
        or goal in obstacles
    ):
        return False

    queue = deque([start])
    visited = {start}

    while queue:
        current = queue.popleft()

        if current == goal:
            return True

        for move in ACTIONS.values():
            nxt = (current[0] + move[0], current[1] + move[1])

            if (
                is_inside_grid(nxt, rows, columns)
                and nxt not in obstacles
                and nxt not in visited
            ):
                visited.add(nxt)
                queue.append(nxt)

    return False



def generate_random_environment(obstacle_count=10, seed=None):
    """Generate a random 8x8 map that has at least one valid route."""
    if (
        not isinstance(obstacle_count, int)
        or isinstance(obstacle_count, bool)
        or obstacle_count < 0
        or obstacle_count > ROWS * COLUMNS - 2
    ):
        raise ValueError("Invalid obstacle count.")

    rng = random.Random(seed)

    available_cells = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLUMNS)
        if (row, col) not in (START, GOAL)
    ]

    for _ in range(1000):
        obstacles = set(rng.sample(available_cells, obstacle_count))

        if path_exists(obstacles, START, GOAL, ROWS, COLUMNS):
            states = [
                (row, col)
                for row in range(ROWS)
                for col in range(COLUMNS)
                if (row, col) not in obstacles
            ]

            return {
                "rows": ROWS,
                "columns": COLUMNS,
                "start": START,
                "goal": GOAL,
                "obstacles": obstacles,
                "actions": ACTIONS.copy(),
                "states": states,
            }

    raise RuntimeError("Could not generate a map with a valid path.")



def get_next_state(environment, state, action):
    """Apply one deterministic action and return (next_state, reward, event)."""
    if not is_valid_state(environment, state):
        raise ValueError("Invalid current state.")

    if action not in environment["actions"]:
        raise ValueError("Invalid action.")

    if tuple(state) == environment["goal"]:
        return environment["goal"], 0, "goal"

    move_row, move_col = environment["actions"][action]
    next_state = (state[0] + move_row, state[1] + move_col)

    if not is_inside_grid(
        next_state, environment["rows"], environment["columns"]
    ):
        return tuple(state), BOUNDARY_PENALTY, "boundary"

    if next_state in environment["obstacles"]:
        return tuple(state), OBSTACLE_PENALTY, "obstacle"

    if next_state == environment["goal"]:
        return next_state, GOAL_REWARD, "goal"

    return next_state, STEP_REWARD, "normal"



def get_stochastic_next_state(environment, state, action, rng=None):
    """
    Apply stochastic movement:
    80% intended action, 10% first perpendicular action,
    and 10% second perpendicular action.
    """
    if not is_valid_state(environment, state):
        raise ValueError("Invalid current state.")

    if action not in environment["actions"]:
        raise ValueError("Invalid action.")

    if tuple(state) == environment["goal"]:
        return environment["goal"], 0, "goal", action

    if rng is None:
        rng = random

    sideways_actions = {
        "UP": ("LEFT", "RIGHT"),
        "DOWN": ("LEFT", "RIGHT"),
        "LEFT": ("UP", "DOWN"),
        "RIGHT": ("UP", "DOWN"),
    }

    probability = rng.random()

    if probability < INTENDED_PROBABILITY:
        actual_action = action
    elif probability < INTENDED_PROBABILITY + SIDEWAYS_PROBABILITY:
        actual_action = sideways_actions[action][0]
    else:
        actual_action = sideways_actions[action][1]

    next_state, reward, event = get_next_state(
        environment, state, actual_action
    )

    return next_state, reward, event, actual_action



def print_environment_info(environment):
    print("\n" + "=" * 45)
    print("RANDOM ROBOT ENVIRONMENT")
    print("=" * 45)
    print("Grid Size:", environment["rows"], "x", environment["columns"])
    print("Start:", environment["start"])
    print("Goal:", environment["goal"])
    print("Number of Obstacles:", len(environment["obstacles"]))
    print("Obstacles:", sorted(environment["obstacles"]))
    print("Number of Valid States:", len(environment["states"]))
    print(
        "Valid Path Exists:",
        path_exists(
            environment["obstacles"],
            environment["start"],
            environment["goal"],
            environment["rows"],
            environment["columns"],
        ),
    )
    print("\nStochastic Movement Probabilities:")
    print("Intended Movement:", INTENDED_PROBABILITY * 100, "%")
    print("Sideways Movement 1:", SIDEWAYS_PROBABILITY * 100, "%")
    print("Sideways Movement 2:", SIDEWAYS_PROBABILITY * 100, "%")



if __name__ == "__main__":
    env = generate_random_environment(obstacle_count=10, seed=10)
    print_environment_info(env)

    print("\nSTOCHASTIC MOVEMENT TEST")
    print("-" * 40)

    rng = random.Random(42)
    state = START
    action = "RIGHT"

    for attempt in range(10):
        next_state, reward, event, actual_action = get_stochastic_next_state(
            env, state, action, rng
        )

        print(
            f"Attempt {attempt + 1}: "
            f"Requested={action}, Actual={actual_action}, "
            f"Next State={next_state}, Reward={reward}, Event={event}"
        )

        
        state = next_state
        if event == "goal":
            state = START
