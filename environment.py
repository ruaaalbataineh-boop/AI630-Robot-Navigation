
ROWS = 8
COLUMNS = 8

START = (0, 0)
GOAL = (7, 7)

OBSTACLES = {
    (1, 2),
    (2, 2),
    (3, 4),
    (4, 4),
    (5, 1),
    (5, 5)
}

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

GAMMA = 0.95




STATES = [
    (row, col)
    for row in range(ROWS)
    for col in range(COLUMNS)
    if (row, col) not in OBSTACLES
]

VALID_STATES = set(STATES)




def is_inside_grid(state):
    """Check whether a position is inside the grid."""

    if not isinstance(state, tuple) or len(state) != 2:
        return False

    row, col = state

    if (
        not isinstance(row, int)
        or isinstance(row, bool)
        or not isinstance(col, int)
        or isinstance(col, bool)
    ):
        return False

    return 0 <= row < ROWS and 0 <= col < COLUMNS




def is_valid_state(state):
    """Check whether a position is a valid robot state."""

    return (
        is_inside_grid(state)
        and state not in OBSTACLES
    )




def get_next_state(state, action):
    """
    Return next_state, immediate reward, and transition event.

    Events:
    normal, goal, obstacle, boundary.
    """

    if not is_valid_state(state):
        raise ValueError(f"Invalid current state: {state}")

    if action not in ACTIONS:
        raise ValueError(f"Invalid action: {action}")

    
    if state == GOAL:
        return GOAL, 0, "goal"

    row, col = state
    move_row, move_col = ACTIONS[action]

    next_state = (
        row + move_row,
        col + move_col
    )


    if not is_inside_grid(next_state):
        return state, BOUNDARY_PENALTY, "boundary"

    
    if next_state in OBSTACLES:
        return state, OBSTACLE_PENALTY, "obstacle"


    if next_state == GOAL:
        return GOAL, GOAL_REWARD, "goal"

    
    return next_state, STEP_REWARD, "normal"




def get_reward(state, action, next_state):
    """
    Return R(s, a, s') for the deterministic environment.
    """

    actual_next_state, reward, _ = get_next_state(
        state,
        action
    )

    if next_state != actual_next_state:
        raise ValueError(
            "The supplied next_state does not match "
            "the environment transition."
        )

    return reward




def get_transition_probability(state, action, next_state):
    """
    Return deterministic P(s' | s, a).
    """

    actual_next_state, _, _ = get_next_state(
        state,
        action
    )

    return (
        1.0
        if next_state == actual_next_state
        else 0.0
    )




def print_environment_info():

    print("\n" + "=" * 45)
    print("ROBOT NAVIGATION ENVIRONMENT")
    print("=" * 45)

    print(f"Grid Size: {ROWS} x {COLUMNS}")
    print(f"Starting State: {START}")
    print(f"Goal State: {GOAL}")

    print(f"Number of Obstacles: {len(OBSTACLES)}")
    print(f"Obstacles: {sorted(OBSTACLES)}")

    print(f"Number of Valid States: {len(STATES)}")
    print(f"Available Actions: {list(ACTIONS.keys())}")

    print("\nReward Configuration:")

    print(f"Step Reward: {STEP_REWARD}")
    print(f"Goal Reward: {GOAL_REWARD}")
    print(f"Obstacle Penalty: {OBSTACLE_PENALTY}")
    print(f"Boundary Penalty: {BOUNDARY_PENALTY}")

    print(f"\nDiscount Factor (Gamma): {GAMMA}")

    print("=" * 45)




if __name__ == "__main__":
    print_environment_info()
    



