
from environment import (
    START,
    GOAL,
    STATES,
    get_next_state,
    get_reward,
    get_transition_probability
)


def test_normal_movement():

    next_state, reward, event = get_next_state(
        (0, 0), "RIGHT"
    )

    assert next_state == (0, 1)
    assert reward == -1
    assert event == "normal"

    assert get_reward(
        (0, 0), "RIGHT", (0, 1)
    ) == -1

    print("Normal movement: PASSED")


def test_obstacle_collision():

    next_state, reward, event = get_next_state(
        (1, 1), "RIGHT"
    )

    assert next_state == (1, 1)
    assert reward == -10
    assert event == "obstacle"

    assert get_reward(
        (1, 1), "RIGHT", (1, 1)
    ) == -10

    print("Obstacle collision: PASSED")


def test_boundary():

    next_state, reward, event = get_next_state(
        START, "UP"
    )

    assert next_state == START
    assert reward == -1
    assert event == "boundary"

    print("Boundary handling: PASSED")


def test_goal():

    next_state, reward, event = get_next_state(
        (7, 6), "RIGHT"
    )

    assert next_state == GOAL
    assert reward == 100
    assert event == "goal"

    print("Goal reached: PASSED")


def test_valid_states():

    assert len(STATES) == 58

    assert START in STATES
    assert GOAL in STATES

    print("Valid states: PASSED")


def test_goal_is_terminal():

    next_state, reward, event = get_next_state(
        GOAL, "UP"
    )

    assert next_state == GOAL
    assert reward == 0
    assert event == "goal"

    print("Goal terminal state: PASSED")


def test_invalid_action():

    try:
        get_next_state(START, "JUMP")

    except ValueError:
        print("Invalid action handling: PASSED")

    else:
        raise AssertionError(
            "Invalid action was not rejected"
        )


def test_transition_probability():

    assert get_transition_probability(
        (0, 0), "RIGHT", (0, 1)
    ) == 1.0

    assert get_transition_probability(
        (0, 0), "RIGHT", (1, 0)
    ) == 0.0

    assert get_transition_probability(
        (1, 1), "RIGHT", (1, 1)
    ) == 1.0

    print("Transition probability: PASSED")


def test_invalid_next_state_for_reward():

    try:
        get_reward(
            (0, 0), "RIGHT", (1, 0)
        )

    except ValueError:
        print("Reward transition validation: PASSED")

    else:
        raise AssertionError(
            "Invalid transition was accepted"
        )

if __name__ == "__main__":

    test_normal_movement()
    test_obstacle_collision()
    test_boundary()
    test_goal()
    test_valid_states()
    test_goal_is_terminal()
    test_invalid_action()
    test_transition_probability()
    test_invalid_next_state_for_reward()

    print("\nAll environment tests passed!")
