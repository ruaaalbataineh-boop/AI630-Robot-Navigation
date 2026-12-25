
from environment import (
    STATES,
    ACTIONS,
    GOAL,
    GAMMA,
    ROWS,
    COLUMNS,
    get_next_state
)



def validate_parameters(theta, max_iterations):

    if (
        not isinstance(theta, (int, float))
        or isinstance(theta, bool)
        or theta <= 0
    ):
        raise ValueError("Theta must be greater than zero.")

    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations <= 0
    ):
        raise ValueError(
            "Maximum iterations must be a positive integer."
        )



def get_action_values(state, values):

    action_values = {}

    for action in ACTIONS:

        next_state, reward, _ = get_next_state(
            state,
            action
        )

        action_values[action] = (
            reward + GAMMA * values[next_state]
        )

    return action_values




def get_best_action(action_values):

    return max(
        action_values,
        key=action_values.get
    )


def extract_policy(values):

    policy = {}

    for state in STATES:

        if state == GOAL:
            policy[state] = "GOAL"
            continue

        action_values = get_action_values(
            state,
            values
        )

        policy[state] = get_best_action(
            action_values
        )

    return policy



def save_snapshot(history, iteration, values, policy):

    history.append({
        "iteration": iteration,
        "values": values.copy(),
        "policy": policy.copy()
    })



def save_final_snapshot(history, iteration, values, policy):

    if (
        not history
        or history[-1]["iteration"] != iteration
    ):
        save_snapshot(
            history,
            iteration,
            values,
            policy
        )




def value_iteration(
    theta=0.001,
    max_iterations=10000,
    return_history=False
):

    validate_parameters(theta, max_iterations)

    values = {
        state: 0.0
        for state in STATES
    }

    history = []

    selected_iterations = {1, 5, 10, 15}

    for iteration in range(max_iterations):

        delta = 0.0

        for state in STATES:

            if state == GOAL:
                continue

            old_value = values[state]

            action_values = get_action_values(
                state,
                values
            )

            values[state] = max(
                action_values.values()
            )

            delta = max(
                delta,
                abs(old_value - values[state])
            )

        current_iteration = iteration + 1

        
        current_policy = extract_policy(values)

        if current_iteration in selected_iterations:

            save_snapshot(
                history,
                current_iteration,
                values,
                current_policy
            )

        if delta < theta:
            break

    else:
        raise RuntimeError(
            "Value Iteration did not converge."
        )

    policy = extract_policy(values)

   
    save_final_snapshot(
        history,
        current_iteration,
        values,
        policy
    )

    if return_history:

        return (
            values,
            policy,
            current_iteration,
            history
        )

    return values, policy, current_iteration



def policy_iteration(
    theta=0.001,
    max_iterations=10000,
    max_evaluation_iterations=10000,
    return_history=False
):

    validate_parameters(theta, max_iterations)

    validate_parameters(
        theta,
        max_evaluation_iterations
    )

    values = {
        state: 0.0
        for state in STATES
    }

    policy = {
        state: "UP"
        for state in STATES
        if state != GOAL
    }

    policy[GOAL] = "GOAL"

    history = []

    selected_iterations = {1, 5, 10, 15}

    for iteration in range(max_iterations):

       

        for evaluation_iteration in range(
            max_evaluation_iterations
        ):

            delta = 0.0

            for state in STATES:

                if state == GOAL:
                    continue

                old_value = values[state]

                action = policy[state]

                next_state, reward, _ = get_next_state(
                    state,
                    action
                )

                values[state] = (
                    reward + GAMMA * values[next_state]
                )

                delta = max(
                    delta,
                    abs(old_value - values[state])
                )

            if delta < theta:
                break

        else:
            raise RuntimeError(
                "Policy Evaluation did not converge."
            )

        current_iteration = iteration + 1


        if current_iteration in selected_iterations:

            save_snapshot(
                history,
                current_iteration,
                values,
                policy
            )

        

        policy_stable = True

        for state in STATES:

            if state == GOAL:
                continue

            old_action = policy[state]

            action_values = get_action_values(
                state,
                values
            )

            best_action = get_best_action(
                action_values
            )

            policy[state] = best_action

            if old_action != best_action:
                policy_stable = False

       

        if policy_stable:
            break

    else:
        raise RuntimeError(
            "Policy Iteration did not converge."
        )


    save_final_snapshot(
        history,
        current_iteration,
        values,
        policy
    )

    if return_history:

        return (
            values,
            policy,
            current_iteration,
            history
        )

    return values, policy, current_iteration



def print_results(title, values, policy, iterations):

    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    print("Number of iterations:", iterations)

    print("\nState Values:\n")

    for row in range(ROWS):

        for col in range(COLUMNS):

            state = (row, col)

            if state not in values:
                print("  ####  ", end="")

            else:
                print(
                    f"{values[state]:7.2f}",
                    end=""
                )

        print()

    print("\nPolicy:\n")

    symbols = {
        "UP": "↑",
        "DOWN": "↓",
        "LEFT": "←",
        "RIGHT": "→",
        "GOAL": "G"
    }

    for row in range(ROWS):

        for col in range(COLUMNS):

            state = (row, col)

            if state not in policy:
                print(" # ", end="")

            else:
                print(
                    f" {symbols[policy[state]]} ",
                    end=""
                )

        print()

