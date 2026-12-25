import random
import math
import numpy as np
from collections import defaultdict

from random_environment import (
    START,
    ACTIONS,
    generate_random_environment,
    get_next_state,
    get_stochastic_next_state,
)


def calculate_discounted_returns(rewards, gamma):
    """Calculate Monte Carlo discounted returns using a NumPy array."""
    reward_array = np.asarray(rewards, dtype=float)
    returns = np.empty(reward_array.shape, dtype=float)
    running_return = 0.0

    for index in range(len(reward_array) - 1, -1, -1):
        running_return = reward_array[index] + gamma * running_return
        returns[index] = running_return

    return returns




def create_q_table():
    return defaultdict(lambda: {action: 0.0 for action in ACTIONS})


def copy_q_table(q_table, environment):
    """Return an independent, ordinary-dict snapshot of a Q-table."""
    return {
        state: {
            action: float(q_table.get(state, {}).get(action, 0.0))
            for action in ACTIONS
        }
        for state in environment["states"]
    }


def learn_from_exploration(environment, path, algorithm="Q-Learning",
                           alpha=0.1, gamma=0.95):
    """Learn from one valid completed path that starts at START and ends at GOAL."""
    if (not path or path[0] != environment["start"]
            or path[-1] != environment["goal"]):
        raise ValueError("Exploration path must start at START and end at GOAL.")

    
    if environment["start"] in path[1:]:
        raise ValueError("Exploration path must not return to START.")

    q_table = create_q_table()
    transitions = []
    action_for_move = {tuple(move): action for action, move in ACTIONS.items()}

    for current, nxt in zip(path, path[1:]):
        delta = (nxt[0] - current[0], nxt[1] - current[1])
        action = action_for_move.get(delta)
        if action is None:
            raise ValueError("Exploration path contains a non-adjacent move.")

        next_state, reward, event = get_next_state(environment, current, action)
        if next_state != nxt or event in ("obstacle", "boundary"):
            raise ValueError("Exploration path contains an invalid transition.")

        transitions.append((current, action, reward, nxt, event))

    if algorithm == "Q-Learning":
        for state, action, reward, next_state, event in transitions:
            next_best = 0.0 if event == "goal" else max(q_table[next_state].values())
            target = reward if event == "goal" else reward + gamma * next_best
            q_table[state][action] += alpha * (target - q_table[state][action])

    elif algorithm == "Monte Carlo":
        returns = calculate_discounted_returns(
            [transition[2] for transition in transitions], gamma
        )
        seen = set()
        for (state, action, _, _, _), value in zip(transitions, returns):
            pair = (state, action)
            if pair in seen:
                continue
            seen.add(pair)
            q_table[state][action] += alpha * (value - q_table[state][action])

    else:
        raise ValueError("algorithm must be 'Q-Learning' or 'Monte Carlo'.")

    return copy_q_table(q_table, environment)




def choose_action(q_table, state, epsilon, rng):
    """Unrestricted epsilon-greedy action selection (kept for compatibility)."""
    if rng.random() < epsilon:
        return rng.choice(list(ACTIONS.keys()))

    values = q_table[state]
    best_value = max(values.values())
    best_actions = [
        action for action, value in values.items()
        if value == best_value
    ]
    return rng.choice(best_actions)


def get_legal_actions(environment, state, prevent_start_return=True):
    """Return actions that do not hit obstacles, boundaries, or revisit START."""
    legal_actions = []
    start = environment["start"]

    for action in ACTIONS:
        next_state, _, event = get_next_state(environment, state, action)

        if event in ("obstacle", "boundary"):
            continue

        if prevent_start_return and state != start and next_state == start:
            continue

        legal_actions.append(action)

    return legal_actions


def choose_training_action(q_table, state, epsilon, rng, environment):
    """Choose a legal action and never select a move back to START."""
    legal_actions = get_legal_actions(
        environment, state, prevent_start_return=True
    )

   
    if not legal_actions:
        return None

    if rng.random() < epsilon:
        return rng.choice(legal_actions)

    best_value = max(
        float(q_table[state].get(action, 0.0))
        for action in legal_actions
    )
    best_actions = [
        action for action in legal_actions
        if abs(float(q_table[state].get(action, 0.0)) - best_value) < 1e-12
    ]

    return rng.choice(best_actions)


def get_epsilon(episode, total_episodes, epsilon_start, epsilon_min=0.05):
    if total_episodes <= 1:
        return max(epsilon_min, epsilon_start)

    progress = (episode - 1) / (total_episodes - 1)
    decay = 5.0
    return epsilon_min + (epsilon_start - epsilon_min) * math.exp(-decay * progress)



def extract_learned_policy(q_table, environment, rng=None):
    """Extract a greedy policy while excluding any action that returns to START."""
    tie_rng = rng if rng is not None else random.Random(0)
    policy = {}

    for state in environment["states"]:
        if state == environment["goal"]:
            continue

        legal_actions = get_legal_actions(
            environment, state, prevent_start_return=True
        )

        
        if not legal_actions:
            continue

        values = q_table.get(state, {})
        best_value = max(
            float(values.get(action, 0.0))
            for action in legal_actions
        )
        best_actions = [
            action for action in legal_actions
            if abs(float(values.get(action, 0.0)) - best_value) < 1e-12
        ]
        policy[state] = tie_rng.choice(best_actions)

    return policy


def rollout_policy_path(q_table, environment, max_steps=100):
    """Build a greedy path from START without revisiting any state."""
    state = environment["start"]
    goal = environment["goal"]
    path = [state]
    visited = {state}

    for _ in range(max_steps):
        if state == goal:
            break

        values = q_table.get(state, {})
        learned = {
            action: float(values.get(action, 0.0))
            for action in get_legal_actions(environment, state)
            if abs(float(values.get(action, 0.0))) > 1e-12
        }

        if not learned:
            break

        ranked_actions = sorted(
            learned,
            key=lambda action: (-learned[action], action)
        )
        next_state = None

        for action in ranked_actions:
            candidate, _, event = get_next_state(environment, state, action)
            if (
                event not in ("obstacle", "boundary")
                and candidate != state
                and candidate not in visited
                and not (state != environment["start"]
                         and candidate == environment["start"])
            ):
                next_state = candidate
                break

        if next_state is None:
            break

        path.append(next_state)
        visited.add(next_state)

        if next_state == goal:
            break

        state = next_state

    return path



def save_policy_snapshot(q_table, environment, rng=None):
    return extract_learned_policy(q_table, environment, rng=rng)


def _record_checkpoint(
    episode,
    checkpoints,
    q_table,
    environment,
    policy_rng,
    episode_path,
    best_successful_path,
    history,
    trajectory_history,
    q_table_history,
):
    """Save every requested checkpoint using an actual recorded trajectory."""
    if episode not in checkpoints:
        return

    display_path = (
        best_successful_path[:]
        if best_successful_path is not None
        else episode_path[:]
    )

    history[episode] = save_policy_snapshot(
        q_table,
        environment,
        rng=policy_rng,
    )
    trajectory_history[episode] = display_path
    q_table_history[episode] = copy_q_table(q_table, environment)




def train_q_learning(
    environment,
    episodes=5000,
    alpha=0.1,
    gamma=0.95,
    epsilon=1.0,
    min_epsilon=0.05,
    max_steps=100,
    seed=42,
    return_history=False,
    return_trajectories=False,
    return_q_table_history=False,
    initial_q_table=None,
):
    rng = random.Random(seed)
    policy_rng = random.Random(seed + 10000)
    q_table = create_q_table()

    if initial_q_table:
        for state, values in initial_q_table.items():
            for action in ACTIONS:
                q_table[state][action] = float(values.get(action, 0.0))

    successful_episodes = 0
    history, trajectory_history, q_table_history = {}, {}, {}
    checkpoints = {p for p in (10, 50, 100, 500, 1000) if p <= episodes}
    best_successful_path = None

    for episode in range(1, episodes + 1):
        
        state = environment["start"]
        episode_path = [state]

        for _ in range(max_steps):
            current_epsilon = get_epsilon(
                episode, episodes, epsilon, min_epsilon
            )
            action = choose_training_action(
                q_table, state, current_epsilon, rng, environment
            )

            if action is None:
                break

            next_state, reward, event = get_next_state(
                environment, state, action
            )

            
            if state != environment["start"] and next_state == environment["start"]:
                break

            next_max = (
                0.0 if event == "goal"
                else max(q_table[next_state].values())
            )
            target = (
                reward if event == "goal"
                else reward + gamma * next_max
            )
            q_table[state][action] += alpha * (
                target - q_table[state][action]
            )

            if next_state != state:
                episode_path.append(next_state)

            if event == "goal":
                successful_episodes += 1
                break

            state = next_state

        candidate_path = episode_path[:]
        if (
            candidate_path[-1] == environment["goal"]
            and (
                best_successful_path is None
                or len(candidate_path) < len(best_successful_path)
            )
        ):
            best_successful_path = candidate_path

        _record_checkpoint(
            episode,
            checkpoints,
            q_table,
            environment,
            policy_rng,
            episode_path,
            best_successful_path,
            history,
            trajectory_history,
            q_table_history,
        )

    if return_q_table_history:
        return (
            q_table, successful_episodes, history,
            trajectory_history, q_table_history
        )
    if return_trajectories:
        return q_table, successful_episodes, history, trajectory_history
    if return_history:
        return q_table, successful_episodes, history
    return q_table, successful_episodes



def train_monte_carlo(
    environment,
    episodes=5000,
    gamma=0.95,
    epsilon=1.0,
    min_epsilon=0.05,
    max_steps=100,
    seed=42,
    return_history=False,
    return_trajectories=False,
    return_q_table_history=False,
    initial_q_table=None,
):
    rng = random.Random(seed)
    policy_rng = random.Random(seed + 10000)
    q_table = create_q_table()
    returns_sum = defaultdict(float)
    returns_count = defaultdict(int)

    if initial_q_table:
        for state, values in initial_q_table.items():
            for action in ACTIONS:
                value = float(values.get(action, 0.0))
                q_table[state][action] = value
                if abs(value) > 1e-12:
                    returns_sum[(state, action)] = value
                    returns_count[(state, action)] = 1

    successful_episodes = 0
    history, trajectory_history, q_table_history = {}, {}, {}
    checkpoints = {p for p in (10, 50, 100, 500, 1000) if p <= episodes}
    best_successful_path = None

    for episode in range(1, episodes + 1):
       
        state = environment["start"]
        episode_history = []
        episode_path = [state]

        for _ in range(max_steps):
            current_epsilon = get_epsilon(
                episode, episodes, epsilon, min_epsilon
            )
            action = choose_training_action(
                q_table, state, current_epsilon, rng, environment
            )

            if action is None:
                break

            next_state, reward, event = get_next_state(
                environment, state, action
            )

            if state != environment["start"] and next_state == environment["start"]:
                break

            episode_history.append((state, action, reward))

            if next_state != state:
                episode_path.append(next_state)

            if event == "goal":
                successful_episodes += 1
                break

            state = next_state

        returns = calculate_discounted_returns(
            [transition[2] for transition in episode_history], gamma
        )

        visited_pairs = set()
        for index, (state, action, _) in enumerate(episode_history):
            pair = (state, action)
            if pair in visited_pairs:
                continue

            visited_pairs.add(pair)
            returns_sum[pair] += returns[index]
            returns_count[pair] += 1
            q_table[state][action] = (
                returns_sum[pair] / returns_count[pair]
            )

        candidate_path = episode_path[:]
        if (
            candidate_path[-1] == environment["goal"]
            and (
                best_successful_path is None
                or len(candidate_path) < len(best_successful_path)
            )
        ):
            best_successful_path = candidate_path

        _record_checkpoint(
            episode,
            checkpoints,
            q_table,
            environment,
            policy_rng,
            episode_path,
            best_successful_path,
            history,
            trajectory_history,
            q_table_history,
        )

    if return_q_table_history:
        return (
            q_table, successful_episodes, history,
            trajectory_history, q_table_history
        )
    if return_trajectories:
        return q_table, successful_episodes, history, trajectory_history
    if return_history:
        return q_table, successful_episodes, history
    return q_table, successful_episodes



def evaluate_policy(environment, policy, episodes=100, max_steps=200):
    if (
        not isinstance(episodes, int) or isinstance(episodes, bool)
        or episodes <= 0
        or not isinstance(max_steps, int) or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError("Episodes and max_steps must be positive integers.")

    total_reward = 0.0
    total_steps = 0
    successful_steps = 0
    successful_episodes = 0
    total_collisions = 0

    for _ in range(episodes):
        state = environment["start"]
        episode_reward = 0.0
        episode_steps = 0

        for _ in range(max_steps):
            if state == environment["goal"]:
                successful_episodes += 1
                successful_steps += episode_steps
                break

            action = policy.get(state)
            if action not in ACTIONS:
                break

            next_state, reward, event = get_next_state(
                environment, state, action
            )

           
            if state != environment["start"] and next_state == environment["start"]:
                break

            episode_reward += reward
            episode_steps += 1

            if event in ("obstacle", "boundary"):
                total_collisions += 1

            state = next_state
            if event == "goal":
                successful_episodes += 1
                successful_steps += episode_steps
                break

        total_reward += episode_reward
        total_steps += episode_steps

    return {
        "success_rate": successful_episodes / episodes * 100,
        "average_reward": total_reward / episodes,
        "average_steps": total_steps / episodes,
        "average_path_length": (
            successful_steps / successful_episodes
            if successful_episodes else 0.0
        ),
        "average_collisions": total_collisions / episodes,
        "average_collisions_per_episode": total_collisions / episodes,
        "total_collisions": total_collisions,
        "successful_episodes": successful_episodes,
    }



def _get_stochastic_transition_without_start_return(
    environment, state, intended_action, rng, max_attempts=100
):
    """Sample stochastic movement while rejecting outcomes that return to START.

    This conditions the stochastic transition on not revisiting START.
    If repeated samples all return to START, use the intended deterministic
    move only when that move is legal and does not return to START.
    """
    start = environment["start"]

    for _ in range(max_attempts):
        result = get_stochastic_next_state(
            environment, state, intended_action, rng
        )
        next_state, reward, event, actual_action = result

        if state == start or next_state != start:
            return result

    
    intended_next, intended_reward, intended_event = get_next_state(
        environment, state, intended_action
    )

    if (
        intended_event not in ("obstacle", "boundary")
        and intended_next != start
    ):
        return intended_next, intended_reward, intended_event, intended_action

    return state, -1, "blocked", intended_action




def evaluate_stochastic_policy(
    environment,
    policy,
    episodes=100,
    max_steps=200,
    seed=42,
):
    if (
        not isinstance(episodes, int) or isinstance(episodes, bool)
        or episodes <= 0
        or not isinstance(max_steps, int) or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError("Episodes and max_steps must be positive integers.")

    rng = random.Random(seed)
    total_reward = 0.0
    total_steps = 0
    total_collisions = 0
    successful_episodes = 0

    for _ in range(episodes):
        state = environment["start"]
        episode_reward = 0.0

        for step in range(max_steps):
            action = policy.get(state)
            if action not in ACTIONS:
                break

            next_state, reward, event, actual_action = (
                _get_stochastic_transition_without_start_return(
                    environment, state, action, rng
                )
            )

            episode_reward += reward

            if event in ("obstacle", "boundary"):
                total_collisions += 1

            if event == "goal":
                successful_episodes += 1
                total_steps += step + 1
                break

            if event == "blocked":
                break

            state = next_state

        total_reward += episode_reward

    return {
        "success_rate": successful_episodes / episodes * 100,
        "average_reward": total_reward / episodes,
        "average_path_length": (
            total_steps / successful_episodes
            if successful_episodes > 0 else 0
        ),
        "successful_episodes": successful_episodes,
        "total_collisions": total_collisions,
        "average_collisions_per_episode": total_collisions / episodes,
    }



def train_stochastic_q_learning(
    environment,
    episodes=20000,
    alpha=0.1,
    gamma=0.95,
    epsilon=0.3,
    max_steps=200,
    seed=42,
):
    rng = random.Random(seed)
    q_table = create_q_table()
    successful_episodes = 0

    for _ in range(episodes):
        
        state = environment["start"]

        for _ in range(max_steps):
            legal_actions = get_legal_actions(
                environment, state, prevent_start_return=True
            )
            if not legal_actions:
                break

            if rng.random() < epsilon:
                action = rng.choice(legal_actions)
            else:
                values = q_table[state]
                best_value = max(values[a] for a in legal_actions)
                best_actions = [
                    a for a in legal_actions
                    if abs(values[a] - best_value) < 1e-12
                ]
                action = rng.choice(best_actions)

            next_state, reward, event, actual_action = (
                _get_stochastic_transition_without_start_return(
                    environment, state, action, rng
                )
            )

            if event == "blocked":
                break

            if event == "goal":
                target = reward
            else:
                next_max = max(q_table[next_state].values())
                target = reward + gamma * next_max

            q_table[state][action] += alpha * (
                target - q_table[state][action]
            )

            if event == "goal":
                successful_episodes += 1
                break

            state = next_state

    return q_table, successful_episodes



def print_q_table(q_table, environment, title):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    print(f"{'State':<12}{'UP':>12}{'DOWN':>12}{'LEFT':>12}{'RIGHT':>12}")

    for state in environment["states"]:
        if state == environment["goal"]:
            continue

        values = q_table[state]
        print(
            f"{str(state):<12}"
            f"{values['UP']:>12.2f}"
            f"{values['DOWN']:>12.2f}"
            f"{values['LEFT']:>12.2f}"
            f"{values['RIGHT']:>12.2f}"
        )



def print_policy(policy, environment, title):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    rows = environment["rows"]
    columns = environment["columns"]
    obstacles = environment["obstacles"]
    symbols = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}

    for row in range(rows):
        line = []
        for column in range(columns):
            state = (row, column)

            if state == environment["start"]:
                symbol = "S"
            elif state == environment["goal"]:
                symbol = "G"
            elif state in obstacles:
                symbol = "#"
            else:
                symbol = symbols.get(policy.get(state), "?")

            line.append(f"{symbol:^5}")

        print("".join(line))



def print_evaluation(title, training_successes, training_episodes, evaluation):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    print("Training Episodes:", training_episodes)
    print(
        "Training Success Rate:",
        round(training_successes / training_episodes * 100, 2),
        "%",
    )
    print("Evaluation Success Rate:", round(evaluation["success_rate"], 2), "%")
    print("Average Reward:", round(evaluation["average_reward"], 2))
    print("Average Path Length:", round(evaluation["average_path_length"], 2))



if __name__ == "__main__":
    environment = generate_random_environment(obstacle_count=10, seed=42)
    training_episodes = 5000

    q_table, q_successes = train_q_learning(
        environment=environment,
        episodes=training_episodes,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        min_epsilon=0.05,
        max_steps=100,
        seed=42,
    )
    q_policy = extract_learned_policy(q_table, environment)
    q_evaluation = evaluate_policy(environment, q_policy, episodes=100)

    mc_table, mc_successes = train_monte_carlo(
        environment=environment,
        episodes=training_episodes,
        gamma=0.95,
        epsilon=1.0,
        min_epsilon=0.05,
        max_steps=100,
        seed=42,
    )
    mc_policy = extract_learned_policy(mc_table, environment)
    mc_evaluation = evaluate_policy(environment, mc_policy, episodes=100)

    print_evaluation(
        "Q-LEARNING RESULTS", q_successes, training_episodes, q_evaluation
    )
    print_evaluation(
        "MONTE CARLO RESULTS", mc_successes, training_episodes, mc_evaluation
    )
    print_q_table(q_table, environment, "Q-LEARNING Q-TABLE")
    print_q_table(mc_table, environment, "MONTE CARLO Q-TABLE")
    print_policy(q_policy, environment, "Q-LEARNING POLICY")
    print_policy(mc_policy, environment, "MONTE CARLO POLICY")
