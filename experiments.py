
import random
import numpy as np
import matplotlib.pyplot as plt

from random_environment import generate_random_environment, get_next_state

from learning import (
    train_q_learning,
    train_stochastic_q_learning,
    extract_learned_policy,
    create_q_table,
    choose_training_action,
    evaluate_stochastic_policy,
)
from random_environment import (
    ACTIONS,
    generate_random_environment,
    get_next_state
)



COLORS = {
    "background": "#FFF7FA",
    "burgundy": "#9F2858",
    "pink": "#D66A98",
    "light_pink": "#F4C6D8",
    "dark": "#4A2635",
    "grid": "#E8B8CA",
}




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



def run_experiment_group(
    environment, parameter_name, parameter_values, base_parameters
):
    if parameter_name not in ("alpha", "gamma", "epsilon"):
        raise ValueError("Invalid parameter name.")

    results = []

    for value in parameter_values:
        print(f"\nTesting {parameter_name} = {value}")

        parameters = base_parameters.copy()
        parameters[parameter_name] = value

        
        q_table, training_successes = train_q_learning(
            environment=environment,
            episodes=20000,
            alpha=parameters["alpha"],
            gamma=parameters["gamma"],
            epsilon=parameters["epsilon"],
            min_epsilon=parameters["epsilon"],
            max_steps=200,
            seed=42,
        )

        policy = extract_learned_policy(q_table, environment)
        evaluation = evaluate_policy(environment, policy, episodes=100)

        results.append({
            "parameter": value,
            "training_success_rate": training_successes / 20000 * 100,
            "success_rate": evaluation["success_rate"],
            "average_reward": evaluation["average_reward"],
            "average_steps": evaluation["average_steps"],
            "average_collisions": evaluation["average_collisions"],
        })

    return results



def print_results(results, parameter_name):
    print("\n" + "=" * 75)
    print(f"RESULTS: {parameter_name.upper()} EXPERIMENT")
    print("=" * 75)
    print(
        f"{'Value':<12}{'Success %':<15}{'Avg Reward':<15}"
        f"{'Avg Steps':<12}{'Collisions':<12}"
    )
    print("-" * 75)

    for result in results:
        print(
            f"{result['parameter']:<12}"
            f"{result['success_rate']:<15.2f}"
            f"{result['average_reward']:<15.2f}"
            f"{result['average_steps']:<12.2f}"
            f"{result['average_collisions']:<12.2f}"
        )



def plot_experiment_results(results, parameter_name):
    if not results:
        raise ValueError("Results cannot be empty.")

    values = [str(item["parameter"]) for item in results]
    success_rates = [item["success_rate"] for item in results]
    average_rewards = [item["average_reward"] for item in results]
    average_steps = [item["average_steps"] for item in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor(COLORS["background"])
    fig.suptitle(
        f"{parameter_name.capitalize()} Experiment",
        fontsize=16,
        fontweight="bold",
        color=COLORS["burgundy"],
    )

    plots = [
        (success_rates, "Success Rate (%)", COLORS["burgundy"]),
        (average_rewards, "Average Reward", COLORS["pink"]),
        (average_steps, "Average Path Length", COLORS["burgundy"]),
    ]

    for ax, (data, title, color) in zip(axes, plots):
        ax.set_facecolor(COLORS["background"])
        ax.bar(
            values, data, color=color,
            edgecolor=COLORS["dark"], linewidth=1
        )
        ax.set_title(title, color=COLORS["dark"])
        ax.set_xlabel(parameter_name)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.show()



def train_with_history(
    environment,
    episodes=5000,
    alpha=0.1,
    gamma=0.95,
    epsilon=0.3,
    max_steps=200,
    seed=42,
    decay_epsilon=False,
    min_epsilon=0.05,
):
    if (
        not isinstance(episodes, int) or isinstance(episodes, bool)
        or episodes <= 0
        or not isinstance(max_steps, int) or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError("Episodes and max_steps must be positive integers.")

    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")
    if not 0 <= gamma <= 1:
        raise ValueError("Gamma must be between 0 and 1.")
    if not 0 <= epsilon <= 1 or not 0 <= min_epsilon <= 1:
        raise ValueError("Epsilon must be between 0 and 1.")
    if decay_epsilon and min_epsilon > epsilon:
        raise ValueError("Minimum epsilon cannot exceed initial epsilon.")

    rng = random.Random(seed)
    q_table = create_q_table()

    episode_rewards = []
    success_history = []
    epsilon_history = []

    for episode in range(episodes):
        state = environment["start"]
        total_reward = 0.0
        reached_goal = False

        if decay_epsilon:
            progress = episode / max(episodes - 1, 1)
            current_epsilon = epsilon - progress * (epsilon - min_epsilon)
        else:
            current_epsilon = epsilon

        epsilon_history.append(current_epsilon)

        for _ in range(max_steps):
            
            action = choose_training_action(
                q_table, state, current_epsilon, rng, environment
            )

            next_state, reward, event = get_next_state(
                environment, state, action
            )

            if event == "goal":
                target = reward
                reached_goal = True
            else:
                target = reward + gamma * max(q_table[next_state].values())

            q_table[state][action] += alpha * (
                target - q_table[state][action]
            )

            total_reward += reward
            state = next_state

            if event == "goal":
                break

        episode_rewards.append(total_reward)
        success_history.append(1 if reached_goal else 0)

    return q_table, episode_rewards, success_history, epsilon_history



def moving_average(values, window=100):
    """Return a trailing moving average using NumPy."""
    if (
        not isinstance(window, int) or isinstance(window, bool)
        or window <= 0
    ):
        raise ValueError("Window must be a positive integer.")

    value_array = np.asarray(values, dtype=float)
    if value_array.ndim != 1:
        raise ValueError("Values must be a one-dimensional sequence.")
    if value_array.size == 0:
        return []

    cumulative = np.cumsum(value_array)
    indices = np.arange(value_array.size)
    starts = np.maximum(0, indices - window + 1)
    previous_sums = np.zeros(value_array.size, dtype=float)
    has_previous = starts > 0
    previous_sums[has_previous] = cumulative[starts[has_previous] - 1]
    counts = indices - starts + 1

    return ((cumulative - previous_sums) / counts).tolist()



def plot_learning_curves(histories):
    if not histories:
        raise ValueError("Histories cannot be empty.")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor(COLORS["background"])
    fig.suptitle(
        "Q-Learning Curves - Different Epsilon Values",
        fontsize=16,
        fontweight="bold",
        color=COLORS["burgundy"],
    )

    colors = [COLORS["burgundy"], COLORS["pink"], COLORS["dark"]]

    for (epsilon, history), color in zip(histories.items(), colors):
        rewards = moving_average(history["rewards"], window=100)
        success = moving_average(history["success"], window=100)

        axes[0].plot(
            rewards, label=f"Epsilon = {epsilon}",
            color=color, linewidth=2
        )
        axes[1].plot(
            [value * 100 for value in success],
            label=f"Epsilon = {epsilon}",
            color=color, linewidth=2
        )

    axes[0].set_title("Average Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[1].set_title("Success Rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate (%)")

    for ax in axes:
        ax.set_facecolor(COLORS["background"])
        ax.grid(alpha=0.25)
        ax.legend()

    plt.tight_layout()
    plt.show()



def run_learning_curves(environment):
    print("\n" + "=" * 65)
    print("LEARNING CURVES - EPSILON EXPERIMENT")
    print("=" * 65)

    histories = {}
    epsilon_values = [0.9, 0.3, 0.05]

    for epsilon in epsilon_values:
        print(f"\nTraining with epsilon = {epsilon}")

        _, rewards, success, _ = train_with_history(
            environment,
            episodes=5000,
            alpha=0.1,
            gamma=0.95,
            epsilon=epsilon,
            seed=42,
        )

        histories[epsilon] = {"rewards": rewards, "success": success}
        last_count = min(100, len(rewards))

        print(
            "Average reward (last 100 episodes):",
            round(sum(rewards[-last_count:]) / last_count, 2),
        )
        print(
            "Success rate (last 100 episodes):",
            round(sum(success[-last_count:]) / last_count * 100, 2),
            "%",
        )

    plot_learning_curves(histories)
    return histories



def run_epsilon_comparison(environment):
    print("\n" + "=" * 65)
    print("CONSTANT EPSILON VS DECAYING EPSILON")
    print("=" * 65)

    episodes = 5000

    _, constant_rewards, constant_success, constant_epsilon_history = (
        train_with_history(
            environment,
            episodes=episodes,
            alpha=0.1,
            gamma=0.95,
            epsilon=0.3,
            seed=42,
            decay_epsilon=False,
        )
    )

    _, decaying_rewards, decaying_success, decaying_epsilon_history = (
        train_with_history(
            environment,
            episodes=episodes,
            alpha=0.1,
            gamma=0.95,
            epsilon=0.3,
            min_epsilon=0.05,
            seed=42,
            decay_epsilon=True,
        )
    )

    last_count = min(100, episodes)

    print("\nConstant Epsilon = 0.3")
    print(
        "Average reward:",
        round(sum(constant_rewards[-last_count:]) / last_count, 2),
    )
    print(
        "Success rate:",
        round(sum(constant_success[-last_count:]) / last_count * 100, 2),
        "%",
    )

    print("\nDecaying Epsilon = 0.3 to 0.05")
    print(
        "Average reward:",
        round(sum(decaying_rewards[-last_count:]) / last_count, 2),
    )
    print(
        "Success rate:",
        round(sum(decaying_success[-last_count:]) / last_count * 100, 2),
        "%",
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor(COLORS["background"])
    fig.suptitle(
        "Constant vs Decaying Epsilon",
        fontsize=16,
        fontweight="bold",
        color=COLORS["burgundy"],
    )

    axes[0].plot(
        moving_average(constant_rewards),
        color=COLORS["burgundy"],
        label="Constant Epsilon = 0.3",
        linewidth=2,
    )
    axes[0].plot(
        moving_average(decaying_rewards),
        color=COLORS["pink"],
        label="Decaying Epsilon: 0.3 to 0.05",
        linewidth=2,
    )
    axes[0].set_title("Average Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")

    axes[1].plot(
        [value * 100 for value in moving_average(constant_success)],
        color=COLORS["burgundy"],
        label="Constant Epsilon = 0.3",
        linewidth=2,
    )
    axes[1].plot(
        [value * 100 for value in moving_average(decaying_success)],
        color=COLORS["pink"],
        label="Decaying Epsilon: 0.3 to 0.05",
        linewidth=2,
    )
    axes[1].set_title("Success Rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate (%)")

    for ax in axes:
        ax.set_facecolor(COLORS["background"])
        ax.grid(alpha=0.25)
        ax.legend()

    plt.tight_layout()
    plt.show()

    return {
        "constant": {
            "rewards": constant_rewards,
            "success": constant_success,
            "epsilon": constant_epsilon_history,
        },
        "decaying": {
            "rewards": decaying_rewards,
            "success": decaying_success,
            "epsilon": decaying_epsilon_history,
        },
    }



def run_model_comparison(environment):
    print("\n" + "=" * 65)
    print("DETERMINISTIC VS STOCHASTIC Q-LEARNING")
    print("=" * 65)

    print("\nTraining Deterministic Q-Learning...")
    deterministic_q, deterministic_successes = train_q_learning(
        environment,
        episodes=20000,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.3,
        min_epsilon=0.05,
        max_steps=200,
        seed=42,
    )
    deterministic_policy = extract_learned_policy(
        deterministic_q, environment
    )

    print("\nTraining Stochastic Q-Learning...")
    stochastic_q, stochastic_successes = train_stochastic_q_learning(
        environment,
        episodes=20000,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.3,
        max_steps=200,
        seed=42,
    )
    stochastic_policy = extract_learned_policy(stochastic_q, environment)

    deterministic_result = evaluate_stochastic_policy(
        environment, deterministic_policy,
        episodes=100, max_steps=200, seed=100
    )
    stochastic_result = evaluate_stochastic_policy(
        environment, stochastic_policy,
        episodes=100, max_steps=200, seed=100
    )

    results = {
        "Deterministic Q-Learning": deterministic_result,
        "Stochastic Q-Learning": stochastic_result,
    }

    print("\n" + "-" * 75)
    print(
        f"{'Method':<27}{'Success %':<12}{'Reward':<12}"
        f"{'Steps':<12}{'Collisions':<12}"
    )
    print("-" * 75)

    for method, result in results.items():
        print(
            f"{method:<27}"
            f"{result['success_rate']:<12.2f}"
            f"{result['average_reward']:<12.2f}"
            f"{result['average_path_length']:<12.2f}"
            f"{result['total_collisions']:<12}"
        )

    methods = ["Deterministic", "Stochastic"]
    metrics = [
        ("success_rate", "Success Rate (%)"),
        ("average_reward", "Average Reward"),
        ("average_path_length", "Average Path Length"),
        ("total_collisions", "Total Collisions"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.patch.set_facecolor(COLORS["background"])
    fig.suptitle(
        "Deterministic vs Stochastic Q-Learning",
        fontsize=16,
        fontweight="bold",
        color=COLORS["burgundy"],
    )

    bar_colors = [COLORS["burgundy"], COLORS["pink"]]

    for ax, (metric, title) in zip(axes.flat, metrics):
        values = [
            deterministic_result[metric],
            stochastic_result[metric],
        ]
        ax.set_facecolor(COLORS["background"])
        ax.bar(
            methods, values, color=bar_colors,
            edgecolor=COLORS["dark"], linewidth=1
        )
        ax.set_title(title, color=COLORS["dark"])
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.show()

    return results



if __name__ == "__main__":
    print("=" * 65)
    print("M3 - Q-LEARNING PARAMETER EXPERIMENTS")
    print("=" * 65)

    environment = generate_random_environment(
        obstacle_count=10,
        seed=42,
    )

    base_parameters = {
        "alpha": 0.1,
        "gamma": 0.95,
        "epsilon": 0.3,
    }

    epsilon_results = run_experiment_group(
        environment, "epsilon", [0.9, 0.3, 0.05], base_parameters
    )
    print_results(epsilon_results, "epsilon")
    plot_experiment_results(epsilon_results, "epsilon")

    alpha_results = run_experiment_group(
        environment, "alpha", [0.01, 0.1, 0.5], base_parameters
    )
    print_results(alpha_results, "alpha")
    plot_experiment_results(alpha_results, "alpha")

    gamma_results = run_experiment_group(
        environment, "gamma", [0.5, 0.8, 0.95], base_parameters
    )
    print_results(gamma_results, "gamma")
    plot_experiment_results(gamma_results, "gamma")

    run_learning_curves(environment)
    run_epsilon_comparison(environment)
    run_model_comparison(environment)

    print("\nAll experiments are complete.")
