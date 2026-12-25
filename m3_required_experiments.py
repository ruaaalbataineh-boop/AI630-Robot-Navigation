
import random
import os

import numpy as np
import matplotlib.pyplot as plt

from environment import (
    ROWS,
    COLUMNS,
    START,
    GOAL,
    OBSTACLES,
    ACTIONS,
)

from planning import (
    value_iteration,
    policy_iteration,
)

from random_environment import generate_random_environment

from learning import (
    train_q_learning,
    train_monte_carlo,
    extract_learned_policy,
    evaluate_policy,
    create_q_table,
    choose_action,
    get_epsilon,
    print_policy
)

from experiments import (
    train_with_history,
    moving_average,
)

from collections import deque



from random_environment import path_exists



COLORS = {
    "background": "#FFF7FA",
    "burgundy": "#9F2858",
    "pink": "#D66A98",
    "dark": "#4A2635",
    "light_pink": "#F4C6D8",
}


OUTPUT_DIR = "M3_results"
FIGURE_COUNTER = 0


def save_current_figure(filename):
    """Save the current Matplotlib figure without closing it."""
    global FIGURE_COUNTER
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    FIGURE_COUNTER += 1
    path = os.path.join(OUTPUT_DIR, filename)
    plt.gcf().savefig(path, dpi=180, bbox_inches="tight")
    print(f"Figure saved: {path}")
    return path


def display_all_figures():
    """Display all generated figures together in one Matplotlib session."""
    if plt.get_fignums():
        print(f"\nDisplaying {len(plt.get_fignums())} figures. They are also saved in '{OUTPUT_DIR}'.")
        plt.show()



def validate_experiment_inputs(episodes, seeds=None):

    if (
        not isinstance(episodes, int)
        or isinstance(episodes, bool)
        or episodes <= 0
    ):
        raise ValueError("Episodes must be a positive integer.")

    if seeds is not None:

        if not seeds:
            raise ValueError("At least one seed is required.")

        for seed in seeds:

            if not isinstance(seed, int) or isinstance(seed, bool):
                raise ValueError("Seeds must be integers.")



def fixed_grid_as_learning_environment():

    states = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLUMNS)
        if (row, col) not in OBSTACLES
    ]

    return {
        "rows": ROWS,
        "columns": COLUMNS,
        "start": START,
        "goal": GOAL,
        "obstacles": set(OBSTACLES),
        "actions": ACTIONS,
        "states": states,
    }



def print_results(results, title="EXPERIMENT RESULTS"):

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    print(
        f"{'Method':<28}"
        f"{'Success %':>12}"
        f"{'Avg Reward':>14}"
        f"{'Avg Steps':>12}"
        f"{'Collisions':>14}"
    )

    print("-" * 85)

    for name, result in results.items():

        average_steps = result.get(
            "average_path_length",
            result.get("average_steps", 0)
        )

        average_collisions = result.get(
            "average_collisions_per_episode",
            result.get("average_collisions", 0)
        )

        print(
            f"{name:<28}"
            f"{result['success_rate']:>12.2f}"
            f"{result['average_reward']:>14.2f}"
            f"{average_steps:>12.2f}"
            f"{average_collisions:>14.2f}"
        )



def analyze_results(results):
    """
    Provide a detailed, data-driven interpretation of algorithm results.

    The function compares success rate, reward, path length, and collisions.
    It also explains the practical differences between planning and
    model-free learning without assuming that one method is always best.
    """

    print("\n" + "=" * 85)
    print("DETAILED RESULTS ANALYSIS")
    print("=" * 85)

    if not results:
        print("No results available for analysis.")
        return

    def metric(result, primary, fallback=None):
        value = result.get(primary)
        if value is None and fallback is not None:
            value = result.get(fallback)
        return float(value) if value is not None else 0.0

    success = {
        name: metric(result, "success_rate")
        for name, result in results.items()
    }
    reward = {
        name: metric(result, "average_reward")
        for name, result in results.items()
    }
    steps = {
        name: metric(result, "average_path_length", "average_steps")
        for name, result in results.items()
    }
    collisions = {
        name: metric(
            result,
            "average_collisions_per_episode",
            "average_collisions"
        )
        for name, result in results.items()
    }

    best_success = max(success, key=success.get)
    best_reward = max(reward, key=reward.get)
    shortest_path = min(steps, key=steps.get)
    safest_method = min(collisions, key=collisions.get)

    
    environment_names = {name.lower() for name in results}
    is_environment_comparison = (
        any("simple" in name for name in environment_names)
        and any("complex" in name for name in environment_names)
    )

    if is_environment_comparison:
        simple_name = next(name for name in results if "simple" in name.lower())
        complex_name = next(name for name in results if "complex" in name.lower())

        print("\nENVIRONMENT COMPLEXITY ANALYSIS")
        print("-" * 85)
        print(
            f"Simple environment ({simple_name}): "
            f"{success[simple_name]:.2f}% success, "
            f"{reward[simple_name]:.2f} average reward, "
            f"{steps[simple_name]:.2f} average steps, "
            f"{collisions[simple_name]:.2f} collisions."
        )
        print(
            f"Complex environment ({complex_name}): "
            f"{success[complex_name]:.2f}% success, "
            f"{reward[complex_name]:.2f} average reward, "
            f"{steps[complex_name]:.2f} average steps, "
            f"{collisions[complex_name]:.2f} collisions."
        )

        reward_difference = reward[simple_name] - reward[complex_name]
        step_difference = steps[complex_name] - steps[simple_name]
        print("\nINTERPRETATION")
        if success[simple_name] == success[complex_name]:
            print(
                "Both environments achieved the same evaluation success rate. "
                "This indicates that the trained agent handled the additional "
                "obstacles successfully in the tested episodes."
            )
        elif success[simple_name] > success[complex_name]:
            print(
                "The simple environment achieved a higher success rate. "
                "The additional obstacles made reliable navigation more difficult."
            )
        else:
            print(
                "The complex environment achieved a higher success rate in this run. "
                "This may reflect variation in training and evaluation; it does not "
                "by itself show that adding obstacles makes navigation easier."
            )

        if step_difference > 0:
            print(
                f"The complex environment required {step_difference:.2f} more "
                "steps on average. Extra obstacles can force the robot to take "
                "detours instead of following the shortest route."
            )
        elif step_difference < 0:
            print(
                f"The complex environment used {-step_difference:.2f} fewer "
                "steps on average in this run. This result should be interpreted "
                "in light of the generated maps and routes."
            )
        else:
            print("Both environments had the same average path length.")

        if reward_difference > 0:
            print(
                f"The simple environment achieved {reward_difference:.2f} more "
                "average reward. Longer routes in the complex map can accumulate "
                "more step penalties."
            )
        elif reward_difference < 0:
            print(
                f"The complex environment achieved {-reward_difference:.2f} more "
                "average reward in this run; check the reward and route details "
                "before generalizing this result."
            )
        else:
            print("Both environments achieved the same average reward.")

        print("\nLIMITATIONS")
        print(
            "This comparison uses a finite set of random seeds and generated maps. "
            "The result may change with different obstacle layouts, training "
            "episodes, or stochastic movement. More seeds and repeated evaluations "
            "would provide stronger evidence."
        )
        print("\nCONCLUSION")
        print(
            "The comparison shows how obstacle density can affect navigation "
            "difficulty, route length, and reward. Success rate, reward, path "
            "length, and collisions should be considered together."
        )
        return

    print("\n1. PERFORMANCE SUMMARY")
    print("-" * 85)
    print(f"Highest success rate : {best_success} ({success[best_success]:.2f}%)")
    print(f"Highest average reward: {best_reward} ({reward[best_reward]:.2f})")
    print(f"Shortest average path : {shortest_path} ({steps[shortest_path]:.2f} steps)")
    print(f"Fewest collisions     : {safest_method} ({collisions[safest_method]:.2f} per episode)")

    print("\n2. METHOD-BY-METHOD INTERPRETATION")
    print("-" * 85)

    for name in results:
        print(f"\n{name}:")
        print(
            f"  The robot reached the goal in {success[name]:.2f}% of "
            f"evaluation episodes, with an average reward of {reward[name]:.2f}."
        )
        print(
            f"  Its average path length was {steps[name]:.2f} steps and "
            f"its average collision count was {collisions[name]:.2f} per episode."
        )

        if success[name] >= 99:
            print(
                "  Interpretation: the policy is highly reliable in this "
                "evaluation environment."
            )
        elif success[name] >= 80:
            print(
                "  Interpretation: the policy usually reaches the goal, "
                "but still has room for improvement."
            )
        else:
            print(
                "  Interpretation: the policy has difficulty reaching the "
                "goal consistently; exploration, training, or environment "
                "complexity may be contributing factors."
            )

        if collisions[name] == 0:
            print("  Safety: no collisions were recorded during evaluation.")
        else:
            print(
                "  Safety: collisions remain present, suggesting that the "
                "policy does not avoid blocked moves consistently."
            )

    print("\n3. WHY CAN THE ALGORITHMS PERFORM DIFFERENTLY?")
    print("-" * 85)

    names_lower = {name.lower(): name for name in results}
    planning_names = [
        name for name in results
        if "value iteration" in name.lower()
        or "policy iteration" in name.lower()
    ]
    learning_names = [
        name for name in results
        if "q-learning" in name.lower()
        or "monte carlo" in name.lower()
        or "td" in name.lower()
    ]

    if planning_names:
        print(
            "* Planning methods use the known transition and reward model "
            "to calculate or improve a policy. They can therefore plan "
            "without first collecting trial-and-error episodes."
        )
        print(
            "* Value Iteration repeatedly updates state values using the "
            "Bellman optimality relationship. Policy Iteration alternates "
            "between evaluating a policy and improving it. Their iteration "
            "counts are not directly equivalent to learning episodes."
        )

    if learning_names:
        print(
            "* Model-free methods learn from interaction. Their results "
            "depend on the experiences collected, exploration schedule, "
            "learning rate, discount factor, and number of training episodes."
        )
        print(
            "* Q-Learning updates action values after each transition using "
            "a bootstrapped target. Monte Carlo control updates action values "
            "from returns observed after an episode. This difference can "
            "affect how quickly information is propagated through the maze."
        )

    if planning_names and learning_names:
        print(
            "* Planning and learning results should be compared using the "
            "same environment, reward function, transition dynamics, and "
            "evaluation procedure. Planning has access to the model, whereas "
            "model-free learning must discover useful behavior through experience."
        )

    if len(results) > 1:
        success_gap = max(success.values()) - min(success.values())
        reward_gap = max(reward.values()) - min(reward.values())
        print(
            f"* In this run, the success-rate spread was {success_gap:.2f} "
            f"percentage points and the average-reward spread was {reward_gap:.2f}."
        )
        if success_gap < 1.0 and reward_gap < 1.0:
            print(
                "  The measured evaluation performance is very similar across "
                "methods. This does not mean their learning processes or "
                "computational requirements are identical."
            )
        else:
            print(
                "  The measured differences show that the methods did not "
                "achieve identical evaluation performance in this run."
            )

    print("\n4. TRADE-OFFS AND LIMITATIONS")
    print("-" * 85)
    print(
        "* Planning advantage: it can produce a strong policy efficiently "
        "when the environment model is known and accurate. Limitation: it "
        "depends on having that model."
    )
    print(
        "* Q-Learning advantage: it does not require a known transition model "
        "and can learn action values through interaction. Limitation: training "
        "quality depends on sufficient exploration and suitable parameters."
    )
    print(
        "* Monte Carlo advantage: it learns from complete episode returns "
        "and does not require bootstrapping. Limitation: updates generally "
        "wait until an episode finishes, and return estimates can vary between "
        "episodes."
    )
    print(
        "* Evaluation limitation: results from a finite number of episodes "
        "and random seeds are estimates. They do not guarantee identical "
        "performance in every maze or under different transition dynamics."
    )
    print(
        "* A short path is not automatically the best policy: success rate, "
        "reward, and collision rate must be considered together."
    )

    print("\n5. OVERALL CONCLUSION")
    print("-" * 85)
    if (
        success[best_success] >= 99
        and collisions[safest_method] == 0
    ):
        print(
            f"{best_success} achieved the highest observed success rate, "
            f"while {safest_method} recorded the fewest collisions. "
            "The results indicate that reliable and safe navigation was "
            "achieved by at least one evaluated policy."
        )
    else:
        print(
            f"{best_success} achieved the highest observed success rate. "
            "The remaining success and collision results indicate that "
            "there is still scope to improve reliability or navigation safety."
        )

    print(
        "The most appropriate method depends on the task: model-based "
        "planning is suitable when a reliable environment model is available, "
        "while model-free learning is useful when the robot must learn from "
        "interaction. The experiment results should be interpreted together "
        "with the environment assumptions and training settings."
    )





def display_q_table(q_table, environment, title):
    """Print and display Q-values in a separate Matplotlib window."""

    actions = list(environment["actions"].keys())

    
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    print(f"{'State':<14}" + "".join(f"{action:>16}" for action in actions))
    print("-" * 90)

    table_rows = []

    for state in environment["states"]:
        action_values = q_table.get(state, {})

        values = [
            float(action_values.get(action, 0.0))
            for action in actions
        ]

        print(
            f"{str(state):<14}"
            + "".join(f"{value:>16.3f}" for value in values)
        )

        table_rows.append([f"{value:.3f}" for value in values])

    
    is_initial = "INITIAL" in title.upper()

    if is_initial:
        figure_title = "Q-Table Before Q-Learning Training"
        filename = "09_q_table_before_training.png"
    else:
        figure_title = "Q-Table After Q-Learning Training"
        filename = "10_q_table_after_training.png"

   
    fig_height = max(10, len(environment["states"]) * 0.27 + 2.5)

    fig, ax = plt.subplots(figsize=(10, fig_height))

    fig.patch.set_facecolor(COLORS["background"])
    ax.set_facecolor(COLORS["background"])
    ax.axis("off")

    row_labels = [
        str(state) for state in environment["states"]
    ]

    column_labels = [
        action.replace("_", " ").title()
        for action in actions
    ]

    table = ax.table(
        cellText=table_rows,
        rowLabels=row_labels,
        colLabels=column_labels,
        cellLoc="center",
        rowLoc="center",
        loc="center",
        bbox=[0.08, 0.02, 0.84, 0.88],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.15)

    
    for (row, col), cell in table.get_celld().items():

        cell.set_edgecolor("#E7B7CA")
        cell.set_linewidth(0.6)

        if row == 0:
            cell.set_facecolor(COLORS["burgundy"])
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")

        elif col == -1:
            cell.set_facecolor(COLORS["light_pink"])
            cell.get_text().set_color(COLORS["dark"])
            cell.get_text().set_weight("bold")

        else:
            if row % 2 == 0:
                cell.set_facecolor("#FCEAF1")
            else:
                cell.set_facecolor("#FFFFFF")

            cell.get_text().set_color(COLORS["dark"])

    
    fig.suptitle(
        figure_title,
        fontsize=16,
        fontweight="bold",
        color=COLORS["burgundy"],
        y=0.97,
    )

    fig.text(
        0.5,
        0.925,
        "Rows = States | Columns = Actions | Cell = Q(s, a)",
        ha="center",
        va="center",
        fontsize=9,
        color=COLORS["dark"],
    )

    # Adjust figure layout
    fig.subplots_adjust(
        top=0.88,
        bottom=0.04,
        left=0.08,
        right=0.92,
    )

    
    save_current_figure(filename)




def experiment_a_planning_vs_learning(episodes=5000):

    validate_experiment_inputs(episodes)

    environment = fixed_grid_as_learning_environment()

    print("\n" + "=" * 75)
    print("EXPERIMENT A - PLANNING VS LEARNING")
    print("=" * 75)

    

    _, vi_policy, vi_iterations = value_iteration()

    

    _, pi_policy, pi_iterations = policy_iteration()

    
    initial_q_table = create_q_table()
    display_q_table(
        initial_q_table,
        environment,
        "INITIAL Q-TABLE (BEFORE Q-LEARNING TRAINING)"
    )

    

    q_table, q_successes = train_q_learning(
        environment,
        episodes=episodes,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.3,
        min_epsilon=0.05,
        max_steps=200,
        seed=42,
    )

    
    display_q_table(
        q_table,
        environment,
        "FINAL Q-TABLE (AFTER Q-LEARNING TRAINING)"
    )

    q_policy = extract_learned_policy(
        q_table,
        environment
    )

    

    mc_table, mc_successes = train_monte_carlo(
        environment,
        episodes=episodes,
        gamma=0.95,
        epsilon=0.3,
        min_epsilon=0.05,
        max_steps=200,
        seed=42,
    )

    mc_policy = extract_learned_policy(
        mc_table,
        environment
    )

    

    results = {
        "Value Iteration": evaluate_policy(
            environment,
            vi_policy,
            episodes=100
        ),

        "Policy Iteration": evaluate_policy(
            environment,
            pi_policy,
            episodes=100
        ),

        "Q-Learning": evaluate_policy(
            environment,
            q_policy,
            episodes=100
        ),

        "Monte Carlo": evaluate_policy(
            environment,
            mc_policy,
            episodes=100
        ),
    }

    print(f"\nValue Iteration iterations: {vi_iterations}")
    print(f"Policy Iteration iterations: {pi_iterations}")

    print(
        f"Q-Learning training successes: "
        f"{q_successes}/{episodes}"
    )

    print(
        f"Monte Carlo training successes: "
        f"{mc_successes}/{episodes}"
    )

    print_results(results)
    analyze_results(results)

    
    labels = list(results.keys())
    metrics = [
        ("success_rate", "Success Rate (%)"),
        ("average_reward", "Average Reward"),
        ("average_path_length", "Average Path Length"),
        ("average_collisions_per_episode", "Collisions per Episode"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor(COLORS["background"])
    palette = [COLORS["burgundy"], COLORS["pink"], COLORS["dark"], "#B85C83"]
    for ax, (key, title) in zip(axes.flat, metrics):
        values = [result.get(key, result.get("average_collisions", 0)) for result in results.values()]
        bars = ax.bar(labels, values, color=palette[:len(labels)])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_facecolor(COLORS["background"])
        ax.tick_params(axis="x", rotation=18)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Experiment A: Planning vs Model-Free Learning", color=COLORS["burgundy"], fontweight="bold")
    plt.tight_layout()
    save_current_figure("01_experiment_A_planning_vs_learning.png")

    return results



def experiment_b_exploration(episodes=5000):

    validate_experiment_inputs(episodes)

    environment = fixed_grid_as_learning_environment()

    print("\n" + "=" * 75)
    print("EXPERIMENT B - EXPLORATION STRATEGIES")
    print("=" * 75)

    epsilon_values = [0.9, 0.3, 0.05]

    histories = {}

    for epsilon in epsilon_values:

        print(f"\nTraining with epsilon = {epsilon}")

        (
            q_table,
            rewards,
            successes,
            epsilon_history,
        ) = train_with_history(
            environment,
            episodes=episodes,
            alpha=0.1,
            gamma=0.95,
            epsilon=epsilon,
            seed=42,
            decay_epsilon=False,
        )

        histories[epsilon] = {
            "rewards": rewards,
            "success": successes,
            "epsilon": epsilon_history,
        }

        last_count = min(100, episodes)

        print(
            "Average reward in last episodes:",
            round(
                sum(rewards[-last_count:]) / last_count,
                2
            )
        )

        print(
            "Success rate in last episodes:",
            round(
                sum(successes[-last_count:]) / last_count * 100,
                2
            ),
            "%"
        )

    

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fig.patch.set_facecolor(COLORS["background"])

    for ax in axes:
        ax.set_facecolor(COLORS["background"])
        ax.grid(alpha=0.25)

    colors = [
        COLORS["burgundy"],
        COLORS["pink"],
        COLORS["dark"],
    ]

    for (epsilon, history), color in zip(
        histories.items(),
        colors
    ):

        axes[0].plot(
            moving_average(history["rewards"], 100),
            label=f"Epsilon = {epsilon}",
            color=color,
            linewidth=2,
        )

        axes[1].plot(
            [
                value * 100
                for value in moving_average(
                    history["success"],
                    100
                )
            ],
            label=f"Epsilon = {epsilon}",
            color=color,
            linewidth=2,
        )

    axes[0].set_title("Average Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")

    axes[1].set_title("Success Rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate (%)")

    axes[0].legend()
    axes[1].legend()

    plt.suptitle(
        "Exploration Strategies Comparison",
        color=COLORS["burgundy"],
        fontweight="bold"
    )

    plt.tight_layout()
    save_current_figure("02_experiment_B_epsilon_strategies.png")

    

    print("\nCONSTANT VS DECREASING EPSILON")

    constant_result = train_with_history(
        environment,
        episodes=episodes,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.3,
        seed=42,
        decay_epsilon=False,
    )

    decreasing_result = train_with_history(
        environment,
        episodes=episodes,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.3,
        min_epsilon=0.05,
        seed=42,
        decay_epsilon=True,
    )

    constant_rewards = constant_result[1]
    constant_success = constant_result[2]

    decreasing_rewards = decreasing_result[1]
    decreasing_success = decreasing_result[2]

    last_count = min(100, episodes)

    comparison = {
        "Constant Epsilon": {
            "average_reward": (
                sum(constant_rewards[-last_count:]) / last_count
            ),
            "success_rate": (
                sum(constant_success[-last_count:])
                / last_count * 100
            ),
        },

        "Decreasing Epsilon": {
            "average_reward": (
                sum(decreasing_rewards[-last_count:]) / last_count
            ),
            "success_rate": (
                sum(decreasing_success[-last_count:])
                / last_count * 100
            ),
        },
    }

    for name, result in comparison.items():

        print(f"\n{name}")

        print(
            f"Average reward: "
            f"{result['average_reward']:.2f}"
        )

        print(
            f"Success rate: "
            f"{result['success_rate']:.2f}%"
        )

   

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        moving_average(constant_rewards, 100),
        color=COLORS["burgundy"],
        label="Constant Epsilon = 0.3"
    )

    axes[0].plot(
        moving_average(decreasing_rewards, 100),
        color=COLORS["pink"],
        label="Decreasing Epsilon: 0.3 to 0.05"
    )

    axes[1].plot(
        [
            value * 100
            for value in moving_average(constant_success, 100)
        ],
        color=COLORS["burgundy"],
        label="Constant Epsilon"
    )

    axes[1].plot(
        [
            value * 100
            for value in moving_average(decreasing_success, 100)
        ],
        color=COLORS["pink"],
        label="Decreasing Epsilon"
    )

    for ax in axes:
        ax.set_facecolor(COLORS["background"])
        ax.grid(alpha=0.25)
        ax.legend()

    axes[0].set_title("Average Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")

    axes[1].set_title("Success Rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate (%)")

    plt.tight_layout()
    save_current_figure("03_experiment_B_constant_vs_decreasing.png")

    return histories, comparison




def experiment_c_learning_parameters(episodes=5000, seeds=(11, 22, 33, 44, 55)):

    validate_experiment_inputs(episodes, seeds)
    environment = fixed_grid_as_learning_environment()

    print("\n" + "=" * 75)
    print("EXPERIMENT C - LEARNING PARAMETERS (5 RANDOM SEEDS)")
    print("=" * 75)

    all_results = {}
    configurations = {
        "Alpha": [0.01, 0.1, 0.5],
        "Gamma": [0.5, 0.8, 0.95],
    }

    for parameter, values in configurations.items():
        histories = {}
        parameter_results = []

        for value in values:
            alpha = value if parameter == "Alpha" else 0.1
            gamma = value if parameter == "Gamma" else 0.95
            per_seed = []
            reward_curves = []
            success_curves = []

            for seed in seeds:
                print(f"Training {parameter}={value}, seed={seed}")
                q_table, rewards, successes, epsilon_history, training_successes = train_q_learning_with_history(
                    environment,
                    episodes=episodes,
                    alpha=alpha,
                    gamma=gamma,
                    epsilon=0.3,
                    min_epsilon=0.05,
                    seed=seed,
                    decay_epsilon=True,
                )
                policy = extract_learned_policy(q_table, environment)
                evaluation = evaluate_policy(environment, policy, episodes=200)
                last_n = min(100, episodes)
                per_seed.append({
                    "training_success_rate": training_successes / episodes * 100,
                    "last_reward": sum(rewards[-last_n:]) / last_n,
                    "last_success": sum(successes[-last_n:]) / last_n * 100,
                    "evaluation_success": evaluation["success_rate"],
                    "evaluation_reward": evaluation["average_reward"],
                    "evaluation_steps": evaluation["average_path_length"],
                })
                reward_curves.append(rewards)
                success_curves.append(successes)

            mean_curve = lambda curves: np.mean(
                np.asarray(curves, dtype=float), axis=0
            ).tolist()
            histories[f"{parameter} = {value}"] = {
                "rewards": mean_curve(reward_curves),
                "successes": mean_curve(success_curves),
            }
            parameter_results.append({
                "value": value,
                **{
                    key: float(np.mean([item[key] for item in per_seed]))
                    for key in per_seed[0]
                },
                "runs": len(seeds),
            })

        all_results[parameter] = parameter_results
        print(f"\n{parameter} RESULTS (AVERAGE OVER {len(seeds)} SEEDS)")
        print(f"{'Value':<10}{'Train Success %':>18}{'Last Reward':>15}{'Last Success %':>18}{'Eval Reward':>15}")
        print("-" * 76)
        for result in parameter_results:
            print(f"{result['value']:<10.2f}{result['training_success_rate']:>18.2f}{result['last_reward']:>15.2f}{result['last_success']:>18.2f}{result['evaluation_reward']:>15.2f}")

        plot_reward_and_success(histories, f"{parameter} Effect on Learning and Convergence (Mean of {len(seeds)} Seeds)")

    print("\nPARAMETER ANALYSIS")
    print("Alpha controls how strongly new experiences change learned Q-values.")
    print("Gamma controls the importance of future rewards.")
    print(f"Each configuration is averaged over {len(seeds)} random seeds with the same environment and training settings.")
    return all_results



def experiment_d_multiple_seeds(
    episodes=3000,
    seeds=(11, 22, 33, 44, 55, 66, 77, 88, 99, 111)
):

    validate_experiment_inputs(episodes, seeds)

    environment = generate_random_environment(
        obstacle_count=10,
        seed=42
    )

    all_results = {}

    print("\n" + "=" * 75)
    print("EXPERIMENT D - MULTIPLE RANDOM SEEDS")
    print("=" * 75)

    for seed in seeds:

        print(f"\nTraining with seed = {seed}")

        q_table, training_successes = train_q_learning(
            environment,
            episodes=episodes,
            alpha=0.1,
            gamma=0.95,
            epsilon=0.3,
            min_epsilon=0.05,
            max_steps=200,
            seed=seed,
        )

        policy = extract_learned_policy(
            q_table,
            environment
        )

        result = evaluate_policy(
            environment,
            policy,
            episodes=200
        )

        all_results[seed] = result

        print(
            f"Training successes: "
            f"{training_successes}/{episodes}"
        )

    print("\nRESULTS ACROSS RANDOM SEEDS")

    print_results({
        f"Seed {seed}": result
        for seed, result in all_results.items()
    })

    print(
        "\nUsing different random seeds helps determine "
        "whether performance is consistent across runs."
    )

    labels = [f"Seed {seed}" for seed in all_results]
    success_values = [all_results[seed]["success_rate"] for seed in all_results]
    reward_values = [all_results[seed]["average_reward"] for seed in all_results]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(COLORS["background"])
    axes[0].bar(labels, success_values, color=COLORS["burgundy"])
    axes[0].set_title("Success Rate Across Seeds")
    axes[0].set_ylabel("Success Rate (%)")
    axes[1].bar(labels, reward_values, color=COLORS["pink"])
    axes[1].set_title("Average Reward Across Seeds")
    axes[1].set_ylabel("Average Reward")
    for ax in axes:
        ax.set_facecolor(COLORS["background"])
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Experiment D: Robustness Across Random Seeds", color=COLORS["burgundy"], fontweight="bold")
    plt.tight_layout()
    save_current_figure("06_experiment_D_random_seeds.png")

    return all_results




def shortest_path_length(environment):

    start = environment["start"]
    goal = environment["goal"]

    queue = deque([(start, 0)])
    visited = {start}

    while queue:

        state, distance = queue.popleft()

        if state == goal:
            return distance

        for action, movement in environment["actions"].items():

            dr, dc = movement

            next_state = (
                state[0] + dr,
                state[1] + dc
            )

            if (
                0 <= next_state[0] < environment["rows"]
                and 0 <= next_state[1] < environment["columns"]
                and next_state not in environment["obstacles"]
                and next_state not in visited
            ):

                visited.add(next_state)

                queue.append(
                    (next_state, distance + 1)
                )

    return None



def make_nested_maps(
    seed,
    simple_count=6,
    complex_count=14
):

    rng = random.Random(seed)

    cells = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLUMNS)
        if (row, col) not in (START, GOAL)
    ]

    def create_environment(obstacles):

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
            "obstacles": set(obstacles),
            "actions": ACTIONS,
            "states": states
        }

    
    for attempt in range(5000):

        shuffled_cells = cells[:]
        rng.shuffle(shuffled_cells)

        simple_obstacles = set(
            shuffled_cells[:simple_count]
        )

        complex_obstacles = set(
            shuffled_cells[:complex_count]
        )

        simple_environment = create_environment(
            simple_obstacles
        )

        complex_environment = create_environment(
            complex_obstacles
        )

        simple_distance = shortest_path_length(
            simple_environment
        )

        complex_distance = shortest_path_length(
            complex_environment
        )

        if (
            simple_distance is not None
            and complex_distance is not None
            and complex_distance > simple_distance
        ):

            return (
                simple_environment,
                complex_environment
            )

    raise RuntimeError(
        "Could not generate paired environments "
        "with a longer complex path."
    )



def experiment_e_environment_complexity(
    episodes=4000,
    seeds=(11, 22, 33, 44, 55)
):

    validate_experiment_inputs(episodes, seeds)

    print("\n" + "=" * 75)
    print("EXPERIMENT E - ENVIRONMENT COMPLEXITY")
    print("=" * 75)

    results_by_environment = {
        "Simple (6 obstacles)": [],
        "Complex (14 obstacles)": []
    }

    map_details = {}

    for seed in seeds:

        simple_env, complex_env = make_nested_maps(seed)

        simple_distance = shortest_path_length(
            simple_env
        )

        complex_distance = shortest_path_length(
            complex_env
        )

        map_details[seed] = {
            "simple_obstacles": len(simple_env["obstacles"]),
            "complex_obstacles": len(complex_env["obstacles"]),
            "simple_path": simple_distance,
            "complex_path": complex_distance,
            "nested": simple_env["obstacles"].issubset(
                complex_env["obstacles"]
            )
        }

        print(f"\nEnvironment seed: {seed}")

        for label, environment in [
            ("Simple (6 obstacles)", simple_env),
            ("Complex (14 obstacles)", complex_env)
        ]:

            q_table, training_successes = train_q_learning(
                environment,
                episodes=episodes,
                alpha=0.1,
                gamma=0.95,
                epsilon=0.3,
                min_epsilon=0.05,
                max_steps=200,
                seed=seed + 100
            )

            policy = extract_learned_policy(
                q_table,
                environment
            )

            evaluation = evaluate_policy(
                environment,
                policy,
                episodes=200,
                max_steps=200
            )

            results_by_environment[label].append(
                evaluation
            )

            print(
                f"{label}: "
                f"training successes = "
                f"{training_successes}/{episodes}"
            )

    

    summary = {}

    for label, results in results_by_environment.items():

        summary[label] = {
            "success_rate": float(np.mean([item["success_rate"] for item in results])),

            "average_reward": float(np.mean([item["average_reward"] for item in results])),

            "average_path_length": float(np.mean([item["average_path_length"] for item in results])),

            "average_collisions_per_episode": float(np.mean([item["average_collisions_per_episode"] for item in results]))
        }

    print("\nMAP VALIDATION")

    for seed, details in map_details.items():

        print(
            f"Seed {seed}: "
            f"Obstacles {details['simple_obstacles']} -> "
            f"{details['complex_obstacles']}, "
            f"Shortest path {details['simple_path']} -> "
            f"{details['complex_path']}, "
            f"Nested = {details['nested']}"
        )

    print_results(
        summary,
        "ENVIRONMENT COMPLEXITY RESULTS"
    )

    analyze_results(summary)

    print("\nCOMPLEXITY ANALYSIS")

    simple = summary["Simple (6 obstacles)"]
    complex_env = summary["Complex (14 obstacles)"]

    print(
        f"Simple environment success rate: "
        f"{simple['success_rate']:.2f}%"
    )

    print(
        f"Complex environment success rate: "
        f"{complex_env['success_rate']:.2f}%"
    )

    print(
        f"Simple environment average reward: "
        f"{simple['average_reward']:.2f}"
    )

    print(
        f"Complex environment average reward: "
        f"{complex_env['average_reward']:.2f}"
    )

    print(
        "The complex environment contains all obstacles "
        "from the simple environment plus additional obstacles. "
        "Its shortest route is deliberately longer."
    )

    labels = list(summary.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor(COLORS["background"])
    chart_metrics = [
        ("success_rate", "Success Rate (%)"),
        ("average_reward", "Average Reward"),
        ("average_path_length", "Average Path Length"),
        ("average_collisions_per_episode", "Collisions per Episode"),
    ]
    for ax, (key, title) in zip(axes.flat, chart_metrics):
        values = [summary[label].get(key, summary[label].get("average_collisions", 0)) for label in labels]
        ax.bar(labels, values, color=[COLORS["burgundy"], COLORS["pink"]])
        ax.set_title(title)
        ax.set_facecolor(COLORS["background"])
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Experiment E: Simple vs Complex Environment", color=COLORS["burgundy"], fontweight="bold")
    plt.tight_layout()
    save_current_figure("07_experiment_E_environment_complexity.png")

    return summary, map_details




def experiment_f_cumulative_reward(episodes=5000, seed=42):

    validate_experiment_inputs(episodes)

    environment = fixed_grid_as_learning_environment()

    print("\n" + "=" * 75)
    print("EXPERIMENT F - CUMULATIVE REWARD")
    print("=" * 75)

    (
        q_table,
        rewards,
        successes,
        epsilon_history,
    ) = train_with_history(
        environment,
        episodes=episodes,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.9,
        min_epsilon=0.05,
        decay_epsilon=True,
        seed=seed,
    )

    cumulative_rewards = np.cumsum(
        np.asarray(rewards, dtype=float)
    ).tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    fig.patch.set_facecolor(COLORS["background"])

    axes[0].plot(
        range(1, episodes + 1),
        cumulative_rewards,
        color=COLORS["burgundy"],
        linewidth=2,
    )

    axes[0].set_title("Cumulative Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")

    axes[1].plot(
        moving_average(rewards, 100),
        color=COLORS["pink"],
        linewidth=2,
    )

    axes[1].set_title("Moving Average Episode Reward")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Average Reward")

    for ax in axes:

        ax.set_facecolor(COLORS["background"])
        ax.grid(alpha=0.25)

    plt.suptitle(
        "Q-Learning Performance",
        color=COLORS["burgundy"],
        fontweight="bold"
    )

    plt.tight_layout()
    save_current_figure("08_experiment_F_cumulative_reward.png")

    print(f"Total episodes: {episodes}")

    print(
        f"Final cumulative reward: "
        f"{cumulative_rewards[-1]:.2f}"
    )

    print(
        f"Average episode reward: "
        f"{sum(rewards) / len(rewards):.2f}"
    )

    print(
        f"Overall training success rate: "
        f"{sum(successes) / len(successes) * 100:.2f}%"
    )

    print(
        "The cumulative reward represents the running total "
        "of rewards obtained across training episodes."
    )

    return rewards, cumulative_rewards



def get_environment_next_state(environment, state, action):
    """
    Calculate the next state using the selected environment.
    """

    dr, dc = environment["actions"][action]

    next_state = (
        state[0] + dr,
        state[1] + dc
    )

   
    if not (
        0 <= next_state[0] < environment["rows"]
        and 0 <= next_state[1] < environment["columns"]
    ):
        return state, -1, "boundary"

    
    if next_state in environment["obstacles"]:
        return state, -10, "obstacle"

   
    if next_state == environment["goal"]:
        return next_state, 100, "goal"

    return next_state, -1, "normal"




def train_q_learning_with_history(
    environment,
    episodes=5000,
    alpha=0.1,
    gamma=0.95,
    epsilon=0.9,
    min_epsilon=0.05,
    max_steps=200,
    seed=42,
    decay_epsilon=True
):

    rng = random.Random(seed)
    q_table = create_q_table()

    rewards = []
    successes = []
    epsilon_values = []
    successful_count = 0

    for episode in range(1, episodes + 1):

        state = environment["start"]
        episode_reward = 0
        reached_goal = False

        if decay_epsilon:

            current_epsilon = get_epsilon(
                episode,
                episodes,
                epsilon,
                min_epsilon
            )

        else:
            current_epsilon = epsilon

        epsilon_values.append(current_epsilon)

        for step in range(max_steps):

            action = choose_action(
                q_table,
                state,
                current_epsilon,
                rng
            )

            next_state, reward, event = get_environment_next_state(
              environment,
              state,
              action
            )

            if event == "goal":

                target = reward

            else:

                target = (
                    reward
                    + gamma * max(
                        q_table[next_state].values()
                    )
                )

            q_table[state][action] += alpha * (
                target - q_table[state][action]
            )

            episode_reward += reward

            if event == "goal":

                reached_goal = True
                successful_count += 1
                break

            state = next_state

        rewards.append(episode_reward)

        successes.append(
            1 if reached_goal else 0
        )

    return (
        q_table,
        rewards,
        successes,
        epsilon_values,
        successful_count
    )



def plot_reward_and_success(histories, title):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    fig.patch.set_facecolor(
        COLORS["background"]
    )

    colors = [
        COLORS["burgundy"],
        COLORS["pink"],
        COLORS["dark"],
        "#B85C83"
    ]

    for (label, data), color in zip(
        histories.items(),
        colors
    ):

        axes[0].plot(
            moving_average(data["rewards"], 100),
            label=label,
            color=color,
            linewidth=2
        )

        success_curve = moving_average(
            data["successes"], 100
        )

        axes[1].plot(
            [x * 100 for x in success_curve],
            label=label,
            color=color,
            linewidth=2
        )

    axes[0].set_title(
        "Moving Average Episode Reward"
    )

    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")

    axes[1].set_title(
        "Moving Average Success Rate"
    )

    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Success Rate (%)")

    for ax in axes:

        ax.set_facecolor(
            COLORS["background"]
        )

        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        title,
        color=COLORS["burgundy"],
        fontweight="bold"
    )

    plt.tight_layout()
    safe_title = "_".join(part.lower() for part in title.replace(":", "").split())
    figure_number = "04" if "Alpha" in title else "05"
    save_current_figure(f"{figure_number}_experiment_C_{safe_title}.png")


def run_all_experiments(display=True):
    """
    Run Experiments A-F from one central M3 entry point.
    When display=False, leave all figures open so m3_main.py can
    display experiment figures together with the interactive M3 UI.
    """

    print("=" * 75)
    print("AI630 - M3 REQUIRED EXPERIMENTS")
    print("=" * 75)
    print("\nStarting all M3 experiments...")

    print("\n[1/6] Experiment A")
    experiment_a_planning_vs_learning()

    print("\n[2/6] Experiment B")
    experiment_b_exploration()

    print("\n[3/6] Experiment C")
    experiment_c_learning_parameters()

    print("\n[4/6] Experiment D")
    experiment_d_multiple_seeds()

    print("\n[5/6] Experiment E")
    experiment_e_environment_complexity()

    print("\n[6/6] Experiment F")
    experiment_f_cumulative_reward()

    print("\n" + "=" * 75)
    print("ALL M3 EXPERIMENTS COMPLETED")
    print("=" * 75)
    print(f"\nAll generated plots are saved in: {os.path.abspath(OUTPUT_DIR)}")

    if display:
        display_all_figures()


if __name__ == "__main__":
    run_all_experiments(display=True)
