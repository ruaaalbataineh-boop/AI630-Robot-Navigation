
import matplotlib.pyplot as plt

from environment import GOAL

from planning import (
    value_iteration,
    policy_iteration,
    print_results
)

from visualization import (
    draw_environment,
    draw_iteration_history
)

from robot_path import (
    run_policy,
    draw_comparison_paths
)




def arrange_windows(figures):

    positions = [
        (30, 30),
        (70, 70),
        (110, 110),
        (150, 150)
    ]

    for index, fig in enumerate(figures):

        if fig is None:
            continue

        manager = fig.canvas.manager

        try:
            manager.set_window_title(
                f"AI630 - Figure {index + 1}"
            )
        except Exception:
            pass

        try:
            manager.window.wm_geometry(
                f"+{positions[index][0]}+{positions[index][1]}"
            )
        except Exception:
            pass

    if figures and figures[0] is not None:

        manager = figures[0].canvas.manager

        try:
            manager.window.wm_attributes(
                "-topmost", True
            )

            manager.window.lift()

            manager.window.after(
                500,
                lambda: manager.window.wm_attributes(
                    "-topmost", False
                )
            )

        except Exception:
            pass




print("\nDisplaying Environment...")

environment_fig = draw_environment()




print("\nRunning Value Iteration...")

vi_values, vi_policy, vi_iterations, vi_history = (
    value_iteration(return_history=True)
)

print_results(
    "VALUE ITERATION RESULTS",
    vi_values,
    vi_policy,
    vi_iterations
)

print("\nVisualizing Value Iteration History...")

vi_history_fig = draw_iteration_history(
    vi_history,
    "Value Iteration"
)

print("\nRunning Robot with Value Iteration Policy...")

vi_path, vi_reward, vi_success = run_policy(
    vi_policy
)




print("\nRunning Policy Iteration...")

pi_values, pi_policy, pi_iterations, pi_history = (
    policy_iteration(return_history=True)
)

print_results(
    "POLICY ITERATION RESULTS",
    pi_values,
    pi_policy,
    pi_iterations
)

print("\nVisualizing Policy Iteration History...")

pi_history_fig = draw_iteration_history(
    pi_history,
    "Policy Iteration"
)

print("\nRunning Robot with Policy Iteration Policy...")

pi_path, pi_reward, pi_success = run_policy(
    pi_policy
)




if not vi_success or not pi_success:

    raise RuntimeError(
        "One or both algorithms failed to reach the goal."
    )




print("\n" + "=" * 55)
print("ALGORITHM COMPARISON")
print("=" * 55)




print("\nConvergence:")

print(
    f"Value Iteration iterations: {vi_iterations}"
)

print(
    f"Policy Iteration iterations: {pi_iterations}"
)




max_difference = max(
    abs(
        vi_values[state] - pi_values[state]
    )
    for state in vi_values
)

print("\nState Value Comparison:")

print(
    f"Maximum Value Difference: {max_difference:.6f}"
)




matching_actions = sum(
    vi_policy[state] == pi_policy[state]
    for state in vi_policy
    if state != GOAL
)

total_actions = len(vi_policy) - 1

policy_agreement = (
    matching_actions / total_actions
) * 100

print("\nPolicy Comparison:")

print(
    f"Matching Actions: {matching_actions}/{total_actions}"
)

print(
    f"Policy Agreement: {policy_agreement:.2f}%"
)




print("\nRobot Path Comparison:")

print(
    f"Value Iteration reached goal: {vi_success}"
)

print(
    f"Policy Iteration reached goal: {pi_success}"
)

print(
    f"Value Iteration steps: {len(vi_path) - 1}"
)

print(
    f"Policy Iteration steps: {len(pi_path) - 1}"
)

print(
    f"Value Iteration total reward: {vi_reward}"
)

print(
    f"Policy Iteration total reward: {pi_reward}"
)




print("\nVisualizing Robot Path Comparison...")

comparison_fig = draw_comparison_paths(
    vi_path,
    pi_path
)




print("\n" + "=" * 55)

print(
    "Both algorithms successfully reached the goal."
)

print(
    "Project planning stage completed successfully."
)

print("=" * 55)



figures = [
    environment_fig,
    vi_history_fig,
    pi_history_fig,
    comparison_fig
]

print(
    "\nDisplaying Organized Visualization Windows..."
)

plt.show(block=False)

arrange_windows(figures)

plt.show()


