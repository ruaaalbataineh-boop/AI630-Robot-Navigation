
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, FancyBboxPatch

from random_environment import (
    generate_random_environment,
    get_next_state,
)

from learning import (
    train_q_learning,
    train_monte_carlo,
    extract_learned_policy,
)



COLORS = {
    "background": "#FFF7FA",
    "cell": "#FFFFFF",
    "cell_border": "#E8B8CC",
    "obstacle": "#55515A",
    "start": "#DDF2E1",
    "goal": "#F6C5D8",
    "robot": "#9F2858",
    "robot_edge": "#741B40",
    "q_path": "#9F2858",
    "mc_path": "#D66A98",
    "policy": "#D66A98",
    "text": "#51263B",
    "panel": "#FCEAF1",
    "white": "#FFFFFF",
}

ARROWS = {
    "UP": (0, 0.25),
    "DOWN": (0, -0.25),
    "LEFT": (-0.25, 0),
    "RIGHT": (0.25, 0),
}


def generate_robot_episode(environment, policy, max_steps=200):

    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer.")

    start = environment["start"]
    goal = environment["goal"]

    state = start

    history = [{
        "state": state,
        "action": None,
        "reward": 0,
        "total_reward": 0,
        "event": "start",
    }]

    total_reward = 0
    visited = set()

    for _ in range(max_steps):

        if state == goal:
            break

        action = policy.get(state)

        if action not in environment["actions"]:

            history.append({
                "state": state,
                "action": None,
                "reward": 0,
                "total_reward": total_reward,
                "event": "no_action",
            })

            break

        pair = (state, action)

        if pair in visited:

            history.append({
                "state": state,
                "action": action,
                "reward": 0,
                "total_reward": total_reward,
                "event": "loop",
            })

            break

        visited.add(pair)

        next_state, reward, event = get_next_state(
            environment,
            state,
            action
        )

        total_reward += reward

        history.append({
            "state": next_state,
            "action": action,
            "reward": reward,
            "total_reward": total_reward,
            "event": event,
        })

        state = next_state

        if event == "goal":
            break

    else:

        history.append({
            "state": state,
            "action": None,
            "reward": 0,
            "total_reward": total_reward,
            "event": "max_steps_reached",
        })

    return history



def draw_grid(ax, environment, policy, path_color):

    rows = environment["rows"]
    columns = environment["columns"]

    start = environment["start"]
    goal = environment["goal"]
    obstacles = environment["obstacles"]

    ax.set_facecolor(COLORS["background"])

    for row in range(rows):

        for col in range(columns):

            state = (row, col)

            x = col
            y = rows - 1 - row

            if state in obstacles:
                face = COLORS["obstacle"]

            elif state == start:
                face = COLORS["start"]

            elif state == goal:
                face = COLORS["goal"]

            else:
                face = COLORS["cell"]

            cell = FancyBboxPatch(
                (x + 0.06, y + 0.06),
                0.88,
                0.88,
                boxstyle="round,pad=0.025,rounding_size=0.10",
                facecolor=face,
                edgecolor=COLORS["cell_border"],
                linewidth=1.0,
            )

            ax.add_patch(cell)

            if state in obstacles:

                ax.text(
                    x + 0.5,
                    y + 0.5,
                    "■",
                    ha="center",
                    va="center",
                    color=COLORS["white"],
                    fontsize=13,
                )

            elif state == start:

                ax.text(
                    x + 0.5,
                    y + 0.5,
                    "S",
                    ha="center",
                    va="center",
                    color=COLORS["text"],
                    fontsize=13,
                    fontweight="bold",
                )

            elif state == goal:

                ax.text(
                    x + 0.5,
                    y + 0.5,
                    "G",
                    ha="center",
                    va="center",
                    color=COLORS["text"],
                    fontsize=13,
                    fontweight="bold",
                )

            else:

                action = policy.get(state)

                if action in ARROWS:

                    dx, dy = ARROWS[action]

                    ax.annotate(
                        "",
                        xy=(x + 0.5 + dx, y + 0.5 + dy),
                        xytext=(
                            x + 0.5 - dx * 0.45,
                            y + 0.5 - dy * 0.45
                        ),
                        arrowprops={
                            "arrowstyle": "-|>",
                            "color": COLORS["policy"],
                            "lw": 1.8,
                            "mutation_scale": 12,
                        },
                    )

    ax.set_xlim(0, columns)
    ax.set_ylim(0, rows)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    ax.set_title(
        "Robot Navigation",
        fontsize=15,
        fontweight="bold",
        color=COLORS["text"],
        pad=12,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)



def animate_robot(
    environment,
    policy,
    algorithm_name,
    path_color,
    max_steps=200,
):

    history = generate_robot_episode(
        environment,
        policy,
        max_steps=max_steps,
    )

    rows = environment["rows"]
    start = environment["start"]

    fig, ax = plt.subplots(figsize=(9, 8))

    fig.patch.set_facecolor(COLORS["background"])

    draw_grid(
        ax,
        environment,
        policy,
        path_color,
    )

    # Robot marker

    robot = Circle(
        (
            start[1] + 0.5,
            rows - 1 - start[0] + 0.5,
        ),
        radius=0.22,
        facecolor=COLORS["robot"],
        edgecolor=COLORS["robot_edge"],
        linewidth=2,
        zorder=10,
    )

    ax.add_patch(robot)

    # Robot path

    path_line, = ax.plot(
        [],
        [],
        color=path_color,
        linewidth=3,
        marker="o",
        markersize=4,
        zorder=8,
    )

    path_x = []
    path_y = []

    # Information panel

    info = fig.text(
        0.5,
        0.035,
        "",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["text"],
        bbox={
            "boxstyle": "round,pad=0.7",
            "facecolor": COLORS["panel"],
            "edgecolor": COLORS["cell_border"],
            "linewidth": 1.2,
        },
    )

    fig.suptitle(
        f"{algorithm_name} - Robot Movement",
        fontsize=18,
        fontweight="bold",
        color=COLORS["robot"],
        y=0.97,
    )

    # Animation update

    def update(frame):

        item = history[frame]

        row, col = item["state"]

        x = col + 0.5
        y = rows - 1 - row + 0.5

        robot.center = (x, y)

        if not path_x or (path_x[-1], path_y[-1]) != (x, y):

            path_x.append(x)
            path_y.append(y)

        path_line.set_data(path_x, path_y)

        action = item["action"] if item["action"] else "—"

        event = item["event"].replace("_", " ").title()

        info.set_text(
            f"Step: {frame}     "
            f"Action: {action}     "
            f"Reward: {item['reward']}     "
            f"Total Reward: {item['total_reward']}     "
            f"Status: {event}"
        )

        return robot, path_line, info

    animation = FuncAnimation(
        fig,
        update,
        frames=len(history),
        interval=650,
        blit=False,
        repeat=False,
    )

    plt.tight_layout(
        rect=[0.03, 0.09, 0.97, 0.93]
    )

    plt.show()

    return animation



if __name__ == "__main__":

    print("=" * 55)
    print("M3 - BURGUNDY & PINK ROBOT ANIMATION")
    print("=" * 55)

    environment = generate_random_environment(
        obstacle_count=10,
        seed=42,
    )

    print("\nTraining Q-Learning...")

    q_table, q_success = train_q_learning(
        environment,
        episodes=20000,
        seed=42,
    )

    q_policy = extract_learned_policy(
        q_table,
        environment
    )

    print("\nTraining Monte Carlo...")

    mc_table, mc_success = train_monte_carlo(
        environment,
        episodes=20000,
        seed=42,
    )

    mc_policy = extract_learned_policy(
        mc_table,
        environment
    )

    print("\nQ-Learning Training Successes:", q_success)

    print("Monte Carlo Training Successes:", mc_success)

    print("\nStarting Q-Learning animation...")

    animate_robot(
        environment,
        q_policy,
        "Q-Learning",
        COLORS["q_path"],
    )

    print("\nStarting Monte Carlo animation...")

    animate_robot(
        environment,
        mc_policy,
        "Monte Carlo",
        COLORS["mc_path"],
    )

    print("\nBoth animations are complete.")
