
import copy
import random
import queue
import threading

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.widgets import Button, RadioButtons

from environment import ACTIONS
from random_environment import (
    generate_random_environment,
    get_next_state as get_random_next_state,
)

from learning import (
    train_q_learning,
    train_monte_carlo,
    extract_learned_policy,
    evaluate_policy,
    print_q_table,
)




TRAINING_EPISODES = 5000
TRAINING_MAX_STEPS = 200
RANDOM_BASELINE_MAX_STEPS = 180
RANDOM_BASELINE_INTERVAL_MS = 140
EVALUATION_EPISODES = 100

COLORS = {
    "background": "#FFF7FA",
    "normal": "#FFFDFE",
    "start": "#F4B8CE",
    "goal": "#D96B96",
    "obstacle": "#542238",
    "border": "#E8C9D6",
    "text": "#42172B",
    "subtitle": "#87566B",
    "white": "#FFFFFF",
    "burgundy": "#54152F",
    "q": "#9F2858",
    "mc": "#D66A98",
    "path": "#B52F65",
}

ACTION_SYMBOLS = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→",
}

LEARNING_ALGORITHMS = ("Q-Learning", "Monte Carlo")
ALL_ALGORITHMS = LEARNING_ALGORITHMS




app = {
    "environment": None,
    "algorithm": "Q-Learning",
    "stage": 0,
    "environment_seed": 42,
    "trained": False,
    "training": False,
    "advance_after_training": False,
    "training_queue": None,
    "training_timer": None,
    "worker": None,
    "animation": None,
    "robot": None,
    "path_line": None,
    "current_path": [],
    "current_step": 0,
    "random_path": [],
    "random_exploration_completed": False,
    "baseline_play_count": 0,
    "before_q_table": None,
    "before_mc_table": None,
    "q_policy": None,
    "mc_policy": None,
    "q_table": None,
    "mc_table": None,
    "q_table_history": {},
    "mc_table_history": {},
    "q_history": {},
    "mc_history": {},
    "q_trajectory_history": {},
    "mc_trajectory_history": {},
    "q_evaluation": None,
    "mc_evaluation": None,
    "q_table_fig": None,
    "q_table_ax": None,
}




def zero_q_table(env):
    return {
        state: {action: 0.0 for action in ACTIONS}
        for state in env["states"]
    }


def clone_q_table(table):
    return None if table is None else copy.deepcopy(dict(table))


def draw_cell(ax, row, col, color, rows):
    cell = FancyBboxPatch(
        (col + 0.035, rows - 1 - row + 0.035),
        0.93,
        0.93,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=color,
        edgecolor=COLORS["border"],
        linewidth=0.8,
    )
    ax.add_patch(cell)


def setup_grid(ax, env, title):
    rows, columns = env["rows"], env["columns"]
    ax.set_xlim(0, columns)
    ax.set_ylim(0, rows)
    ax.set_xticks([i + 0.5 for i in range(columns)])
    ax.set_yticks([i + 0.5 for i in range(rows)])
    ax.set_xticklabels(range(columns))
    ax.set_yticklabels(range(rows - 1, -1, -1))
    ax.xaxis.tick_bottom()
    ax.set_aspect("equal")
    ax.set_facecolor(COLORS["background"])
    ax.set_title(
        title, fontsize=12, fontweight="bold",
        color=COLORS["text"], pad=12,
    )
    ax.tick_params(labelsize=8, colors=COLORS["subtitle"], length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_environment(ax, env, policy=None):
    rows, columns = env["rows"], env["columns"]
    start, goal = env["start"], env["goal"]
    obstacles = set(env["obstacles"])

    for row in range(rows):
        for col in range(columns):
            state = (row, col)
            if state in obstacles:
                color = COLORS["obstacle"]
            elif state == start:
                color = COLORS["start"]
            elif state == goal:
                color = COLORS["goal"]
            else:
                color = COLORS["normal"]

            draw_cell(ax, row, col, color, rows)

            if state in obstacles:
                continue

            label = "S" if state == start else "G" if state == goal else ""
            if not label and policy:
                label = ACTION_SYMBOLS.get(policy.get(state), "")

            if label:
                ax.text(
                    col + 0.5,
                    rows - 1 - row + 0.5,
                    label,
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=COLORS["text"],
                )


#

def get_random_baseline_path(
    env,
    seed=42,
    max_steps=RANDOM_BASELINE_MAX_STEPS,
    exploration_steps=None,
):
    """Generate one genuinely random legal episode before learning.

    The path stops at GOAL or at max_steps. No BFS/shortest path is appended.
    exploration_steps is retained for compatibility with older calls.
    """
    del exploration_steps

    rng = random.Random(seed)
    state = env["start"]
    goal = env["goal"]
    obstacles = set(env["obstacles"])
    moves = list(env["actions"].values())

    path = [state]
    visits = {state: 1}

    for _ in range(max_steps):
        if state == goal:
            break

        neighbors = []
        for dr, dc in moves:
            nxt = (state[0] + dr, state[1] + dc)
            if (
                0 <= nxt[0] < env["rows"]
                and 0 <= nxt[1] < env["columns"]
                and nxt not in obstacles
            ):
                neighbors.append(nxt)

        if not neighbors:
            break

       
        if len(path) >= 2:
            previous = path[-2]
            alternatives = [cell for cell in neighbors if cell != previous]
            if alternatives:
                neighbors = alternatives

        weights = [
            1.0 / (1.0 + 3.0 * visits.get(cell, 0))
            for cell in neighbors
        ]
        next_state = rng.choices(neighbors, weights=weights, k=1)[0]

        path.append(next_state)
        visits[next_state] = visits.get(next_state, 0) + 1
        state = next_state

    return path


def learned_policy_path(env, policy):
    """Follow the learned deterministic policy; stop on invalid moves or loops."""
    state = env["start"]
    goal = env["goal"]
    path = [state]
    visited = {state}

    for _ in range(TRAINING_MAX_STEPS):
        if state == goal:
            break

        action = (policy or {}).get(state)
        if action not in ACTION_SYMBOLS:
            break

        next_state, _, event = get_random_next_state(env, state, action)
        if event in ("obstacle", "boundary"):
            break

        path.append(next_state)
        if next_state == goal or next_state in visited:
            break

        visited.add(next_state)
        state = next_state

    return path


def checkpoint_display_path(env, stage, trajectory=None, seed=42):
    """Validate and return the actual trajectory recorded during training."""
    del stage, seed

    if not trajectory:
        return [env["start"]]

    path = list(trajectory)

    if path[0] != env["start"]:
        raise ValueError("Checkpoint trajectory must begin at START.")

    if any(state not in env["states"] for state in path):
        raise ValueError("Checkpoint trajectory contains an invalid state.")

    for current, nxt in zip(path, path[1:]):
        distance = abs(current[0] - nxt[0]) + abs(current[1] - nxt[1])
        if distance != 1:
            raise ValueError("Checkpoint trajectory contains an invalid move.")

    if env["goal"] in path[:-1]:
        raise ValueError("Checkpoint trajectory continues after reaching GOAL.")

  
    return path




def render_q_table(ax, table_data, env, title):
    ax.clear()
    ax.axis("off")
    ax.set_facecolor(COLORS["background"])

    states = [state for state in env["states"] if state != env["goal"]]
    columns = ["State", "UP", "DOWN", "LEFT", "RIGHT"]
    rows = []

    for state in states:
        values = (table_data or {}).get(state, {})
        rows.append([
            str(state),
            f"{values.get('UP', 0.0):.4f}",
            f"{values.get('DOWN', 0.0):.4f}",
            f"{values.get('LEFT', 0.0):.4f}",
            f"{values.get('RIGHT', 0.0):.4f}",
        ])

    ax.text(
        0.02, 0.985, title, transform=ax.transAxes,
        ha="left", va="top", fontsize=14,
        fontweight="bold", color=COLORS["burgundy"],
    )

    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0.02, 0.02, 0.96, 0.88],
        colWidths=[0.20, 0.18, 0.18, 0.18, 0.18],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.30)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS["border"])
        if row == 0:
            cell.set_facecolor(COLORS["burgundy"])
            cell.get_text().set_color(COLORS["white"])
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor(
                COLORS["start"] if row % 2 == 0 else COLORS["normal"]
            )
            cell.get_text().set_color(COLORS["text"])

    ax.figure.tight_layout()


def refresh_q_table_window(table_data, title):
    fig = app.get("q_table_fig")
    ax = app.get("q_table_ax")
    env = app.get("environment")

    if (
        fig is None or ax is None or env is None
        or not plt.fignum_exists(fig.number)
    ):
        return

    render_q_table(ax, table_data, env, title)
    fig.canvas.draw_idle()


def selected_learning_data():
    if app["algorithm"] == "Q-Learning":
        return (
            app["q_policy"], app["q_history"],
            app["q_trajectory_history"], app["q_table_history"],
            app["q_table"], app["before_q_table"],
            app["q_evaluation"], COLORS["q"],
        )

    return (
        app["mc_policy"], app["mc_history"],
        app["mc_trajectory_history"], app["mc_table_history"],
        app["mc_table"], app["before_mc_table"],
        app["mc_evaluation"], COLORS["mc"],
    )


def get_available_stages():
    if not app["trained"]:
        return ["Before Learning"]

    history = app["q_history"] if app["algorithm"] == "Q-Learning" else app["mc_history"]
    checkpoints = sorted((history or {}).keys(), key=lambda value: int(value))
    return ["Before Learning"] + checkpoints + ["After Learning"]


def get_current_q_table():
    env = app.get("environment")
    if env is None:
        return None, "Select a learning algorithm"

    stages = get_available_stages()
    if not app["trained"] or not stages:
        return zero_q_table(env), "Before Learning"

    index = min(max(app["stage"], 0), len(stages) - 1)
    selected = stages[index]

    _, _, _, table_history, final_table, before_table, _, _ = selected_learning_data()

    if selected == "Before Learning":
        return before_table or zero_q_table(env), "Before Learning"

    if selected == "After Learning":
        return final_table, f"{app['algorithm']} | After Learning (Episode {TRAINING_EPISODES})"

    snapshot = (table_history or {}).get(selected)

    def has_learned_values(candidate):
        return bool(candidate) and any(
            abs(float(value)) > 1e-12
            for action_values in candidate.values()
            for value in action_values.values()
        )

    if not has_learned_values(snapshot) and has_learned_values(final_table):
        snapshot = final_table

    if snapshot is None:
        snapshot = zero_q_table(env)

    return snapshot, f"{app['algorithm']} | Episode {selected}"


def show_q_tables(event=None):
    table_data, title = get_current_q_table()
    if table_data is None:
        return

    fig = app.get("q_table_fig")
    ax = app.get("q_table_ax")

    if fig is None or not plt.fignum_exists(fig.number):
        fig, ax = plt.subplots(figsize=(10, 12))
        fig.patch.set_facecolor(COLORS["background"])
        app["q_table_fig"] = fig
        app["q_table_ax"] = ax

    render_q_table(ax, table_data, app["environment"], title)
    plt.show(block=False)




def set_status(message):
    label = app.get("status_label")
    if label is not None:
        label.set_text(message)
        app["fig"].canvas.draw_idle()
    print(message)


def stop_animation():
    animation = app.get("animation")
    if animation is not None:
        if animation.event_source is not None:
            animation.event_source.stop()
        app["animation"] = None


def pause_animation(event=None):
    animation = app.get("animation")
    if animation is not None and animation.event_source is not None:
        animation.event_source.stop()


def update_animation(frame):
    path = app["current_path"]

    if (
        not path
        or app["robot"] is None
        or app["path_line"] is None
        or frame < 0
        or frame >= len(path)
    ):
        return ()

    env = app["environment"]
    row, col = path[frame]

    app["robot"].set_offsets([[
        col + 0.5,
        env["rows"] - 1 - row + 0.5,
    ]])

    app["path_line"].set_data(
        [c + 0.5 for _, c in path[:frame + 1]],
        [env["rows"] - 1 - r + 0.5 for r, _ in path[:frame + 1]],
    )
    app["current_step"] = frame

  
    if frame == len(path) - 1 and not app["trained"]:
        if path[-1] == env["goal"]:
            app["random_exploration_completed"] = True
            app["before_q_table"] = zero_q_table(env)
            app["before_mc_table"] = zero_q_table(env)

            selected_table = (
                app["before_q_table"]
                if app["algorithm"] == "Q-Learning"
                else app["before_mc_table"]
            )
            refresh_q_table_window(selected_table, "Before Learning")

            if app.get("btn_train") is not None:
                app["btn_train"].label.set_text("Start Learning")

            set_status(
                "Random exploration reached GOAL. Q-values are still zero. "
                "Press Start Learning to train."
            )
        else:
            set_status(
                "Random exploration stopped before GOAL. "
                "Press Play to generate another random episode."
            )

    return app["robot"], app["path_line"]


def play_animation(event=None):
    if app["environment"] is None:
        return

    if not app["trained"]:
        app["baseline_play_count"] = app.get("baseline_play_count", 0) + 1
        app["random_path"] = get_random_baseline_path(
            app["environment"],
            seed=app["environment_seed"] + app["baseline_play_count"] * 997,
        )
        app["current_path"] = app["random_path"]

    else:
        _, _, trajectories, _, _, _, _, _ = selected_learning_data()
        stages = get_available_stages()
        selected = stages[min(max(app["stage"], 0), len(stages) - 1)]

        if selected == "Before Learning":
            app["current_path"] = app["random_path"] or [app["environment"]["start"]]
        elif selected == "After Learning":
            policy = app["q_policy"] if app["algorithm"] == "Q-Learning" else app["mc_policy"]
            app["current_path"] = learned_policy_path(app["environment"], policy)
        else:
            app["current_path"] = checkpoint_display_path(
                app["environment"],
                selected,
                (trajectories or {}).get(selected),
            )

    path = app["current_path"]
    if len(path) < 2 or app["robot"] is None or app["path_line"] is None:
        set_status("No valid movement path is available for this stage.")
        return

    stop_animation()

    first_row, first_col = path[0]
    rows = app["environment"]["rows"]
    app["robot"].set_offsets([[
        first_col + 0.5,
        rows - 1 - first_row + 0.5,
    ]])
    app["path_line"].set_data([], [])
    app["current_step"] = 0

    app["animation"] = FuncAnimation(
        app["fig"],
        update_animation,
        frames=range(len(path)),
        interval=RANDOM_BASELINE_INTERVAL_MS if not app["trained"] else 180,
        repeat=False,
        blit=False,
        cache_frame_data=False,
    )
    app["fig"].canvas.draw_idle()




def draw_current_stage():
    stop_animation()
    ax = app["grid_axis"]
    ax.clear()

    algorithm = app["algorithm"]
    env = app["environment"]

    (
        policy, history, trajectories, table_history,
        final_table, before_table, evaluation, color,
    ) = selected_learning_data()

    if not app["trained"]:
        app["stage"] = 0

        if not app["random_path"]:
            app["random_path"] = get_random_baseline_path(
                env, app["environment_seed"]
            )

        path = app["random_path"]
        stage_name = "Before Learning"

        if app["status_label"] is not None:
            app["status_label"].set_text(
                "Press Start Learning to train; Play shows a random exploration episode."
            )
        if app["stage_label"] is not None:
            app["stage_label"].set_text("Before Learning | Stage 1/1")

    else:
        stages = get_available_stages()
        app["stage"] = min(max(app["stage"], 0), len(stages) - 1)
        selected_stage = stages[app["stage"]]

        if selected_stage == "Before Learning":
            path = app["random_path"] or [env["start"]]
            stage_name = "Before Learning"
            table_data = before_table or zero_q_table(env)
            table_title = "Before Learning"

        elif selected_stage == "After Learning":
            path = learned_policy_path(env, policy or {})
            stage_name = "After Learning - Learned Policy Route"
            table_data = final_table
            table_title = f"{algorithm} | After Learning (Episode {TRAINING_EPISODES})"

        else:
            path = checkpoint_display_path(
                env,
                selected_stage,
                (trajectories or {}).get(selected_stage),
            )
            successful = bool(path and path[-1] == env["goal"])
            description = (
                "Recorded Successful Training Episode"
                if successful else "Recorded Partial Training Episode"
            )
            stage_name = f"Episode {selected_stage} | {description}"
            table_data = (table_history or {}).get(selected_stage, final_table)
            table_title = f"{algorithm} | Episode {selected_stage}"

        refresh_q_table_window(table_data, table_title)

        if selected_stage not in ("Before Learning", "After Learning"):
            nonzero_count = sum(
                abs(float(value)) > 1e-12
                for action_values in (table_data or {}).values()
                for value in action_values.values()
            )
            if nonzero_count == 0:
                set_status(
                    f"Warning: Episode {selected_stage} Q-table snapshot has no learned values."
                )

        if app["stage_label"] is not None:
            app["stage_label"].set_text(
                f"{selected_stage if isinstance(selected_stage, str) else 'Episode ' + str(selected_stage)}"
                f" | Stage {app['stage'] + 1}/{len(stages)}"
            )

        if app["status_label"] is not None:
            if evaluation is not None:
                app["status_label"].set_text(
                    f"Evaluation: {evaluation['success_rate']:.1f}% success | "
                    f"Reward {evaluation['average_reward']:.1f} | "
                    f"Path {evaluation['average_path_length']:.1f}"
                )

            if selected_stage not in ("Before Learning", "After Learning"):
                if path and path[-1] == env["goal"]:
                    app["status_label"].set_text(
                        f"Episode {selected_stage}: recorded training episode reached GOAL. "
                        f"Steps: {len(path) - 1}."
                    )
                else:
                    app["status_label"].set_text(
                        f"Episode {selected_stage}: recorded training episode is partial "
                        f"({len(path) - 1} moves). This is the actual episode path; "
                        "no artificial route is added. Review a later checkpoint."
                    )

    app["current_path"] = path or []
    app["current_step"] = 0

    draw_environment(ax, env)
    setup_grid(ax, env, f"{algorithm} | {stage_name}")

    rows = env["rows"]
    if path:
        row, col = path[0]
        path_color = color if app["trained"] else COLORS["path"]

        app["robot"] = ax.scatter(
            [col + 0.5],
            [rows - 1 - row + 0.5],
            s=240,
            marker="o",
            color=path_color,
            edgecolors=COLORS["white"],
            linewidths=2,
            zorder=12,
        )
        app["path_line"], = ax.plot(
            [], [],
            color=path_color,
            linewidth=2.5,
            marker="o",
            markersize=3,
            alpha=0.75,
            zorder=8,
        )

        if app["trained"]:
            outcome = "Goal reached" if path[-1] == env["goal"] else "Goal not reached"
            caption = f"Steps: {len(path) - 1} | {outcome}"
        else:
            caption = "Before Learning | Press Play to explore"

        ax.text(
            0.5, -0.13, caption,
            transform=ax.transAxes,
            ha="center", fontsize=9,
            fontweight="bold", color=path_color,
        )
    else:
        app["robot"] = None
        app["path_line"] = None
        ax.text(
            0.5, -0.13, "No path recorded for this stage",
            transform=ax.transAxes, ha="center",
            fontsize=9, color=COLORS["subtitle"],
        )

    app["fig"].canvas.draw_idle()



def previous_stage(event=None):
    stages = get_available_stages()
    if stages and app["stage"] > 0:
        app["stage"] -= 1
    draw_current_stage()


def next_stage(event=None):
    if app.get("training"):
        set_status("Training is still running. Please wait for it to finish.")
        return

    if not app.get("trained"):
        app["advance_after_training"] = True
        set_status("Training is required before Episode 10. Starting learning now...")
        train_algorithms()
        return

    stages = get_available_stages()
    if stages and app["stage"] < len(stages) - 1:
        app["stage"] += 1
    else:
        set_status("You are already at the final learning stage.")
    draw_current_stage()


def change_algorithm(label):
    if label not in ALL_ALGORITHMS:
        return

    stop_animation()
    app["algorithm"] = label
    app["stage"] = 0

    if app.get("btn_q_tables") is not None:
        app["btn_q_tables"].label.set_text(
            "Show Q-Table" if label == "Q-Learning" else "Show MC Table"
        )

    draw_current_stage()



def new_environment(event=None):
    if app["training"]:
        set_status("Please wait until training is complete before changing the environment.")
        return

    stop_animation()
    app["environment_seed"] += 1
    app["environment"] = generate_random_environment(
        obstacle_count=10,
        seed=app["environment_seed"],
    )

    history_keys = {
        "q_table_history", "mc_table_history", "q_history", "mc_history",
        "q_trajectory_history", "mc_trajectory_history",
    }
    reset_keys = (
        "q_policy", "mc_policy", "q_table", "mc_table",
        "q_table_history", "mc_table_history", "q_history", "mc_history",
        "q_trajectory_history", "mc_trajectory_history",
        "q_evaluation", "mc_evaluation", "before_q_table", "before_mc_table",
    )
    for key in reset_keys:
        app[key] = {} if key in history_keys else None

    app["trained"] = False
    app["training"] = False
    app["advance_after_training"] = False
    app["stage"] = 0
    app["random_path"] = []
    app["baseline_play_count"] = 0
    app["random_exploration_completed"] = False

    draw_current_stage()
    set_status(f"New random environment generated | Seed: {app['environment_seed']}")



def training_worker(env, seed, result_queue, initial_q, initial_mc):
    try:
        q_result = train_q_learning(
            environment=env,
            episodes=TRAINING_EPISODES,
            alpha=0.1,
            gamma=0.95,
            epsilon=1.0,
            min_epsilon=0.05,
            max_steps=TRAINING_MAX_STEPS,
            seed=seed,
            return_history=True,
            return_trajectories=True,
            return_q_table_history=True,
            initial_q_table=initial_q,
        )
        q_table, q_successes, q_history, q_trajectories, q_table_history = q_result
        q_policy = extract_learned_policy(q_table, env)
        q_evaluation = evaluate_policy(
            env, q_policy,
            episodes=EVALUATION_EPISODES,
            max_steps=TRAINING_MAX_STEPS,
        )

        mc_result = train_monte_carlo(
            environment=env,
            episodes=TRAINING_EPISODES,
            gamma=0.95,
            epsilon=1.0,
            min_epsilon=0.05,
            max_steps=TRAINING_MAX_STEPS,
            seed=seed,
            return_history=True,
            return_trajectories=True,
            return_q_table_history=True,
            initial_q_table=initial_mc,
        )
        mc_table, mc_successes, mc_history, mc_trajectories, mc_table_history = mc_result
        mc_policy = extract_learned_policy(mc_table, env)
        mc_evaluation = evaluate_policy(
            env, mc_policy,
            episodes=EVALUATION_EPISODES,
            max_steps=TRAINING_MAX_STEPS,
        )

        result_queue.put({
            "ok": True,
            "q_table": q_table,
            "q_successes": q_successes,
            "q_history": q_history,
            "q_trajectories": q_trajectories,
            "q_table_history": q_table_history,
            "q_policy": q_policy,
            "q_evaluation": q_evaluation,
            "mc_table": mc_table,
            "mc_successes": mc_successes,
            "mc_history": mc_history,
            "mc_trajectories": mc_trajectories,
            "mc_table_history": mc_table_history,
            "mc_policy": mc_policy,
            "mc_evaluation": mc_evaluation,
        })
    except Exception as exc:
        result_queue.put({"ok": False, "error": repr(exc)})


def print_final_results():
    print("\n" + "=" * 55)
    print("FINAL LEARNING COMPARISON")
    print("=" * 55)

    for name, result in (
        ("Q-Learning", app["q_evaluation"]),
        ("Monte Carlo", app["mc_evaluation"]),
    ):
        if result is None:
            continue

        print(f"\n{name}")
        print("Success Rate:", round(result["success_rate"], 2), "%")
        print("Average Reward:", round(result["average_reward"], 2))
        print("Average Path Length:", round(result["average_path_length"], 2))
        print(
            "Average Collisions per Episode:",
            round(result.get("average_collisions_per_episode", 0), 2),
        )


def poll_training_result():
    result_queue = app.get("training_queue")
    if result_queue is None:
        return False

    try:
        result = result_queue.get_nowait()
    except queue.Empty:
        return True

    app["training"] = False
    timer = app.get("training_timer")
    if timer is not None:
        timer.stop()
        app["training_timer"] = None

    if not result.get("ok"):
        set_status(f"Training failed: {result.get('error', 'Unknown error')}")
        if app.get("btn_train") is not None:
            app["btn_train"].label.set_text("Start Learning")
        return False

    app["q_policy"] = result["q_policy"]
    app["q_table"] = result["q_table"]
    app["q_table_history"] = result["q_table_history"] or {}
    app["q_history"] = result["q_history"] or {}
    app["q_trajectory_history"] = result["q_trajectories"] or {}
    app["q_evaluation"] = result["q_evaluation"]

    app["mc_policy"] = result["mc_policy"]
    app["mc_table"] = result["mc_table"]
    app["mc_table_history"] = result["mc_table_history"] or {}
    app["mc_history"] = result["mc_history"] or {}
    app["mc_trajectory_history"] = result["mc_trajectories"] or {}
    app["mc_evaluation"] = result["mc_evaluation"]

    app["trained"] = True

    print("\nQ-Learning training completed.")
    print_q_table(app["q_table"], app["environment"], "Q-LEARNING Q-TABLE")
    print("\nMonte Carlo training completed.")
    print_q_table(app["mc_table"], app["environment"], "MONTE CARLO Q-TABLE")
    print_final_results()

    if app.get("advance_after_training"):
        available = get_available_stages()
        app["stage"] = 1 if len(available) > 1 else 0
        app["advance_after_training"] = False
    else:
        app["stage"] = 0

    if app.get("btn_train") is not None:
        app["btn_train"].label.set_text("Train Again")

    set_status(
        "Training completed. Press Next to view Episode 10 and subsequent checkpoints."
    )
    draw_current_stage()
    return False


def train_algorithms(event=None):
    if app["training"]:
        set_status("Training is already running.")
        return

    env = app.get("environment")
    if env is None:
        set_status("Generate an environment first.")
        return

    stop_animation()
    app["before_q_table"] = zero_q_table(env)
    app["before_mc_table"] = zero_q_table(env)
    app["stage"] = 0
    app["training"] = True
    app["training_queue"] = queue.Queue()

    refresh_q_table_window(
        app["before_q_table"]
        if app["algorithm"] == "Q-Learning"
        else app["before_mc_table"],
        "Before Learning",
    )

    if app.get("btn_train") is not None:
        app["btn_train"].label.set_text("Training...")

    set_status("Training started: Q-Learning and Monte Carlo.")

    worker = threading.Thread(
        target=training_worker,
        args=(
            env,
            app["environment_seed"],
            app["training_queue"],
            clone_q_table(app["before_q_table"]),
            clone_q_table(app["before_mc_table"]),
        ),
        daemon=True,
    )
    app["worker"] = worker
    worker.start()

    timer = app["fig"].canvas.new_timer(interval=250)
    timer.add_callback(poll_training_result)
    app["training_timer"] = timer
    timer.start()



def launch_interactive_m3():
    app["fig"] = plt.figure(
        figsize=(14, 9),
        facecolor=COLORS["background"],
    )
    app["fig"].suptitle(
        "AI630 | M3 - INTERACTIVE ROBOT NAVIGATION",
        fontsize=17,
        fontweight="bold",
        color=COLORS["text"],
        y=0.97,
    )

    app["grid_axis"] = app["fig"].add_axes([0.06, 0.18, 0.59, 0.70])
    app["environment"] = generate_random_environment(
        obstacle_count=10,
        seed=app["environment_seed"],
    )

    ax_new = app["fig"].add_axes([0.72, 0.82, 0.22, 0.05])
    ax_train = app["fig"].add_axes([0.72, 0.75, 0.22, 0.05])
    ax_q = app["fig"].add_axes([0.72, 0.69, 0.22, 0.05])
    ax_play = app["fig"].add_axes([0.72, 0.62, 0.105, 0.05])
    ax_pause = app["fig"].add_axes([0.835, 0.62, 0.105, 0.05])
    ax_prev = app["fig"].add_axes([0.72, 0.55, 0.105, 0.05])
    ax_next = app["fig"].add_axes([0.835, 0.55, 0.105, 0.05])

    btn_new = Button(ax_new, "New Environment", color=COLORS["start"], hovercolor=COLORS["goal"])
    btn_train = Button(ax_train, "Start Learning", color=COLORS["goal"], hovercolor=COLORS["start"])
    btn_q = Button(ax_q, "Show Q-Table", color=COLORS["start"], hovercolor=COLORS["goal"])
    btn_play = Button(ax_play, "Play", color=COLORS["start"])
    btn_pause = Button(ax_pause, "Pause", color=COLORS["start"])
    btn_prev = Button(ax_prev, "Previous", color=COLORS["start"])
    btn_next = Button(ax_next, "Next", color=COLORS["start"])

    app.update({
        "btn_train": btn_train,
        "btn_q_tables": btn_q,
        "btn_previous": btn_prev,
        "btn_next": btn_next,
    })

    app["stage_label"] = app["fig"].text(
        0.83, 0.535, "", fontsize=9,
        fontweight="bold", color=COLORS["burgundy"], ha="center",
    )
    app["status_label"] = app["fig"].text(
        0.83, 0.495, "", fontsize=8,
        color=COLORS["subtitle"], ha="center",
    )

    btn_new.on_clicked(new_environment)
    btn_train.on_clicked(train_algorithms)
    btn_q.on_clicked(show_q_tables)
    btn_play.on_clicked(play_animation)
    btn_pause.on_clicked(pause_animation)
    btn_prev.on_clicked(previous_stage)
    btn_next.on_clicked(next_stage)

    ax_radio = app["fig"].add_axes(
    [0.72, 0.22, 0.23, 0.18],
    facecolor=COLORS["background"],
)
    app["algorithm_radio"] = RadioButtons(
     ax_radio,
    ALL_ALGORITHMS,
    active=ALL_ALGORITHMS.index("Q-Learning"),
)
    app["algorithm_radio"].on_clicked(change_algorithm)
    ax_radio.set_title("Choose Algorithm", fontsize=10, color=COLORS["text"])

    app["fig"].text(
    0.72, 0.125,
    "Learning: Start Learning trains both algorithms.\n"
    "Play shows random exploration before learning or\n"
    "the recorded/learned route after training.\n"
    "Use Next to review training checkpoints.\n"
    "Partial checkpoints show the actual episode path.",
    fontsize=7,
    color=COLORS["subtitle"],
    linespacing=1.35,
    va="top",
)
    handles = [
        Line2D(
            [0], [0], marker="s", linestyle="None",
            color=COLORS["start"], markeredgecolor=COLORS["burgundy"],
            label="START",
        ),
        Line2D(
            [0], [0], marker="s", linestyle="None",
            color=COLORS["goal"], markeredgecolor=COLORS["burgundy"],
            label="GOAL",
        ),
        Line2D(
            [0], [0], marker="s", linestyle="None",
            color=COLORS["obstacle"], label="OBSTACLE",
        ),
    ]
    app["fig"].legend(
        handles=handles, loc="lower center", ncol=3,
        frameon=False, bbox_to_anchor=(0.36, 0.04),
    )

    app["fig"].canvas.manager.set_window_title(
        "AI630 - Interactive Robot Navigation"
    )

    draw_current_stage()
    print("Interactive interface is ready.")
    print("Learning algorithms use the random M3 environment.")
    plt.show()


if __name__ == "__main__":
    launch_interactive_m3()
