import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.lines import Line2D

from environment import (
    ROWS,
    COLUMNS,
    START,
    GOAL,
    OBSTACLES,
    ACTIONS,
    get_next_state,
    is_valid_state
)


COLORS = {
    "background": "#FFF7FA",
    "normal": "#FFFDFE",
    "start": "#F4B8CE",
    "goal": "#D96B96",
    "obstacle": "#542238",
    "text": "#42172B",
    "subtitle": "#87566B",
    "border": "#E8C9D6",
    "vi_path": "#9F2858",
    "pi_path": "#D66A98",
    "robot": "#B52F65",
    "burgundy": "#54152F",
    "white": "#FFFFFF"
}




def run_policy(policy, max_steps=200):

    if (
        not isinstance(max_steps, int)
        or isinstance(max_steps, bool)
        or max_steps <= 0
    ):
        raise ValueError(
            "max_steps must be a positive integer."
        )

    if not isinstance(policy, dict):
        raise TypeError(
            "Policy must be a dictionary."
        )

    current_state = START
    path = [START]

    total_reward = 0

    obstacle_collisions = 0
    boundary_attempts = 0

    visited_states = {START}

    reached_goal = False
    status = "Maximum steps reached"

    for step in range(max_steps):

        if current_state == GOAL:

            reached_goal = True
            status = "Goal reached"
            break

        if current_state not in policy:
            raise ValueError(
                f"No action found for state {current_state}"
            )

        action = policy[current_state]

        if action not in ACTIONS:
            raise ValueError(
                f"Invalid action '{action}' "
                f"for state {current_state}"
            )

        next_state, reward, event = get_next_state(
            current_state,
            action
        )

        total_reward += reward

        if event == "obstacle":
            obstacle_collisions += 1

        elif event == "boundary":
            boundary_attempts += 1

        path.append(next_state)

        if next_state == GOAL:

            current_state = next_state
            reached_goal = True
            status = "Goal reached"
            break

        if next_state in visited_states:

            current_state = next_state
            status = "Loop detected"
            break

        visited_states.add(next_state)
        current_state = next_state

    print("\n" + "=" * 45)
    print("ROBOT PATH RESULTS")
    print("=" * 45)

    print("Status:", status)
    print("Start:", START)
    print("Goal:", GOAL)
    print("Reached Goal:", reached_goal)
    print("Number of Steps:", len(path) - 1)
    print("Total Reward:", total_reward)

    print("Obstacle Collisions:", obstacle_collisions)
    print("Boundary Attempts:", boundary_attempts)

    print("\nRobot Path:")

    print(
        " -> ".join(str(state) for state in path)
    )

    return path, total_reward, reached_goal




def draw_cell(ax, row, col, color):

    cell = FancyBboxPatch(
        (col + 0.035, ROWS - 1 - row + 0.035),
        0.93,
        0.93,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=color,
        edgecolor=COLORS["border"],
        linewidth=0.8,
        zorder=1
    )

    ax.add_patch(cell)




def draw_robot(ax, row, col):

    x = col
    y = ROWS - 1 - row

    
    ax.plot(
        [x + 0.5, x + 0.5],
        [y + 0.76, y + 0.86],
        color=COLORS["burgundy"],
        linewidth=2,
        zorder=10
    )

    
    ax.add_patch(
        Circle(
            (x + 0.5, y + 0.88),
            0.035,
            facecolor=COLORS["goal"],
            edgecolor=COLORS["burgundy"],
            zorder=11
        )
    )

   
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.27, y + 0.48),
            0.46,
            0.30,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=COLORS["robot"],
            edgecolor=COLORS["burgundy"],
            linewidth=1.2,
            zorder=10
        )
    )

    
    for eye_x in [x + 0.39, x + 0.61]:

        ax.add_patch(
            Circle(
                (eye_x, y + 0.64),
                0.035,
                facecolor=COLORS["white"],
                edgecolor=COLORS["white"],
                zorder=11
            )
        )

    ax.add_patch(
        FancyBboxPatch(
            (x + 0.33, y + 0.20),
            0.34,
            0.24,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=COLORS["burgundy"],
            edgecolor=COLORS["burgundy"],
            linewidth=1,
            zorder=10
        )
    )



def draw_path_legend(fig):

    handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markerfacecolor=COLORS["start"],
            markeredgecolor=COLORS["text"],
            markersize=10,
            label="START"
        ),

        Line2D(
            [0], [0],
            marker="*",
            linestyle="None",
            markerfacecolor=COLORS["goal"],
            markeredgecolor=COLORS["text"],
            markersize=13,
            label="GOAL"
        ),

        Line2D(
            [0], [0],
            marker="X",
            linestyle="None",
            markerfacecolor=COLORS["obstacle"],
            markeredgecolor=COLORS["obstacle"],
            markersize=9,
            label="OBSTACLE"
        ),

        Line2D(
            [0], [0],
            color=COLORS["vi_path"],
            linewidth=2.8,
            label="VI PATH"
        ),

        Line2D(
            [0], [0],
            color=COLORS["pi_path"],
            linewidth=2.8,
            label="PI PATH"
        ),

        Line2D(
            [0], [0],
            marker="D",
            linestyle="None",
            markerfacecolor=COLORS["robot"],
            markeredgecolor=COLORS["burgundy"],
            markersize=8,
            label="ROBOT"
        )
    ]

    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=6,
        frameon=True,
        fontsize=9,
        fancybox=True,
        framealpha=1,
        borderpad=0.8,
        columnspacing=1.5
    )

    legend.get_frame().set_facecolor("#FFFFFF")
    legend.get_frame().set_edgecolor(COLORS["border"])




def draw_path_on_axis(ax, path, title, path_color):

    if not isinstance(path, (list, tuple)) or not path:
        raise ValueError(
            "Robot path cannot be empty."
        )

    if path[0] != START:
        raise ValueError(
            "Robot path must start at START."
        )

    for state in path:

        if not is_valid_state(state):
            raise ValueError(
                f"Invalid state in robot path: {state}"
            )

    for current, next_state in zip(path, path[1:]):

        distance = (
            abs(current[0] - next_state[0])
            + abs(current[1] - next_state[1])
        )

        if distance > 1:
            raise ValueError(
                f"Invalid movement from {current} "
                f"to {next_state}"
            )

  

    for row in range(ROWS):

        for col in range(COLUMNS):

            state = (row, col)

            if state in OBSTACLES:
                color = COLORS["obstacle"]

            elif state == START:
                color = COLORS["start"]

            elif state == GOAL:
                color = COLORS["goal"]

            else:
                color = COLORS["normal"]

            draw_cell(
                ax,
                row,
                col,
                color
            )

            if state in OBSTACLES:
                continue

            if state == START:
                label = "START"

            elif state == GOAL:
                label = "GOAL"

            else:
                label = ""

            if label:

                ax.text(
                    col + 0.5,
                    ROWS - 1 - row + 0.5,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=COLORS["text"],
                    zorder=3
                )

    

    for current, next_state in zip(path, path[1:]):

        if current == next_state:
            continue

        x1 = current[1] + 0.5
        y1 = ROWS - 1 - current[0] + 0.5

        x2 = next_state[1] + 0.5
        y2 = ROWS - 1 - next_state[0] + 0.5

        if next_state == GOAL:

            x2 -= 0.28 * (x2 - x1)
            y2 -= 0.28 * (y2 - y1)

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=path_color,
                lw=2.8,
                mutation_scale=13,
                shrinkA=7,
                shrinkB=7
            ),
            zorder=5
        )

    

    final_row, final_col = path[-1]

    draw_robot(
        ax,
        final_row,
        final_col
    )

    

    ax.set_xlim(0, COLUMNS)
    ax.set_ylim(0, ROWS)

    ax.set_xticks(
        [i + 0.5 for i in range(COLUMNS)]
    )

    ax.set_yticks(
        [i + 0.5 for i in range(ROWS)]
    )

    ax.set_xticklabels(range(COLUMNS))

    ax.set_yticklabels(
        range(ROWS - 1, -1, -1)
    )

    ax.set_aspect("equal")
    ax.set_facecolor(COLORS["background"])

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
        color=COLORS["text"],
        pad=15
    )

    ax.set_xlabel(
        "COLUMN",
        fontsize=10,
        fontweight="bold",
        color=COLORS["subtitle"],
        labelpad=9
    )

    ax.set_ylabel(
        "ROW",
        fontsize=10,
        fontweight="bold",
        color=COLORS["subtitle"],
        labelpad=9
    )

    ax.tick_params(
        axis="both",
        labelsize=9,
        colors=COLORS["subtitle"],
        length=0,
        pad=7
    )

    for spine in ax.spines.values():
        spine.set_visible(False)



def draw_robot_path(path, title="Robot Path"):

    fig, ax = plt.subplots(figsize=(9, 9))

    fig.patch.set_facecolor(
        COLORS["background"]
    )

    draw_path_on_axis(
        ax,
        path,
        title,
        COLORS["vi_path"]
    )

    draw_path_legend(fig)

    fig.tight_layout(
        rect=[0, 0, 1, 0.87]
    )

    return fig



def draw_comparison_paths(vi_path, pi_path):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 9)
    )

    fig.patch.set_facecolor(
        COLORS["background"]
    )

    fig.suptitle(
        "ROBOT NAVIGATION | PATH COMPARISON",
        fontsize=17,
        fontweight="bold",
        color=COLORS["text"],
        y=0.985
    )

    draw_path_on_axis(
        axes[0],
        vi_path,
        "VALUE ITERATION PATH",
        COLORS["vi_path"]
    )

    draw_path_on_axis(
        axes[1],
        pi_path,
        "POLICY ITERATION PATH",
        COLORS["pi_path"]
    )

    draw_path_legend(fig)

    fig.tight_layout(
        rect=[0, 0, 1, 0.86]
    )

    fig.subplots_adjust(
        bottom=0.16
    )

    return fig


