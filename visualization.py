import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.colors import Normalize, to_rgb, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

from environment import (
    ROWS, COLUMNS, START, GOAL, OBSTACLES, STATES, is_valid_state
)



COLORS = {
    "background": "#FFF7FA",
    "normal": "#FFFDFE",
    "start": "#F4B8CE",
    "goal": "#D96B96",
    "obstacle": "#542238",
    "robot": "#B52F65",
    "border": "#E8C9D6",
    "text": "#42172B",
    "subtitle": "#87566B",
    "white": "#FFFFFF",
    "burgundy": "#54152F",
    "rose": "#B94F78",
    "blush": "#FBE7EF"
}

ACTION_SYMBOLS = {
    "UP": "↑",
    "DOWN": "↓",
    "LEFT": "←",
    "RIGHT": "→"
}

VALUE_CMAP = LinearSegmentedColormap.from_list(
    "burgundy_pink",
    ["#FCEAF1", "#F1B5CC", "#D96B96", "#A93665", "#54152F"]
)



def style_figure(fig):
    fig.patch.set_facecolor(COLORS["background"])


def setup_grid(ax, title):

    ax.set_xlim(0, COLUMNS)
    ax.set_ylim(0, ROWS)

    ax.set_xticks([i + 0.5 for i in range(COLUMNS)])
    ax.set_yticks([i + 0.5 for i in range(ROWS)])

    ax.set_xticklabels(range(COLUMNS))
    ax.set_yticklabels(range(ROWS - 1, -1, -1))

    ax.xaxis.tick_bottom()

    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.set_aspect("equal")
    ax.set_facecolor(COLORS["background"])

    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold",
        color=COLORS["text"],
        pad=16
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

    ax.grid(False)


def draw_cell(ax, row, col, color):

    cell = FancyBboxPatch(
        (col + 0.035, ROWS - 1 - row + 0.035),
        0.93,
        0.93,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=color,
        edgecolor=COLORS["border"],
        linewidth=0.8
    )

    ax.add_patch(cell)



def draw_robot(ax, row, col):

    x = col
    y = ROWS - 1 - row

    # Antenna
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
            color=COLORS["goal"],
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



def draw_legend(fig, include_robot=False):

    handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="None",
            markerfacecolor=COLORS["start"],
            markeredgecolor=COLORS["burgundy"],
            markersize=10,
            label="START"
        ),

        Line2D(
            [0], [0],
            marker="*",
            linestyle="None",
            markerfacecolor=COLORS["goal"],
            markeredgecolor=COLORS["burgundy"],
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
        )
    ]

    if include_robot:

        handles.append(
            Line2D(
                [0], [0],
                marker="D",
                linestyle="None",
                markerfacecolor=COLORS["robot"],
                markeredgecolor=COLORS["burgundy"],
                markersize=8,
                label="ROBOT"
            )
        )

    legend = fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=len(handles),
        frameon=True,
        fontsize=9,
        fancybox=True,
        framealpha=1,
        borderpad=0.8,
        handletextpad=0.55,
        columnspacing=1.8
    )

    legend.get_frame().set_facecolor("#FFFFFF")
    legend.get_frame().set_edgecolor(COLORS["border"])
    legend.get_frame().set_linewidth(1.1)


def draw_environment(robot_position=START):

    if robot_position is not None and not is_valid_state(robot_position):
        raise ValueError("Invalid robot position.")

    fig, ax = plt.subplots(figsize=(9, 9))

    style_figure(fig)

    for row in range(ROWS):
        for col in range(COLUMNS):

            state = (row, col)

            if state in OBSTACLES:
                color = COLORS["obstacle"]

            elif robot_position == state:
                color = COLORS["robot"]

            elif state == START:
                color = COLORS["start"]

            elif state == GOAL:
                color = COLORS["goal"]

            else:
                color = COLORS["normal"]

            draw_cell(ax, row, col, color)

            if state in OBSTACLES:
                continue

            if robot_position == state:
                label = "ROBOT"

            elif state == START:
                label = "START"

            elif state == GOAL:
                label = "GOAL"

            else:
                label = ""

            if robot_position == state:

                draw_robot(ax, row, col)

            elif label:

                ax.text(
                    col + 0.5,
                    ROWS - 1 - row + 0.5,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=COLORS["text"]
                )

    setup_grid(
        ax,
        "ROBOT NAVIGATION | GRID WORLD ENVIRONMENT"
    )

    draw_legend(
        fig,
        include_robot=robot_position is not None
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.92,
        bottom=0.12,
        top=0.84
    )

    return fig



def get_readable_text_color(background_color):

    red, green, blue = to_rgb(background_color)

    luminance = (
        0.2126 * red +
        0.7152 * green +
        0.0722 * blue
    )

    return (
        "#FFFFFF"
        if luminance < 0.53
        else COLORS["text"]
    )



def draw_values_on_axis(ax, values):

    valid_values = [
        values[state]
        for state in STATES
        if state in values
    ]

    if not valid_values:
        raise ValueError("No state values available to display.")

    minimum = min(valid_values)
    maximum = max(valid_values)

    if minimum == maximum:
        maximum = minimum + 1

    norm = Normalize(
        vmin=minimum,
        vmax=maximum
    )

    for row in range(ROWS):
        for col in range(COLUMNS):

            state = (row, col)

            if state in OBSTACLES:
                color = COLORS["obstacle"]

            elif state in values:
                color = VALUE_CMAP(norm(values[state]))

            else:
                color = COLORS["normal"]

            draw_cell(ax, row, col, color)

            if state in OBSTACLES or state not in values:
                continue

            if state == GOAL:
                label = f"GOAL\n{values[state]:.2f}"

            elif state == START:
                label = f"START\n{values[state]:.2f}"

            else:
                label = f"{values[state]:.2f}"

            ax.text(
                col + 0.5,
                ROWS - 1 - row + 0.5,
                label,
                ha="center",
                va="center",
                fontsize=6,
                fontweight="bold",
                color=get_readable_text_color(color)
            )

    setup_grid(ax, "STATE VALUE FUNCTION")

    scalar_map = ScalarMappable(
        norm=norm,
        cmap=VALUE_CMAP
    )

    scalar_map.set_array([])

    colorbar = ax.figure.colorbar(
        scalar_map,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label(
        "State Value",
        fontsize=9,
        color=COLORS["text"]
    )

    colorbar.ax.tick_params(
        labelsize=8,
        colors=COLORS["subtitle"]
    )

    colorbar.outline.set_edgecolor(COLORS["border"])






def draw_policy_on_axis(ax, policy):

    for row in range(ROWS):
        for col in range(COLUMNS):

            state = (row, col)
            y = ROWS - 1 - row

            if state in OBSTACLES:
                color = COLORS["obstacle"]

            elif state == START:
                color = COLORS["start"]

            elif state == GOAL:
                color = COLORS["goal"]

            else:
                color = COLORS["normal"]

            draw_cell(ax, row, col, color)

            if state in OBSTACLES:
                continue

            # ------------------------------------
            # Goal State
            # ------------------------------------

            if state == GOAL:

                ax.text(
                    col + 0.5,
                    y + 0.5,
                    "G",
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                    color=COLORS["white"]
                )

            # ------------------------------------
            # Start State - Four Directions
            # ------------------------------------

            elif state == START:

                # State label
                ax.text(
                    col + 0.5,
                    y + 0.5,
                    "S",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color=COLORS["text"]
                )

                # UP
                ax.text(
                    col + 0.5,
                    y + 0.82,
                    "↑",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=COLORS["burgundy"]
                )

                # DOWN
                ax.text(
                    col + 0.5,
                    y + 0.18,
                    "↓",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=COLORS["burgundy"]
                )

                # LEFT
                ax.text(
                    col + 0.18,
                    y + 0.5,
                    "←",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=COLORS["burgundy"]
                )

                # RIGHT
                ax.text(
                    col + 0.82,
                    y + 0.5,
                    "→",
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=COLORS["burgundy"]
                )

            # ------------------------------------
            # Other States - Selected Policy Action
            # ------------------------------------

            elif state in policy:

                action_symbol = ACTION_SYMBOLS.get(
                    policy[state], "?"
                )

                ax.text(
                    col + 0.5,
                    y + 0.5,
                    action_symbol,
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                    color=get_readable_text_color(color)
                )

    setup_grid(ax, "OPTIMAL POLICY")




def draw_planning_results(values, policy, algorithm_name):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 9)
    )

    style_figure(fig)

    fig.suptitle(
        f"{algorithm_name.upper()} | PLANNING RESULTS",
        fontsize=17,
        fontweight="bold",
        color=COLORS["text"],
        y=0.97
    )

    draw_values_on_axis(axes[0], values)
    draw_policy_on_axis(axes[1], policy)

    draw_legend(fig)

    fig.subplots_adjust(
        left=0.07,
        right=0.94,
        bottom=0.12,
        top=0.82,
        wspace=0.38
    )

    return fig



def draw_iteration_history(history, algorithm_name):

    if not history:
        print(
            f"No iteration history available for {algorithm_name}."
        )
        return None

    number_of_snapshots = len(history)

    fig, axes = plt.subplots(
        2,
        number_of_snapshots,
        figsize=(5.5 * number_of_snapshots, 10)
    )

    style_figure(fig)

    if number_of_snapshots == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(
        f"{algorithm_name.upper()} | ITERATION PROGRESS",
        fontsize=18,
        fontweight="bold",
        color=COLORS["text"],
        y=0.97
    )

    for index, snapshot in enumerate(history):

        iteration = snapshot["iteration"]
        values = snapshot["values"]
        policy = snapshot["policy"]

        
        draw_values_on_axis(
            axes[0, index],
            values
        )

        axes[0, index].set_title(
            f"STATE VALUES | ITERATION {iteration}",
            fontsize=10,
            fontweight="bold",
            color=COLORS["text"],
            pad=12
        )

        
        draw_policy_on_axis(
            axes[1, index],
            policy
        )

        axes[1, index].set_title(
            f"POLICY | ITERATION {iteration}",
            fontsize=10,
            fontweight="bold",
            color=COLORS["text"],
            pad=12
        )

    draw_legend(fig)

    fig.subplots_adjust(
        left=0.045,
        right=0.97,
        bottom=0.09,
        top=0.84,
        wspace=0.42,
        hspace=0.55
    )

    return fig



if __name__ == "__main__":

    draw_environment()

    plt.show()


