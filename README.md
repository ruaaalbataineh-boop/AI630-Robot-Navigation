
<div align="center">

# 🤖 AI630 | Intelligent Autonomous Robot Navigation

### Grid-World • Dynamic Programming • Reinforcement Learning

**An interactive robot-navigation project that compares model-based planning with model-free learning.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-11557C)
![Project](https://img.shields.io/badge/Course-AI630-8B294B)

</div>

---

## 🌸 Project Overview

This project develops an autonomous robot-navigation system in a grid-world environment. The robot must move from a **start state** to a **goal state** while avoiding obstacles.

The project brings together two approaches:

- **Model-based planning:** Value Iteration and Policy Iteration.
- **Model-free learning:** Q-Learning and Monte Carlo Control.

An interactive interface visualizes the environment, robot movement, learning progress, and learned action values.

## 🗺️ Environment

| Component | Configuration |
|---|---|
| Grid size | 8 × 8 |
| Start state | `(0, 0)` |
| Goal state | `(7, 7)` |
| Actions | UP, DOWN, LEFT, RIGHT |
| Base environment | 6 obstacles; 58 valid states |
| Step reward | −1 |
| Goal reward | +100 |
| Obstacle penalty | −10 |
| Boundary penalty | −1 |
| Discount factor | `γ = 0.95` |

The project also generates random environments for learning experiments. The stochastic environment uses an intended-movement probability of **0.8** and sideways-movement probabilities of **0.1** each.

## 🧠 Algorithms

| Algorithm | Approach | Purpose |
|---|---|---|
| Value Iteration | Dynamic Programming | Finds optimal state values and derives a policy |
| Policy Iteration | Dynamic Programming | Repeatedly evaluates and improves a policy |
| Q-Learning | Temporal-Difference Learning | Learns action values through interaction |
| Monte Carlo Control | Episode-Based Learning | Improves action values using complete episodes |

## 🔄 How the System Works

```mermaid
flowchart TD
    A([🚀 Start]) --> B[🧩 Create Grid-World]
    B --> C[📍 Define States, Actions, Rewards]
    C --> D{Choose Approach}
    D --> E[📘 Model-Based Planning]
    D --> F[🧠 Model-Free Learning]
    E --> G[Value Iteration]
    E --> H[Policy Iteration]
    F --> I[Q-Learning]
    F --> J[Monte Carlo]
    G --> K[🧭 Derive Navigation Policy]
    H --> K
    I --> L[📊 Evaluate Learned Policy]
    J --> L
    K --> M[🤖 Visualize Robot Navigation]
    L --> M
    M --> N([🏁 Compare Results])
```

## 🖥️ Interactive Demonstration

The M3 interface allows the user to:

- Generate a new random environment.
- Select Q-Learning or Monte Carlo.
- View the Q-table before and after training.
- Start and pause robot movement.
- Navigate through recorded training checkpoints.
- Compare the learned navigation behavior.

### Interface Preview

After uploading the screenshot, keep it at this path:

`docs/images/m3_interactive_before_learning.png`

![M3 interactive robot-navigation interface](docs/images/m3_interactive_before_learning.png)

## 📈 Experiments and Evaluation

The experimental work includes:

1. **Planning vs. Learning:** comparison of Value Iteration, Policy Iteration, Q-Learning, and Monte Carlo.
2. **Exploration Strategies:** comparison of different epsilon values and exploration schedules.
3. **Learning Parameters:** analysis of learning-rate (`α`) and discount-factor (`γ`) settings.
4. **Multiple Random Seeds:** evaluation across different random seeds.
5. **Environment Complexity:** comparison of simpler and more complex obstacle layouts.
6. **Cumulative Reward:** tracking learning performance over training episodes.

Performance is evaluated using success rate, average reward, average path length, and average collisions per episode.

### 📊 Results and Project Visuals

#### Environment and Planning

![Environment](docs/images/environment.png)

![Value Iteration](docs/images/value_iteration.png)

![Policy Iteration](docs/images/policy_iteration.png)

#### Robot Navigation

![Path Comparison](docs/images/path_comparison.png)

![M3 Interactive Interface](docs/images/m3_interactive_before_learning.png)


## 🧰 Technologies

- Python
- Matplotlib
- Matplotlib Animation
- Python `random`, `queue`, `threading`, and `copy` modules

## ⚙️ Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR-USERNAME/AI630-Robot-Navigation.git
   cd AI630-Robot-Navigation
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   **Windows:**

   ```bash
   .venv\Scripts\activate
   ```

3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Run the Project

Run the interactive M3 interface:

```bash
python m3_visualization.py
```

Run the required M3 experiments:

```bash
python m3_required_experiments.py
```

Run the automated tests:

```bash
python -m unittest discover
```

> Run these commands from the project root directory. If your local entry-point filenames differ, use the filenames included in the uploaded project.

## 📁 Repository Structure

```text
AI630-Robot-Navigation/
│
├── environment.py
├── planning.py
├── learning.py
├── random_environment.py
├── visualization.py
├── m3_visualization.py
├── m3_main.py
├── m3_required_experiments.py
├── experiments.py
├── robot_animation.py
├── robot_path.py
├── main.py
│
├── test_environment.py
├── test_planning.py
├── test_m3.py
├── requirements.txt
│
├── M3_results/
│   └── experiment charts
│
├── docs/
│   └── images/
│       ├── environment.png
│       ├── value_iteration.png
│       ├── policy_iteration.png
│       ├── path_comparison.png
│       └── m3_interactive_before_learning.png
│
├── report/
│   ├── AI630_M4_Final_Technical_Report.pdf
│   └── AI630_M4_Final_Technical_Report.docx
│
└── presentation/
    └── AI630_M4_Final_Presentation.pptx
```

## 📚 Project Deliverables

- Complete Python implementation.
- M3 experimental scripts and generated result charts.
- Final technical report (PDF and editable DOCX).
- Final presentation (PPTX).

## 👩‍💻 Project Information

**Course:** AI630 — Robotics and Planning  
**Project:** Intelligent Autonomous Robot Navigation Using Planning and Reinforcement Learning  
**University:** Yarmouk University  
**Academic Year:** 2026–2027  
**Prepared by:** Ruaa Albataineh

---

<div align="center">

### 🌷 From states to actions, from learning to navigation.

**AI630 | Robot Navigation Project**

</div>
