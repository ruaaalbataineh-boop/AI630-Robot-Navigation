import math
from planning import (
    value_iteration,
    policy_iteration
)

from robot_path import run_policy

from environment import (
    STATES,
    ACTIONS,
    GOAL,
    OBSTACLES
)


print("\nRunning Planning Tests...")




vi_values, vi_policy, vi_iterations = value_iteration()

pi_values, pi_policy, pi_iterations = policy_iteration()




print("\nTest 0: Policy Validity")

for state in STATES:

    if state == GOAL:
        continue

    assert state in vi_policy
    assert state in pi_policy

    assert vi_policy[state] in ACTIONS
    assert pi_policy[state] in ACTIONS

assert vi_policy[GOAL] == "GOAL"
assert pi_policy[GOAL] == "GOAL"

print("Policy Validity: PASSED")




print("\nTest 1: State Values")

assert set(vi_values) == set(STATES)
assert set(pi_values) == set(STATES)


for state in STATES:

    assert isinstance(vi_values[state], (int, float))
    assert isinstance(pi_values[state], (int, float))

    assert math.isfinite(vi_values[state])
    assert math.isfinite(pi_values[state])

print("State Values: PASSED")




print("\nTest 2: Value Iteration Path")

vi_path, vi_reward, vi_success = run_policy(
    vi_policy
)

assert vi_success
assert vi_path[-1] == GOAL

print("Value Iteration: PASSED")




print("\nTest 3: Policy Iteration Path")

pi_path, pi_reward, pi_success = run_policy(
    pi_policy
)

assert pi_success
assert pi_path[-1] == GOAL

print("Policy Iteration: PASSED")




print("\nTest 4: Value Comparison")

max_difference = max(
    abs(
        vi_values[state] - pi_values[state]
    )
    for state in STATES
)

assert max_difference < 0.01

print(
    f"Maximum Value Difference: {max_difference:.6f}"
)

print("Value Comparison: PASSED")




print("\nTest 5: Obstacle Avoidance")

for state in vi_path + pi_path:

    assert state not in OBSTACLES


for path in [vi_path, pi_path]:

    for i in range(len(path) - 1):

        row_diff = abs(path[i][0] - path[i + 1][0])
        col_diff = abs(path[i][1] - path[i + 1][1])

        assert row_diff + col_diff == 1

print("Obstacle Avoidance: PASSED")

print("\nTest 6: Starting Position")

assert vi_path[0] == (0, 0)
assert pi_path[0] == (0, 0)

print("Starting Position: PASSED")





print("\nTest 7: Algorithm Convergence")

assert isinstance(vi_iterations, int)
assert isinstance(pi_iterations, int)

assert vi_iterations > 0
assert pi_iterations > 0

print("Value Iteration Iterations:", vi_iterations)
print("Policy Iteration Iterations:", pi_iterations)

print("Algorithm Convergence: PASSED")




print("\n" + "=" * 50)
print("ALL PLANNING TESTS PASSED SUCCESSFULLY")
print("=" * 50)
