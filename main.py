import numpy as np
from mdp import STATES, LEFT, RIGHT
from value_iteration import value_iteration
from simulator import simulate_episode, total_reward
from visualize import visualize_episodes


def action_name(action):
    return "LEFT" if action == LEFT else "RIGHT"


def main():
    print("Robot in 1D Hallway MDP")
    print("-" * 40)
    
    V, policy, num_iter = value_iteration(gamma=0.9, threshold=1e-6)
    print(f"Value iteration converged in {num_iter} iterations\n")
    
    print("Value Function:")
    for state in STATES:
        suffix = " (terminal)" if state == 3 else ""
        print(f"  V[{state}] = {V[state]:.4f}{suffix}")
    
    print("\nOptimal Policy:")
    for state in STATES:
        if state == 3:
            print(f"  State {state}: TERMINAL")
        else:
            print(f"  State {state}: {action_name(policy[state])}")
    
    print("\nSimulating episodes:")
    initial_states = [0, 1, 2]
    trajectories = []
    
    for init_state in initial_states:
        traj = simulate_episode(init_state, policy, seed=42 + init_state)
        trajectories.append(traj)
        
        print(f"\n  From state {init_state}:")
        for i, (s, a, ns, r) in enumerate(traj):
            print(f"    Step {i+1}: {s} → {action_name(a)} → {ns} (r={r:+.0f})")
        print(f"    Total: {total_reward(traj):+.0f} reward, {len(traj)} steps")
    
    print("\n\nLaunching GUI visualization...")
    visualize_episodes(trajectories, initial_states)


if __name__ == "__main__":
    main()
