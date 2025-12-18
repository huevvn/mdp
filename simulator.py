import numpy as np
from mdp import TERMINAL_STATE, transition


def simulate_episode(initial_state, policy, max_steps=100, seed=None):
    """    
    Returns:
        trajectory: list of (state, action, next_state, reward) tuples
    """
    if seed is not None:
        np.random.seed(seed)
    
    trajectory = []
    state = initial_state
    
    for _ in range(max_steps):
        if state == TERMINAL_STATE:
            break
        
        action = policy[state]
        
        # Sample next state
        transitions = transition(state, action)
        next_states = [s for s, _ in transitions]
        probs = [p for _, p in transitions]
        next_state = np.random.choice(next_states, p=probs)
        
        # Compute reward
        from mdp import reward as get_reward
        r = get_reward(state, action, next_state)
        
        trajectory.append((state, action, next_state, r))
        state = next_state
    
    return trajectory


def total_reward(trajectory):
    # Calculate total reward for a trajectory
    return sum(r for _, _, _, r in trajectory)
