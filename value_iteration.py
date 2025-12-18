import numpy as np
from mdp import STATES, ACTIONS, TERMINAL_STATE, transition, reward


def value_iteration(gamma=0.9, threshold=1e-6, max_iter=1000):
    """    
    Returns:
        V: dict mapping state -> value
        policy: dict mapping state -> action
        num_iter: number of iterations until convergence
    """
    V = {s: 0.0 for s in STATES}
    
    for iteration in range(max_iter):
        delta = 0
        V_new = V.copy()
        
        for state in STATES:
            if state == TERMINAL_STATE:
                V_new[state] = 0
                continue
            
            # Compute Q-value for each action
            q_values = []
            for action in ACTIONS:
                q = 0
                for next_state, prob in transition(state, action):
                    r = reward(state, action, next_state)
                    q += prob * (r + gamma * V[next_state])
                q_values.append(q)
            
            V_new[state] = max(q_values)
            delta = max(delta, abs(V_new[state] - V[state]))
        
        V = V_new
        
        if delta < threshold:
            break
    
    # Extract policy
    policy = {}
    for state in STATES:
        if state == TERMINAL_STATE:
            policy[state] = None
            continue
        
        best_action = None
        best_value = float('-inf')
        
        for action in ACTIONS:
            q = 0
            for next_state, prob in transition(state, action):
                r = reward(state, action, next_state)
                q += prob * (r + gamma * V[next_state])
            
            if q > best_value:
                best_value = q
                best_action = action
        
        policy[state] = best_action
    
    return V, policy, iteration + 1
