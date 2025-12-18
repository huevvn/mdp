import numpy as np

# Actions
LEFT = 0
RIGHT = 1
ACTIONS = [LEFT, RIGHT]

# States
STATES = [0, 1, 2, 3]
TERMINAL_STATE = 3


def transition(state, action):
    """
    Transition model:
        RIGHT: 0.8 prob to move right, 0.2 prob to stay
        LEFT:  0.8 prob to move left, 0.2 prob to stay
    """
    if state == TERMINAL_STATE:
        return [(state, 1.0)]
    
    if action == RIGHT:
        next_success = min(state + 1, 3)
        next_fail = state
    else:  # LEFT
        next_success = max(state - 1, 0)
        next_fail = state
    
    if next_success == next_fail:
        return [(next_success, 1.0)]
    else:
        return [(next_success, 0.8), (next_fail, 0.2)]


def reward(state, action, next_state):
    """
    Reward function:
        -1 for every step
        +10 for reaching terminal state
    """
    r = -1
    if next_state == TERMINAL_STATE:
        r += 10
    return r
