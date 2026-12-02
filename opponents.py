import random

def random_opponent(env):
    return random.randrange(len(env.ACTIONS))


def smart_random_opponent(env):
    valid_actions = [
        action
        for action in range(len(env.ACTIONS))
        if env._can_perform_action("player", action)
    ]

    return random.choice(valid_actions)

def aggressive_opponent(env):
    ATTACK = 0
    BLAST = 1
    CHARGE = 4
    MOVE = 5

    if env.distance > 0:
        if env._can_perform_action("player", MOVE):
            return MOVE

    if env.distance == 0:
        if env._can_perform_action("player", ATTACK):
            return ATTACK

    if env._can_perform_action("player", BLAST):
        return BLAST

    return CHARGE

def ranged_opponent(env):
    BLAST = 1
    CHARGE = 4
    MOVE = 5

    if env.distance == 0:
        if env._can_perform_action("player", MOVE):
            return MOVE

    if env._can_perform_action("player", BLAST):
        return BLAST

    return CHARGE

def balanced_opponent(env):
    ATTACK = 0
    BLAST = 1
    CHARGE = 4

    if env.distance == 0:
        if env._can_perform_action("player", ATTACK):
            return ATTACK

    if env._can_perform_action("player", BLAST):
        return BLAST

    if env.player_ki < 25:
        return CHARGE

    return smart_random_opponent(env)