import random
import torch
from opponents import random_opponent
from ssj.env_v2 import CombatEnvV2


def evaluate(model, num_episodes=100, opponent=random_opponent):
    action_counts = {
        action: 0 for action in CombatEnvV2.ACTIONS
    }
        
    env = CombatEnvV2()

    wins = 0
    losses = 0
    draws = 0
    invalid_actions = 0
    total_actions = 0

    for episode in range(num_episodes):
        env.reset()
        player_action = opponent(env)
        state = env.prepare_turn(player_action)
        done = False
        info = {"winner": None}
        
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)

            with torch.no_grad():
                logits, _ = model(state_tensor)
                ai_action = torch.argmax(logits).item()

                action_name = CombatEnvV2.ACTIONS[int(ai_action)]
                action_counts[action_name] += 1

            state, reward, done, info = env.step(player_action, ai_action)

            total_actions += 1

            if not info["ai_action_valid"]:
                invalid_actions += 1

            if not done:
                player_action = opponent(env)
                state = env.prepare_turn(player_action)

        if info["winner"] == "ai":
            wins += 1
        elif info["winner"] == "player":
            losses += 1
        else:
            draws += 1

    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "total_episodes": num_episodes,
        "win_rate": wins / num_episodes,
        "loss_rate": losses / num_episodes,
        "draw_rate": draws / num_episodes,
        "action_counts": action_counts,
        "invalid_actions": invalid_actions,
        "invalid_action_rate": invalid_actions / max(1, total_actions),
    }