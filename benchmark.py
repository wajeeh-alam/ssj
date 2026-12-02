import torch

from ssj.models.actor_critic import ActorCritic
from ssj.evaluate import evaluate
from opponents import (
    random_opponent,
    smart_random_opponent,
    aggressive_opponent,
    ranged_opponent,
    balanced_opponent
)
model = ActorCritic(state_dim=16, action_dim=6)

model.load_state_dict(
    torch.load("combat_ppo.pt", map_location="cpu")
)

model.eval()

opponents = [
    random_opponent,
    smart_random_opponent,
    aggressive_opponent,
    ranged_opponent,
    balanced_opponent
]

for opponent in opponents:
    print(f"Evaluating against {opponent.__name__}:")

    results = evaluate(
        model,
        num_episodes=100,
        opponent=opponent
    )

    print(results)