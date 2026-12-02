import torch

from ssj.env_v2 import CombatEnvV2
from ssj.models.actor_critic import ActorCritic
from ssj.ppo.buffer import RolloutBuffer
from ssj.ppo.rollout_v2 import collect_rollout
from ssj.ppo.advantages import compute_gae
from ssj.ppo.trainer import ppo_update
from ssj.evaluate import evaluate
from opponents import random_opponent, smart_random_opponent

def train():
    env = CombatEnvV2()
    state = env.reset()

    model = ActorCritic(state_dim=len(state), action_dim=len(env.ACTIONS))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    buffer = RolloutBuffer()

    print("Observation dimension:", len(state))

    num_updates = 200
    rollout_steps = 1024

    print("Before training evaluation: ", evaluate(model, num_episodes=100))

    for update in range(num_updates):
        buffer.clear()

        last_value = collect_rollout(
            env, model, buffer, num_steps=rollout_steps)

        advantages, returns = compute_gae(buffer, last_value)
        loss = ppo_update(model, optimizer, buffer, advantages, returns)

        print(f"Update {update + 1}/{num_updates} | Loss: {loss:.4f}")

        if (update + 1) % 50 == 0:
            torch.save(
                model.state_dict(),
                f"combat_ppo_{update + 1}.pt"
            )

    torch.save(model.state_dict(), "combat_ppo.pt")
    print("Model saved successfully!")
    
    print("Random opponent:")
    print(evaluate(model, num_episodes=100, opponent=random_opponent))

    print("Smart random opponent:")
    print(evaluate(model, num_episodes=100, opponent=smart_random_opponent))

if __name__ == "__main__":
    train()