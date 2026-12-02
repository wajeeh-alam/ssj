import torch
from torch.distributions import Categorical

def compute_policy_loss(
        model, 
        states,
        actions,
        old_log_probs, 
        advantages, 
        clip_epsilon=0.2):

    logits, values = model(states)
    dist = Categorical(logits=logits)

    new_log_probs = dist.log_prob(actions)
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped_loss = ratio * advantages
    clipped_objective = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
    policy_objective = -torch.min(unclipped_loss, clipped_objective).mean()

    return policy_objective


def compute_value_loss(model, states, returns):
    _, values = model(states)

    # Makes both tensors the same shape for MSE computation
    values = values.squeeze(-1)

    value_loss = torch.nn.functional.mse_loss(values, returns)
    return value_loss

def ppo_update(model, optimizer, buffer, advantages, returns,
               epochs=4, minibatch_size=64):

    device = next(model.parameters()).device

    # Buffers -> Tensors
    states = torch.stack(buffer.states).to(device)
    actions = torch.as_tensor(buffer.actions, dtype=torch.long, device=device)
    old_log_probs = torch.tensor(buffer.log_probs, dtype=torch.float32, device=device)

    advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
    returns = torch.tensor(returns, dtype=torch.float32, device=device)

    # Normalize advantages to train stably
    advantages = (advantages-advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)


    total_loss_sum = 0.0
    num_updates = 0

    for epoch in range(epochs):
        # Shuffle the indices for minibatch sampling
        indices = torch.randperm(len(states), device=device) 

        for start in range(0, len(states), minibatch_size):
            batch_indices = indices[start:start + minibatch_size]
            batch_states = states[batch_indices]
            batch_actions = actions[batch_indices]
            batch_old_log_probs = old_log_probs[batch_indices]
            batch_advantages = advantages[batch_indices]
            batch_returns = returns[batch_indices]

            # One model forward pass (more efficient than calculating 3x)
            logits, values = model(batch_states)
            values = values.squeeze(-1)

            dist = Categorical(logits=logits)

            # PPO actor loss
            new_log_probs = dist.log_prob(batch_actions)
            ratio = torch.exp(new_log_probs - batch_old_log_probs)

            unclipped = ratio * batch_advantages
            clipped = torch.clamp(ratio, 0.8, 1.2) * batch_advantages

            actor_loss = -torch.min(unclipped, clipped).mean()

            # Critic loss
            critic_loss = torch.nn.functional.mse_loss(values, batch_returns)

            # entropy bonus (encourages exploration)
            entropy = dist.entropy().mean()

            # Combined losses
            total_loss = (actor_loss + 0.5 * critic_loss - 0.01 * entropy)

            # update model
            optimizer.zero_grad()
            total_loss.backward()

            # prevent huge gradient changes
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)

            # actually update weights
            optimizer.step()

            # track loss on all minibatches
            total_loss_sum += total_loss.item()
            num_updates += 1

    return total_loss_sum / max(1, num_updates)