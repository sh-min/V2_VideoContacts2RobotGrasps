"""PPO update for batches collected with the Stage 4 squashed Gaussian policy."""
import torch


@torch.no_grad()
def advantages(rewards, values, dones, last_value, *, gamma, gae_lambda=.95):
    """Time-major tensors. dones marks a terminal transition for each environment."""
    if (rewards.ndim != 2 or not len(rewards) or rewards.shape != values.shape
            or dones.shape != rewards.shape or last_value.shape != rewards.shape[1:]
            or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1):
        raise ValueError("Invalid rollout dimensions or advantage discounts")
    result = torch.zeros_like(rewards)
    carry = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        alive = 1 - dones[t].to(values.dtype)
        delta = rewards[t] + gamma * next_value * alive - values[t]
        carry = delta + gamma * gae_lambda * alive * carry
        result[t] = carry
    return result, result + values


def update_policy(policy, optimizer, observations, raw_actions, old_log_probs, advantage, returns,
                  *, epochs=5, minibatch_size=256):
    """Use pre-tanh actions and log probabilities from the same on-policy rollout."""
    if (advantage.ndim != 2 or not advantage.numel() or advantage.shape != returns.shape
            or advantage.shape != old_log_probs.shape or observations.shape[:2] != advantage.shape
            or raw_actions.shape[:2] != advantage.shape or epochs < 1 or minibatch_size < 1):
        raise ValueError("Expected a time-by-environment PPO batch")
    obs = observations.detach().flatten(0, 1)
    raw = raw_actions.detach().flatten(0, 1)
    old, adv, target = (x.detach().flatten() for x in (old_log_probs, advantage, returns))
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(epochs):
        for ids in torch.randperm(len(adv), device=obs.device).split(minibatch_size):
            _, _, log_prob, value = policy.evaluate(obs[ids], raw[ids])
            delta = log_prob - old[ids]
            ratio = delta.exp()
            loss = torch.maximum(-adv[ids] * ratio, -adv[ids] * ratio.clamp(.8, 1.2)).mean()
            loss = loss + .5 * (value - target[ids]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
            approx_kl = float((ratio - 1 - delta).mean().detach())
        if approx_kl > .03:
            break
    return {"loss": float(loss.detach()), "approx_kl": approx_kl}
