"""Native wrist/actuator policy with a shared learned clearance output per digit."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .observation import FEATURES_PER_DIGIT


class ActorCritic(nn.Module):
    def __init__(self, observation_size, action_size):
        super().__init__()
        def network(output):
            return nn.Sequential(nn.Linear(observation_size, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, output))
        self.actor, self.critic = network(action_size), network(1)
        self.log_std = nn.Parameter(torch.full((action_size,), -1.))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, np.sqrt(2))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor[-1].weight, .01)
        nn.init.orthogonal_(self.critic[-1].weight, 1.)

    def distribution(self, observation):
        mean = self.actor(observation.clamp(-20, 20))
        return Normal(mean, self.log_std.clamp(-5, 1).exp().expand_as(mean))

    def evaluate(self, observation, raw_action=None):
        dist = self.distribution(observation)
        raw = dist.sample() if raw_action is None else raw_action
        action = torch.tanh(raw)
        log_jacobian = 2 * (np.log(2.) - raw - nn.functional.softplus(-2 * raw))
        log_prob = (dist.log_prob(raw) - log_jacobian).sum(-1)
        value = self.critic(observation.clamp(-20, 20)).squeeze(-1)
        return action, raw, log_prob, value

    def deterministic(self, observation):
        return torch.tanh(self.actor(observation.clamp(-20, 20)))


class _ApproachActor(nn.Module):
    def __init__(self, native_actor, num_digits):
        super().__init__()
        self.num_digits = num_digits
        self.encoder = native_actor[:-1]
        self.native_commands = native_actor[-1]
        self.clearance = nn.Sequential(nn.Linear(self.native_commands.in_features + FEATURES_PER_DIGIT, 64),
                                       nn.Tanh(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.clearance[0].weight, np.sqrt(2))
        nn.init.orthogonal_(self.clearance[-1].weight, .01)
        nn.init.zeros_(self.clearance[0].bias)
        nn.init.zeros_(self.clearance[-1].bias)

    def forward(self, observation):
        context = self.encoder(observation)
        digit_features = observation[..., -self.num_digits * FEATURES_PER_DIGIT:]
        digits = digit_features.unflatten(-1, (self.num_digits, FEATURES_PER_DIGIT))
        repeated_context = context.unsqueeze(-2).expand(*digits.shape[:-1], context.shape[-1])
        clearance = self.clearance(torch.cat((repeated_context, digits), dim=-1)).squeeze(-1)
        return torch.cat((self.native_commands(context), clearance), dim=-1)


class ApproachPolicy(ActorCritic):
    """The final N Gaussian outputs use a shared clearance head and the native PPO loss."""
    def __init__(self, observation_size, action_size, num_digits):
        if not 2 <= num_digits <= 5 or observation_size <= num_digits * FEATURES_PER_DIGIT:
            raise ValueError('Expected native state followed by ten measured/target features per digit')
        if action_size <= 6 + num_digits:
            raise ValueError('Expected wrist, actuator and per-digit clearance actions')
        super().__init__(observation_size, action_size - num_digits)
        self.actor = _ApproachActor(self.actor, num_digits)
        self.log_std = nn.Parameter(torch.full((action_size,), -1.))
