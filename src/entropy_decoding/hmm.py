import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


def _log_entropy(probabilities: torch.Tensor, epsilon: float = 1e-30) -> torch.Tensor:
    clamped = probabilities.clamp_min(epsilon)
    return -(probabilities * torch.log(clamped)).sum(dim=-1)


@dataclass
class HMMConfig:
    num_states: int
    vocab_size: int
    num_tokens_seen: int = 0
    em_iterations: int = 0
    final_log_likelihood: Optional[float] = None


class HMM:
    def __init__(
        self,
        initial: torch.Tensor,
        transition: torch.Tensor,
        emission: torch.Tensor,
        config: Optional[HMMConfig] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        if device is None:
            device = transition.device
        self.device = torch.device(device)
        self.dtype = dtype
        self.initial = initial.to(device=self.device, dtype=dtype)
        self.transition = transition.to(device=self.device, dtype=dtype)
        self.emission = emission.to(device=self.device, dtype=dtype)
        self.config = config
        self.prepare()

    def prepare(self):
        self.log_initial = torch.log(self.initial.clamp_min(1e-30))
        self.log_transition = torch.log(self.transition.clamp_min(1e-30))
        self.log_emission = torch.log(self.emission.clamp_min(1e-30))
        self.emission_t = self.emission.t().contiguous()
        self.h_transition = _log_entropy(
            torch.where(
                self.transition > 0,
                self.transition,
                torch.zeros_like(self.transition),
            )
        )
        self.h_emission = _log_entropy(
            torch.where(
                self.emission > 0,
                self.emission,
                torch.zeros_like(self.emission),
            )
        )
        mixture = self.transition @ self.emission
        mixture_clamped = mixture.clamp_min(1e-30)
        h_mixture = -(mixture * torch.log(mixture_clamped)).sum(dim=-1)
        self.h_local_transition = self.h_transition + self.transition @ self.h_emission - h_mixture

    def state_dict(self):
        return {
            "initial": self.initial.detach().cpu(),
            "transition": self.transition.detach().cpu(),
            "emission": self.emission.detach().cpu(),
            "config": self.config.__dict__ if self.config is not None else None,
        }

    @classmethod
    def from_state_dict(cls, payload):
        config_data = payload.get("config")
        config = HMMConfig(**config_data) if config_data else None
        return cls(
            payload["initial"],
            payload["transition"],
            payload["emission"],
            config=config,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, device="cuda", dtype=torch.float32):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config_data = payload.get("config")
        config = HMMConfig(**config_data) if config_data else None
        return cls(
            payload["initial"],
            payload["transition"],
            payload["emission"],
            config=config,
            device=torch.device(device),
            dtype=dtype,
        )

    def forward_belief(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
            if mask is not None and mask.dim() == 1:
                mask = mask.unsqueeze(0)
        batch_size = tokens.shape[0]
        belief = self.initial.unsqueeze(0).expand(batch_size, -1).clone()
        sequence_length = tokens.shape[1]
        for position in range(sequence_length):
            token_ids = tokens[:, position]
            emission = self.emission_t[token_ids]
            posterior = belief * emission
            posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            next_belief = posterior @ self.transition
            if mask is not None:
                valid = mask[:, position].to(dtype=torch.bool)
                belief = torch.where(valid.unsqueeze(-1), next_belief, belief)
            else:
                belief = next_belief
        return belief

    def update_belief(self, belief: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        emission = self.emission_t[tokens]
        posterior = belief * emission
        posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        return posterior @ self.transition

    def root_local_entropy(
        self,
        belief: torch.Tensor,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        flat = belief.reshape(-1, belief.shape[-1])
        outputs = []
        for start in range(0, flat.shape[0], chunk_size):
            chunk = flat[start : start + chunk_size]
            h_prior = _log_entropy(chunk)
            mixed = chunk @ self.emission
            mixed_clamped = mixed.clamp_min(1e-30)
            h_mixed = -(mixed * torch.log(mixed_clamped)).sum(dim=-1)
            outputs.append(h_prior + chunk @ self.h_emission - h_mixed)
        result = torch.cat(outputs, dim=0)
        return result.reshape(belief.shape[:-1])

    def future_bounds(
        self,
        belief: torch.Tensor,
        horizon: int,
        need_lower: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        original_shape = belief.shape[:-1]
        flat = belief.reshape(-1, belief.shape[-1])
        h_prior = _log_entropy(flat)
        state = flat
        hidden_entropy = torch.zeros(flat.shape[0], device=flat.device, dtype=flat.dtype)
        emission_entropy = torch.zeros(flat.shape[0], device=flat.device, dtype=flat.dtype)
        local_transition = torch.zeros(flat.shape[0], device=flat.device, dtype=flat.dtype)
        for step in range(horizon):
            emission_entropy = emission_entropy + state @ self.h_emission
            if step < horizon - 1:
                hidden_entropy = hidden_entropy + state @ self.h_transition
                local_transition = local_transition + state @ self.h_local_transition
                state = state @ self.transition
        upper = h_prior + hidden_entropy + emission_entropy
        lower = None
        if need_lower:
            root_local = self.root_local_entropy(flat)
            lower = upper - root_local - local_transition
        return upper.reshape(original_shape), (
            lower.reshape(original_shape) if lower is not None else None
        )

    def candidate_posterior_beliefs(
        self,
        belief: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> torch.Tensor:
        emission = self.emission_t[candidate_ids]
        if candidate_ids.dim() == 1:
            posterior = belief * emission
            posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            return posterior @ self.transition
        posterior = belief.unsqueeze(1) * emission
        posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        return posterior @ self.transition

    def candidate_future_bounds(
        self,
        belief: torch.Tensor,
        candidate_ids: torch.Tensor,
        horizon: int,
        need_lower: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        next_beliefs = self.candidate_posterior_beliefs(belief, candidate_ids)
        upper, lower = self.future_bounds(next_beliefs, horizon, need_lower=need_lower)
        return upper, lower


def exact_hmm_entropy(
    initial: np.ndarray,
    transition: np.ndarray,
    emission: np.ndarray,
    length: int,
) -> float:
    initial = np.asarray(initial, dtype=np.float64)
    transition = np.asarray(transition, dtype=np.float64)
    emission = np.asarray(emission, dtype=np.float64)
    states = transition.shape[0]
    vocabulary = emission.shape[1]
    total_entropy = 0.0
    for sequence in np.ndindex(*([vocabulary] * length)):
        alpha = initial * emission[:, sequence[0]]
        for position in range(1, length):
            alpha = (alpha @ transition) * emission[:, sequence[position]]
        probability = float(alpha.sum())
        if probability > 0:
            total_entropy -= probability * math.log(probability)
    return float(total_entropy)


def exact_hidden_entropy(initial: np.ndarray, transition: np.ndarray, length: int) -> float:
    initial = np.asarray(initial, dtype=np.float64)
    transition = np.asarray(transition, dtype=np.float64)
    states = transition.shape[0]
    total = 0.0
    for path in np.ndindex(*([states] * length)):
        probability = float(initial[path[0]])
        for position in range(1, length):
            probability *= float(transition[path[position - 1], path[position]])
        if probability > 0:
            total -= probability * math.log(probability)
    return float(total)


def exact_conditional_emission_entropy(
    initial: np.ndarray,
    transition: np.ndarray,
    emission: np.ndarray,
    length: int,
) -> float:
    initial = np.asarray(initial, dtype=np.float64)
    transition = np.asarray(transition, dtype=np.float64)
    emission = np.asarray(emission, dtype=np.float64)
    states = transition.shape[0]
    emission_entropy = -(emission * np.log(np.clip(emission, 1e-300, None))).sum(axis=1)
    total = 0.0
    for path in np.ndindex(*([states] * length)):
        probability = float(initial[path[0]])
        for position in range(1, length):
            probability *= float(transition[path[position - 1], path[position]])
        if probability > 0:
            total += probability * sum(float(emission_entropy[state]) for state in path)
    return float(total)
