import math
from typing import Dict, List, Sequence, Tuple

import torch

from .hmm import HMM, HMMConfig


def build_padded_batch(sequences: Sequence[Sequence[int]], pad_id: int, device: torch.device):
    lengths = [len(sequence) for sequence in sequences]
    max_length = max(lengths)
    batch_size = len(sequences)
    tokens = torch.full((batch_size, max_length), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, max_length), dtype=torch.bool, device=device)
    for index, sequence in enumerate(sequences):
        length = len(sequence)
        tokens[index, :length] = torch.tensor(sequence, dtype=torch.long, device=device)
        mask[index, :length] = True
    return tokens, mask


def forward_backward_batch(
    tokens: torch.Tensor,
    mask: torch.Tensor,
    initial: torch.Tensor,
    transition: torch.Tensor,
    emission: torch.Tensor,
):
    batch_size, max_length = tokens.shape
    states = initial.shape[0]
    alpha = torch.zeros((batch_size, max_length, states), device=tokens.device, dtype=torch.float32)
    beta = torch.zeros_like(alpha)
    scales = torch.ones((batch_size, max_length), device=tokens.device, dtype=torch.float32)
    emission_by_token = emission.t()
    first_token = tokens[:, 0]
    alpha_hat = initial.unsqueeze(0) * emission_by_token[first_token]
    scale = alpha_hat.sum(dim=-1)
    alpha[:, 0, :] = alpha_hat / scale.unsqueeze(-1).clamp_min(1e-30)
    scales[:, 0] = scale
    for position in range(1, max_length):
        previous = alpha[:, position - 1, :]
        predicted = previous @ transition
        current_emission = emission_by_token[tokens[:, position]]
        alpha_hat = predicted * current_emission
        scale = alpha_hat.sum(dim=-1)
        alpha[:, position, :] = alpha_hat / scale.unsqueeze(-1).clamp_min(1e-30)
        scales[:, position] = scale
        valid = mask[:, position]
        if not bool(valid.all()):
            alpha[:, position, :] = torch.where(
                valid.unsqueeze(-1),
                alpha[:, position, :],
                alpha[:, position - 1, :],
            )
            scales[:, position] = torch.where(valid, scale, torch.ones_like(scale))
    beta[:, max_length - 1, :] = 1.0
    for position in range(max_length - 2, -1, -1):
        next_token = tokens[:, position + 1]
        next_emission = emission_by_token[next_token] * beta[:, position + 1, :]
        transition_back = next_emission @ transition.t()
        next_scale = scales[:, position + 1].clamp_min(1e-30)
        beta_current = transition_back / next_scale.unsqueeze(-1)
        next_valid = mask[:, position + 1]
        beta_current = torch.where(
            next_valid.unsqueeze(-1),
            beta_current,
            torch.ones_like(beta_current),
        )
        valid = mask[:, position]
        beta[:, position, :] = torch.where(
            valid.unsqueeze(-1),
            beta_current,
            torch.ones_like(beta_current),
        )
    gamma = alpha * beta
    gamma_sum = gamma.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    gamma = gamma / gamma_sum
    transition_counts = torch.zeros_like(transition)
    valid_step = mask[:, 1:]
    for position in range(max_length - 1):
        step_mask = valid_step[:, position].float()
        if not bool((step_mask > 0).any()):
            continue
        token_next = tokens[:, position + 1]
        emission_next = emission_by_token[token_next]
        numerator = (
            alpha[:, position, :, None]
            * transition.unsqueeze(0)
            * emission_next[:, None, :]
            * beta[:, position + 1, :].unsqueeze(1)
        )
        denominator = scales[:, position + 1].clamp_min(1e-30).unsqueeze(-1).unsqueeze(-1)
        xi = numerator / denominator
        xi = xi * step_mask[:, None, None]
        transition_counts = transition_counts + xi.sum(dim=0)
    initial_counts = gamma[:, 0, :].sum(dim=0)
    valid_tokens = tokens[mask]
    valid_weights = gamma[mask]
    emission_counts = torch.zeros_like(emission)
    if valid_tokens.numel() > 0:
        emission_counts.scatter_add_(
            1,
            valid_tokens.unsqueeze(0).expand(states, -1),
            valid_weights.t().contiguous(),
        )
    sequence_log_likelihood = torch.log(scales.clamp_min(1e-30))
    sequence_log_likelihood = torch.where(mask, sequence_log_likelihood, torch.zeros_like(sequence_log_likelihood))
    log_likelihood = sequence_log_likelihood.sum(dim=1)
    return initial_counts, transition_counts, emission_counts, log_likelihood


def train_hmm(
    sequences: Sequence[Sequence[int]],
    vocab_size: int,
    num_states: int = 16,
    num_iterations: int = 12,
    batch_size: int = 16,
    pad_id: int = 0,
    seed: int = 20261219,
    emission_floor: float = 1e-4,
    transition_smoothing: float = 1e-3,
    device: str = "cuda",
) -> Tuple[HMM, List[Dict]]:
    torch_device = torch.device(device)
    generator = torch.Generator(device=torch_device)
    generator.manual_seed(seed)
    clean_sequences = [list(map(int, sequence)) for sequence in sequences if len(sequence) > 1]
    if not clean_sequences:
        raise ValueError("No sequences available for HMM training")
    transition = torch.full((num_states, num_states), 0.15 / max(num_states - 1, 1), device=torch_device)
    transition.fill_diagonal_(0.85)
    initial = torch.full((num_states,), 1.0 / num_states, device=torch_device)
    token_counts = torch.zeros(vocab_size, device=torch_device)
    for sequence in clean_sequences:
        token_array = torch.tensor(sequence, dtype=torch.long, device=torch_device)
        token_counts.index_add_(0, token_array, torch.ones_like(token_array, dtype=torch.float32))
    background = (token_counts + 1e-3) / (token_counts.sum() + 1e-3 * vocab_size)
    state_assignment = torch.randint(
        0, num_states, (vocab_size,), generator=generator, device=torch_device
    )
    specific = torch.zeros((num_states, vocab_size), device=torch_device)
    specific[state_assignment, torch.arange(vocab_size, device=torch_device)] = 1.0
    specific = specific / specific.sum(dim=1, keepdim=True).clamp_min(1.0)
    emission = 0.7 * background.unsqueeze(0) + 0.3 * specific
    emission = emission / emission.sum(dim=1, keepdim=True)
    history: List[Dict] = []
    total_tokens = sum(len(sequence) for sequence in clean_sequences)
    for iteration in range(num_iterations):
        initial_counts = torch.zeros_like(initial)
        transition_counts = torch.zeros_like(transition)
        emission_counts = torch.zeros_like(emission)
        total_log_likelihood = 0.0
        for start in range(0, len(clean_sequences), batch_size):
            batch_sequences = clean_sequences[start : start + batch_size]
            tokens, mask = build_padded_batch(batch_sequences, pad_id, torch_device)
            initial_part, transition_part, emission_part, log_likelihood = forward_backward_batch(
                tokens, mask, initial, transition, emission
            )
            initial_counts += initial_part
            transition_counts += transition_part
            emission_counts += emission_part
            total_log_likelihood += float(log_likelihood.sum().item())
        initial = (initial_counts + 1e-8)
        initial = initial / initial.sum()
        transition = transition_counts + transition_smoothing
        transition = transition / transition.sum(dim=1, keepdim=True)
        emission_counts = emission_counts + emission_floor * emission_counts.sum(dim=1, keepdim=True).clamp_min(1.0) / vocab_size
        emission = emission_counts / emission_counts.sum(dim=1, keepdim=True)
        emission = (1.0 - emission_floor) * emission + emission_floor / vocab_size
        emission = emission / emission.sum(dim=1, keepdim=True)
        history.append(
            {
                "iteration": iteration + 1,
                "total_log_likelihood": total_log_likelihood,
                "mean_log_likelihood_per_token": total_log_likelihood / max(total_tokens, 1),
            }
        )
    config = HMMConfig(
        num_states=num_states,
        vocab_size=vocab_size,
        num_tokens_seen=total_tokens,
        em_iterations=num_iterations,
        final_log_likelihood=history[-1]["total_log_likelihood"] if history else None,
    )
    model = HMM(initial, transition, emission, config=config, device=torch_device, dtype=torch.float32)
    return model, history
