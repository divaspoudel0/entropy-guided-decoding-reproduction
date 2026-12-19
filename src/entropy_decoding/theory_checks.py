import json
import math
import time

import numpy as np
import torch

from .hmm import (
    HMM,
    exact_conditional_emission_entropy,
    exact_hidden_entropy,
    exact_hmm_entropy,
)
from .probabilistic_circuits import build_hmm_circuit_with_length


def random_stochastic_matrix(generator, rows, columns, concentration=1.0):
    weights = generator.dirichlet(np.full(columns, concentration), size=rows)
    return weights.astype(np.float64)


def sample_random_hmm(generator, states, vocabulary):
    initial = generator.dirichlet(np.full(states, 1.5))
    transition = generator.dirichlet(np.full(states, 1.5), size=states)
    emission = generator.dirichlet(np.full(vocabulary, 1.2), size=states)
    return initial, transition, emission


def run_small_hmm_checks():
    generator = np.random.default_rng(20261219)
    configurations = [
        (2, 2, 2),
        (2, 2, 3),
        (2, 3, 2),
        (3, 2, 2),
        (3, 3, 2),
        (2, 3, 3),
        (3, 2, 3),
        (3, 3, 3),
    ]
    max_latent_error = 0.0
    max_conditional_error = 0.0
    max_local_error = 0.0
    max_upper_error = 0.0
    max_lower_error = 0.0
    max_lower_violation = 0.0
    max_upper_violation = 0.0
    min_gap = float("inf")
    max_gap = 0.0
    rows = []
    for states, vocabulary, length in configurations:
        for repeat in range(3):
            initial, transition, emission = sample_random_hmm(
                generator, states, vocabulary
            )
            exact_entropy = exact_hmm_entropy(initial, transition, emission, length)
            exact_latent = exact_hidden_entropy(initial, transition, length)
            exact_conditional = exact_conditional_emission_entropy(
                initial, transition, emission, length
            )
            circuit = build_hmm_circuit_with_length(
                initial, transition, emission, length
            )
            latent, conditional, local_total, lower_pc, upper_pc = (
                circuit.approximate_entropy_bounds()
            )
            model = HMM(
                torch.tensor(initial),
                torch.tensor(transition),
                torch.tensor(emission),
                device="cpu",
                dtype=torch.float64,
            )
            upper_hmm, lower_hmm = model.future_bounds(
                model.initial, length, need_lower=True
            )
            upper_hmm = float(upper_hmm)
            lower_hmm = float(lower_hmm)
            max_latent_error = max(max_latent_error, abs(latent - exact_latent))
            max_conditional_error = max(
                max_conditional_error, abs(conditional - exact_conditional)
            )
            max_local_error = max(
                max_local_error,
                abs(local_total - float((upper_hmm - lower_hmm))),
            )
            max_upper_error = max(max_upper_error, abs(upper_pc - upper_hmm))
            max_lower_error = max(max_lower_error, abs(lower_pc - lower_hmm))
            lower_violation = max(0.0, lower_pc - exact_entropy)
            upper_violation = max(0.0, exact_entropy - upper_pc)
            max_lower_violation = max(max_lower_violation, lower_violation)
            max_upper_violation = max(max_upper_violation, upper_violation)
            gap = upper_pc - lower_pc
            min_gap = min(min_gap, gap)
            max_gap = max(max_gap, gap)
            rows.append(
                {
                    "states": states,
                    "vocabulary": vocabulary,
                    "length": length,
                    "repeat": repeat,
                    "exact_entropy": exact_entropy,
                    "exact_latent_entropy": exact_latent,
                    "exact_conditional_entropy": exact_conditional,
                    "latent_entropy": latent,
                    "conditional_entropy": conditional,
                    "local_selection_entropy": local_total,
                    "lower_bound": lower_pc,
                    "upper_bound": upper_pc,
                    "hmm_lower_bound": lower_hmm,
                    "hmm_upper_bound": upper_hmm,
                    "gap": gap,
                }
            )
    one_step_lower_errors = []
    one_step_gaps = []
    for states, vocabulary, length in configurations:
        initial, transition, emission = sample_random_hmm(
            generator, states, vocabulary
        )
        model = HMM(
            torch.tensor(initial),
            torch.tensor(transition),
            torch.tensor(emission),
            device="cpu",
            dtype=torch.float64,
        )
        belief = torch.tensor(generator.dirichlet(np.ones(states)), dtype=torch.float64)
        upper, lower = model.future_bounds(belief.unsqueeze(0), 1, need_lower=True)
        mixture = belief.numpy() @ emission
        exact_one_step = float(-(mixture * np.log(np.clip(mixture, 1e-300, None))).sum())
        one_step_lower_errors.append(abs(float(lower[0]) - exact_one_step))
        one_step_gaps.append(float(upper[0]) - float(lower[0]))
    return {
        "num_cases": len(rows),
        "max_abs_latent_entropy_error": max_latent_error,
        "max_abs_conditional_entropy_error": max_conditional_error,
        "max_abs_local_entropy_error": max_local_error,
        "max_abs_upper_bound_error": max_upper_error,
        "max_abs_lower_bound_error": max_lower_error,
        "max_lower_bound_violation": max_lower_violation,
        "max_upper_bound_violation": max_upper_violation,
        "min_bound_gap": min_gap,
        "max_bound_gap": max_gap,
        "max_one_step_lower_error": max(float(value) for value in one_step_lower_errors),
        "min_one_step_gap": min(float(value) for value in one_step_gaps),
        "max_one_step_gap": max(float(value) for value in one_step_gaps),
        "all_bounds_valid": (
            max_lower_violation < 1e-8 and max_upper_violation < 1e-8
        ),
        "all_formula_matches": (
            max_latent_error < 1e-8
            and max_conditional_error < 1e-8
            and max_local_error < 1e-8
            and max_upper_error < 1e-8
            and max_lower_error < 1e-8
            and max(float(value) for value in one_step_lower_errors) < 1e-8
        ),
    }


def run_scalability_check(states=16, vocabulary=152064, horizon=8, batch=16, top_k=50, repeats=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device)
    generator.manual_seed(20261219)
    transition = torch.softmax(
        torch.randn(states, states, generator=generator, device=device), dim=-1
    )
    emission = torch.softmax(
        torch.randn(states, vocabulary, generator=generator, device=device), dim=-1
    )
    initial = torch.full((states,), 1.0 / states, device=device)
    model = HMM(initial, transition, emission, device=device, dtype=torch.float32)
    belief = torch.softmax(
        torch.randn(batch, states, generator=generator, device=device), dim=-1
    )
    candidates = torch.randint(
        0, vocabulary, (batch, top_k), generator=generator, device=device
    )
    timings_upper = []
    timings_lower = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        upper, _ = model.candidate_future_bounds(
            belief, candidates, horizon, need_lower=False
        )
        torch.cuda.synchronize()
        timings_upper.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        upper, lower = model.candidate_future_bounds(
            belief, candidates, horizon, need_lower=True
        )
        torch.cuda.synchronize()
        timings_lower.append((time.perf_counter() - start) * 1000.0)
    return {
        "device": str(device),
        "states": states,
        "vocabulary": vocabulary,
        "horizon": horizon,
        "batch": batch,
        "top_k": top_k,
        "median_upper_ms": float(np.median(timings_upper)),
        "median_lower_ms": float(np.median(timings_lower)),
        "bounds_order_valid": bool((lower <= upper + 1e-4).all().item()),
    }


def run_theory_experiment():
    small = run_small_hmm_checks()
    scalability = run_scalability_check()
    results = {
        "task": "theory_bounds",
        "paper_claim": "Exact latent augmentation recovers H(Z) and H(X|Z); H(Z|X) <= local selection entropy gives valid lower and upper bounds on PC/HMM entropy.",
        "small_hmm_checks": small,
        "scalability": scalability,
    }
    return results
