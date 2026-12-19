import time
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import format_prompt, load_task_rows
from .decoding import build_training_corpus
from .em import train_hmm
from .models import load_model_and_tokenizer


def _correlation_statistics(x: np.ndarray, y: np.ndarray, prefix_ids: Sequence[int]):
    from scipy import stats

    pearson = float(stats.pearsonr(x, y).statistic)
    spearman = float(stats.spearmanr(x, y).statistic)
    slope, intercept = np.polyfit(x, y, 1)
    centered_x = x.copy()
    centered_y = y.copy()
    prefix_array = np.asarray(prefix_ids)
    for prefix in np.unique(prefix_array):
        mask = prefix_array == prefix
        centered_x[mask] -= centered_x[mask].mean()
        centered_y[mask] -= centered_y[mask].mean()
    centered_pearson = float(stats.pearsonr(centered_x, centered_y).statistic)
    per_prefix = []
    for prefix in np.unique(prefix_array):
        mask = prefix_array == prefix
        per_prefix.append(float(stats.spearmanr(x[mask], y[mask]).statistic))
    return {
        "pearson": pearson,
        "spearman": spearman,
        "centered_pearson": centered_pearson,
        "mean_within_prefix_spearman": float(np.mean(per_prefix)),
        "min_within_prefix_spearman": float(np.min(per_prefix)),
        "max_within_prefix_spearman": float(np.max(per_prefix)),
        "slope": float(slope),
        "intercept": float(intercept),
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }


def run_correlation_experiment(
    model_id: str,
    dataset_name: str,
    num_prefixes: int,
    num_candidates: int,
    horizon: int,
    mc_samples: int,
    corpus_prompts: int,
    corpus_tokens: int,
    num_states: int,
    em_iterations: int,
    seed: int,
    model_substitution: str = None,
):
    start_time = time.perf_counter()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, tokenizer = load_model_and_tokenizer(model_id)
    device = next(model.parameters()).device
    split = "test" if dataset_name == "gsm8k" else "validation"
    rows = load_task_rows(dataset_name, split, limit=num_prefixes, seed=seed)
    prompts = [format_prompt(tokenizer, dataset_name, row) for row in rows]
    corpus_start = time.perf_counter()
    sequences, corpus_summary = build_training_corpus(
        model,
        tokenizer,
        dataset_name,
        corpus_prompts,
        corpus_tokens,
        seed + 1000,
        8,
    )
    corpus_seconds = time.perf_counter() - corpus_start
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    vocabulary_size = int(model.get_output_embeddings().weight.shape[0])
    hmm_start = time.perf_counter()
    hmm, em_history = train_hmm(
        sequences,
        vocab_size=vocabulary_size,
        num_states=num_states,
        num_iterations=em_iterations,
        batch_size=16,
        pad_id=pad_id,
        seed=seed + 2000,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    hmm_seconds = time.perf_counter() - hmm_start
    print(
        f"[corr] trained HMM states={num_states} tokens={corpus_summary['total_tokens']} "
        f"seconds={hmm_seconds:.1f}",
        flush=True,
    )
    points: List[Dict] = []
    prefixes_detail: List[Dict] = []
    for prefix_index, prompt in enumerate(prompts):
        encoded = tokenizer(prompt, return_tensors="pt")
        prefix_ids = encoded.input_ids.to(device)
        prefix_length = int(prefix_ids.shape[1])
        with torch.no_grad():
            prefix_output = model(input_ids=prefix_ids, use_cache=True)
        prefix_logits = prefix_output.logits[:, -1, :].float()
        candidate_logits, candidate_ids = torch.topk(prefix_logits, k=num_candidates, dim=-1)
        candidate_logits = candidate_logits.squeeze(0)
        candidate_ids = candidate_ids.squeeze(0)
        cache = prefix_output.past_key_values
        cache.batch_repeat_interleave(num_candidates)
        candidate_position = torch.full(
            (num_candidates, 1),
            prefix_length,
            dtype=torch.long,
            device=device,
        )
        candidate_mask = torch.ones(
            (num_candidates, prefix_length + 1),
            dtype=torch.long,
            device=device,
        )
        with torch.no_grad():
            candidate_output = model(
                input_ids=candidate_ids.unsqueeze(1),
                attention_mask=candidate_mask,
                position_ids=candidate_position,
                past_key_values=cache,
                use_cache=True,
            )
        after_candidate_logits = candidate_output.logits[:, -1, :].float()
        cache = candidate_output.past_key_values
        cache.batch_repeat_interleave(mc_samples)
        repeated_logits = after_candidate_logits.repeat_interleave(mc_samples, dim=0)
        batch_multiplier = num_candidates * mc_samples
        attention_mask = torch.ones(
            (batch_multiplier, prefix_length + 1),
            dtype=torch.long,
            device=device,
        )
        log_probability_sum = torch.zeros(batch_multiplier, dtype=torch.float32, device=device)
        step_entropy_sum = torch.zeros(batch_multiplier, dtype=torch.float32, device=device)
        current_logits = repeated_logits
        with torch.no_grad():
            for step in range(horizon):
                log_probabilities = F.log_softmax(current_logits, dim=-1)
                probabilities = log_probabilities.exp()
                step_entropies = -(probabilities * log_probabilities).sum(dim=-1)
                step_entropy_sum += step_entropies
                sampled = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
                log_probability_sum += log_probabilities.gather(
                    1, sampled.unsqueeze(1)
                ).squeeze(1)
                if step == horizon - 1:
                    break
                positions = attention_mask.long().sum(dim=1, keepdim=True)
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (batch_multiplier, 1),
                            dtype=attention_mask.dtype,
                            device=device,
                        ),
                    ],
                    dim=1,
                )
                next_output = model(
                    input_ids=sampled.unsqueeze(1),
                    attention_mask=attention_mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = next_output.past_key_values
                current_logits = next_output.logits[:, -1, :].float()
        trajectory_entropy = -log_probability_sum.reshape(num_candidates, mc_samples)
        mc_entropy = trajectory_entropy.mean(dim=1)
        mc_std = trajectory_entropy.std(dim=1, unbiased=True) if mc_samples > 1 else torch.zeros_like(mc_entropy)
        trajectory_chain = step_entropy_sum.reshape(num_candidates, mc_samples)
        chain_entropy = trajectory_chain.mean(dim=1)
        chain_std = trajectory_chain.std(dim=1, unbiased=True) if mc_samples > 1 else torch.zeros_like(chain_entropy)
        prefix_belief = hmm.forward_belief(prefix_ids).expand(num_candidates, -1)
        upper, lower = hmm.candidate_future_bounds(
            prefix_belief,
            candidate_ids,
            horizon,
            need_lower=True,
        )
        upper = upper.float().cpu().numpy()
        lower = lower.float().cpu().numpy()
        empirical = 0.5 * (upper + lower)
        mc_values = mc_entropy.float().cpu().numpy()
        std_values = mc_std.float().cpu().numpy()
        chain_values = chain_entropy.float().cpu().numpy()
        chain_std_values = chain_std.float().cpu().numpy()
        token_ids_cpu = candidate_ids.cpu().tolist()
        token_texts = [tokenizer.decode([token_id]) for token_id in token_ids_cpu]
        logit_values = candidate_logits.float().cpu().numpy()
        for rank in range(num_candidates):
            points.append(
                {
                    "prefix_index": prefix_index,
                    "row_index": rows[prefix_index]["index"],
                    "candidate_rank": rank,
                    "candidate_token_id": int(token_ids_cpu[rank]),
                    "candidate_token": token_texts[rank],
                    "candidate_logit": float(logit_values[rank]),
                    "llm_mc_entropy": float(mc_values[rank]),
                    "llm_mc_std": float(std_values[rank]),
                    "llm_chain_entropy": float(chain_values[rank]),
                    "llm_chain_std": float(chain_std_values[rank]),
                    "hmm_upper": float(upper[rank]),
                    "hmm_lower": float(lower[rank]),
                    "hmm_empirical": float(empirical[rank]),
                }
            )
        prefixes_detail.append(
            {
                "prefix_index": prefix_index,
                "row_index": rows[prefix_index]["index"],
                "prefix_length": prefix_length,
                "llm_mc_entropy_mean": float(mc_values.mean()),
                "llm_chain_entropy_mean": float(chain_values.mean()),
                "hmm_upper_mean": float(upper.mean()),
                "hmm_lower_mean": float(lower.mean()),
                "hmm_gap_mean": float((upper - lower).mean()),
            }
        )
        print(
            f"[corr] prefix={prefix_index + 1}/{len(prompts)} len={prefix_length} "
            f"llm_mc_mean={mc_values.mean():.3f} llm_chain_mean={chain_values.mean():.3f} "
            f"upper_mean={upper.mean():.3f} lower_mean={lower.mean():.3f}",
            flush=True,
        )
    array_prefix = np.array([point["prefix_index"] for point in points])
    x = np.array([point["llm_mc_entropy"] for point in points], dtype=np.float64)
    x_chain = np.array([point["llm_chain_entropy"] for point in points], dtype=np.float64)
    upper_y = np.array([point["hmm_upper"] for point in points], dtype=np.float64)
    lower_y = np.array([point["hmm_lower"] for point in points], dtype=np.float64)
    empirical_y = np.array([point["hmm_empirical"] for point in points], dtype=np.float64)
    stats_upper = _correlation_statistics(x, upper_y, array_prefix)
    stats_lower = _correlation_statistics(x, lower_y, array_prefix)
    stats_empirical = _correlation_statistics(x, empirical_y, array_prefix)
    chain_stats_upper = _correlation_statistics(x_chain, upper_y, array_prefix)
    chain_stats_lower = _correlation_statistics(x_chain, lower_y, array_prefix)
    chain_stats_empirical = _correlation_statistics(x_chain, empirical_y, array_prefix)
    bounds_valid = bool(np.all(lower_y <= upper_y + 1e-5))
    summary = {
        "task": "correlation",
        "model_id": model_id,
        "model_substitution": model_substitution,
        "dataset": dataset_name,
        "split": split,
        "seed": seed,
        "design": {
            "num_prefixes": len(rows),
            "num_candidates": num_candidates,
            "horizon_after_candidate": horizon,
            "mc_samples_per_candidate": mc_samples,
            "total_points": len(points),
            "llm_entropy_estimator": "mean over Monte-Carlo trajectories of negative log joint probability of horizon tokens",
            "hmm_signal": "future entropy bounds after conditioning on candidate token",
        },
        "corpus": corpus_summary,
        "hmm": {
            "num_states": num_states,
            "em_iterations": em_iterations,
            "vocab_size": vocabulary_size,
            "em_history": em_history,
            "bounds_valid_lower_le_upper": bounds_valid,
        },
        "correlations": {
            "upper": stats_upper,
            "lower": stats_lower,
            "empirical": stats_empirical,
        },
        "correlations_chain_entropy": {
            "upper": chain_stats_upper,
            "lower": chain_stats_lower,
            "empirical": chain_stats_empirical,
        },
        "hmm_entropy_summary": {
            "upper_mean": float(upper_y.mean()),
            "lower_mean": float(lower_y.mean()),
            "empirical_mean": float(empirical_y.mean()),
            "mean_gap_upper_lower": float((upper_y - lower_y).mean()),
            "llm_mc_mean": float(x.mean()),
            "llm_chain_mean": float(x_chain.mean()),
        },
        "prefixes": prefixes_detail,
        "timings": {
            "corpus_seconds": corpus_seconds,
            "hmm_seconds": hmm_seconds,
            "total_seconds": time.perf_counter() - start_time,
        },
    }
    return summary, points
