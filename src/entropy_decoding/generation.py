from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


def _probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.float(), dim=-1)


def sample_next_tokens(
    logits: torch.Tensor,
    strategy: str,
    top_k: int = 50,
    top_p: float = 0.9,
    min_p: float = 0.1,
):
    if strategy == "greedy":
        return torch.argmax(logits, dim=-1)
    if strategy == "none":
        probabilities = _probabilities(logits)
        return torch.multinomial(probabilities, num_samples=1).squeeze(-1)
    if strategy == "top_k":
        values, indices = torch.topk(logits.float(), k=top_k, dim=-1)
        probabilities = torch.softmax(values, dim=-1)
        sampled = torch.multinomial(probabilities, num_samples=1)
        return indices.gather(-1, sampled).squeeze(-1)
    if strategy == "top_p":
        probabilities = _probabilities(logits)
        sorted_probabilities, sorted_indices = torch.sort(probabilities, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        mask = (cumulative - sorted_probabilities) < top_p
        mask[:, 0] = True
        filtered = sorted_probabilities * mask
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        sampled = torch.multinomial(filtered, num_samples=1)
        return sorted_indices.gather(-1, sampled).squeeze(-1)
    if strategy == "min_p":
        probabilities = _probabilities(logits)
        maximum = probabilities.max(dim=-1, keepdim=True).values
        mask = probabilities >= (min_p * maximum)
        filtered = probabilities * mask
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        return torch.multinomial(filtered, num_samples=1).squeeze(-1)
    raise ValueError(f"Unsupported base sampling strategy {strategy}")


def _entropy_candidate_scores(
    logits: torch.Tensor,
    belief: torch.Tensor,
    hmm,
    strategy: str,
    horizon: int,
    mix_ratio: float,
    top_k: int,
) -> torch.Tensor:
    values, candidate_ids = torch.topk(logits.float(), k=top_k, dim=-1)
    batch_size = logits.shape[0]
    expanded_belief = belief.unsqueeze(1).expand(batch_size, top_k, -1).reshape(-1, belief.shape[-1])
    flat_candidates = candidate_ids.reshape(-1)
    need_lower = strategy in ("lower", "empirical")
    upper, lower = hmm.candidate_future_bounds(
        expanded_belief,
        flat_candidates,
        horizon,
        need_lower=need_lower,
    )
    if strategy == "upper":
        signal = upper
    elif strategy == "lower":
        signal = lower
    elif strategy == "empirical":
        signal = 0.5 * (upper + lower)
    else:
        raise ValueError(f"Unsupported entropy strategy {strategy}")
    signal = signal.reshape(batch_size, top_k)
    adjusted = values + mix_ratio * signal
    probabilities = torch.softmax(adjusted, dim=-1)
    sampled = torch.multinomial(probabilities, num_samples=1)
    return candidate_ids.gather(-1, sampled).squeeze(-1)


def generate_texts(
    model,
    tokenizer,
    prompts: Sequence[str],
    strategy: str,
    max_new_tokens: int = 384,
    batch_size: int = 8,
    seed: int = 20261219,
    top_k: int = 50,
    top_p: float = 0.9,
    min_p: float = 0.1,
    hmm=None,
    horizon: int = 4,
    mix_ratio: float = 0.0,
    progress_label: Optional[str] = None,
) -> List[Dict]:
    device = next(model.parameters()).device
    stop_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    generation_config = getattr(model, "generation_config", None)
    config_eos = getattr(generation_config, "eos_token_id", None)
    if isinstance(config_eos, (list, tuple)):
        stop_ids.update(int(token_id) for token_id in config_eos)
    elif config_eos is not None:
        stop_ids.add(int(config_eos))
    for token_id in getattr(tokenizer, "additional_special_tokens_ids", []) or []:
        stop_ids.add(int(token_id))
    entropy_strategies = {"upper", "lower", "empirical"}
    if strategy in entropy_strategies and hmm is None:
        raise ValueError("Entropy-guided generation requires an HMM")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    results: List[Optional[Dict]] = [None] * len(prompts)
    completed_total = 0
    for start in range(0, len(prompts), batch_size):
        batch_prompts = list(prompts[start : start + batch_size])
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )
        input_ids = encoded.input_ids.to(device)
        attention_mask = encoded.attention_mask.to(device)
        batch_size_now = input_ids.shape[0]
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids = position_ids.masked_fill(attention_mask == 0, 0)
        with torch.no_grad():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
            )
        cache = output.past_key_values
        logits = output.logits[:, -1, :].float()
        belief = None
        if strategy in entropy_strategies:
            prompt_belief = hmm.forward_belief(input_ids, attention_mask.bool())
            belief = prompt_belief
        generated_ids: List[List[int]] = [[] for _ in range(batch_size_now)]
        finished = torch.zeros(batch_size_now, dtype=torch.bool, device=device)
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        for step in range(max_new_tokens):
            active = ~finished
            if not bool(active.any()):
                break
            if strategy in entropy_strategies:
                next_tokens = _entropy_candidate_scores(
                    logits,
                    belief,
                    hmm,
                    strategy,
                    horizon,
                    mix_ratio,
                    top_k,
                )
            else:
                next_tokens = sample_next_tokens(
                    logits,
                    strategy,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                )
            next_tokens = torch.where(
                active,
                next_tokens,
                torch.full_like(next_tokens, pad_id),
            )
            if belief is not None:
                belief = hmm.update_belief(belief, next_tokens)
            cpu_tokens = next_tokens.detach().cpu().tolist()
            for batch_index, token_id in enumerate(cpu_tokens):
                if bool(active[batch_index].item()):
                    generated_ids[batch_index].append(int(token_id))
            token_stop = torch.zeros(batch_size_now, dtype=torch.bool, device=device)
            for stop_id in stop_ids:
                token_stop = token_stop | (next_tokens == stop_id)
            finished = finished | (active & token_stop)
            if step == max_new_tokens - 1:
                break
            positions = attention_mask.long().sum(dim=1, keepdim=True)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((batch_size_now, 1), dtype=attention_mask.dtype, device=device)],
                dim=1,
            )
            with torch.no_grad():
                output = model(
                    input_ids=next_tokens.unsqueeze(1),
                    attention_mask=attention_mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                )
            cache = output.past_key_values
            logits = output.logits[:, -1, :].float()
        for batch_index in range(batch_size_now):
            ids = generated_ids[batch_index]
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            results[start + batch_index] = {
                "text": text,
                "token_ids": ids,
                "num_tokens": len(ids),
            }
        completed_total += batch_size_now
        if progress_label is not None:
            print(
                f"[decode] {progress_label} samples={completed_total}/{len(prompts)} max_step={max_new_tokens}",
                flush=True,
            )
    return [item for item in results if item is not None]
