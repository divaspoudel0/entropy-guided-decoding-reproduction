import time
from typing import Dict, List, Sequence

import torch

from .datasets import format_prompt, load_task_rows, score_prediction
from .em import train_hmm
from .generation import generate_texts
from .models import load_model_and_tokenizer


TABLE_TWO = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "gsm8k": {
            "upper": {"mix_ratio": 0.1, "k": 4},
            "lower": {"mix_ratio": -0.05, "k": 4},
            "empirical": {"mix_ratio": -0.3, "k": 4},
        },
        "csqa": {
            "upper": {"mix_ratio": -0.2, "k": 8},
            "lower": {"mix_ratio": -0.2, "k": 8},
            "empirical": {"mix_ratio": -0.05, "k": 4},
        },
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "gsm8k": {
            "upper": {"mix_ratio": -0.3, "k": 8},
            "lower": {"mix_ratio": -0.2, "k": 8},
            "empirical": {"mix_ratio": -0.3, "k": 8},
        },
        "csqa": {
            "upper": {"mix_ratio": 0.1, "k": 4},
            "lower": {"mix_ratio": 0.3, "k": 4},
            "empirical": {"mix_ratio": 0.2, "k": 4},
        },
    },
}

TABLE_TWO["Qwen/Qwen2.5-7B"] = TABLE_TWO["Qwen/Qwen2.5-7B-Instruct"]
TABLE_TWO["mistralai/Mistral-7B-v0.3"] = TABLE_TWO["mistralai/Mistral-7B-Instruct-v0.3"]
TABLE_TWO["meta-llama/Llama-3.1-8B"] = {
    "gsm8k": {
        "upper": {"mix_ratio": -0.05, "k": 4},
        "lower": {"mix_ratio": -0.1, "k": 8},
        "empirical": {"mix_ratio": -0.1, "k": 8},
    },
    "csqa": {
        "upper": {"mix_ratio": 0.1, "k": 8},
        "lower": {"mix_ratio": -0.1, "k": 4},
        "empirical": {"mix_ratio": 0.05, "k": 8},
    },
}

PAPER_TABLE_ONE = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "gsm8k": {
            "none": 88.9,
            "top_k": 88.5,
            "top_p": 89.3,
            "min_p": 89.2,
            "p_less": 89.5,
            "top_h": 89.5,
            "upper": 89.7,
            "lower": 88.5,
            "empirical": 89.3,
        },
        "csqa": {
            "none": 82.2,
            "top_k": 81.6,
            "top_p": 81.7,
            "min_p": 80.7,
            "p_less": 81.4,
            "top_h": 81.5,
            "upper": 79.8,
            "lower": 81.1,
            "empirical": 82.3,
        },
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "gsm8k": {
            "none": 66.0,
            "top_k": 67.2,
            "top_p": 66.7,
            "min_p": 68.6,
            "p_less": 70.6,
            "top_h": 69.7,
            "upper": 70.6,
            "lower": 70.0,
            "empirical": 68.5,
        },
        "csqa": {
            "none": 70.1,
            "top_k": 71.1,
            "top_p": 70.1,
            "min_p": 70.4,
            "p_less": 70.4,
            "top_h": 70.4,
            "upper": 70.1,
            "lower": 70.6,
            "empirical": 71.4,
        },
    },
}

PAPER_TABLE_ONE["Qwen/Qwen2.5-7B"] = PAPER_TABLE_ONE["Qwen/Qwen2.5-7B-Instruct"]
PAPER_TABLE_ONE["mistralai/Mistral-7B-v0.3"] = PAPER_TABLE_ONE[
    "mistralai/Mistral-7B-Instruct-v0.3"
]
PAPER_TABLE_ONE["meta-llama/Llama-3.1-8B"] = {
    "gsm8k": {
        "none": 85.6,
        "top_k": 85.1,
        "top_p": 86.7,
        "min_p": 87.8,
        "p_less": 87.6,
        "top_h": 87.7,
        "upper": 85.4,
        "lower": 85.4,
        "empirical": 85.6,
    },
    "csqa": {
        "none": 75.4,
        "top_k": 75.4,
        "top_p": 77.0,
        "min_p": 75.9,
        "p_less": 77.6,
        "top_h": 77.3,
        "upper": 76.3,
        "lower": 74.6,
        "empirical": 75.3,
    },
}


def build_training_corpus(
    model,
    tokenizer,
    dataset_name: str,
    num_prompts: int,
    max_new_tokens: int,
    seed: int,
    batch_size: int,
):
    rows = load_task_rows(dataset_name, "train", limit=num_prompts, seed=seed)
    prompts = [format_prompt(tokenizer, dataset_name, row) for row in rows]
    generated = generate_texts(
        model,
        tokenizer,
        prompts,
        strategy="top_p",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        seed=seed + 7,
        top_p=0.9,
        progress_label=f"corpus-{dataset_name}",
    )
    sequences = []
    total_generated_tokens = 0
    for prompt, item in zip(prompts, generated):
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        full_sequence = (prompt_ids + item["token_ids"])[:768]
        if len(full_sequence) > 2:
            sequences.append(full_sequence)
            total_generated_tokens += item["num_tokens"]
    summary = {
        "num_prompts": len(prompts),
        "num_sequences": len(sequences),
        "total_tokens": int(sum(len(sequence) for sequence in sequences)),
        "generated_tokens": int(total_generated_tokens),
        "mean_sequence_length": float(
            sum(len(sequence) for sequence in sequences) / max(len(sequences), 1)
        ),
    }
    return sequences, summary


def run_decoding_experiment(
    model_id: str,
    dataset_name: str,
    sample_size: int,
    seed: int,
    max_new_tokens: int,
    batch_size: int,
    num_states: int,
    em_iterations: int,
    corpus_prompts: int,
    corpus_tokens: int,
    strategies: Sequence[str],
    table_model_id: str = None,
    model_substitution: str = None,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    start_time = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(model_id)
    split = "test" if dataset_name == "gsm8k" else "validation"
    rows = load_task_rows(dataset_name, split, limit=sample_size, seed=seed)
    prompts = [format_prompt(tokenizer, dataset_name, row) for row in rows]
    print(
        f"[eval] loaded model={model_id} dataset={dataset_name} samples={len(rows)}",
        flush=True,
    )
    corpus_start = time.perf_counter()
    sequences, corpus_summary = build_training_corpus(
        model,
        tokenizer,
        dataset_name,
        corpus_prompts,
        corpus_tokens,
        seed + 1000,
        batch_size,
    )
    corpus_seconds = time.perf_counter() - corpus_start
    print(f"[hmm] corpus built {corpus_summary} seconds={corpus_seconds:.1f}", flush=True)
    hmm_start = time.perf_counter()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    vocabulary_size = int(model.get_output_embeddings().weight.shape[0])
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
        f"[hmm] trained states={num_states} iterations={em_iterations} "
        f"final_loglik={em_history[-1]['total_log_likelihood']:.2f} seconds={hmm_seconds:.1f}",
        flush=True,
    )
    table_key = table_model_id or model_id
    table_config = TABLE_TWO.get(table_key, {}).get(dataset_name, {})
    strategy_results: Dict[str, Dict] = {}
    predictions: List[Dict] = []
    for strategy_index, strategy in enumerate(strategies):
        if strategy in ("upper", "lower", "empirical") and strategy not in table_config:
            continue
        config = table_config.get(strategy, {})
        mix_ratio = float(config.get("mix_ratio", 0.0))
        horizon = int(config.get("k", 4))
        strategy_start = time.perf_counter()
        print(
            f"[eval] start strategy={strategy} mix_ratio={mix_ratio} k={horizon}",
            flush=True,
        )
        generated = generate_texts(
            model,
            tokenizer,
            prompts,
            strategy=strategy,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            seed=seed + 100 + strategy_index,
            top_k=50,
            top_p=0.9,
            min_p=0.1,
            hmm=hmm,
            horizon=horizon,
            mix_ratio=mix_ratio,
            progress_label=f"{dataset_name}-{strategy}",
        )
        correct_count = 0
        token_counts = []
        for row, item in zip(rows, generated):
            correct, extracted = score_prediction(dataset_name, row, item["text"])
            correct_count += int(correct)
            token_counts.append(item["num_tokens"])
            predictions.append(
                {
                    "strategy": strategy,
                    "index": row["index"],
                    "correct": bool(correct),
                    "extracted": extracted,
                    "response": item["text"],
                    "num_tokens": item["num_tokens"],
                }
            )
        elapsed = time.perf_counter() - strategy_start
        accuracy = 100.0 * correct_count / max(len(rows), 1)
        strategy_results[strategy] = {
            "accuracy": accuracy,
            "correct": int(correct_count),
            "total": len(rows),
            "mix_ratio": mix_ratio if strategy in ("upper", "lower", "empirical") else None,
            "k": horizon if strategy in ("upper", "lower", "empirical") else None,
            "sum_tokens": int(sum(token_counts)),
            "mean_tokens": float(sum(token_counts) / max(len(token_counts), 1)),
            "seconds": elapsed,
            "paper_accuracy": PAPER_TABLE_ONE.get(table_key, {})
            .get(dataset_name, {})
            .get(strategy),
        }
        print(
            f"[eval] done strategy={strategy} accuracy={accuracy:.2f}% "
            f"correct={correct_count}/{len(rows)} mean_tokens={strategy_results[strategy]['mean_tokens']:.1f} "
            f"seconds={elapsed:.1f}",
            flush=True,
        )
    timings = {
        "total_seconds": time.perf_counter() - start_time,
        "corpus_seconds": corpus_seconds,
        "hmm_seconds": hmm_seconds,
        "strategy_seconds": {
            name: value["seconds"] for name, value in strategy_results.items()
        },
    }
    summary = {
        "task": "decoding",
        "model_id": model_id,
        "model_substitution": model_substitution,
        "dataset": dataset_name,
        "split": split,
        "sample_size": len(rows),
        "seed": seed,
        "decoding": {
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.9,
            "min_p": 0.1,
            "top_h_alpha": 0.4,
            "candidate_set": "top-50 raw logits for entropy-guided strategies",
            "horizon_convention": "k generated tokens after the candidate token",
        },
        "hmm": {
            "num_states": num_states,
            "em_iterations": em_iterations,
            "vocab_size": vocabulary_size,
            "pad_token_id": int(tokenizer.eos_token_id if pad_id is None else pad_id),
            "em_history": em_history,
        },
        "corpus": corpus_summary,
        "strategies": strategy_results,
        "timings": timings,
        "paper_reference_model": (
            "Llama3.1-8B"
            if "Llama" in model_id
            else ("Mistral-7B-v0.3" if "Mistral" in model_id else "Qwen2.5-7B")
        ),
    }
    return summary, predictions
