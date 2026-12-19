import re
from typing import Dict, List, Optional, Tuple

from datasets import load_dataset


def _sample_indices(total: int, limit: Optional[int], seed: int) -> List[int]:
    if limit is None or limit >= total:
        return list(range(total))
    generator = __import__("random").Random(seed)
    indices = list(range(total))
    generator.shuffle(indices)
    selected = sorted(indices[:limit])
    return selected


def load_gsm8k(split: str, limit: Optional[int] = None, seed: int = 20261219) -> List[Dict]:
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    indices = _sample_indices(len(dataset), limit, seed)
    rows = []
    for index in indices:
        item = dataset[index]
        answer_text = item["answer"]
        match = re.search(r"####\s*(.+)", answer_text)
        final_answer = match.group(1).strip() if match else answer_text.strip()
        rows.append(
            {
                "index": index,
                "question": item["question"],
                "answer_text": answer_text,
                "final_answer": final_answer,
            }
        )
    return rows


def load_csqa(split: str, limit: Optional[int] = None, seed: int = 20261219) -> List[Dict]:
    dataset = load_dataset("tau/commonsense_qa", split=split)
    indices = _sample_indices(len(dataset), limit, seed)
    rows = []
    for index in indices:
        item = dataset[index]
        choices = list(zip(item["choices"]["label"], item["choices"]["text"]))
        rows.append(
            {
                "index": index,
                "question": item["question"],
                "choices": choices,
                "answer_key": item["answerKey"],
            }
        )
    return rows


def load_task_rows(dataset_name: str, split: str, limit: Optional[int] = None, seed: int = 20261219) -> List[Dict]:
    if dataset_name == "gsm8k":
        return load_gsm8k(split, limit=limit, seed=seed)
    if dataset_name == "csqa":
        return load_csqa(split, limit=limit, seed=seed)
    raise ValueError(f"Unsupported dataset {dataset_name}")


def format_prompt(tokenizer, dataset_name: str, row: Dict) -> str:
    if dataset_name == "gsm8k":
        content = (
            "Solve the following math problem step by step. "
            "Put your final numerical answer after ####.\n\n"
            f"Question: {row['question']}\nAnswer:"
        )
    elif dataset_name == "csqa":
        choices_text = "\n".join(
            f"{label}. {text}" for label, text in row["choices"]
        )
        content = (
            "Answer the following multiple choice question. "
            "Think step by step and finish with a line of the form 'Answer: X' "
            "where X is one of the options A, B, C, D, or E.\n\n"
            f"Question: {row['question']}\nChoices:\n{choices_text}\n"
        )
    else:
        raise ValueError(f"Unsupported dataset {dataset_name}")
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return content


def format_train_prompt(tokenizer, dataset_name: str, row: Dict) -> str:
    if dataset_name == "gsm8k":
        content = (
            "Solve the following math problem step by step. "
            "Put your final numerical answer after ####.\n\n"
            f"Question: {row['question']}\nAnswer:"
        )
    elif dataset_name == "csqa":
        choices_text = "\n".join(
            f"{label}. {text}" for label, text in row["choices"]
        )
        content = (
            "Answer the following multiple choice question. "
            "Think step by step and finish with a line of the form 'Answer: X' "
            "where X is one of the options A, B, C, D, or E.\n\n"
            f"Question: {row['question']}\nChoices:\n{choices_text}\n"
        )
    else:
        raise ValueError(f"Unsupported dataset {dataset_name}")
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return content


def normalize_number(text: str) -> str:
    cleaned = text.strip().replace(",", "").replace("$", "").replace(" ", "")
    cleaned = cleaned.rstrip(".")
    if cleaned.startswith("+"):
        cleaned = cleaned[1:]
    try:
        value = float(cleaned)
        if value.is_integer():
            return str(int(value))
        return f"{value:.12g}"
    except ValueError:
        return cleaned.lower()


def extract_gsm8k_answer(response: str) -> str:
    markers = re.findall(r"####\s*([^\n]+)", response)
    if markers:
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", markers[-1])
        if numbers:
            return normalize_number(numbers[-1])
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", response)
    if numbers:
        return normalize_number(numbers[-1])
    return ""


def gsm8k_gold(row: Dict) -> str:
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", row["final_answer"])
    if numbers:
        return normalize_number(numbers[-1])
    return normalize_number(row["final_answer"])


def extract_csqa_answer(response: str) -> str:
    answer_matches = re.findall(
        r"(?i)answer\s*[:\-]?\s*\(?\s*([A-E])\b", response
    )
    if answer_matches:
        return answer_matches[-1].upper()
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    if lines:
        match = re.search(r"\(?\b([A-E])\b\)?", lines[-1])
        if match:
            return match.group(1).upper()
    match = re.search(r"\b([A-E])\b", response)
    if match:
        return match.group(1).upper()
    return ""


def score_prediction(dataset_name: str, row: Dict, response: str) -> Tuple[bool, str]:
    if dataset_name == "gsm8k":
        extracted = extract_gsm8k_answer(response)
        gold = gsm8k_gold(row)
        return extracted == gold and extracted != "", extracted
    if dataset_name == "csqa":
        extracted = extract_csqa_answer(response)
        return extracted == row["answer_key"].upper(), extracted
    raise ValueError(f"Unsupported dataset {dataset_name}")
