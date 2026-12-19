import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SUMMARY = DATA / "decoding_summary.json"
ORDER = ["none", "greedy", "top_k", "top_p", "min_p", "p_less", "top_h", "upper", "lower", "empirical"]
INSTRUCT_ORDER = ["none", "greedy", "top_k", "top_p", "min_p", "upper", "lower", "empirical"]
LABELS = {
    "none": "None",
    "greedy": "Greedy (diagnostic)",
    "top_k": "Top-K=50",
    "top_p": "Top-P=0.9",
    "min_p": "Min-P=0.1",
    "p_less": "P-Less",
    "top_h": "Top-H (alpha=0.4)",
    "upper": "Upper",
    "lower": "Lower",
    "empirical": "Empirical",
}
PRIMARY_KEYS = ["qwen_gsm8k_base", "qwen_csqa_base", "mistral_gsm8k_base", "mistral_csqa_base", "llama_gsm8k", "llama_csqa"]
INSTRUCT_KEYS = ["qwen_gsm8k", "qwen_csqa", "mistral_gsm8k", "mistral_csqa"]
ALL_KEYS = PRIMARY_KEYS + INSTRUCT_KEYS


def fmt_accuracy(values):
    return f"{values['accuracy']:.1f} [{values['wilson_95'][0]:.1f}, {values['wilson_95'][1]:.1f}]"


def write_csv(experiments):
    fields = [
        "model_key",
        "dataset",
        "strategy",
        "accuracy",
        "wilson_low",
        "wilson_high",
        "paper_accuracy",
        "correct",
        "total",
        "mean_tokens",
        "seconds",
        "mix_ratio",
        "k",
        "delta_vs_top_k",
        "delta_ci_low",
        "delta_ci_high",
    ]
    with (DATA / "decoding_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in experiments:
            results = item["results"]
            for strategy in ORDER:
                if strategy not in results["strategies"]:
                    continue
                values = results["strategies"][strategy]
                paired = item["paired_vs_top_k"].get(strategy, {})
                writer.writerow(
                    {
                        "model_key": item["key"],
                        "dataset": results["dataset"],
                        "strategy": strategy,
                        "accuracy": values["accuracy"],
                        "wilson_low": values["wilson_95"][0],
                        "wilson_high": values["wilson_95"][1],
                        "paper_accuracy": values["paper_accuracy"],
                        "correct": values["correct"],
                        "total": values["total"],
                        "mean_tokens": values["mean_tokens"],
                        "seconds": values["seconds"],
                        "mix_ratio": values["mix_ratio"],
                        "k": values["k"],
                        "delta_vs_top_k": paired.get("delta_points"),
                        "delta_ci_low": paired.get("ci_low_points"),
                        "delta_ci_high": paired.get("ci_high_points"),
                    }
                )


def print_model_tables(by_key, groups, strategies):
    for title, first_key, second_key, first_dataset, second_dataset in groups:
        if first_key not in by_key or second_key not in by_key:
            continue
        first = by_key[first_key]["results"]["strategies"]
        second = by_key[second_key]["results"]["strategies"]
        print(f"### {title}")
        print()
        print(
            f"| Strategy | {first_dataset} observed [95% CI] | {first_dataset} paper | "
            f"{second_dataset} observed [95% CI] | {second_dataset} paper |"
        )
        print("| --- | ---: | ---: | ---: | ---: |")
        for strategy in strategies:
            if strategy not in first and strategy not in second:
                continue
            first_cell = fmt_accuracy(first[strategy]) if strategy in first else "not run"
            second_cell = fmt_accuracy(second[strategy]) if strategy in second else "not run"
            first_paper = first.get(strategy, {}).get("paper_accuracy")
            second_paper = second.get(strategy, {}).get("paper_accuracy")
            first_paper_cell = f"{first_paper:.1f}" if first_paper is not None else "—"
            second_paper_cell = f"{second_paper:.1f}" if second_paper is not None else "—"
            print(
                f"| {LABELS[strategy]} | {first_cell} | {first_paper_cell} | "
                f"{second_cell} | {second_paper_cell} |"
            )
        print()


def print_delta_table(experiments, keys, titles, strategies):
    selected = [item for item in experiments if item["key"] in keys]
    selected.sort(key=lambda item: keys.index(item["key"]))
    print("| Strategy | " + " | ".join(titles[key] for key in keys) + " |")
    print("| --- | " + " | ".join("---:" for _ in keys) + " |")
    by_key = {item["key"]: item for item in selected}
    for strategy in strategies:
        cells = []
        for key in keys:
            item = by_key.get(key)
            stats = item["paired_vs_top_k"].get(strategy) if item else None
            if stats is None:
                cells.append("—")
            else:
                cells.append(
                    f"{stats['delta_points']:+.1f} [{stats['ci_low_points']:+.1f}, {stats['ci_high_points']:+.1f}]"
                )
        print(f"| {LABELS[strategy]} | " + " | ".join(cells) + " |")
    print()


def main():
    experiments = json.loads(SUMMARY.read_text(encoding="utf-8"))
    experiments = [item for item in experiments if item["key"] in ALL_KEYS]
    by_key = {item["key"]: item for item in experiments}
    write_csv(experiments)
    primary_groups = [
        ("Qwen2.5-7B (base)", "qwen_gsm8k_base", "qwen_csqa_base", "GSM8K", "CSQA"),
        ("Mistral-7B-v0.3 (base)", "mistral_gsm8k_base", "mistral_csqa_base", "GSM8K", "CSQA"),
        ("Llama3.1-8B", "llama_gsm8k", "llama_csqa", "GSM8K", "CSQA"),
    ]
    print_model_tables(by_key, primary_groups, ORDER)
    primary_titles = {
        "qwen_gsm8k_base": "Qwen base GSM8K",
        "qwen_csqa_base": "Qwen base CSQA",
        "mistral_gsm8k_base": "Mistral base GSM8K",
        "mistral_csqa_base": "Mistral base CSQA",
        "llama_gsm8k": "Llama GSM8K",
        "llama_csqa": "Llama CSQA",
    }
    print_delta_table(experiments, PRIMARY_KEYS, primary_titles, ["none", "top_p", "min_p", "p_less", "top_h", "upper", "lower", "empirical"])
    instruct_groups = [
        ("Qwen2.5-7B-Instruct (sensitivity)", "qwen_gsm8k", "qwen_csqa", "GSM8K", "CSQA"),
        ("Mistral-7B-Instruct-v0.3 (sensitivity)", "mistral_gsm8k", "mistral_csqa", "GSM8K", "CSQA"),
    ]
    print_model_tables(by_key, instruct_groups, INSTRUCT_ORDER)
    instruct_titles = {
        "qwen_gsm8k": "Qwen instruct GSM8K",
        "qwen_csqa": "Qwen instruct CSQA",
        "mistral_gsm8k": "Mistral instruct GSM8K",
        "mistral_csqa": "Mistral instruct CSQA",
    }
    print_delta_table(experiments, INSTRUCT_KEYS, instruct_titles, ["none", "top_p", "min_p", "upper", "lower", "empirical"])


if __name__ == "__main__":
    main()
