import collections
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCAL_RUNS = Path(r"C:\Users\ACER\.local\share\openresearch\local-runs")
DATA = ROOT / "data"
SEED = 20261219
BOOTSTRAP_SAMPLES = 10000

EXPERIMENTS = [
    ("qwen_gsm8k", "57321c8b-fbc5-4cff-a0e4-9005564bc9ce", "gsm8k"),
    ("qwen_csqa", "5efa3a7d-8a75-4129-890c-01411b45d954", "csqa"),
    ("mistral_gsm8k", "7de41214-a777-4d01-8ceb-486d4129274e", "gsm8k"),
    ("mistral_csqa", "f37ad58c-0bd4-4f1c-9ec5-ee977dcb0543", "csqa"),
    ("qwen_gsm8k_base", "6288ee08-8f9a-4e29-93ab-8d87c053c83e", "gsm8k"),
    ("qwen_csqa_base", "fc202842-8806-4546-845c-02247e15987f", "csqa"),
    ("mistral_gsm8k_base", "2c61a84e-c951-4cfb-b893-e80b498886f3", "gsm8k"),
    ("mistral_csqa_base", "e8945888-630d-4efe-90bc-ac2322201d75", "csqa"),
    ("llama_gsm8k", "0bef56b6-1055-488a-80e5-15708c5fc3d3", "gsm8k"),
    ("llama_csqa", "c0197bcb-9dec-4ddd-90fd-97f93bd60313", "csqa"),
]


def wilson_interval(correct, total, z=1.959963984540054):
    p = correct / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * ((p * (1.0 - p) / total + z * z / (4.0 * total * total)) ** 0.5) / denominator
    return [100.0 * (center - half), 100.0 * (center + half)]


def paired_bootstrap(reference, strategy, indices, rng):
    reference_array = np.array([reference[index] for index in indices], dtype=float)
    strategy_array = np.array([strategy[index] for index in indices], dtype=float)
    differences = strategy_array - reference_array
    draws = rng.integers(0, len(indices), size=(BOOTSTRAP_SAMPLES, len(indices)))
    bootstrap_deltas = differences[draws].mean(axis=1) * 100.0
    low, high = np.quantile(bootstrap_deltas, [0.025, 0.975])
    return {
        "delta_points": float(differences.mean() * 100.0),
        "ci_low_points": float(low),
        "ci_high_points": float(high),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
    }


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    experiments = []
    correctness = {}
    for key, run_id, dataset in EXPERIMENTS:
        source = LOCAL_RUNS / run_id / "repo" / "outputs"
        results_path = source / "results.json"
        predictions_path = source / f"predictions_{dataset}.json"
        if not results_path.exists() or not predictions_path.exists():
            print(f"skipping {key}: outputs not yet available at {source}")
            continue
        results = json.loads(results_path.read_text(encoding="utf-8"))
        predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
        shutil.copy2(results_path, DATA / f"decoding_{key}_results.json")
        by_strategy = collections.defaultdict(dict)
        for row in predictions:
            by_strategy[row["strategy"]][row["index"]] = bool(row["correct"])
        indices = sorted(next(iter(by_strategy.values())).keys())
        correctness[key] = {
            strategy: [int(by_strategy[strategy][index]) for index in indices]
            for strategy in by_strategy
        }
        rng = np.random.default_rng(SEED)
        paired = {}
        if "top_k" in by_strategy:
            for strategy in by_strategy:
                if strategy == "top_k":
                    continue
                paired[strategy] = paired_bootstrap(
                    by_strategy["top_k"], by_strategy[strategy], indices, rng
                )
        for strategy, values in results["strategies"].items():
            values["wilson_95"] = wilson_interval(values["correct"], values["total"])
        experiments.append(
            {
                "key": key,
                "run_id": run_id,
                "indices": [int(index) for index in indices],
                "results": results,
                "paired_vs_top_k": paired,
            }
        )
        print(f"prepared {key} from {run_id}")
    (DATA / "decoding_summary.json").write_text(
        json.dumps(experiments, indent=2), encoding="utf-8"
    )
    (DATA / "decoding_correctness.json").write_text(
        json.dumps(correctness, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
