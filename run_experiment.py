import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import experiment_config as config

from entropy_decoding.correlation import run_correlation_experiment
from entropy_decoding.decoding import run_decoding_experiment
from entropy_decoding.serialization import to_builtin
from entropy_decoding.theory_checks import run_theory_experiment


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(payload), indent=2), encoding="utf-8")


def run_theory():
    results = run_theory_experiment()
    write_json(Path("outputs/results.json"), results)
    print(json.dumps(to_builtin(results), indent=2), flush=True)
    return results


def run_correlation():
    summary, points = run_correlation_experiment(
        model_id=config.MODEL_ID,
        dataset_name=config.DATASET,
        num_prefixes=config.NUM_PREFIXES,
        num_candidates=config.NUM_CANDIDATES,
        horizon=config.HORIZON,
        mc_samples=config.MC_SAMPLES,
        corpus_prompts=config.CORPUS_PROMPTS,
        corpus_tokens=config.CORPUS_TOKENS,
        num_states=config.NUM_STATES,
        em_iterations=config.EM_ITERATIONS,
        seed=config.SEED,
        model_substitution=getattr(config, "MODEL_SUBSTITUTION", None),
    )
    write_json(Path("outputs/results.json"), summary)
    write_json(Path("outputs/correlation_points.json"), points)
    compact = {
        "task": summary["task"],
        "model_id": summary["model_id"],
        "dataset": summary["dataset"],
        "design": summary["design"],
        "corpus": summary["corpus"],
        "correlations": summary["correlations"],
        "hmm_entropy_summary": summary["hmm_entropy_summary"],
        "timings": summary["timings"],
    }
    print(json.dumps(to_builtin(compact), indent=2), flush=True)
    return summary


def run_decoding():
    strategies = list(config.STRATEGIES)
    summary, predictions = run_decoding_experiment(
        model_id=config.MODEL_ID,
        dataset_name=config.DATASET,
        sample_size=config.SAMPLE_SIZE,
        seed=config.SEED,
        max_new_tokens=config.MAX_NEW_TOKENS,
        batch_size=config.BATCH_SIZE,
        num_states=config.NUM_STATES,
        em_iterations=config.EM_ITERATIONS,
        corpus_prompts=config.CORPUS_PROMPTS,
        corpus_tokens=config.CORPUS_TOKENS,
        strategies=strategies,
        table_model_id=getattr(config, "TABLE_MODEL_ID", None),
        model_substitution=getattr(config, "MODEL_SUBSTITUTION", None),
    )
    summary["dataset"] = summary["dataset"]
    write_json(Path("outputs/results.json"), summary)
    write_json(Path(f"outputs/predictions_{config.DATASET}.json"), predictions)
    print("[result] decoding accuracy table", flush=True)
    for strategy, values in summary["strategies"].items():
        print(
            f"[result] {strategy}: accuracy={values['accuracy']:.2f}% "
            f"correct={values['correct']}/{values['total']} "
            f"mean_tokens={values['mean_tokens']:.1f} "
            f"paper={values['paper_accuracy']}",
            flush=True,
        )
    print(json.dumps(to_builtin(summary), indent=2), flush=True)
    return summary


def main():
    start = time.perf_counter()
    task = config.TASK
    print(
        f"[start] task={task} model={getattr(config, 'MODEL_ID', None)} "
        f"dataset={getattr(config, 'DATASET', None)} seed={config.SEED}",
        flush=True,
    )
    if task == "theory":
        run_theory()
    elif task == "correlation":
        run_correlation()
    elif task == "decoding":
        run_decoding()
    else:
        raise ValueError(f"Unsupported task {task}")
    print(f"[done] task={task} elapsed_seconds={time.perf_counter() - start:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
