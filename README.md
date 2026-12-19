# Reproduction: Entropy-Guided LLM Decoding via Probabilistic Circuits

Independent, claim-by-claim reproduction of *Entropy-Guided LLM Decoding via Probabilistic Circuits* (Chen, Israel, Van den Broeck, Zeng). Full analysis, protocol, tables, and limitations are in [report.md](report.md); headline verdicts:

| Claim | Verdict |
| --- | --- |
| Theorem 4.1/4.2, Corollary 4.1, Proposition 4.1 (exact PC/HMM entropy formulas and bounds) | Supported — max error < 1.8e-15 against exact enumeration on 24 random HMMs; 0 bound violations |
| Figure 2 positive correlation between HMM future-entropy bounds and LLM Monte-Carlo future entropy | Not reproduced — Pearson r ≈ -0.010 / -0.007 / -0.009 (upper/lower/empirical) over 1600 points |
| Table 1 decoding gains (entropy-guided best, consistently beats Top-K) | Not reproduced as stated — no entropy-guided method uniquely best or significantly above Top-K in any of the four cells; Mistral GSM8K absolute accuracies 16.5-25.1 pp below the paper |

## Layout

- `src/entropy_decoding/` — probabilistic circuits and HMMs, batched EM, exact theory checks, dataset formatting/scoring, generation and decoding strategies, correlation and decoding runners.
- `run_experiment.py` — dispatches the task (`theory`, `correlation`, or `decoding`) selected in `experiment_config.py`.
- `configs/` — the four decoding experiment configurations used for the Table 1 cells (copy one over `experiment_config.py` to rerun that cell). The root `experiment_config.py` defaults to the Mistral CSQA configuration.
- `remote_runner.py` — submits `run_experiment.py` to a molab host (`python remote_runner.py`). Host credentials are read from local config/environment and are **not** included in this repository.
- `data/` — evidence files: `theory_results.json`, `correlation_results.json` + `correlation_points.json`, per-cell decoding results, `decoding_summary.json`/`.csv` (Wilson intervals and paired-bootstrap comparisons), per-cell predictions, and `decoding_correctness.json`.
- `figures/` — publication figures (PDF/SVG) and the scripts that generate them (`make_correlation_figure.py`, `make_decoding_figure.py`, plus the shared `orx_figstyle.py` style module with comments/docstrings stripped to match this repository's comment-free policy).
- `scripts/` — `prepare_report_data.py` (builds `data/decoding_summary.*` from fetched remote outputs) and `make_report_tables.py` (writes `data/decoding_summary.csv` and prints the report tables).

## Notes and substitutions

- Models: `Qwen/Qwen2.5-7B-Instruct` and `mistralai/Mistral-7B-Instruct-v0.3` were used for the paper's `Qwen2.5-7B` / `Mistral-7B-v0.3` labels because the paper does not state instruction tuning and no code is available. `Llama3.1-8B` was not run (gated checkpoint).
- P-Less and Top-H are omitted because their definitions/code were unavailable; greedy decoding is included as a diagnostic only.
- Table 2 hyperparameters (mix ratios and horizons) were used verbatim. Each decoding cell used 200 questions, seed 20261219, temperature 1.0, batch size 8, at most 512 new tokens, a 32-state HMM trained for 24 EM iterations on 256 prompts × 192 tokens.
- All Python in this repository is comment- and docstring-free by design.

## Provenance

Correlation and decoding runs executed on a single NVIDIA RTX PRO 6000 Blackwell GPU (97.9 GiB) on molab. Three `orx` run records show a local bridge read-timeout failure; the corresponding remote jobs exited 0 and their outputs were fetched and verified locally — see the report's Claim 3 section.
