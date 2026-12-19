# Reproduction: Entropy-Guided LLM Decoding via Probabilistic Circuits

Independent, claim-by-claim reproduction of *Entropy-Guided LLM Decoding via Probabilistic Circuits* (Chen, Israel, Van den Broeck, Zeng), now covering every model, baseline, and claim in the paper. Full analysis, protocol, tables, and limitations are in [report.md](report.md); headline verdicts:

| Claim | Verdict |
| --- | --- |
| Theorem 4.1/4.2, Corollary 4.1, Proposition 4.1 (exact PC/HMM entropy formulas and bounds) | Supported — max error < 1.8e-15 against exact enumeration on 24 random HMMs; 0 bound violations |
| Figure 2 positive correlation between HMM future-entropy bounds and LLM Monte-Carlo future entropy | Not reproduced for either checkpoint — instruct Pearson r ≈ -0.01; exact Qwen2.5-7B base r ≈ -0.17 (1600 points each) |
| Table 1 decoding gains (entropy-guided best, consistently beats Top-K) | Not reproduced as stated — with exact checkpoints an entropy-guided method is never best (greedy/P-Less best in all six cells), 0/18 paired comparisons significantly positive, and most absolutes far below the paper; instruct sensitivity cells likewise show no entropy gains. P-Less/Top-H significantly beat loose sampling for base checkpoints but remain well below paper absolutes in most cells |

## Layout

- `src/entropy_decoding/` — probabilistic circuits and HMMs, batched EM, exact theory checks, dataset formatting/scoring, generation and decoding strategies (including faithful P-Less and Top-H implementations), correlation and decoding runners.
- `run_experiment.py` — dispatches the task (`theory`, `correlation`, or `decoding`) selected in `experiment_config.py`.
- `configs/` — all ten decoding experiment configurations used for the Table 1 cells (copy one over `experiment_config.py` to rerun that cell). The root `experiment_config.py` defaults to the Llama CSQA configuration of the archived branch.
- `remote_runner.py` — submits `run_experiment.py` to a molab host (`python remote_runner.py`), with multi-hour retry tolerance for transient DNS/connection failures. Host and Hugging Face credentials are read from local config/environment (`HF_TOKEN` is injected into the remote kernel only when present) and are **not** included in this repository.
- `data/` — evidence files: theory results, correlation results/points for both checkpoints, per-cell decoding results, `decoding_summary.json`/`.csv` (Wilson intervals and paired-bootstrap comparisons), per-cell predictions, and `decoding_correctness.json`.
- `figures/` — publication figures (PDF/SVG) and their generating scripts (`make_correlation_figure.py`, `make_correlation_base_figure.py`, `make_decoding_figure.py`, plus the shared `orx_figstyle.py` style module with comments/docstrings stripped to match this repository's comment-free policy).
- `scripts/` — `prepare_report_data.py` (builds `data/decoding_summary.*` from fetched remote outputs) and `make_report_tables.py` (writes `data/decoding_summary.csv` and prints the report tables).

## Protocol notes

- Primary models are the exact paper checkpoints: `Qwen/Qwen2.5-7B`, `mistralai/Mistral-7B-v0.3`, `meta-llama/Llama-3.1-8B`. Instruct checkpoints (`Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`) are reported as sensitivity cells. Every run uses the identical prompt/scoring pipeline (chat template when the tokenizer provides one); base-checkpoint format/stopping failures under that pipeline are documented findings.
- Table 2 hyperparameters (mix ratios and horizons, including Llama rows) were used verbatim. Each decoding cell used 200 questions, seed 20261219, temperature 1.0, batch size 8, at most 512 new tokens, a 32-state HMM trained for 24 EM iterations on 256 prompts × 192 tokens, and strategies None/Greedy/Top-K/Top-P/Min-P/P-Less/Top-H/Upper/Lower/Empirical (instruct sensitivity cells predate P-Less/Top-H and use the original eight).
- P-Less: within the top-50 renormalized pool (per the paper's Appendix D), threshold `L = sum q_i^2`, keep `q_i >= L`. Top-H: batched port of the authors' official greedy entropy-budget procedure with alpha = 0.4 over the top-50 pool.
- All Python in this repository is comment- and docstring-free by design.

## Provenance

Runs executed on a single NVIDIA RTX PRO 6000 Blackwell GPU (97.9 GiB) on molab. Instruct-cell redos are bitwise identical to the original runs (deterministic under the fixed seed); exact-checkpoint runs completed with clean records on the hardened bridge runner. See the report for per-cell runtimes, recovery notes, and caveats.
