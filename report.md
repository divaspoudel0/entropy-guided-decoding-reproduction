# Reproduction of *Entropy-Guided LLM Decoding via Probabilistic Circuits*

Date: 19 December 2026  
Paper: Zhizhen Chen, Daniel Israel, Guy Van den Broeck, Zhe Zeng, *Entropy-Guided LLM Decoding via Probabilistic Circuits*.

## Scope and verdict

This report checks the paper claim by claim using an independent implementation on a single NVIDIA RTX PRO 6000 Blackwell GPU (97.9 GiB) on molab. The code is in the published reproduction repository; the numerical evidence and figure sources are in `data/` and `figures/` beside this report.

| Claim | Paper statement | Observed in this reproduction | Verdict |
| --- | --- | --- | --- |
| 1. Theory | The latent augmentation gives tractable <tex>$\mathrm{H}(Z)$</tex> and <tex>$\mathrm{H}(X\mid Z)$</tex>; Corollary 4.1 and Proposition 4.1 give valid upper and lower bounds on PC/HMM entropy at polynomial cost. | Exact enumeration on 24 small random HMMs matched every formula to <tex>$<1.8\times 10^{-15}$</tex>; bound violations were 0; a 16-state full-vocabulary CUDA check ran in 0.64 ms (upper) and 3.77 ms (lower) per 16-prefix, top-50 batch at horizon 8. | **Supported** (formulas and bound validity). |
| 2. Figure 2 correlation | HMM future 8-step entropy bounds are positively correlated with LLM Monte-Carlo future entropy across the top 50 next-token candidates. | Across 1600 points (32 Qwen GSM8K prefixes × 50 candidates), Pearson <tex>$r$</tex> was <tex>$-0.010$</tex> (upper), <tex>$-0.0068$</tex> (lower), and <tex>$-0.0086$</tex> (empirical); Spearman <tex>$\rho$</tex> was <tex>$-0.018$</tex>, <tex>$-0.010$</tex>, and <tex>$-0.012$</tex>. | **Not reproduced** in this implementation. |
| 3. Table 1 decoding | Entropy-guided Upper/Lower/Empirical decoding improves GSM8K and CSQA accuracy, is the best method for Qwen2.5-7B and Mistral-7B-v0.3, and consistently beats Top-K. | Single-seed runs on 200 questions per cell: no entropy-guided method was uniquely best or significantly beat Top-K in any cell (all 12 paired 95% intervals include zero; Lower only tied Top-K for best on Qwen CSQA), and Mistral GSM8K absolute accuracies were 16.5–25.1 pp below the paper. | **Not reproduced** as stated; details below. |
| 4. Baselines and hyperparameters | Table 2 gives the selected mix ratios and horizons; P-Less and Top-H are included in Table 1 comparisons; Llama3.1-8B is also evaluated. | Table 2 settings were used verbatim. P-Less and Top-H could not be reproduced because their definitions and code were unavailable; Llama3.1-8B was skipped because the official checkpoint is gated. | **Partial reproduction**; substitutions documented below. |

## Reproduction protocol

**Models.** The paper labels the models `Qwen2.5-7B`, `Mistral-7B-v0.3`, and `Llama3.1-8B` without stating whether instruction-tuned checkpoints were used. This reproduction used `Qwen/Qwen2.5-7B-Instruct` and `mistralai/Mistral-7B-Instruct-v0.3` as the closest ungated instruction-following checkpoints. The base `Qwen2.5-7B` and `Mistral-7B-v0.3` checkpoints are in fact ungated on Hugging Face but were not used in these runs; this is a material deviation because checkpoint tuning and prompt format affect both absolute accuracy and entropy magnitude. `meta-llama/Llama-3.1-8B` is gated and was not evaluated.

**Datasets and prompting.** GSM8K test questions and CommonsenseQA (`tau/commonsense_qa`) validation questions were sampled with seed `20261219`; 200 questions per cell were evaluated. GSM8K prompts asked for step-by-step reasoning and a final answer after `####`; the scorer extracted the last normalized number after that marker (falling back to the last number in the response). CSQA prompts listed choices A–E and asked for a final `Answer: X`; the scorer extracted the final option letter. Responses ended at EOS/configured stop tokens or after at most 512 generated tokens. The paper does not state its sample size, prompt template, temperature, maximum length, or scoring code.

**HMM surrogate and entropy-guided decoding.** The paper says only that the HMM was distilled from LLM samples using the Ctrl-G pipeline. Here each experiment trained a 32-state HMM (vocabulary 152,064) for 24 Baum-Welch EM iterations on 256 training prompts, each generating up to 192 tokens with Top-P = 0.9; sequence padding was handled explicitly and verified against brute-force enumeration. Entropy-guided decoding scored the top 50 raw-logit candidate tokens with the HMM future bound after the candidate token, added `mix_ratio × bound` to the candidate logit, and sampled from the renormalized candidate set. The horizon <tex>$k$</tex> counts generated tokens after the candidate token. Sampling used temperature 1.0, batch size 8, maximum 512 new tokens, and Table 2's mix ratios and <tex>$k$</tex> values:

| Model / dataset | Upper (mix, k) | Lower (mix, k) | Empirical (mix, k) |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B GSM8K | (0.1, 4) | (−0.05, 4) | (−0.3, 4) |
| Qwen2.5-7B CSQA | (−0.2, 8) | (−0.2, 8) | (−0.05, 4) |
| Mistral-7B-v0.3 GSM8K | (−0.3, 8) | (−0.2, 8) | (−0.3, 8) |
| Mistral-7B-v0.3 CSQA | (0.1, 4) | (0.3, 4) | (0.2, 4) |

The baselines used Top-K = 50, Top-P = 0.9, Min-P = 0.1, and unfiltered temperature-1 sampling (`None`). Greedy decoding was added as a diagnostic, not as a paper baseline. P-Less and Top-H were not implemented because the paper does not define P-Less or give code and Top-H's definition was not available; their paper numbers are shown for reference only.

## Claim 1: exact entropy formulas, bounds, and scaling

The implementation builds the latent-augmented probabilistic circuit for an HMM, evaluates the latent entropy (Theorem 4.1), conditional emission entropy (Theorem 4.2), and local-selection entropy (Definition 4.1), and forms the upper bound of Corollary 4.1 and lower bound of Proposition 4.1. We checked these against exact enumeration on 24 random HMM circuits covering eight `(states, vocabulary, sequence length)` configurations (states and vocabulary 2–3, lengths 2–3, three random seeds each).

| Check | Maximum error or violation |
| --- | ---: |
| Latent entropy <tex>$\mathrm{H}(Z)$</tex> | 8.88 × 10<sup>−16</sup> |
| Conditional entropy <tex>$\mathrm{H}(X\mid Z)$</tex> | 8.88 × 10<sup>−16</sup> |
| Local-selection entropy <tex>$\widetilde{\mathrm{H}}(Z\mid X)$</tex> | 1.33 × 10<sup>−15</sup> |
| PC upper bound vs. HMM upper bound | 1.78 × 10<sup>−15</sup> |
| PC lower bound vs. HMM lower bound | 1.78 × 10<sup>−15</sup> |
| Lower-bound violation | 0.0 |
| Upper-bound violation | 0.0 |
| One-step lower bound vs. exact one-step entropy | 0.0 |

The bound gap ranged from 0.661 to 2.680 nats across the 24 cases; one-step gaps ranged from 0.214 to 0.715 nats. The scalability check used a 16-state HMM with vocabulary 152,064, horizon 8, batch 16, and 50 candidates per prefix on CUDA; median timings were **0.640 ms** for the upper-bound batch and **3.772 ms** for the full lower-bound batch, with bounds ordered correctly. The paper gives the polynomial complexities and no numerical timing target. These checks support Claim 1. Evidence: `data/theory_results.json`.

## Claim 2: Figure 2 correlation between HMM bounds and LLM future entropy

We reproduced the Figure 2 protocol on Qwen2.5-7B-Instruct GSM8K: 32 test prefixes, the top 50 next-token candidates at each prefix, and an 8-token future horizon after each candidate, giving 1,600 points. For each candidate, the LLM signal was the mean over 8 Monte-Carlo trajectories of the negative log joint probability of the next 8 sampled tokens; we also logged the sum of the eight per-step Shannon entropies as a diagnostic (`llm_chain_entropy`). The HMM was trained as described above on 256 prompts (74,996 tokens; 24 EM iterations), taking 366 s for corpus generation and 154 s for HMM fitting.

| Bound | Pearson <tex>$r$</tex> | Spearman <tex>$\rho$</tex> | Within-prefix centered <tex>$r$</tex> | Mean within-prefix <tex>$\rho$</tex> | Mean (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upper | −0.0102 | −0.0175 | −0.0215 | −0.0262 | 33.60 |
| Lower | −0.0068 | −0.0101 | −0.0178 | −0.0182 | 31.93 |
| Empirical (midpoint) | −0.0086 | −0.0121 | −0.0198 | −0.0204 | 32.76 |
| LLM Monte-Carlo future entropy | — | — | — | — | 2.910 |
| LLM chain-entropy diagnostic | — | — | — | — | 2.909 |

Correlations using the chain-entropy diagnostic were likewise near zero: Pearson <tex>$r$</tex> = −0.0010 (upper), +0.0024 (lower), +0.0006 (empirical); Spearman <tex>$\rho$</tex> = −0.0106, −0.0033, −0.0055. Aggregating over candidate tokens appearing at least four times gave <tex>$r=-0.022$</tex> across 49 tokens. The HMM bounds mostly separate by candidate-token identity: for example, `Step`, `First`, and `To` had average upper bounds around 29.6 nats, whereas ` since`, `###`, ` Step`, `The`, and `Now` clustered around 40.8–41.1 nats and `**` reached 42.4 nats, with no corresponding ordering in LLM entropy.

![HMM future-entropy bounds versus LLM Monte-Carlo future entropy across 1,600 candidate points](figures/correlation_scatter.svg)

The paper's Figure 2 displays an LLM entropy range of roughly 18–25 nats and HMM bounds roughly 10–27.5 nats with a visible positive trend, whereas this implementation produced LLM future entropies centered at 2.91 nats and HMM bounds at 31.9–33.6 nats. The negative result therefore diagnoses a real implementation difference as well as a failure of the claim under this configuration: the HMM was fit by 24 standard EM iterations rather than the unspecified Ctrl-G distillation, and the instructed checkpoint produced much sharper future distributions than the paper's plotted range. Under this feasible setup, the bounds do not track LLM future entropy monotonically. Claim 2 was **not reproduced**. Evidence: `data/correlation_results.json`, `data/correlation_points.json`, and `figures/make_correlation_figure.py`.

## Claim 3: Table 1 decoding accuracy

Each cell below is a single run (seed 20261219) on 200 questions. Bracketed intervals in the accuracy tables are Wilson 95% intervals for a single proportion; the paired table and figure use a paired bootstrap over questions (10,000 resamples, same seed), so they measure question-sampling uncertainty for the difference between two strategies run on identical questions. Neither interval accounts for generation-seed or training-seed variance, and the paper reports no intervals or sample sizes.

### Qwen2.5-7B-Instruct

| Strategy | GSM8K observed [95% CI] | GSM8K paper | CSQA observed [95% CI] | CSQA paper |
| --- | ---: | ---: | ---: | ---: |
| None | 88.5 [83.3, 92.2] | 88.9 | 76.5 [70.2, 81.8] | 82.2 |
| Greedy (diagnostic) | 88.5 [83.3, 92.2] | — | 78.0 [71.8, 83.2] | — |
| Top-K=50 | 88.0 [82.8, 91.8] | 88.5 | 83.5 [77.7, 88.0] | 81.6 |
| Top-P=0.9 | 91.0 [86.2, 94.2] | 89.3 | 79.5 [73.4, 84.5] | 81.7 |
| Min-P=0.1 | 88.5 [83.3, 92.2] | 89.2 | 77.0 [70.7, 82.3] | 80.7 |
| Upper | 87.5 [82.2, 91.4] | 89.7 | 81.5 [75.5, 86.3] | 79.8 |
| Lower | 90.0 [85.1, 93.4] | 88.5 | 83.5 [77.7, 88.0] | 81.1 |
| Empirical | 89.5 [84.5, 93.0] | 89.3 | 78.5 [72.3, 83.6] | 82.3 |

### Mistral-7B-Instruct-v0.3

| Strategy | GSM8K observed [95% CI] | GSM8K paper | CSQA observed [95% CI] | CSQA paper |
| --- | ---: | ---: | ---: | ---: |
| None | 49.5 [42.6, 56.4] | 66.0 | 67.0 [60.2, 73.1] | 70.1 |
| Greedy (diagnostic) | 51.5 [44.6, 58.3] | — | 66.5 [59.7, 72.7] | — |
| Top-K=50 | 48.0 [41.2, 54.9] | 67.2 | 65.5 [58.7, 71.7] | 71.1 |
| Top-P=0.9 | 48.5 [41.7, 55.4] | 66.7 | 67.0 [60.2, 73.1] | 70.1 |
| Min-P=0.1 | 48.5 [41.7, 55.4] | 68.6 | 68.5 [61.8, 74.5] | 70.4 |
| Upper | 45.5 [38.7, 52.4] | 70.6 | 67.0 [60.2, 73.1] | 70.1 |
| Lower | 51.0 [44.1, 57.8] | 70.0 | 66.5 [59.7, 72.7] | 70.6 |
| Empirical | 46.0 [39.2, 52.9] | 68.5 | 66.5 [59.7, 72.7] | 71.4 |

Negative means the row strategy scored below Top-K on the same questions. Greedy is a diagnostic added here and has no paper counterpart.

| Strategy | Qwen GSM8K | Qwen CSQA | Mistral GSM8K | Mistral CSQA |
| --- | ---: | ---: | ---: | ---: |
| None | +0.5 [-3.5, +4.5] | -7.0 [-11.5, -2.5] | +1.5 [-6.0, +9.5] | +1.5 [-2.0, +5.5] |
| Top-P=0.9 | +3.0 [-1.5, +7.5] | -4.0 [-8.5, +0.0] | +0.5 [-7.0, +8.0] | +1.5 [-1.5, +5.0] |
| Min-P=0.1 | +0.5 [-3.0, +4.0] | -6.5 [-11.0, -2.5] | +0.5 [-7.5, +8.5] | +3.0 [-0.5, +6.5] |
| Upper | -0.5 [-4.5, +3.5] | -2.0 [-6.5, +2.5] | -2.5 [-10.0, +5.0] | +1.5 [-2.0, +5.5] |
| Lower | +2.0 [-2.0, +6.0] | +0.0 [-4.0, +4.0] | +3.0 [-5.0, +11.0] | +1.0 [-2.5, +4.5] |
| Empirical | +1.5 [-3.0, +6.0] | -5.0 [-9.5, -0.5] | -2.0 [-10.0, +6.5] | +1.0 [-2.5, +4.5] |

![Paired accuracy differences versus Top-K decoding in percentage points, with bootstrap 95% intervals](figures/decoding_paired_differences.svg)

Paired accuracy differences versus observed Top-K decoding (dots) with paired-bootstrap 95% intervals over questions (10,000 resamples), single generation seed per cell, 200 questions per cell. A difference of zero (grey line) means the strategy matched Top-K on the same questions.

### What happened in each cell

- **Qwen GSM8K** reproduced the paper's absolute level closely (observed 87.5–91.0 across strategies versus paper 88.5–89.7; for example `None` 88.5 versus 88.9). But the ranking did not reproduce: the paper's best method here is Upper (89.7), whereas observed Upper is the lowest entropy-guided method at 87.5 and the observed best is Top-P (91.0). Against observed Top-K, Upper is −0.5 pp [−4.5, +3.5], Lower +2.0 pp [−2.0, +6.0], and Empirical +1.5 pp [−3.0, +6.0]; all intervals include zero.
- **Qwen CSQA** did not reproduce the claimed ordering either. Lower ties Top-K as the observed best (both 83.5), Upper is 81.5, and Empirical is 78.5, which is significantly below Top-K in the paired comparison (−5.0 pp [−9.5, −0.5]). Unfiltered sampling (`None`, 76.5) is also 7.0 pp below Top-K [−11.5, −2.5] under this prompt, a larger filtering effect than the paper's table shows (82.2 versus 81.6).
- **Mistral GSM8K** missed the paper's absolute values by a wide margin for every strategy: observed 45.5–51.5 versus paper 66.0–70.6, i.e. 16.5–25.1 pp below the paper, and every Wilson interval excludes the corresponding paper value. Relative to observed Top-K, Upper is −2.5 pp [−10.0, +5.0], Lower +3.0 pp [−5.0, +11.0], and Empirical −2.0 pp [−10.0, +6.5]; all intervals include zero and are wide. The diagnosis below shows this is a genuine generation-quality gap under this prompt/checkpoint, not a scoring artefact.
- **Mistral CSQA** is the closest cell to the paper pattern in relative terms but still not significant: observed 65.5–68.5 versus paper 70.1–71.4 (1.9–5.6 pp below; Wilson intervals include the paper values). Observed Top-K (65.5) is numerically the lowest strategy and Min-P (68.5) the highest, while the entropy-guided methods sit in between (Upper +1.5 pp [−2.0, +5.5], Lower +1.0 pp [−2.5, +4.5], Empirical +1.0 pp [−2.5, +4.5] versus Top-K; all include zero).

### Diagnosing the Mistral GSM8K gap

Inspecting the 1,600 Mistral GSM8K generations rules out a parser explanation. Every strategy produced a non-empty extracted answer for all 200 questions (the scorer falls back to the last number in the response when no `####` marker is present), so the errors are content errors: wrong arithmetic (for example "20 + 16 + 32 = 78"), wrong reasoning steps, and responses that stop mid-sentence at the 512-token cap. Mistral followed the requested format less reliably than Qwen — the `####` marker appears in only 95–113 of 200 generations per strategy (47.5–56.5%), versus 191–197 of 200 (95.5–98.5%) for Qwen — and hit the 512-token cap in 4–13 generations per strategy (63 of 1,600 overall, 3.9%), versus 0–2 per strategy for Qwen (10 of 1,600, 0.6%). Median response lengths are similar (about 238–246 tokens for Mistral versus 228–246 for Qwen), and deterministic greedy decoding is also low (51.5), so the gap is not a sampling-temperature artefact alone. Because Qwen GSM8K under the identical prompt and scorer matches the paper's absolute level, the Mistral gap most likely reflects the unstated checkpoint variant (base versus instruct), prompt, or sampling settings behind the paper's numbers rather than a defect in this scorer; the available paper text cannot distinguish these. Either way, the Mistral GSM8K cell does not reproduce the paper's absolute accuracies, and its relative comparisons are too noisy (and too far from the paper's baseline) to support the claimed improvements.

### Runtimes and recovered outputs

Total wall times on the shared molab GPU were 4,374 s (Qwen GSM8K; corpus 74,996 tokens, HMM final log-likelihood −337,955.16), 2,867 s (Qwen CSQA; 73,633 tokens, −348,673.73), 4,709 s (Mistral GSM8K; 70,396 tokens, −329,603.18), and 1,440 s (Mistral CSQA; 28,533 tokens, −103,606.33). Several jobs ran concurrently, so these times are indicative only. Three of the original `orx` runs are recorded as failed because the local bridge hit read timeouts before a retry fix was applied; in each case the remote job itself ran to completion (exit code 0, `[done]` in its log), and the `results.json` and predictions used here were fetched from the remote run directories and verified locally.

**Verdict on Claim 3: not reproduced as stated.** No entropy-guided strategy was uniquely best in any of the four cells (Lower only tied Top-K for best, on Qwen CSQA), none of the 12 paired comparisons against observed Top-K was significantly positive (every 95% interval includes zero, and Empirical on Qwen CSQA is significantly negative), and the Mistral GSM8K absolute accuracies missed the paper by 16.5–25.1 pp. Evidence: `data/decoding_summary.json`, `data/decoding_summary.csv`, `data/decoding_correctness.json`, the per-cell `data/decoding_*_results.json` files, and `figures/make_decoding_figure.py`.

## Claim 4 and paper reference values

The paper's Table 1 reports single accuracy values without confidence intervals or sample sizes. For completeness, the paper's values are:

| Strategy | Llama3.1-8B GSM8K | Llama3.1-8B CSQA | Qwen2.5-7B GSM8K | Qwen2.5-7B CSQA | Mistral-7B-v0.3 GSM8K | Mistral-7B-v0.3 CSQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 85.6 | 75.4 | 88.9 | 82.2 | 66.0 | 70.1 |
| Top-K | 85.1 | 75.4 | 88.5 | 81.6 | 67.2 | 71.1 |
| Top-P | 86.7 | 77.0 | 89.3 | 81.7 | 66.7 | 70.1 |
| Min-P | 87.8 | 75.9 | 89.2 | 80.7 | 68.6 | 70.4 |
| P-Less | 87.6 | 77.6 | 89.5 | 81.4 | 70.6 | 70.4 |
| Top-H | 87.7 | 77.3 | 89.5 | 81.5 | 69.7 | 70.4 |
| Upper | 85.4 | 76.3 | 89.7 | 79.8 | 70.6 | 70.1 |
| Lower | 85.4 | 74.6 | 88.5 | 81.1 | 70.0 | 70.6 |
| Empirical | 85.6 | 75.3 | 89.3 | 82.3 | 68.5 | 71.4 |

The paper's own table already shows non-uniform effects: for example, on Qwen CSQA Upper (79.8) and Lower (81.1) are below None (82.2) while Empirical (82.3) is 0.1 above it, and Llama3.1-8B is not the best model for any entropy-guided strategy. The paper's claim that the method consistently beats Top-K is therefore only partially visible even in its Table 1 (on Qwen CSQA, Empirical beats Top-K by 0.7 points while Upper and Lower are 1.8 and 0.5 points below it; on Mistral GSM8K all three beat Top-K). P-Less and Top-H are listed with paper numbers only because their implementations were unavailable; the Llama3.1-8B column was not run because the official checkpoint is gated. The Table 2 hyperparameters were used exactly as printed (table in Reproduction protocol).

## Limitations

- **Single seed and sample size.** Decoding used one model-generation seed and 200 questions per cell. Wilson intervals in the tables and paired bootstrap intervals in the decoding figure quantify question-sampling uncertainty, not training-seed or model-sampling variance; the paper reports neither.
- **Checkpoint substitution.** The paper's model labels do not specify instruction tuning. The base Qwen2.5-7B and Mistral-7B-v0.3 checkpoints were not tested; the instructed checkpoints deviated substantially from the paper's absolute accuracy in some cells, especially Mistral GSM8K and Qwen CSQA `None`.
- **Unreported paper details.** HMM architecture, distillation procedure, prompt templates, decoding temperature, length limits, and evaluation sample construction are not fully specified in the paper. The 32-state Baum-Welch HMM and scoring templates here are documented substitutes.
- **Omitted baselines.** P-Less and Top-H could not be implemented faithfully from the paper text; Llama3.1-8B could not be downloaded because it is gated.
- **Correlation estimator.** Figure 2 used 8 Monte-Carlo trajectories per candidate and negative log joint probability as the LLM entropy estimator. The very low absolute LLM entropy (about 0.36 nats per generated token) is a property of this instructed checkpoint and prompt/estimator choice and differs sharply from the paper's plotted range.

## Reproducibility and files

- `data/theory_results.json` — exact checks and CUDA scalability results.
- `data/correlation_results.json` — correlation statistics and HMM summary.
- `data/correlation_points.json` — 1,600 candidate-level points used in the correlation figure.
- `data/decoding_summary.json` and `data/decoding_summary.csv` — decoding results, Wilson intervals, and paired bootstrap comparisons.
- `figures/correlation_scatter.pdf` / `.svg` and `figures/make_correlation_figure.py`.
- `figures/decoding_paired_differences.pdf` / `.svg` and `figures/make_decoding_figure.py`.
- `scripts/prepare_report_data.py` and `scripts/make_report_tables.py` — artifact preparation and table generation.

All code is in the reproduction repository. The Python package `src/entropy_decoding` contains the probabilistic-circuit/HMM implementation, exact checks, batched EM, correlation runner, decoding strategies, dataset formatting, and generation; `run_experiment.py` dispatches the experiment configured in `experiment_config.py`.
