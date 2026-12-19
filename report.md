# Reproduction of *Entropy-Guided LLM Decoding via Probabilistic Circuits*

Date: 19–20 December 2026  
Paper: Zhizhen Chen, Daniel Israel, Guy Van den Broeck, Zhe Zeng, *Entropy-Guided LLM Decoding via Probabilistic Circuits*.

## Scope and verdict

This report checks the paper claim by claim using an independent implementation on a single NVIDIA RTX PRO 6000 Blackwell GPU (97.9 GiB) on molab. The code is in the published reproduction repository; the numerical evidence and figure sources are in `data/` and `figures/` beside this report.

| Claim | Paper statement | Observed in this reproduction | Verdict |
| --- | --- | --- | --- |
| 1. Theory | The latent augmentation gives tractable <tex>$\mathrm{H}(Z)$</tex> and <tex>$\mathrm{H}(X\mid Z)$</tex>; Corollary 4.1 and Proposition 4.1 give valid upper and lower bounds on PC/HMM entropy at polynomial cost. | Exact enumeration on 24 small random HMMs matched every formula to <tex>$<1.8\times 10^{-15}$</tex>; bound violations were 0; a 16-state full-vocabulary CUDA check ran in 0.64 ms (upper) and 3.77 ms (lower) per 16-prefix, top-50 batch at horizon 8. | **Supported** (formulas and bound validity). |
| 2. Figure 2 correlation | HMM future 8-step entropy bounds are positively correlated with LLM Monte-Carlo future entropy across the top 50 next-token candidates. | Across 1,600 points each (32 Qwen GSM8K prefixes × 50 candidates): instruct checkpoint Pearson <tex>$r$</tex> −0.010/−0.007/−0.009 (upper/lower/empirical); exact base checkpoint <tex>$r$</tex> −0.181/−0.161/−0.172 with Spearman ≈ −0.10. | **Not reproduced** for either checkpoint. |
| 3. Table 1 decoding | Entropy-guided Upper/Lower/Empirical decoding improves GSM8K and CSQA accuracy, is the best method for Qwen2.5-7B and Mistral-7B-v0.3, and consistently beats Top-K. | Primary exact-checkpoint cells (Qwen/Mistral base, Llama3.1-8B; 200 questions each, single seed): an entropy-guided method was never best (greedy or P-Less was best in all six cells), 0 of 18 paired comparisons versus Top-K were significantly positive (2 significantly negative), and most absolute accuracies were far below the paper. Instruct-checkpoint sensitivity cells likewise showed no significant entropy gains. | **Not reproduced** as stated; details below. |
| 4. Baselines and hyperparameters | Table 2 gives the selected mix ratios and horizons; P-Less and Top-H are included in Table 1 comparisons; Llama3.1-8B is also evaluated. | Table 2 settings were used verbatim including Llama rows. P-Less and Top-H were implemented from their source papers/official code (Appendix D top-50 pool; Top-H α = 0.4). Llama3.1-8B was run with a gated-checkpoint Hugging Face token supplied via environment (never committed). | **All baselines and models run**; implementation interpretations documented below. |

## Reproduction protocol

**Models.** Primary runs use the exact checkpoints named in the paper: `Qwen/Qwen2.5-7B`, `mistralai/Mistral-7B-v0.3`, and `meta-llama/Llama-3.1-8B` (gated; run with an `HF_TOKEN` supplied through the project environment and injected only into the remote kernel — it is never printed or committed). Because the paper does not state whether instruction-tuned checkpoints or chat prompts were used, sensitivity runs with `Qwen/Qwen2.5-7B-Instruct` and `mistralai/Mistral-7B-Instruct-v0.3` are also reported. Every run uses the identical prompt/scoring pipeline (the tokenizer chat template when one is present), so the checkpoint is the single varied factor between primary and sensitivity cells; base-checkpoint format failures under that pipeline are reported as findings, not hidden.

**Datasets and prompting.** GSM8K test questions and CommonsenseQA (`tau/commonsense_qa`) validation questions were sampled with seed `20261219`; 200 questions per cell were evaluated. GSM8K prompts asked for step-by-step reasoning and a final answer after `####`; the scorer extracted the last normalized number after that marker (falling back to the last number in the response). CSQA prompts listed choices A–E and asked for a final `Answer: X`; the scorer extracted the final option letter. Responses ended at EOS/configured stop tokens or after at most 512 generated tokens. The paper does not state its sample size, prompt template, temperature, maximum length, or scoring code.

**HMM surrogate and entropy-guided decoding.** The paper says only that the HMM was distilled from LLM samples using the Ctrl-G pipeline. Here each experiment trained a 32-state HMM (vocabulary 152,064) for 24 Baum-Welch EM iterations on 256 training prompts, each generating up to 192 tokens with Top-P = 0.9; sequence padding was handled explicitly and verified against brute-force enumeration. Entropy-guided decoding scored the top 50 raw-logit candidate tokens with the HMM future bound after the candidate token, added `mix_ratio × bound` to the candidate logit, and sampled from the renormalized candidate set. The horizon <tex>$k$</tex> counts generated tokens after the candidate token. Sampling used temperature 1.0, batch size 8, maximum 512 new tokens, and Table 2's mix ratios and <tex>$k$</tex> values:

| Model / dataset | Upper (mix, k) | Lower (mix, k) | Empirical (mix, k) |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B GSM8K | (0.1, 4) | (−0.05, 4) | (−0.3, 4) |
| Qwen2.5-7B CSQA | (−0.2, 8) | (−0.2, 8) | (−0.05, 4) |
| Mistral-7B-v0.3 GSM8K | (−0.3, 8) | (−0.2, 8) | (−0.3, 8) |
| Mistral-7B-v0.3 CSQA | (0.1, 4) | (0.3, 4) | (0.2, 4) |
| Llama3.1-8B GSM8K | (−0.05, 4) | (−0.1, 8) | (−0.1, 8) |
| Llama3.1-8B CSQA | (0.1, 8) | (−0.1, 4) | (0.05, 8) |

The baselines used Top-K = 50, Top-P = 0.9, Min-P = 0.1, and unfiltered temperature-1 sampling (`None`). Greedy decoding was added as a diagnostic, not as a paper baseline. P-Less (Tan et al.) was implemented within the Appendix D top-50 pool: renormalize the top-50 probabilities, compute the threshold <tex>$L=\sum_i q_i^2$</tex>, keep tokens with <tex>$q_i \ge L$</tex>, and sample from the renormalized remainder. Top-H (Baghaei Potraghloo et al.) is a batched port of the authors’ official greedy entropy-budget procedure with α = 0.4 over the same top-50 pool (verified identical keep-counts to the official loop on 200 random distributions, with a guard against the official code’s end-of-pool indexing crash).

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

The paper's Figure 2 displays an LLM entropy range of roughly 18–25 nats and HMM bounds roughly 10–27.5 nats with a visible positive trend, whereas this implementation produced LLM future entropies centered at 2.91 nats and HMM bounds at 31.9–33.6 nats. The negative result therefore diagnoses a real implementation difference as well as a failure of the claim under this configuration: the HMM was fit by 24 standard EM iterations rather than the unspecified Ctrl-G distillation, and the instructed checkpoint produced much sharper future distributions than the paper's plotted range. Under this feasible setup, the bounds do not track LLM future entropy monotonically. Claim 2 was **not reproduced** for the instruct checkpoint. Evidence: `data/correlation_results.json`, `data/correlation_points.json`, and `figures/make_correlation_figure.py`.

### Exact base checkpoint (Qwen2.5-7B)

Repeating the identical protocol with the exact paper checkpoint `Qwen/Qwen2.5-7B` (base; corpus 72,276 tokens; 24 EM iterations) removes the sharpness confound: LLM Monte-Carlo future entropy now averages 15.69 nats (chain diagnostic 15.77), much closer to the paper's plotted range, yet the association is materially **negative**: Pearson <tex>$r$</tex> = −0.1808 (upper), −0.1614 (lower), −0.1717 (empirical); Spearman <tex>$\rho$</tex> = −0.1091, −0.0992, −0.1015; mean within-prefix Spearman ≈ −0.10; chain-entropy Pearson = −0.1925, −0.1711, −0.1824. HMM bound means are 35.53/33.78/34.66 nats (upper/lower/empirical).

![HMM future-entropy bounds versus LLM Monte-Carlo future entropy for the exact Qwen2.5-7B base checkpoint across 1,600 candidate points](figures/correlation_base_scatter.svg)

With the instruct checkpoint the correlation is near zero; with the exact base checkpoint it is negative. Under neither checkpoint interpretation do 24-EM HMM bounds track LLM future entropy positively, so Claim 2 remains **not reproduced** — with the caveat that the paper's Ctrl-G distillation is unspecified and could in principle produce a differently aligned surrogate. Evidence: `data/correlation_base_results.json`, `data/correlation_base_points.json`, and `figures/make_correlation_base_figure.py`.

## Claim 3: Table 1 decoding accuracy

Each cell below is a single run (seed 20261219) on 200 questions. Bracketed intervals in the accuracy tables are Wilson 95% intervals for a single proportion; the paired tables and figure use a paired bootstrap over questions (10,000 resamples, same seed), so they measure question-sampling uncertainty for the difference between two strategies run on identical questions. Neither interval accounts for generation-seed or training-seed variance, and the paper reports no intervals or sample sizes.

### Primary: exact paper checkpoints

#### Qwen2.5-7B (base)

| Strategy | GSM8K observed [95% CI] | GSM8K paper | CSQA observed [95% CI] | CSQA paper |
| --- | ---: | ---: | ---: | ---: |
| None | 33.0 [26.9, 39.8] | 88.9 | 63.5 [56.6, 69.9] | 82.2 |
| Greedy (diagnostic) | 70.5 [63.8, 76.4] | — | 82.0 [76.1, 86.7] | — |
| Top-K=50 | 43.5 [36.8, 50.4] | 88.5 | 69.5 [62.8, 75.5] | 81.6 |
| Top-P=0.9 | 45.5 [38.7, 52.4] | 89.3 | 66.0 [59.2, 72.2] | 81.7 |
| Min-P=0.1 | 50.5 [43.6, 57.4] | 89.2 | 74.5 [68.0, 80.0] | 80.7 |
| P-Less | 71.0 [64.4, 76.8] | 89.5 | 83.5 [77.7, 88.0] | 81.4 |
| Top-H (alpha=0.4) | 62.5 [55.6, 68.9] | 89.5 | 82.5 [76.6, 87.1] | 81.5 |
| Upper | 40.5 [33.9, 47.4] | 89.7 | 52.0 [45.1, 58.8] | 79.8 |
| Lower | 45.5 [38.7, 52.4] | 88.5 | 49.5 [42.6, 56.4] | 81.1 |
| Empirical | 35.0 [28.7, 41.8] | 89.3 | 66.5 [59.7, 72.7] | 82.3 |

#### Mistral-7B-v0.3 (base)

| Strategy | GSM8K observed [95% CI] | GSM8K paper | CSQA observed [95% CI] | CSQA paper |
| --- | ---: | ---: | ---: | ---: |
| None | 2.0 [0.8, 5.0] | 66.0 | 29.0 [23.2, 35.6] | 70.1 |
| Greedy (diagnostic) | 14.5 [10.3, 20.0] | — | 57.5 [50.6, 64.1] | — |
| Top-K=50 | 5.5 [3.1, 9.6] | 67.2 | 28.5 [22.7, 35.1] | 71.1 |
| Top-P=0.9 | 5.5 [3.1, 9.6] | 66.7 | 22.5 [17.3, 28.8] | 70.1 |
| Min-P=0.1 | 7.0 [4.2, 11.4] | 68.6 | 33.0 [26.9, 39.8] | 70.4 |
| P-Less | 12.0 [8.2, 17.2] | 70.6 | 53.0 [46.1, 59.8] | 70.4 |
| Top-H (alpha=0.4) | 13.5 [9.4, 18.9] | 69.7 | 43.5 [36.8, 50.4] | 70.4 |
| Upper | 4.0 [2.0, 7.7] | 70.6 | 26.0 [20.4, 32.5] | 70.1 |
| Lower | 4.5 [2.4, 8.3] | 70.0 | 23.5 [18.2, 29.8] | 70.6 |
| Empirical | 3.0 [1.4, 6.4] | 68.5 | 28.0 [22.2, 34.6] | 71.4 |

#### Llama3.1-8B

| Strategy | GSM8K observed [95% CI] | GSM8K paper | CSQA observed [95% CI] | CSQA paper |
| --- | ---: | ---: | ---: | ---: |
| None | 8.0 [5.0, 12.6] | 85.6 | 30.5 [24.5, 37.2] | 75.4 |
| Greedy (diagnostic) | 24.0 [18.6, 30.4] | — | 69.5 [62.8, 75.5] | — |
| Top-K=50 | 6.0 [3.5, 10.2] | 85.1 | 29.5 [23.6, 36.2] | 75.4 |
| Top-P=0.9 | 10.5 [7.0, 15.5] | 86.7 | 30.0 [24.1, 36.7] | 77.0 |
| Min-P=0.1 | 15.0 [10.7, 20.6] | 87.8 | 45.5 [38.7, 52.4] | 75.9 |
| P-Less | 25.0 [19.5, 31.4] | 87.6 | 68.5 [61.8, 74.5] | 77.6 |
| Top-H (alpha=0.4) | 16.0 [11.6, 21.7] | 87.7 | 52.0 [45.1, 58.8] | 77.3 |
| Upper | 5.5 [3.1, 9.6] | 85.4 | 32.5 [26.4, 39.3] | 76.3 |
| Lower | 7.5 [4.6, 12.0] | 85.4 | 27.0 [21.3, 33.5] | 74.6 |
| Empirical | 6.5 [3.8, 10.8] | 85.6 | 29.0 [23.2, 35.6] | 75.3 |

Negative means the row strategy scored below Top-K on the same questions. Greedy is a diagnostic added here and has no paper counterpart.

| Strategy | Qwen base GSM8K | Qwen base CSQA | Mistral base GSM8K | Mistral base CSQA | Llama GSM8K | Llama CSQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | -10.5 [-19.5, -1.5] | -6.0 [-14.5, +2.0] | -3.5 [-7.5, +0.0] | +0.5 [-7.5, +8.5] | +2.0 [-3.0, +7.0] | +1.0 [-7.0, +8.5] |
| Top-P=0.9 | +2.0 [-7.5, +11.5] | -3.5 [-11.0, +4.0] | +0.0 [-4.5, +4.5] | -6.0 [-14.0, +2.0] | +4.5 [-0.5, +9.5] | +0.5 [-8.5, +9.5] |
| Min-P=0.1 | +7.0 [-3.0, +16.5] | +5.0 [-2.0, +12.0] | +1.5 [-3.0, +6.0] | +4.5 [-4.0, +13.0] | +9.0 [+3.0, +14.5] | +16.0 [+8.0, +24.5] |
| P-Less | +27.5 [+19.0, +36.0] | +14.0 [+7.5, +21.0] | +6.5 [+1.0, +12.0] | +24.5 [+16.5, +33.0] | +19.0 [+12.5, +25.5] | +39.0 [+31.5, +46.5] |
| Top-H (alpha=0.4) | +19.0 [+10.5, +27.5] | +13.0 [+6.0, +20.0] | +8.0 [+3.0, +13.5] | +15.0 [+6.0, +24.0] | +10.0 [+4.0, +16.0] | +22.5 [+14.0, +31.0] |
| Upper | -3.0 [-11.5, +5.5] | -17.5 [-26.0, -9.0] | -1.5 [-5.0, +2.0] | -2.5 [-11.0, +6.0] | -0.5 [-4.5, +4.0] | +3.0 [-6.0, +12.0] |
| Lower | +2.0 [-7.5, +12.0] | -20.0 [-28.5, -11.5] | -1.0 [-5.5, +3.0] | -5.0 [-13.5, +4.0] | +1.5 [-3.0, +6.0] | -2.5 [-10.0, +5.0] |
| Empirical | -8.5 [-17.5, +0.5] | -3.0 [-10.5, +4.5] | -2.5 [-6.5, +1.0] | -0.5 [-9.0, +7.5] | +0.5 [-4.0, +5.0] | -0.5 [-8.5, +7.5] |

![Paired accuracy differences versus Top-K decoding in percentage points, with bootstrap 95% intervals, for the exact-checkpoint cells](figures/decoding_paired_differences.svg)

Paired accuracy differences versus observed Top-K decoding (dots) with paired-bootstrap 95% intervals over questions (10,000 resamples), single generation seed per cell, 200 questions per cell. A difference of zero (grey line) means the strategy matched Top-K on the same questions.

### What happened in each exact-checkpoint cell

- **Qwen base GSM8K:** greedy (70.5) and P-Less (71.0) were best; every sampled strategy was far below the paper (33.0–50.5 versus 88.5–89.7, entropy-guided included). Generations ramble without stopping (mean 286–377 tokens; 26–96 of 200 hit the 512-token cap per strategy). P-Less (+27.5 pp) and Top-H (+19.0 pp) significantly beat Top-K, entropy-guided methods do not (all intervals include zero).
- **Qwen base CSQA:** P-Less (83.5), Top-H (82.5), and greedy (82.0) were best and close to their paper values, but entropy-guided Upper (52.0) and Lower (49.5) collapsed — significantly below Top-K (−17.5 and −20.0 pp) with frequent 512-token truncation (27 and 30 of 200).
- **Mistral base GSM8K:** every strategy scored 2.0–14.5% versus paper 66.0–70.6%. The base checkpoint under the chat-template prompt often emits EOS almost immediately (62–82 of 200 empty extractions for sampled strategies) or rambles to the cap; greedy (14.5) was best. P-Less/Top-H significantly beat the near-floor Top-K, entropy-guided methods do not.
- **Mistral base CSQA:** greedy (57.5) and P-Less (53.0) were best; entropy-guided methods (23.5–28.0) were indistinguishable from Top-K amid long generations (mean 224–447 tokens; greedy hit the cap in 162 of 200). All strategies sit 18–48 pp below the paper.
- **Llama GSM8K:** P-Less (25.0) and greedy (24.0) were best; all strategies were 61–80 pp below the paper. The `####` format appears in only 44–88 of 200 generations per strategy, with frequent truncation and empty extractions. P-Less/Top-H/Min-P significantly beat Top-K; entropy-guided methods do not.
- **Llama CSQA:** greedy (69.5, mean 5.3 tokens) and P-Less (68.5) were best and closest to paper; loose sampled strategies (27.0–45.5) often never emit a parseable final letter (39–67 of 200 empty extractions). Entropy-guided methods are indistinguishable from Top-K.

The cross-cell pattern is consistent: in all six exact-checkpoint cells the best strategy is greedy or P-Less, never an entropy-guided method; none of the 18 entropy-guided paired comparisons against Top-K is significantly positive (two are significantly negative: Qwen base CSQA Upper/Lower); and in all 12 P-Less/Top-H comparisons the paired interval is significantly positive — tight, near-greedy truncation rescues base checkpoints from sampling failure modes, while HMM logit mixing does not. Absolute accuracies nonetheless miss the paper by wide margins in most cells, which localizes the discrepancy to the paper's unstated prompt/checkpoint-variant/sampling configuration rather than to the entropy signal: under this pipeline the named base checkpoints frequently do not follow the requested answer format or stopping behaviour at temperature 1.0.

### Sensitivity: instruct checkpoints

The instruct-sensitivity runs (original 8-strategy protocol, without P-Less/Top-H) show the same qualitative conclusion without the base-format collapse:

#### Qwen2.5-7B-Instruct (sensitivity)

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

#### Mistral-7B-Instruct-v0.3 (sensitivity)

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

| Strategy | Qwen instruct GSM8K | Qwen instruct CSQA | Mistral instruct GSM8K | Mistral instruct CSQA |
| --- | ---: | ---: | ---: | ---: |
| None | +0.5 [-3.5, +4.5] | -7.0 [-11.5, -2.5] | +1.5 [-6.0, +9.5] | +1.5 [-2.0, +5.5] |
| Top-P=0.9 | +3.0 [-1.5, +7.5] | -4.0 [-8.5, +0.0] | +0.5 [-7.0, +8.0] | +1.5 [-1.5, +5.0] |
| Min-P=0.1 | +0.5 [-3.0, +4.0] | -6.5 [-11.0, -2.5] | +0.5 [-7.5, +8.5] | +3.0 [-0.5, +6.5] |
| Upper | -0.5 [-4.5, +3.5] | -2.0 [-6.5, +2.5] | -2.5 [-10.0, +5.0] | +1.5 [-2.0, +5.5] |
| Lower | +2.0 [-2.0, +6.0] | +0.0 [-4.0, +4.0] | +3.0 [-5.0, +11.0] | +1.0 [-2.5, +4.5] |
| Empirical | +1.5 [-3.0, +6.0] | -5.0 [-9.5, -0.5] | -2.0 [-10.0, +6.5] | +1.0 [-2.5, +4.5] |

On Qwen instruct GSM8K the paper's absolute level reproduces closely (87.5–91.0 versus 88.5–89.7) but the ranking does not: paper-best Upper (89.7) is observed lowest among entropy-guided methods (87.5) and Top-P (91.0) is best. On Qwen instruct CSQA, Lower ties Top-K as best (83.5) while Empirical is significantly below Top-K (−5.0 pp). Mistral instruct GSM8K misses the paper by 16.5–25.1 pp for every strategy (Wilson intervals exclude paper values) with genuine arithmetic errors — zero empty extractions, `####` in only 95–113 of 200 generations per strategy versus 191–197 for Qwen instruct, and 4–13 truncations per strategy versus 0–2 — not a parser artefact. Mistral instruct CSQA is the closest sensitivity cell (1.9–5.6 pp below paper) but no entropy-guided comparison against Top-K is significant. Across the four sensitivity cells, none of the 12 entropy-guided paired comparisons is significantly positive.

### Runtimes and recovered outputs

Exact-checkpoint decoding totals on the shared molab GPU were 10,009 s (Qwen base GSM8K; corpus 72,276 tokens), 6,659 s (Qwen base CSQA; 60,099), 9,797 s (Mistral base GSM8K; 47,677), 10,413 s (Mistral base CSQA; 58,524), 8,035 s (Llama GSM8K; 43,188), and 4,553 s (Llama CSQA; 34,153), mostly under 3–4-way contention so indicative only; Top-H was the slowest strategy in several cells (up to 2,194 s) due to its per-row greedy loop. Instruct sensitivity totals were 4,374 s (Qwen GSM8K), 2,867 s (Qwen CSQA), 4,709 s (Mistral GSM8K), and 1,440 s (Mistral CSQA). The instruct cells were rerun end-to-end: the redo predictions are bitwise identical to the first recovery (0/1,600 mismatches per cell), confirming determinism under the fixed seed. Several local run records show `failed` because the local bridge lost DNS resolution for the molab host for multi-minute stretches (eventually hardened to 720 retries); in each such case the remote job ran to completion with exit code 0 and its outputs were fetched and verified, and all exact-checkpoint runs completed with clean `done` records on the hardened runner.

**Verdict on Claim 3: not reproduced as stated.** With the exact named checkpoints, entropy-guided decoding is never the best strategy in any of the six primary cells, never significantly beats Top-K (0 of 18 comparisons; 2 significantly negative), and absolute accuracies miss the paper by wide margins in most cells; the instruct sensitivity cells show the same absence of entropy-guided gains. The consistently significant winners under base checkpoints are the tight-truncation baselines (greedy/P-Less/Top-H), not HMM-entropy mixing. Evidence: `data/decoding_summary.json`, `data/decoding_summary.csv`, `data/decoding_correctness.json`, the per-cell `data/decoding_*_results.json` files, and `figures/make_decoding_figure.py`.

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

The paper's own table already shows non-uniform effects: for example, on Qwen CSQA Upper (79.8) and Lower (81.1) are below None (82.2) while Empirical (82.3) is 0.1 above it, and Llama3.1-8B is not the best model for any entropy-guided strategy. The paper's claim that the method consistently beats Top-K is therefore only partially visible even in its Table 1 (on Qwen CSQA, Empirical beats Top-K by 0.7 points while Upper and Lower are 1.8 and 0.5 points below it; on Mistral GSM8K all three beat Top-K). In this reproduction P-Less and Top-H were implemented from their source papers and official code, and the Llama3.1-8B column was run with the gated checkpoint via an environment-supplied token. The Table 2 hyperparameters were used exactly as printed, including the Llama rows (table in Reproduction protocol).

## Limitations

- **Single seed and sample size.** Decoding used one model-generation seed and 200 questions per cell. Wilson intervals in the tables and paired bootstrap intervals in the decoding figure quantify question-sampling uncertainty, not training-seed or model-sampling variance; the paper reports neither. (Instruct redos were bitwise identical to the first runs, confirming seed determinism of this pipeline.)
- **Prompt/checkpoint ambiguity is the dominant confound.** The paper does not state its prompt templates or whether checkpoints are base or instruction-tuned. Primary runs use the exact named base checkpoints under the same chat-template pipeline as the instruct sensitivity runs; under that pipeline base checkpoints often fail the requested format/stopping behaviour when sampling (immediate EOS, rambling to the 512-token cap, unparseable final answers), which explains most of the absolute gap to the paper. A few-shot or raw-completion prompt could change base-checkpoint absolutes materially; it cannot be ruled in or out from the paper text.
- **Unreported paper details.** HMM architecture, distillation procedure (Ctrl-G), prompt templates, decoding temperature, length limits, and evaluation sample construction are not fully specified in the paper. The 32-state Baum-Welch HMM and scoring templates here are documented substitutes.
- **P-Less/Top-H interpretation.** Both were implemented over the Appendix D top-50 pool after renormalization; the original papers define them over the full vocabulary. Top-H ports the official greedy loop semantics exactly (verified on 200 random distributions) with a guard against its end-of-pool indexing crash. Full-vocabulary variants could differ slightly, particularly at temperature 1.0 where top-50 mass is usually near one.
- **Correlation estimator.** Figure 2 used 8 Monte-Carlo trajectories per candidate and negative log joint probability as the LLM entropy estimator. Absolute LLM entropy is checkpoint-dependent (instruct mean 2.91 nats versus base 15.69 nats over the 8-token horizon); neither checkpoint yields the claimed positive association under the 24-EM surrogate.
- **Infrastructure.** Local bridge records for the instruct cells show `failed` from multi-minute DNS outages of the molab host (hardened to 720 retries thereafter); remote jobs completed with exit code 0 and outputs were fetched and verified. All exact-checkpoint runs completed with clean records.

## Reproducibility and files

- `data/theory_results.json` — exact checks and CUDA scalability results.
- `data/correlation_results.json` and `data/correlation_base_results.json` — correlation statistics and HMM summaries (instruct and exact base checkpoints).
- `data/correlation_points.json` and `data/correlation_base_points.json` — 1,600 candidate-level points per checkpoint used in the correlation figures.
- `data/decoding_summary.json` and `data/decoding_summary.csv` — decoding results for all ten cells (exact-checkpoint primary, instruct sensitivity), Wilson intervals, and paired bootstrap comparisons; per-cell `data/decoding_*_results.json` files and `data/<cell>_predictions.json` in the GitHub repository.
- `figures/correlation_scatter.pdf` / `.svg`, `figures/correlation_base_scatter.pdf` / `.svg`, and their generator scripts.
- `figures/decoding_paired_differences.pdf` / `.svg` and `figures/make_decoding_figure.py`.
- `scripts/prepare_report_data.py` and `scripts/make_report_tables.py` — artifact preparation and table generation.

All code is in the reproduction repository. The Python package `src/entropy_decoding` contains the probabilistic-circuit/HMM implementation, exact checks, batched EM, correlation runner, decoding strategies, dataset formatting, and generation; `run_experiment.py` dispatches the experiment configured in `experiment_config.py`.
