# Experiment Log & Protocol Accounting

Full protocol accounting, per-tier error tables, and auxiliary diagnostics backing the research note at [mwajda.com/notes/echo-dft-rl/](https://mwajda.com/notes/echo-dft-rl/).

## 1. Pre-Registered Protocol Checks

Two checks were fixed before training. Both failed or tripped by the letter and are reported verbatim alongside all pre-logged deviations.

| Pre-registered check | Required | Observed | Outcome |
|---|---|---|---|
| Step-50 greedy forward error (`k0_nMAE`, averaged over steps 40, 45, 50) | Model B <= `0.998` (10% below Model A and below iteration 0) | Model B `1.112`, Model A `1.108` | **Failed** |
| "Both arms flat" clause (mean reward over steps 41 to 49 minus steps 1 to 10) | At least `+0.05` in either arm | Model A `+0.044`, Model B `+0.042` | **Tripped** by the letter (steps 42 to 44 were three unusually hard batches) |

**Deviations logged prior to execution:**
1. Warm-starting Model B (`v2`) from Model A's step-25 checkpoint (`it000025`) with `lambda = 0.005` and `T_obs = 1.0` after Model B `v1` collapsed under `lambda = 0.05`, `T_obs = 0.8`.
2. Adding the 25-sample `T = 1.0` median probe readout after step 40 (the plain greedy probe was saved first).

## 2. Item-Weighted vs. Token-Weighted NLL & Crystal-Blind Prior

Figure 1 in the research note reports **item-weighted mean NLL** across the 100 unseen crystals per tier (averaging `value_nll_per_token` across the 100 rows in `results/<arm>/probe_nll_<split>_items.jsonl`). The aggregate `value_nll_per_token` field in `results/<arm>/probe_nll.json` is **token-weighted** (summing token losses across all 100 items divided by total tokens). Both definitions agree within `0.006` nats on every arm and split and are recorded side-by-side in `results/figure1_summary.json`.

The **Crystal-Blind Prior** is a per-field empirical token distribution over the formatted DFT number strings fitted solely on training-set DFT outputs with zero access to crystal identity, composition, or lattice features.

| Tier | Untrained Base (`k=0`, item / tok) | Model A (`k=0`, item / tok) | Model B (`k=0`, item / tok) | Model B (`k=4`, item) | Crystal-Blind Prior | Paired `B - A` at `k=0` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| Seen families (`test_id`) | `1.458` / `1.463` | `1.461` / `1.467` | `1.098` / `1.103` | `1.050` | **`1.016`** | `-0.363 [-0.386, -0.340]` (B < A on 100/100) |
| Rearranged sites (`test_rearranged`) | `1.432` / `1.435` | `1.430` / `1.433` | `1.044` / `1.046` | `0.997` | **`0.945`** | `-0.386 [-0.412, -0.362]` (B < A on 100/100) |
| Unseen perovskites (`test_perovskite`) | `1.486` / `1.490` | `1.490` / `1.493` | `1.134` / `1.138` | `1.079` | **`1.046`** | `-0.356 [-0.379, -0.333]` (B < A on 100/100) |

## 3. 3-Tier Unseen Crystal Games (`--heldout-frac 1.0`, 100 tasks/tier)

Note: in `results/`, evaluation tiers are named `rung_id.json` (Tier 1), `rung_rearranged.json` (Tier 2), and `rung_perovskite.json` (Tier 3).

| Tier | ExtraTrees (ML) | Untrained Base | Model A (RL) | Model B (RL + ECHO) | Paired `B - A` (95% CI) | Random |
|---|---:|---:|---:|---:|---|---:|
| Tier 1: Seen families (`id`) | `49.1` (67%) | `4.0` (5%) | `7.8` (10%) | `10.6` (14%) | `+2.9 [-3.1, +9.2]` | `3.7` (6.7%) |
| Tier 2: Rearranged sites | `16.8` (29%) | `1.8` (2%) | `6.0` (10%) | `2.9` (6%) | `-3.1 [-7.4, +0.8]` | `3.7` (6.7%) |
| Tier 3: Unseen perovskites | `10.3` (20%) | `0.0` (0%) | `7.1` (9%) | `5.9` (10%) | `-1.2 [-5.9, +3.2]` | `3.8` (6.8%) |
| **Pooled (300 matched tasks)** | n/a | **`1.9`** (2.3%) | **`7.0`** (9.7%) | **`6.5`** (10.0%) | **`-0.50 [-3.42, +2.33]`** | `3.7` (6.7%) |

- **RL vs. Untrained Base (pooled 300 tasks):** `A - Base = +5.04 [+2.46, +7.71]` (`+7.3%` solved), `B - Base = +4.54 [+2.04, +7.21]` (`+7.7%` solved). No-tool-call terminations fell from `258/300` (Base) to `61/300` (A) and `45/300` (B).
- **Tier 2 (`rearranged`) by target structure:**
  - Model A: `cscl 11.4` (`14%`, n=22), `fluorite 7.8` (`12%`, n=16), `halfheusler 6.0` (`15%`, n=27), `rocksalt 2.5` (`4%`, n=25), `zincblende 0.0` (`0%`, n=10).
  - Model B: `cscl 2.8` (`4%`, n=22), `fluorite 8.6` (`12%`, n=16), `halfheusler 2.8` (`7%`, n=27), `rocksalt 0.5` (`4%`, n=25), `zincblende 0.0` (`0%`, n=10).

## 4. Point-Prediction MAE & Prompt-Copying Diagnostics (`k = 0`)

Mean absolute error (pressure / band gap / magnetic moment / band width) across 100 unseen crystals per tier:

| Tier | Constant Training Median | Model A Greedy | Model B Greedy | Model A 25-Sample Med | Model B 25-Sample Med |
|---|---|---|---|---|---|
| `test_id` | `8.69 / 0.236 / 0.580 / 2.43` | `13.31 / 0.236 / 0.730 / 3.54` | `13.09 / 0.236 / 0.601 / 3.76` | `13.31 / 0.236 / 0.749 / 3.20` | `12.22 / 0.236 / 0.688 / 3.05` |
| `test_rearranged` | `7.16 / 0.032 / 0.686 / 2.11` | `10.06 / 0.032 / 1.179 / 3.41` | `10.16 / 0.032 / 0.833 / 3.91` | `10.02 / 0.032 / 1.157 / 3.31` | `9.01 / 0.032 / 0.935 / 3.27` |
| `test_perovskite` | `5.60 / 0.357 / 0.769 / 2.28` | `9.20 / 0.476 / 1.014 / 3.42` | `9.21 / 0.357 / 0.941 / 3.99` | `9.20 / 0.482 / 1.111 / 3.05` | `8.55 / 0.378 / 0.929 / 2.94` |

- **Pearson `r` (25-sample median at `k = 0`, `test_id / rearranged / perovskite`):**
  - Model B: pressure `+0.00 / +0.04 / -0.07`, magnetic moment `+0.08 / -0.08 / +0.04`, band width `+0.16 / -0.15 / +0.07`, band gap undefined (sampled medians are constant `0.0 eV` across mostly metallic candidates).
  - Untrained Base: pressure `+0.03 / +0.06 / -0.07`, magnetic moment `+0.02 / -0.13 / +0.02`, band width `+0.15 / -0.17 / +0.08`, band gap undefined (constant `0.0 eV`).
- **Prompt copying (`k = 0`):** Base and Model A copy the hidden prompt target's pressure verbatim on `99%` to `100%` of greedy answers and `92%` to `95%` of sampled answers. Model B reduced sampled pressure copies to `22%` to `27%` (greedy pressure stayed `94%` to `98%`, while greedy band-width copies dropped from `61%` to `86%` down to `31%` to `63%`).
- **Leading-digit `"1"` greedy artifact:** Because training band widths span `1.x` and `10` to `17 eV`, `"1"` is the modal first digit. Under greedy decoding, Model B opened with `"1"` on `51%` to `69%` of answers (vs. `28%` to `45%` for Model A), degrading greedy band-width MAE (`3.76` to `3.99 eV` vs. `3.41` to `3.54 eV`). Taking the median of 25 samples at `T = 1.0` erased the penalty (`2.94` to `3.27 eV` vs. `3.05` to `3.31 eV`).

## 5. Frozen Crystal-Bench v1.0 Context-Overflow Diagnostic

Running the frozen 50-task Crystal-Bench v1.0 benchmark on `Qwen3-8B` is not measurable within the model's `40,960`-token context window:
- The Crystal-Bench v1.0 prompt consumes `33,708` tokens, leaving roughly `7,252` tokens for multi-turn reasoning and tool calls.
- Mean total sequences reached `41.3k` to `41.7k` tokens, terminating `46/50` (Model A), `48/50` (Model B), and `31/50` (Untrained Base, plus `19/50` `no_tool_call`) on `context_cap` after roughly `2.5` to `3.1` simulator runs (`0/50` solved across all three arms).
