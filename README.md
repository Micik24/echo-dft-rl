# Testing World-Model RL on DFT (ECHO-RL)

This repository contains the training, masking, probe, and evaluation code for a controlled experiment testing whether adding an auxiliary forward-prediction loss (ECHO) to reinforcement learning teaches an 8B language model materials physics. Across 300 matched unseen crystal games and held-out prediction probes, the auxiliary loss lowered token negative log-likelihood on every crystal without beating a crystal-blind digit prior or improving gameplay.

**Research note with figures:** [mwajda.com/notes/echo-dft-rl/](https://mwajda.com/notes/echo-dft-rl/)  
**Full protocol accounting and tables:** [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)

## Summary

- **Setup:** `Qwen/Qwen3-8B` with a rank-32 LoRA trained on 40-compound crystal-identification games (at most 8 DFT simulator runs per game). Model A uses pure multi-turn GRPO for 50 steps. Model B branches from Model A at step 25 and adds an auxiliary next-token cross-entropy loss (ECHO) on the four DFT numbers returned by each simulator run (`lambda = 0.005`, `T_obs = 1.0`, 25 steps, 1 seed, under 15% of 1 training epoch).
- **Gameplay (300 matched unseen crystal games across 3 tiers):** Null result between Model B and Model A (`30/300` vs. `29/300` solved, paired score `-0.50`, 95% CI `[-3.42, +2.33]`). Both clearly beat the untrained base model (`7/300`), largely by learning to emit valid tool calls.
- **Forward-physics prediction (Crystal-Blind Prior test):** Model B lowered item-weighted token NLL by `-0.363` to `-0.386` nats cold (`k = 0`) on 100 of 100 unseen crystals in every tier, including held-out perovskites. Comparing against a crystal-blind digit prior fitted solely on training DFT values shows Model B closed about 80% of the gap to the blind prior without crossing it, while 25-sample medians at `T = 1.0` had near-zero Pearson correlation (`r`) to ground truth.
- **Diagnostics:** Released defaults (`lambda = 0.05`, `T_obs = 0.8`) produced a ~12x auxiliary gradient spike and collapsed tool use within 9 steps (`92%` to `97%` no-tool-call dropouts). Stabilized ECHO weakened prompt copying and surfaced a leading-digit `"1"` greedy-decoding artifact that disappeared under 25-sample medians at `T = 1.0`.

## Repository Layout

- `rl/masking.py`: append-only token classes, action/observation masks, chunked loss, and gradient-isolation checks.
- `rl/env.py`, `rl/pool.py`, `rl/chat.py`: crystal-identification environment, candidate pool loader, and Qwen3 ChatML rendering.
- `rl/train.py`, `rl/rollout.py`: single-process PyTorch + PEFT GRPO/ECHO trainer and vLLM rollout client.
- `rl/probe.py`, `rl/eval.py`, `rl/eval_probe_nll.py`: forward-physics NLL probes, sampled-median readouts, and 3-tier gameplay evaluation.
- `rl/data/mock_pool.jsonl`: small synthetic crystal pool used by CPU unit tests (the full Quantum ESPRESSO DFT pool is not bundled here).
- `rl/tests/`: unit and gradient-isolation test suite (`pytest rl/tests`).
- `results/`: evaluated 3-tier gameplay (`rung_*.json`, where `rung` denotes evaluation tier), forward-physics probes (`probe.json`, `probe_sampled.json`, `probe_nll.json`), per-item NLL records (`probe_nll_*_items.jsonl`), and `figure1_summary.json` (reconciling item-weighted means used in Figure 1 with token-weighted means in `probe_nll.json`, alongside the crystal-blind prior).

## Running the CPU Tests

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-train.txt
python -B -m pytest rl/tests
```

## Scope & License

This is a single-seed, small-dose empirical study (under 15% of 1 training epoch on an 8B LoRA). It does not prove that ECHO cannot learn crystal physics at larger scale. It shows that a consistent drop in forward-prediction NLL is weak evidence for a world model until checked against a structure-agnostic prior.

Released under the [MIT License](LICENSE). Built by [Maciej Wajda](https://mwajda.com).
