"""GRPO + ECHO training on Crystal-Bench-style games (Model A vs Model B).

Modules
-------
pool     data schema, loaders, splits, PoolIndex (port of crystals_mcp.PoolIndex)
env      tools (query_pool / calc / qe_run), prompts, game state machine, episode sampler
chat     Qwen3 ChatML rendering, tool-call parsing, tokenizer adapters
masking  token stream with per-token classes, action/obs masks, GRPO + ECHO losses
rollout  policies (vLLM / scripted / HF) and the episode runner
probe    forward-physics prediction probe (MAE of predicted P, Eg, |M|, W)
train    GRPO + ECHO trainer (LoRA + vLLM rollouts)
eval     evaluator (pilot rungs, frozen v1.0, recalibration probe, design window)
"""

__version__ = "0.1.0"
