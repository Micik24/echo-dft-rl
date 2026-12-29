"""Multi-turn GRPO + ECHO trainer for Qwen3-8B (LoRA, vLLM rollouts).

Model A:  python -m rl.train --pool POOL.jsonl --out-dir runs/A --echo-weight 0.0  --launch-vllm
Model B:  python -m rl.train --pool POOL.jsonl --out-dir runs/B --echo-weight 0.05 --launch-vllm

Everything else is identical between the two: tasks, candidate pools, prompts, sampling seeds,
batch composition and optimizer settings are functions of ``--seed`` and the iteration number
only. ``--echo-weight`` changes one thing, the coefficient of the observation cross-entropy.

One iteration
-------------
  1. save the current LoRA adapter and load it into the vLLM server under a new name
  2. (every N iterations) forward-physics probe and validation games with that adapter
  3. sample ``tasks_per_iter`` tasks x ``group_size`` rollouts with vLLM
  4. group-relative advantages, then one optimizer step on the batch loss of masking.py
     (accumulated one trajectory at a time: decoder forward -> head on the selected rows only,
     in chunks -> backward)
  5. write the next checkpoint atomically, append one line to metrics.jsonl

Resume: rerun the same command. The run continues from ``checkpoints/latest.json``; the tasks and
seeds of an iteration depend only on its number, so an interrupted iteration is simply redone.

``--dry-run`` exercises everything that does not need a GPU (pool, splits, prompts, template
check, a batch of scripted rollouts, masks and normalizers) and prints token statistics.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .chat import HFTokenizer, TokenizerLike, assert_matches_hf_template
from .env import EpisodeSampler, GameConfig, SamplerConfig, TaskContext, openai_tools
from .masking import CLS_OBS_QE_VALUE, LossConfig, Masks, build_masks, check_isolation, group_advantages, rows_loss, sequence_weights, target_rows
from .pool import MasterPool, SplitRule
from .probe import ProbeItem, baseline_means, build_probe_items, flat_probe_metrics, probe_metrics, run_probe
from .rollout import Job, Policy, PolicyFactory, RolloutConfig, Trajectory, VLLMPolicy, VLLMServer, derive_seed, random_guess_policy, run_batch, summarize, trajectory_record

LORA_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


@dataclass
class TrainConfig:
    # --- experiment ---
    out_dir: str = "runs/debug"
    pool: str = ""
    seed: int = 0
    echo_weight: float = 0.0                 # 0.0 = Model A, 0.05 = Model B
    iters: int = 200
    tasks_per_iter: int = 8                  # distinct tasks per iteration
    group_size: int = 8                      # rollouts per task (the GRPO group)
    # --- model ---
    model: str = "Qwen/Qwen3-8B"
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_targets: str = LORA_TARGETS
    attn_impl: str = "sdpa"
    grad_checkpointing: bool = True
    train_device: str = "cuda:0"
    # --- optimizer ---
    lr: float = 2e-5
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    max_grad_norm: float = 1.0
    warmup_steps: int = 5
    minibatches: int = 1                     # optimizer steps per rollout batch (1 = echo-rl)
    # --- loss (see masking.py) ---
    obs_scope: str = "qe_dft_lines"
    reduction: str = "sequence_mean"
    echo_norm: str = "selected"
    clip_low: float = 0.2
    clip_high: float = 0.2
    obs_temperature: float | None = None     # None = sampling temperature (echo-rl); 1.0 = plain CE
    adv_norm_by_std: bool = True
    # --- rollouts ---
    temperature: float = 0.8                 # echo-rl trains at 0.8; no top-k / top-p
    eval_temperature: float = 0.6
    thinking: bool = True
    pool_compounds: int = 40
    max_runs: int = 8
    max_output_tokens: int = 16_000
    per_turn_max_tokens: int = 2_048
    max_turns: int = 24
    min_turn_tokens: int = 128
    max_context_tokens: int = 24_000
    max_seq_len: int = 26_000                # training sequences are cut here (tail only)
    concurrency: int = 64
    max_error_frac: float = 0.05
    # --- data splits ---
    split_seed: str = "pilot-v1"
    frac_val: float = 0.05
    frac_test_id: float = 0.10
    forbid_pool: str = ""                    # pool JSONL whose compounds must not be in the training split
    # --- vLLM ---
    vllm_url: str = "http://127.0.0.1:8000/v1"
    launch_vllm: bool = False
    vllm_gpus: str = ""                      # CUDA_VISIBLE_DEVICES for the server ("" = inherit)
    vllm_gpu_frac: float = 0.40
    vllm_max_model_len: int = 32_768
    vllm_bin: str = "vllm"                   # the vLLM executable (it lives in its own virtualenv, see setup_gpu.sh)
    vllm_extra: str = ""
    # --- monitoring ---
    probe_every: int = 5
    probe_items: int = 48
    probe_k: str = "0,2"
    probe_split: str = "val"
    probe_mode: str = "free"
    probe_nll_items: int = 16
    val_every: int = 10
    val_tasks: int = 32
    diag_seqs: int = 4                       # sequences used for the per-step KL diagnostics
    save_rollouts: int = 4                   # full trajectories written per iteration (0 = none)
    keep_last: int = 3
    keep_every: int = 25
    head_chunk: int = 512                    # logit rows per output-head chunk (512 x 152k x 4 bytes = 0.3 GB)
    wandb_project: str = ""
    run_name: str = ""
    dry_run: bool = False

    def loss_config(self) -> LossConfig:
        return LossConfig(echo_weight=self.echo_weight, obs_scope=self.obs_scope, reduction=self.reduction, echo_norm=self.echo_norm,
                          clip_low=self.clip_low, clip_high=self.clip_high, temperature=self.temperature, obs_temperature=self.obs_temperature)

    def game_config(self) -> GameConfig:
        return GameConfig(max_runs=self.max_runs, max_output_tokens=self.max_output_tokens, per_turn_max_tokens=self.per_turn_max_tokens,
                          max_turns=self.max_turns, min_turn_tokens=self.min_turn_tokens)

    def rollout_config(self) -> RolloutConfig:
        return RolloutConfig(enable_thinking=self.thinking, max_context_tokens=self.max_context_tokens)


# Fields that must not change when a run is resumed (they define the experiment arm).
_FROZEN = ("pool", "seed", "echo_weight", "tasks_per_iter", "group_size", "model", "lora_rank", "lora_alpha", "lora_targets",
           "lr", "weight_decay", "minibatches", "obs_scope", "reduction", "echo_norm", "clip_low", "clip_high", "obs_temperature",
           "adv_norm_by_std", "temperature", "thinking", "pool_compounds", "max_runs", "max_output_tokens", "per_turn_max_tokens",
           "max_turns", "max_context_tokens", "max_seq_len", "split_seed", "frac_val", "frac_test_id")


# --- telemetry ---------------------------------------------------------------------------------

class Telemetry:
    """metrics.jsonl (always) and Weights & Biases (optional)."""

    def __init__(self, out_dir: Path, wandb_project: str = "", run_name: str = "", config: dict[str, Any] | None = None, resume_iter: int = 0) -> None:
        self.path = out_dir / "metrics.jsonl"
        if self.path.exists():   # drop lines of iterations that will be redone
            kept = [l for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("iter", -1) < resume_iter]
            self.path.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
        self.wandb = None
        if wandb_project:
            import wandb
            id_file = out_dir / "wandb_id.txt"
            run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
            id_file.write_text(run_id)
            self.wandb = wandb.init(project=wandb_project, name=run_name or out_dir.name, id=run_id, resume="allow", config=config)

    def log(self, it: int, metrics: dict[str, Any]) -> None:
        rec = {"iter": it, "time": time.time(), **{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}}
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        if self.wandb is not None:
            self.wandb.log({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))}, step=it)


def _flatten(prefix: str, d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(f"{prefix}{k}/", v))
        else:
            out[f"{prefix}{k}"] = v
    return out


# --- model -------------------------------------------------------------------------------------

def load_model(cfg: TrainConfig) -> Any:
    """Qwen3-8B in bf16 with a LoRA adapter (adapter weights stay float32, PEFT's default)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    try:
        base = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=torch.bfloat16, attn_implementation=cfg.attn_impl)
    except TypeError:      # older transformers call the argument torch_dtype
        base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=torch.bfloat16, attn_implementation=cfg.attn_impl)
    base.config.use_cache = False
    if cfg.grad_checkpointing:
        enable_checkpointing(base)
    lcfg = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none",
                      target_modules=[s for s in cfg.lora_targets.split(",") if s], task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)
    model.to(cfg.train_device)
    return model


def enable_checkpointing(base: Any) -> None:
    """Recompute layer activations in the backward pass instead of storing them.

    Non-reentrant checkpointing is required: the embeddings are frozen, so the input of the first
    layer does not require grad, and the reentrant variant would then drop the adapter gradients.
    """
    kw = {"use_reentrant": False}
    new_api = getattr(base, "activation_checkpointing_enable", None)     # transformers >= 5.x name
    if new_api is not None:
        new_api(activation_checkpointing_kwargs=kw)
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)


def model_parts(model: Any) -> tuple[Any, Any]:
    """(decoder, lm_head) of the wrapped causal LM. LoRA layers live inside the decoder modules."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    decoder = getattr(base, base.base_model_prefix)
    return decoder, base.get_output_embeddings()


# --- one training sequence ---------------------------------------------------------------------

@dataclass
class Seq:
    """A trajectory prepared for the loss: token ids, classes, masks and target rows."""
    ids: list[int]
    cls: list[int]
    masks: Masks
    rows: Any                 # logit rows (t-1) of all targets: action rows first, then observation rows
    tpos: Any                 # token positions t of those targets
    is_action: Any
    row_cls: Any
    sampler_logp: Any         # sampler-reported log-probs of the action targets (NaN where unknown)
    truncated: bool


def prepare_seq(traj: Trajectory, loss_cfg: LossConfig, max_seq_len: int) -> Seq:
    import torch

    n = min(len(traj.stream), max_seq_len)
    ids, cls = traj.stream.ids[:n], traj.stream.cls[:n]
    masks = build_masks(cls, loss_cfg.obs_scope)
    rows_a, tg_a = target_rows(masks.action)
    rows_o, tg_o = target_rows(masks.obs)
    tpos = torch.cat([tg_a, tg_o])
    return Seq(
        ids=ids, cls=cls, masks=masks, rows=torch.cat([rows_a, rows_o]), tpos=tpos,
        is_action=torch.cat([torch.ones_like(rows_a, dtype=torch.bool), torch.zeros_like(rows_o, dtype=torch.bool)]),
        row_cls=torch.as_tensor(cls, dtype=torch.long)[tpos],
        sampler_logp=torch.tensor(traj.stream.sampler_logprobs[:n], dtype=torch.float32)[tg_a],
        truncated=n < len(traj.stream),
    )


def _autocast(device: Any) -> Any:
    import torch

    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def seq_forward_backward(model: Any, seq: Seq, advantage: float, w_pg: float, w_obs: float, loss_cfg: LossConfig,
                         head_chunk: int = 1024, old_logp: Any | None = None, backward: bool = True, collect_logp: bool = False) -> dict[str, Any]:
    """Add this trajectory's share of the batch loss gradient to the model's .grad fields.

    The decoder runs once over the whole sequence. The output head runs only on the rows that are
    prediction targets, in chunks: each chunk's loss is back-propagated to a detached copy of the
    hidden states, and the summed hidden-state gradient is then back-propagated through the
    decoder once. Because the loss is a sum of independent per-row terms this is exactly the
    gradient of the trajectory's loss, while the [rows, vocab] logits never exist all at once.
    """
    import torch

    decoder, head = model_parts(model)
    device = next(model.parameters()).device
    m = int(seq.rows.numel())
    has_pg = seq.masks.n_action > 0 and advantage != 0.0
    has_echo = seq.masks.n_obs > 0 and loss_cfg.echo_weight > 0
    need_grad = backward and (has_pg or has_echo)
    stats: dict[str, float] = {}
    out: dict[str, Any] = {"loss": 0.0, "pg": 0.0, "echo": 0.0, "echo_unscaled": 0.0, "had_grad": need_grad}
    if m == 0:
        out["stats"] = stats
        return out

    input_ids = torch.tensor([seq.ids], dtype=torch.long, device=device)
    rows = seq.rows.to(device)
    targets = input_ids[0, seq.tpos.to(device)]
    is_action = seq.is_action.to(device)
    row_cls = seq.row_cls.to(device)
    old = None if old_logp is None else old_logp.to(device)
    lp_parts: list[Any] = []
    lp1_parts: list[Any] = []

    with torch.set_grad_enabled(need_grad):
        with _autocast(device):
            hidden = decoder(input_ids=input_ids, use_cache=False).last_hidden_state[0]
        h_sel = hidden[rows]
        h_leaf = h_sel.detach().requires_grad_(need_grad)
        n_act = int(is_action.sum())
        for s in range(0, m, head_chunk):
            sl = slice(s, min(s + head_chunk, m))
            with _autocast(device):
                logits = head(h_leaf[sl])
            old_sl = None
            if old is not None:      # old log-probs are stored for the action rows, which come first
                old_sl = torch.zeros(sl.stop - sl.start, device=device)
                a_hi = min(sl.stop, n_act)
                if sl.start < a_hi:
                    old_sl[: a_hi - sl.start] = old[sl.start:a_hi]
            res = rows_loss(logits, targets[sl], is_action[sl], advantage, w_pg, w_obs, loss_cfg, old_logp=old_sl, row_cls=row_cls[sl], collect_logp=collect_logp)
            if need_grad and res.total.requires_grad:
                res.total.backward()
            out["loss"] += float(res.total.detach())
            out["pg"] += float(res.pg.detach())
            out["echo"] += float(res.echo.detach())
            out["echo_unscaled"] += float(res.echo_unscaled.detach())
            for k, v in res.stats.items():
                stats[k] = stats.get(k, 0.0) + v
            if collect_logp and res.action_logp is not None:
                lp_parts.append(res.action_logp.float().cpu())
                lp1_parts.append(res.action_logp_t1.float().cpu())
        if need_grad and h_leaf.grad is not None:
            h_sel.backward(h_leaf.grad)
    out["stats"] = stats
    if collect_logp:
        out["action_logp"] = torch.cat(lp_parts) if lp_parts else torch.zeros(0)
        out["action_logp_t1"] = torch.cat(lp1_parts) if lp1_parts else torch.zeros(0)
    return out


def trainable_params(model: Any) -> list[Any]:
    return [p for p in model.parameters() if p.requires_grad]


# --- trainer -----------------------------------------------------------------------------------

class Trainer:
    """The training loop.

    ``sync_policy(it, adapter_dir)`` makes the weights of iteration ``it`` available for sampling
    and returns ``at(temperature) -> PolicyFactory``. It is the only place that knows where
    rollouts come from (vLLM in production, the model itself in the CPU tests).
    """

    def __init__(self, cfg: TrainConfig, tokenizer: TokenizerLike, pool: MasterPool, model: Any,
                 sync_policy: Callable[[int, Path], Callable[[float], PolicyFactory]],
                 telemetry: Telemetry | None = None) -> None:
        import torch

        self.cfg = cfg
        self.tok = tokenizer
        self.pool = pool
        self.model = model
        self.sync_policy = sync_policy
        self.loss_cfg = cfg.loss_config()
        self.game_cfg = cfg.game_config()
        self.rollout_cfg = cfg.rollout_config()
        self.out = Path(cfg.out_dir)
        self.ckpt_root = self.out / "checkpoints"
        self.ckpt_root.mkdir(parents=True, exist_ok=True)
        self.device = next(model.parameters()).device

        self.params = trainable_params(model)
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
        warm = max(1, cfg.warmup_steps)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda step: min(1.0, (step + 1) / warm))

        seed = str(cfg.seed)
        self.train_sampler = EpisodeSampler(pool, SamplerConfig(n_compounds=cfg.pool_compounds, answer_splits=("train",), distractor_splits=("train",), seed=seed))
        self.val_sampler = self._heldout_sampler("val", seed)
        self.probe_sampler = self._heldout_sampler(cfg.probe_split, seed)
        self.baseline = baseline_means(pool, ("train",))
        self._probe_items: list[ProbeItem] | None = None
        self.start_iter = self._load_latest()
        self.telemetry = telemetry or Telemetry(self.out, cfg.wandb_project, cfg.run_name, asdict(cfg), self.start_iter)

    def _heldout_sampler(self, split: str, seed: str) -> EpisodeSampler | None:
        if not self.pool.compounds_in(split):
            return None
        return EpisodeSampler(self.pool, SamplerConfig(n_compounds=self.cfg.pool_compounds, answer_splits=(split,), distractor_splits=("train",),
                                                       min_answer_split_frac=0.25, seed=seed))

    # ---- checkpoints ----
    def _ckpt_dir(self, it: int) -> Path:
        return self.ckpt_root / f"it{it:06d}"

    def _save(self, it: int) -> Path:
        """Write the state after ``it`` optimizer iterations, atomically."""
        import torch

        final = self._ckpt_dir(it)
        if final.exists():
            return final
        tmp = self.ckpt_root / f".tmp_it{it:06d}"
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "adapter").mkdir(parents=True)
        if hasattr(self.model, "peft_config"):
            self.model.save_pretrained(str(tmp / "adapter"), save_embedding_layers=False)   # no Hub lookup, adapter weights only
        else:      # plain model (CPU tests)
            torch.save({k: v for k, v in self.model.state_dict().items()}, tmp / "adapter" / "model.pt")
        torch.save({"iter": it, "opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "torch_rng": torch.get_rng_state()}, tmp / "state.pt")
        os.replace(tmp, final)
        latest_tmp = self.ckpt_root / ".latest.json.tmp"
        latest_tmp.write_text(json.dumps({"iter": it}), encoding="utf-8")
        os.replace(latest_tmp, self.ckpt_root / "latest.json")
        return final

    def _load_latest(self) -> int:
        import torch

        latest = self.ckpt_root / "latest.json"
        if not latest.exists():
            return 0
        it = int(json.loads(latest.read_text(encoding="utf-8"))["iter"])
        d = self._ckpt_dir(it)
        if hasattr(self.model, "peft_config"):
            from peft.utils import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(self.model, load_file(str(d / "adapter" / "adapter_model.safetensors")))
        else:
            self.model.load_state_dict(torch.load(d / "adapter" / "model.pt"))
        st = torch.load(d / "state.pt", weights_only=False)
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["torch_rng"])
        print(f"[resume] continuing from iteration {it}", flush=True)
        return it

    def _prune(self, current: int) -> None:
        for d in sorted(self.ckpt_root.glob("it[0-9]*")):
            it = int(d.name[2:])
            if it > current - self.cfg.keep_last or it == 0 or (self.cfg.keep_every and it % self.cfg.keep_every == 0):
                continue
            shutil.rmtree(d, ignore_errors=True)

    # ---- rollouts ----
    def train_jobs(self, it: int, make_policy: PolicyFactory) -> list[Job]:
        """Tasks and seeds of iteration ``it``: a function of (seed, it) only."""
        jobs = []
        for j in range(self.cfg.tasks_per_iter):
            spec = self.train_sampler.identify(it * self.cfg.tasks_per_iter + j, tag="train")
            ctx = TaskContext(spec, self.game_cfg)
            for g in range(self.cfg.group_size):
                jobs.append((ctx, make_policy, derive_seed(self.cfg.seed, "train", it, j, g), spec.episode_id, g))
        return jobs

    # ---- the update ----
    def update(self, trajs: Sequence[Trajectory], it: int) -> dict[str, Any]:
        import torch

        cfg, lc = self.cfg, self.loss_cfg
        seqs = [prepare_seq(t, lc, cfg.max_seq_len) for t in trajs]
        adv = group_advantages([t.reward for t in trajs], [t.group for t in trajs], cfg.adv_norm_by_std)
        n = len(seqs)
        order = list(range(n))
        if cfg.minibatches > 1:
            random.Random(f"{cfg.seed}:mb:{it}").shuffle(order)
        chunks = [order[i::cfg.minibatches] for i in range(cfg.minibatches)] if cfg.minibatches > 1 else [order]
        chunks = [c for c in chunks if c]

        self.model.train()
        old: dict[int, Any] = {}
        if len(chunks) > 1:      # several steps per batch: importance ratios need the pre-update log-probs
            for i in order:
                old[i] = seq_forward_backward(self.model, seqs[i], 0.0, 0.0, 0.0, lc, cfg.head_chunk, backward=False, collect_logp=True)["action_logp"]

        agg: dict[str, float] = {}
        tot = {"loss": 0.0, "pg": 0.0, "echo": 0.0, "echo_unscaled": 0.0}
        grad_norms: list[float] = []
        diag_idx = [i for i in order if seqs[i].masks.n_action > 0][: cfg.diag_seqs]
        before: dict[int, Any] = {}
        drift_t, drift_1, drift_n = 0.0, 0.0, 0
        for chunk in chunks:
            w_pg, w_obs = sequence_weights([seqs[i].masks.n_action for i in chunk], [seqs[i].masks.n_obs for i in chunk],
                                           [seqs[i].masks.n_full_obs for i in chunk], lc)
            self.opt.zero_grad(set_to_none=True)
            any_grad = False
            for pos, i in enumerate(chunk):
                r = seq_forward_backward(self.model, seqs[i], adv[i], w_pg[pos], w_obs[pos], lc, cfg.head_chunk, old_logp=old.get(i), collect_logp=True)
                any_grad |= bool(r["had_grad"])
                for k in tot:
                    tot[k] += r[k] / len(chunks)
                for k, v in r["stats"].items():
                    agg[k] = agg.get(k, 0.0) + v
                if i in diag_idx:
                    before[i] = r["action_logp"]
                sl = seqs[i].sampler_logp
                ok = torch.isfinite(sl)
                if "action_logp" in r and bool(ok.any()):
                    drift_t += float((r["action_logp"][ok] - sl[ok]).abs().sum())
                    drift_1 += float((r["action_logp_t1"][ok] - sl[ok]).abs().sum())
                    drift_n += int(ok.sum())
            if any_grad:
                gn = float(torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm if cfg.max_grad_norm > 0 else float("inf")))
                if not math.isfinite(gn):
                    raise FloatingPointError(f"non-finite gradient norm at iteration {it}")
                if gn == 0.0:
                    raise RuntimeError("the loss has gradient-carrying terms but every adapter gradient is zero "
                                       "(gradients are not reaching the LoRA weights)")
                grad_norms.append(gn)
                self.opt.step()
                self.sched.step()
        self.opt.zero_grad(set_to_none=True)

        # diagnostics on a few sequences: KL of this update, and KL to the frozen base model
        kl_step = kl_base = math.nan
        if diag_idx and grad_norms:
            a = b = cnt = 0.0
            for i in diag_idx:
                after = seq_forward_backward(self.model, seqs[i], 0.0, 0.0, 0.0, lc, cfg.head_chunk, backward=False, collect_logp=True)["action_logp"]
                a += float((before[i] - after).sum())
                cnt += float(after.numel())
                if hasattr(self.model, "disable_adapter"):
                    with self.model.disable_adapter():
                        base_lp = seq_forward_backward(self.model, seqs[i], 0.0, 0.0, 0.0, lc, cfg.head_chunk, backward=False, collect_logp=True)["action_logp"]
                    b += float((before[i] - base_lp).sum())
            kl_step = a / max(cnt, 1.0)
            kl_base = b / max(cnt, 1.0) if hasattr(self.model, "disable_adapter") else math.nan

        na, no = agg.get("n_action", 0.0), agg.get("n_obs", 0.0)
        nv = agg.get("n_obs_value", 0.0)
        groups: dict[str, list[float]] = {}
        for t in trajs:
            groups.setdefault(t.group, []).append(t.reward)
        return {
            "loss/total": tot["loss"], "loss/pg": tot["pg"], "loss/echo": tot["echo"], "loss/echo_unscaled": tot["echo_unscaled"],
            "policy/entropy": agg.get("entropy_sum", 0.0) / max(na, 1.0),
            "policy/logp_mean": agg.get("logp_sum", 0.0) / max(na, 1.0),
            "policy/clip_frac": agg.get("clipped", 0.0) / max(na, 1.0),
            "policy/approx_kl": agg.get("approx_kl_sum", 0.0) / max(na, 1.0),
            "policy/kl_step": kl_step, "policy/kl_to_base": kl_base,
            "policy/sampler_drift_tempered": drift_t / drift_n if drift_n else math.nan,
            "policy/sampler_drift_raw": drift_1 / drift_n if drift_n else math.nan,
            "obs/ce": agg.get("obs_ce_sum", 0.0) / no if no else math.nan,
            "obs/ce_t1": agg.get("obs_ce_t1_sum", 0.0) / no if no else math.nan,
            "obs/value_ce_t1": agg.get("obs_value_ce_t1_sum", 0.0) / nv if nv else math.nan,
            "obs/value_top1": agg.get("obs_value_top1_sum", 0.0) / nv if nv else math.nan,
            "tokens/action": na, "tokens/obs": no, "tokens/obs_value": nv,
            "tokens/full_obs": float(sum(s.masks.n_full_obs for s in seqs)),
            "tokens/seq_total": float(sum(len(s.ids) for s in seqs)),
            "tokens/truncated_seqs": float(sum(s.truncated for s in seqs)),
            "opt/grad_norm": sum(grad_norms) / len(grad_norms) if grad_norms else 0.0,
            "opt/steps": float(len(grad_norms)), "opt/lr": float(self.sched.get_last_lr()[0]),
            "adv/abs_mean": sum(abs(a) for a in adv) / max(n, 1),
            "adv/zero_variance_groups": sum(1 for rs in groups.values() if max(rs) == min(rs)) / max(len(groups), 1),
        }

    # ---- monitoring ----
    def probe(self, make_policy_at: Callable[[float], PolicyFactory]) -> dict[str, float]:
        import torch

        if self.probe_sampler is None or self.cfg.probe_items <= 0:
            return {}
        if self._probe_items is None:
            ks = [int(k) for k in self.cfg.probe_k.split(",") if k != ""]
            self._probe_items = build_probe_items(self.probe_sampler, self.tok, self.game_cfg, self.cfg.probe_items, ks, tag="probe", enable_thinking=self.cfg.thinking)
        items = self._probe_items
        greedy = make_policy_at(0.0)(TaskContext(self.probe_sampler.identify(0, tag="probe-policy"), self.game_cfg), 0)
        preds = run_probe(items, greedy, self.tok, mode=self.cfg.probe_mode, concurrency=self.cfg.concurrency)
        flat = flat_probe_metrics(probe_metrics(items, preds, self.baseline))
        # teacher-forced NLL of the probed value tokens (plain temperature-1 cross-entropy), in nats per token
        self.model.eval()
        plain = LossConfig(echo_weight=0.0, obs_scope="qe_values", temperature=1.0)
        by_k: dict[int, list[float]] = {}
        for it_ in [x for x in items if x.index < self.cfg.probe_nll_items]:
            if len(it_.stream) > self.cfg.max_seq_len:
                continue
            mask = torch.zeros(len(it_.stream), dtype=torch.bool)
            for vs in it_.target_spans:
                mask[vs.start:vs.end] = True
            rows, tpos = target_rows(mask)
            seq = Seq(ids=it_.stream.ids, cls=it_.stream.cls, masks=Masks(action=torch.zeros_like(mask), obs=mask, n_action=0, n_obs=int(mask.sum()), n_full_obs=0),
                      rows=rows, tpos=tpos, is_action=torch.zeros_like(rows, dtype=torch.bool),
                      row_cls=torch.full_like(rows, CLS_OBS_QE_VALUE), sampler_logp=torch.zeros(0), truncated=False)
            r = seq_forward_backward(self.model, seq, 0.0, 0.0, 1.0, plain, self.cfg.head_chunk, backward=False)
            by_k.setdefault(it_.k, []).append(r["stats"]["obs_ce_t1_sum"] / max(r["stats"]["n_obs"], 1.0))
        for k, vals in by_k.items():
            flat[f"probe/k{k}/value_nll_per_token"] = sum(vals) / len(vals)
        return flat

    def validate(self, make_policy_at: Callable[[float], PolicyFactory]) -> dict[str, Any]:
        if self.val_sampler is None or self.cfg.val_tasks <= 0:
            return {}
        make = make_policy_at(self.cfg.eval_temperature)
        jobs = []
        for j in range(self.cfg.val_tasks):
            spec = self.val_sampler.identify(j, tag="val")
            jobs.append((TaskContext(spec, self.game_cfg), make, derive_seed(self.cfg.seed, "val", j), spec.episode_id, 0))
        s = summarize(run_batch(jobs, self.tok, self.rollout_cfg, self.cfg.concurrency))
        return _flatten("val/", s)

    # ---- main loop ----
    def run(self) -> None:
        import torch

        cfg = self.cfg
        for it in range(self.start_iter, cfg.iters + 1):
            t0 = time.time()
            adapter_dir = self._save(it)                                   # weights after ``it`` updates
            make_policy_at = self.sync_policy(it, adapter_dir)
            metrics: dict[str, Any] = {}
            last = it == cfg.iters
            if cfg.probe_every and (it % cfg.probe_every == 0 or last):
                metrics.update(self.probe(make_policy_at))
            if cfg.val_every and (it % cfg.val_every == 0 or last):
                metrics.update(self.validate(make_policy_at))
            t_mon = time.time()
            if last:
                self.telemetry.log(it, {**metrics, "final": True, "time/monitor_s": t_mon - t0})
                break

            trajs = run_batch(self.train_jobs(it, make_policy_at(cfg.temperature)), self.tok, self.rollout_cfg, cfg.concurrency)
            good = [t for t in trajs if t.error is None]
            if len(trajs) - len(good) > cfg.max_error_frac * len(trajs):
                raise RuntimeError(f"{len(trajs) - len(good)}/{len(trajs)} rollouts failed at iteration {it}: {next(t.error for t in trajs if t.error)}")
            if not good:
                raise RuntimeError(f"no usable rollouts at iteration {it}")
            t_roll = time.time()
            metrics.update(_flatten("game/", summarize(trajs)))

            if it == self.start_iter and good:
                self._startup_checks(good[0])
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            metrics.update(self.update(good, it))
            t_upd = time.time()
            if self.device.type == "cuda":
                metrics["mem/train_peak_gb"] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30

            if cfg.save_rollouts:
                rd = self.out / "rollouts"
                rd.mkdir(exist_ok=True)
                with open(rd / f"it{it:06d}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                    for k, t in enumerate(trajs):
                        f.write(json.dumps(trajectory_record(t, with_stream=k < cfg.save_rollouts), default=float) + "\n")
            metrics.update({"time/monitor_s": t_mon - t0, "time/rollout_s": t_roll - t_mon, "time/update_s": t_upd - t_roll, "echo_weight": cfg.echo_weight})
            self.telemetry.log(it, metrics)
            self._save(it + 1)
            self._prune(it + 1)
            print(f"[it {it:4d}] reward {metrics.get('game/reward_mean', float('nan')):.3f} solve {metrics.get('game/solve_rate', float('nan')):.2f} "
                  f"runs {metrics.get('game/mean_runs', float('nan')):.2f} fmt_err {metrics.get('game/format_error_rate', float('nan')):.3f} "
                  f"pg {metrics['loss/pg']:+.4f} echo {metrics['loss/echo']:.4f} obs_val_ce {metrics['obs/value_ce_t1']:.3f} "
                  f"H {metrics['policy/entropy']:.3f} kl {metrics['policy/kl_step']:.2e} gn {metrics['opt/grad_norm']:.3f} "
                  f"| roll {t_roll - t_mon:.0f}s upd {t_upd - t_roll:.0f}s", flush=True)

    def _startup_checks(self, traj: Trajectory) -> None:
        """Run the gradient-isolation check on real logits of the first trajectory of this process."""
        import torch

        seq = prepare_seq(traj, self.loss_cfg, min(self.cfg.max_seq_len, 4096))
        if seq.masks.n_action == 0:
            return
        decoder, head = model_parts(self.model)
        with torch.no_grad(), _autocast(self.device):
            hidden = decoder(input_ids=torch.tensor([seq.ids], device=self.device), use_cache=False).last_hidden_state[0]
            keep = torch.unique(seq.rows)[:256].to(self.device)
            logits = head(hidden[keep]).float().cpu()
        # compact problem: the kept rows become rows 0..k-1 and their targets positions 1..k
        k = int(keep.numel())
        t_of = {int(r): j for j, r in enumerate(keep.cpu())}
        ids = torch.zeros(k + 1, dtype=torch.long)
        cls = [0] * (k + 1)
        for r, t in zip(seq.rows.tolist(), seq.tpos.tolist()):
            if r in t_of:
                ids[t_of[r] + 1] = seq.ids[t]
                cls[t_of[r] + 1] = seq.cls[t]
        rep = check_isolation(torch.cat([logits, logits[-1:]]), ids, build_masks(cls, self.loss_cfg.obs_scope), self.loss_cfg)
        print(f"[check] gradient isolation on real logits: {rep}", flush=True)


# --- command line ------------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainConfig()
    for name, f in TrainConfig.__dataclass_fields__.items():
        default = getattr(defaults, name)
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        elif name == "obs_temperature":
            ap.add_argument(flag, type=float, default=None)
        else:
            ap.add_argument(flag, type=type(default), default=default)
    return TrainConfig(**vars(ap.parse_args(argv)))


def load_pool(cfg: TrainConfig) -> MasterPool:
    pool = MasterPool.from_jsonl(cfg.pool).with_splits(SplitRule(seed=cfg.split_seed, frac_val=cfg.frac_val, frac_test_id=cfg.frac_test_id))
    if cfg.forbid_pool:
        other = MasterPool.from_jsonl(cfg.forbid_pool)
        clash = pool.overlap_with(other, splits=("train", "val"))
        if clash:
            raise SystemExit(f"{len(clash)} train/val compounds also appear in {cfg.forbid_pool} (first: {clash[:3]}); refusing to train on them")
    return pool


def dry_run(cfg: TrainConfig, pool: MasterPool, tok: TokenizerLike) -> dict[str, Any]:
    """Everything up to the model: one batch of scripted rollouts, masks, normalizers, token counts."""
    lc, gc = cfg.loss_config(), cfg.game_config()
    sampler = EpisodeSampler(pool, SamplerConfig(n_compounds=cfg.pool_compounds, seed=str(cfg.seed)))
    jobs = []
    for j in range(cfg.tasks_per_iter):
        spec = sampler.identify(j, tag="train")
        ctx = TaskContext(spec, gc)
        for g in range(cfg.group_size):
            seed = derive_seed(cfg.seed, "train", 0, j, g)
            jobs.append((ctx, lambda c, s: random_guess_policy(tok, c, s), seed, spec.episode_id, g))
    trajs = run_batch(jobs, tok, cfg.rollout_config(), concurrency=1)
    seqs = [prepare_seq(t, lc, cfg.max_seq_len) for t in trajs]
    w_pg, w_obs = sequence_weights([s.masks.n_action for s in seqs], [s.masks.n_obs for s in seqs], [s.masks.n_full_obs for s in seqs], lc)
    adv = group_advantages([t.reward for t in trajs], [t.group for t in trajs], cfg.adv_norm_by_std)
    lens = sorted(len(s.ids) for s in seqs)
    prompt_tokens = sorted(t.stream.segments[0].end for t in trajs)
    rep = {
        "splits": pool.split_counts(),
        "batch": {"trajectories": len(trajs), "tasks": cfg.tasks_per_iter, "group_size": cfg.group_size},
        "random_guess_baseline": {k: v for k, v in summarize(trajs).items() if k in ("reward_mean", "solve_rate", "mean_runs", "score_0_100")},
        "prompt_tokens": {"min": prompt_tokens[0], "max": prompt_tokens[-1]},
        "seq_len": {"min": lens[0], "median": lens[len(lens) // 2], "max": lens[-1], "sum": sum(lens)},
        "tokens": {"action": sum(s.masks.n_action for s in seqs), "obs_selected": sum(s.masks.n_obs for s in seqs),
                   "obs_value": sum(s.cls.count(CLS_OBS_QE_VALUE) for s in seqs), "full_obs": sum(s.masks.n_full_obs for s in seqs)},
        "weights": {"sum_w_pg_x_n_action": sum(w * s.masks.n_action for w, s in zip(w_pg, seqs)),
                    "sum_w_obs_x_n_obs": sum(w * s.masks.n_obs for w, s in zip(w_obs, seqs))},
        "advantages": {"nonzero": sum(1 for a in adv if a != 0.0), "abs_mean": sum(abs(a) for a in adv) / len(adv)},
        "loss_config": asdict(lc),
    }
    return rep


def vllm_sync(server: VLLMServer, cfg: TrainConfig, tok: TokenizerLike) -> Callable[[int, Path], Callable[[float], PolicyFactory]]:
    """The production ``sync_policy``: hot-load the adapter of iteration ``it`` into vLLM under a new name.

    A new name per iteration matters: vLLM keys its prefix cache by adapter name, so reusing a
    name for changed weights could serve stale cached prefixes.
    """
    loaded: list[str] = []

    def sync_policy(it: int, adapter_dir: Path) -> Callable[[float], PolicyFactory]:
        name = f"it{it:06d}"
        if name not in loaded:
            server.load_lora(name, str((adapter_dir / "adapter").resolve()))
            loaded.append(name)
            while len(loaded) > 1:
                server.unload_lora(loaded.pop(0))
        return lambda temperature: (lambda _ctx, _seed: VLLMPolicy(cfg.vllm_url, name, tok, temperature=temperature))

    return sync_policy


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    if not cfg.pool:
        raise SystemExit("--pool is required")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = load_pool(cfg)
    tok = HFTokenizer.from_pretrained(cfg.model)

    # the rendered prompt must be exactly what the model's own chat template produces
    probe_spec = EpisodeSampler(pool, SamplerConfig(n_compounds=min(cfg.pool_compounds, 8), seed=str(cfg.seed))).identify(0, "check")
    ctx = TaskContext(probe_spec, cfg.game_config())
    assert_matches_hf_template(tok.tok, ctx.system_prompt, openai_tools(), ctx.task_prompt)

    if cfg.dry_run:
        print(json.dumps(dry_run(cfg, pool, tok), indent=1))
        return 0

    cfg_path = out / "config.json"
    if cfg_path.exists():
        prev = json.loads(cfg_path.read_text(encoding="utf-8"))
        changed = {k: (prev.get(k), getattr(cfg, k)) for k in _FROZEN if k in prev and prev[k] != getattr(cfg, k)}
        if changed:
            raise SystemExit(f"{cfg_path} belongs to a run with different settings: {changed}. Use a new --out-dir.")
    cfg_path.write_text(json.dumps(asdict(cfg), indent=1), encoding="utf-8")

    import torch

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    server = VLLMServer(cfg.vllm_url)
    if cfg.launch_vllm:
        port = int(cfg.vllm_url.rsplit(":", 1)[1].split("/")[0])
        cmd = VLLMServer.command(cfg.model, port, cfg.vllm_max_model_len, cfg.vllm_gpu_frac, cfg.lora_rank, extra=cfg.vllm_extra.split(), executable=cfg.vllm_bin)
        env = {"CUDA_VISIBLE_DEVICES": cfg.vllm_gpus} if cfg.vllm_gpus else {}
        print("[vllm] " + " ".join(cmd), flush=True)
        server.launch(cmd, str(out / "vllm.log"), env=env)
    else:
        server.wait_ready(600)

    model = load_model(cfg)
    try:
        Trainer(cfg, tok, pool, model, vllm_sync(server, cfg, tok)).run()
    finally:
        if cfg.launch_vllm:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
