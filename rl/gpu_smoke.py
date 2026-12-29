"""GPU preflight for the ECHO experiment: about ten minutes on the rented box, before any training.

    python -m rl.gpu_smoke --model Qwen/Qwen3-8B --vllm-bin /path/to/venv-vllm/bin/vllm --out rl/runs/_env/preflight.json

It checks the things the CPU tests cannot. Each check prints PASS / WARN / FAIL:

  1 tokens      vLLM takes a token-id prompt and returns exact token ids (no re-tokenizing), the
                same seed gives the same sample and another seed another one. The two compared
                calls both read the prompt from the prefix cache: the first, uncached call with a
                prompt is computed in different bf16 batches, its log-probs differ by up to ~0.2
                and its sample can part ways after some tens of tokens (reported, not judged)
  2 logprobs    the trainer's log-probs of vLLM-sampled tokens equal the ones vLLM reports
                (also tells whether vLLM reports them at temperature 1 or at the sampling temperature)
  3 truncation  no hidden top-k / top-p: sampled tokens fall outside the top-20 and outside the
                0.95 nucleus about as often as an untruncated sampler's would. At the training
                temperature almost nothing is due outside the top-20, so the count is repeated at
                --truncation-temperature, where the tail is heavy (a hidden cut-off would not
                depend on the temperature of the request)
  4 lora        an adapter saved by PEFT and hot-loaded into vLLM gives the log-probs of the
                trainer's model with that adapter, and a second adapter under a new name is not
                answered from the first one's prefix cache
  5 memory      one forward + backward on a worst-case sequence of --max-seq-len tokens while vLLM
                holds its share of the same GPU: peak memory, seconds, gradient reaches the adapter
  6 loop        one real iteration of the training loop on 2 tasks x 4 rollouts in a throw-away
                directory: adapter sync, rollouts, gradient-isolation check on real logits, one
                optimizer step, checkpoint, probe, validation games

Exit code 0 and the line "PREFLIGHT OK" only if no check FAILED.

Only ``truncation_stats``, ``truncation_verdict`` and ``seq_from_generation`` can be (and are)
unit-tested on a CPU. The rest of this file has never run until the first GPU box.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator, Sequence

from .chat import HFTokenizer, render_prompt
from .env import EpisodeSampler, SamplerConfig, TaskContext, openai_tools
from .masking import CLS_ACTION, CLS_OBS_QE_VALUE, CLS_PROMPT, LossConfig, build_masks, sequence_weights, target_rows
from .pool import MasterPool, SplitRule, make_synthetic_records
from .rollout import VLLMPolicy, VLLMServer, _normalize
from .train import Seq, TrainConfig, Trainer, _autocast, load_model, load_pool, model_parts, seq_forward_backward, trainable_params, vllm_sync


# --- pure helpers (unit-tested on CPU) ---------------------------------------------------------

def truncation_stats(logits: Any, targets: Any, temperature: float, top_k: int = 20, top_p: float = 0.95) -> dict[str, float]:
    """How many sampled tokens lie outside the top-k / outside the top-p nucleus, and how many should.

    ``logits`` [m, V] are the model's logits at the rows that produced ``targets`` [m]. The
    expected counts are those of an untruncated sampler from softmax(logits / temperature).
    A sampler that silently applies top-k or top-p produces zero such tokens.
    """
    import torch

    p = torch.softmax(logits.float() / temperature, dim=-1)
    sp, order = p.sort(dim=-1, descending=True)
    above = sp.cumsum(-1) - sp                               # probability mass ranked above each token
    in_nucleus = above < top_p                               # the smallest set whose mass reaches top_p
    rank = (order == targets.unsqueeze(-1)).float().argmax(-1)
    return {
        "n": float(targets.numel()),
        "outside_top_k": float((rank >= top_k).sum()),
        "expected_outside_top_k": float(sp[:, top_k:].sum()),
        "outside_top_p": float((~in_nucleus.gather(-1, rank.unsqueeze(-1))).sum()),
        "expected_outside_top_p": float((sp * (~in_nucleus)).sum()),
    }


def truncation_verdict(stats: dict[str, float], min_expected: float = 6.0) -> dict[str, str]:
    """FAIL when at least ``min_expected`` tail tokens were due and none was seen (chance below e^-6 = 0.25 %)."""
    out = {}
    for name in ("top_k", "top_p"):
        exp, obs = stats[f"expected_outside_{name}"], stats[f"outside_{name}"]
        out[name] = "WARN" if exp < min_expected else ("FAIL" if obs == 0 else "PASS")
    return out


def seq_from_generation(prompt_ids: Sequence[int], gen_ids: Sequence[int], sampler_logprobs: Sequence[float | None] | None = None) -> Seq:
    """A training sequence whose action tokens are exactly ``gen_ids`` (prompt + one model turn)."""
    import torch

    ids = list(prompt_ids) + list(gen_ids)
    cls = [CLS_PROMPT] * len(prompt_ids) + [CLS_ACTION] * len(gen_ids)
    masks = build_masks(cls)
    rows, tpos = target_rows(masks.action)
    lps = [math.nan if x is None else float(x) for x in (sampler_logprobs if sampler_logprobs is not None else [None] * len(gen_ids))]
    return Seq(ids=ids, cls=cls, masks=masks, rows=rows, tpos=tpos, is_action=torch.ones_like(rows, dtype=torch.bool),
               row_cls=torch.full_like(rows, CLS_ACTION), sampler_logp=torch.tensor(lps, dtype=torch.float32), truncated=False)


# --- model-side helpers ------------------------------------------------------------------------

def score(model: Any, seq: Seq, temperature: float, head_chunk: int) -> tuple[Any, Any]:
    """(log-probs at ``temperature``, log-probs at temperature 1) of the action tokens, by the trainer's own code path."""
    r = seq_forward_backward(model, seq, 0.0, 0.0, 0.0, LossConfig(temperature=temperature), head_chunk, backward=False, collect_logp=True)
    return r["action_logp"], r["action_logp_t1"]


def action_logit_chunks(model: Any, seq: Seq, chunk: int = 256) -> Iterator[tuple[Any, Any]]:
    import torch

    decoder, head = model_parts(model)
    device = next(model.parameters()).device
    with torch.no_grad(), _autocast(device):
        hidden = decoder(input_ids=torch.tensor([seq.ids], device=device), use_cache=False).last_hidden_state[0]
        rows = seq.rows.to(device)
        targets = torch.tensor(seq.ids, device=device)[seq.tpos.to(device)]
        for s in range(0, int(rows.numel()), chunk):
            yield head(hidden[rows[s:s + chunk]]).float(), targets[s:s + chunk]


def mean_abs(a: Any, b: Any) -> float:
    import torch

    ok = torch.isfinite(a) & torch.isfinite(b)
    return float((a[ok] - b[ok]).abs().mean()) if bool(ok.any()) else math.nan


def set_lora_b(model: Any, seed: int | None, std: float) -> None:
    """Overwrite every LoRA B matrix: random with ``seed``, or zero (= the base model) when seed is None."""
    import torch

    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                if seed is None:
                    p.zero_()
                else:
                    p.copy_((torch.randn(p.shape, generator=g) * std).to(p.device, p.dtype))


# --- the checks --------------------------------------------------------------------------------

class Smoke:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out = Path(args.out).resolve()
        self.work = self.out.parent / "preflight_work"
        self.results: list[dict[str, Any]] = []
        self.cfg = TrainConfig(
            out_dir=str(self.work / "loop"), pool=args.pool or "synthetic", model=args.model, echo_weight=0.05, iters=1, tasks_per_iter=2, group_size=4,
            train_device="cuda:0", vllm_url=f"http://127.0.0.1:{args.port}/v1", vllm_bin=args.vllm_bin, vllm_gpu_frac=args.vllm_gpu_frac,
            vllm_gpus=args.vllm_gpus, max_seq_len=args.max_seq_len, pool_compounds=args.pool_compounds, concurrency=8,
            probe_every=1, probe_items=4, probe_nll_items=4, val_every=1, val_tasks=2, save_rollouts=2, max_output_tokens=args.loop_output_tokens,
        )

    def record(self, name: str, status: str, **detail: Any) -> None:
        self.results.append({"check": name, "status": status, **detail})
        print(f"[{status:4s}] {name}: " + json.dumps(detail, default=float), flush=True)

    def attempt(self, name: str, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:      # a failed check must not hide the others
            traceback.print_exc()
            self.record(name, "FAIL", error=f"{type(exc).__name__}: {exc}"[:600])

    def setup(self) -> None:
        import torch

        cfg = self.cfg
        assert torch.cuda.is_available(), "no CUDA device"
        if self.args.pool:
            self.pool = load_pool(cfg)
        else:
            self.pool = MasterPool.from_records(make_synthetic_records(240, seed=1)).with_splits(SplitRule(frac_val=0.10, frac_test_id=0.10))
        self.tok = HFTokenizer.from_pretrained(cfg.model)
        spec = EpisodeSampler(self.pool, SamplerConfig(n_compounds=cfg.pool_compounds, seed="smoke")).identify(0, "smoke")
        ctx = TaskContext(spec, cfg.game_config())
        self.prompt_ids = self.tok.encode(render_prompt(ctx.system_prompt, openai_tools(), ctx.task_prompt, enable_thinking=cfg.thinking))
        shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True)
        self.server = VLLMServer(cfg.vllm_url)
        cmd = VLLMServer.command(cfg.model, self.args.port, cfg.vllm_max_model_len, cfg.vllm_gpu_frac, cfg.lora_rank, extra=cfg.vllm_extra.split(), executable=cfg.vllm_bin)
        print("[vllm] " + " ".join(cmd), flush=True)
        t0 = time.time()
        self.server.launch(cmd, str(self.work / "vllm.log"), env={"CUDA_VISIBLE_DEVICES": cfg.vllm_gpus} if cfg.vllm_gpus else {})
        self.record("vllm_start", "PASS", seconds=round(time.time() - t0), models=self.server.models(), prompt_tokens=len(self.prompt_ids))
        self.model = load_model(cfg)        # fresh adapter: B = 0, so it is the base model
        self.model.eval()

    # 1
    def check_tokens(self) -> None:
        pol = VLLMPolicy(self.cfg.vllm_url, "base", self.tok, temperature=self.cfg.temperature)
        gen = pol.generate(self.prompt_ids, 200, seed=11)                             # first request with this prompt: nothing is cached yet
        cached = [pol.generate(self.prompt_ids, 200, seed=11) for _ in range(2)]      # both read the prompt from the prefix cache
        other = pol.generate(self.prompt_ids, 200, seed=12)
        ids, lps, ended = _normalize(gen, self.tok)
        stops = (self.tok.im_end_id, self.tok.eot_id)
        same = cached[0].token_ids == cached[1].token_ids
        seed_used = other.token_ids != cached[0].token_ids
        status = "FAIL" if (gen.retokenized or not ids or lps is None) else ("PASS" if same and seed_used else "WARN")
        self.record("tokens", status, n=len(ids), exact_ids=not gen.retokenized, has_logprobs=lps is not None, finish=gen.finish_reason,
                    stop_token_returned=bool(gen.token_ids) and gen.token_ids[-1] in stops, stop_reason=gen.stop_token_id,
                    same_seed_same_sample=same, other_seed_other_sample=seed_used,
                    uncached_call_same_sample=gen.token_ids == cached[0].token_ids, ended=ended)

    def sample_and_score(self, temperature: float, samples: int, seed0: int) -> tuple[float, float, float, dict[str, float]]:
        """Sample from vLLM at ``temperature`` and score the samples with the trainer's model.

        Returns (sum of |trainer log-prob at ``temperature`` - reported|, the same at temperature 1,
        number of tokens with a reported log-prob, summed ``truncation_stats``).
        """
        import torch

        pol = VLLMPolicy(self.cfg.vllm_url, "base", self.tok, temperature=temperature)
        d_t = d_1 = n = 0.0
        tr: dict[str, float] = {}
        for seed in range(samples):
            ids, lps, _ = _normalize(pol.generate(self.prompt_ids, self.args.sample_tokens, seed=seed0 + seed), self.tok)
            seq = seq_from_generation(self.prompt_ids, ids, lps)
            lp_t, lp_1 = score(self.model, seq, temperature, self.cfg.head_chunk)
            ok = torch.isfinite(seq.sampler_logp)
            d_t += float((lp_t[ok] - seq.sampler_logp[ok]).abs().sum())
            d_1 += float((lp_1[ok] - seq.sampler_logp[ok]).abs().sum())
            n += float(ok.sum())
            for logits, targets in action_logit_chunks(self.model, seq):
                for k, v in truncation_stats(logits, targets, temperature).items():
                    tr[k] = tr.get(k, 0.0) + v
        return d_t, d_1, n, tr

    # 2 + 3
    def check_logprobs_and_truncation(self) -> None:
        t = self.cfg.temperature
        d_t, d_1, n, tr = self.sample_and_score(t, self.args.samples, 100)
        d_t, d_1 = d_t / max(n, 1), d_1 / max(n, 1)
        best = min(d_t, d_1)
        self.record("logprobs", "PASS" if best < 0.03 else ("WARN" if best < 0.10 else "FAIL"), tokens=n, mean_abs_diff_at_sampling_T=d_t,
                    mean_abs_diff_at_T1=d_1, vllm_reports="sampling temperature" if d_t < d_1 else "temperature 1")
        # the same count once more where the tail is heavy enough to show a hidden top-k
        hot_t = self.args.truncation_temperature
        hot = self.sample_and_score(hot_t, self.args.truncation_samples, 200)[3]
        v_train, v_hot = truncation_verdict(tr), truncation_verdict(hot)
        verdict = {k: "FAIL" if "FAIL" in (v_train[k], v_hot[k]) else ("PASS" if "PASS" in (v_train[k], v_hot[k]) else "WARN") for k in v_train}
        status = "FAIL" if "FAIL" in verdict.values() else ("WARN" if "WARN" in verdict.values() else "PASS")
        self.record("truncation", status, **tr, **{f"verdict_{k}": v for k, v in verdict.items()},
                    **{f"verdict_{k}_at_training_temperature": v for k, v in v_train.items()},
                    hot_temperature=hot_t, **{f"hot_{k}": v for k, v in hot.items()}, **{f"verdict_{k}_hot": v for k, v in v_hot.items()})

    # 4
    def check_lora(self) -> None:
        own: dict[str, float] = {}
        gens: dict[str, Seq] = {}
        try:
            for name, seed in (("smoke1", 1), ("smoke2", 2)):
                set_lora_b(self.model, seed, self.args.lora_noise)
                d = self.work / name
                self.model.save_pretrained(str(d), save_embedding_layers=False)
                self.server.load_lora(name, str(d))
                ids, lps, _ = _normalize(VLLMPolicy(self.cfg.vllm_url, name, self.tok, temperature=0.0).generate(self.prompt_ids, 48, seed=0), self.tok)
                gens[name] = seq_from_generation(self.prompt_ids, ids, lps)
                own[name] = mean_abs(score(self.model, gens[name], 1.0, self.cfg.head_chunk)[1], gens[name].sampler_logp)
            # model now carries adapter 2: adapter 1's tokens must NOT fit it, and neither set fits the base model
            cross = mean_abs(score(self.model, gens["smoke1"], 1.0, self.cfg.head_chunk)[1], gens["smoke1"].sampler_logp)
            set_lora_b(self.model, None, 0.0)
            base = {k: mean_abs(score(self.model, s, 1.0, self.cfg.head_chunk)[1], s.sampler_logp) for k, s in gens.items()}
        finally:
            set_lora_b(self.model, None, 0.0)
            for name in ("smoke1", "smoke2"):
                self.server.unload_lora(name)
        worst_own = max(own.values())
        told_apart = min(cross, *base.values()) > 3 * worst_own + 0.02
        status = "FAIL" if not worst_own < 0.10 else ("PASS" if told_apart and worst_own < 0.05 else "WARN")
        self.record("lora", status, diff_vs_same_adapter=own, diff_adapter1_tokens_vs_adapter2=cross, diff_vs_base_model=base,
                    adapters_told_apart=told_apart, same_first_tokens=gens["smoke1"].ids[-48:] == gens["smoke2"].ids[-48:])

    # 5
    def check_memory(self) -> None:
        import torch

        cfg = self.cfg
        dev = next(self.model.parameters()).device
        n = cfg.max_seq_len
        g = torch.Generator().manual_seed(0)
        ids = list(self.prompt_ids) + torch.randint(1000, 100_000, (max(0, n - len(self.prompt_ids)),), generator=g).tolist()
        cls = [CLS_PROMPT] * len(self.prompt_ids)
        while len(cls) < n:                          # worst case: every token after the prompt is a loss target
            cls += [CLS_ACTION] * 1500 + [CLS_OBS_QE_VALUE] * 60
        ids, cls = ids[:n], cls[:n]
        masks = build_masks(cls, "qe_values")
        rows_a, tg_a = target_rows(masks.action)
        rows_o, tg_o = target_rows(masks.obs)
        tpos = torch.cat([tg_a, tg_o])
        seq = Seq(ids=ids, cls=cls, masks=masks, rows=torch.cat([rows_a, rows_o]), tpos=tpos,
                  is_action=torch.cat([torch.ones_like(rows_a, dtype=torch.bool), torch.zeros_like(rows_o, dtype=torch.bool)]),
                  row_cls=torch.as_tensor(cls)[tpos], sampler_logp=torch.zeros(0), truncated=False)
        lc = LossConfig(echo_weight=0.05, obs_scope="qe_values", temperature=cfg.temperature)
        w_pg, w_obs = sequence_weights([masks.n_action], [masks.n_obs], [masks.n_full_obs], lc)
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.time()
        r = seq_forward_backward(self.model, seq, 1.0, w_pg[0], w_obs[0], lc, cfg.head_chunk)
        torch.cuda.synchronize(dev)
        secs = time.time() - t0
        gn = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in trainable_params(self.model) if p.grad is not None))
        self.model.zero_grad(set_to_none=True)
        self.model.eval()
        free, total = torch.cuda.mem_get_info(dev)
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
        ok = math.isfinite(gn) and gn > 0 and math.isfinite(r["loss"]) and peak <= self.args.max_trainer_peak_gb
        self.record("memory", "PASS" if ok else "FAIL", seq_len=n, loss_rows=int(seq.rows.numel()), trainer_peak_gb=round(peak, 1), max_trainer_peak_gb=self.args.max_trainer_peak_gb, seconds=round(secs, 1),
                    grad_norm=gn, gpu_free_gb_after=round(free / 2 ** 30, 1), gpu_total_gb=round(total / 2 ** 30, 1), tokens_per_s=round(n / secs))

    # 6
    def check_loop(self) -> None:
        cfg = self.cfg
        set_lora_b(self.model, None, 0.0)
        Trainer(cfg, self.tok, self.pool, self.model, vllm_sync(self.server, cfg, self.tok)).run()
        m = [json.loads(line) for line in (Path(cfg.out_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()][0]
        keys = ("game/n", "game/n_errors", "game/reward_mean", "game/solve_rate", "game/mean_runs", "game/format_error_rate", "game/no_tool_call_rate",
                "game/truncated_turn_rate", "game/retokenized_turns", "game/mean_output_tokens", "game/max_seq_len", "loss/pg", "loss/echo",
                "obs/value_ce_t1", "policy/entropy", "policy/kl_step", "policy/sampler_drift_tempered", "policy/sampler_drift_raw",
                "opt/steps", "opt/grad_norm", "tokens/truncated_seqs", "tokens/seq_total", "mem/train_peak_gb", "time/rollout_s", "time/update_s")
        shown = {k: m.get(k) for k in keys}
        drift = min(x for x in (m.get("policy/sampler_drift_tempered"), m.get("policy/sampler_drift_raw"), math.inf) if x is not None)
        bad = [k for k in ("loss/pg", "loss/echo", "opt/grad_norm") if m.get(k) is None]
        status = "FAIL" if (bad or m.get("opt/steps") != 1.0 or m.get("game/retokenized_turns") or m.get("game/n_errors")) else ("PASS" if drift < 0.05 else "WARN")
        n = max(m.get("game/n") or 1, 1)
        self.record("loop", status, **shown, non_finite=bad,
                    rough_minutes_per_64_rollouts=round(((m.get("time/rollout_s") or 0) + (m.get("time/update_s") or 0)) * 64 / n / 60, 1))

    def run(self) -> int:
        try:
            self.setup()
            self.attempt("tokens", self.check_tokens)
            self.attempt("logprobs/truncation", self.check_logprobs_and_truncation)
            self.attempt("lora", self.check_lora)
            self.attempt("memory", self.check_memory)
            self.attempt("loop", self.check_loop)
        except Exception as exc:
            traceback.print_exc()
            self.record("setup", "FAIL", error=f"{type(exc).__name__}: {exc}"[:600])
        finally:
            if getattr(self, "server", None) is not None:
                self.server.stop()
        strict_checks = {"tokens", "logprobs", "lora"}
        failed = [r["check"] for r in self.results if r["status"] == "FAIL" or (r["status"] == "WARN" and r["check"] in strict_checks)]
        warned = [r["check"] for r in self.results if r["status"] == "WARN" and r["check"] not in strict_checks]
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps({"ok": not failed, "failed": failed, "warned": warned, "results": self.results}, indent=1, default=float), encoding="utf-8")
        print("\n" + "\n".join(f"  {r['status']:4s}  {r['check']}" for r in self.results))
        print(f"\nPREFLIGHT {'OK' if not failed else 'FAILED: ' + ', '.join(failed)}" + (f"   (warnings: {', '.join(warned)})" if warned else ""), flush=True)
        return 0 if not failed else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--vllm-bin", default="vllm")
    ap.add_argument("--out", default="runs/_env/preflight.json")
    ap.add_argument("--pool", default="", help="pool JSONL (default: a synthetic pool; the checks do not need real data)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vllm-gpus", default="")
    ap.add_argument("--vllm-gpu-frac", type=float, default=TrainConfig.vllm_gpu_frac)
    ap.add_argument("--max-seq-len", type=int, default=TrainConfig.max_seq_len)
    ap.add_argument("--pool-compounds", type=int, default=TrainConfig.pool_compounds)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--sample-tokens", type=int, default=400)
    ap.add_argument("--truncation-temperature", type=float, default=1.75, help="second sampling temperature for the top-k / top-p count")
    ap.add_argument("--truncation-samples", type=int, default=4)
    ap.add_argument("--lora-noise", type=float, default=0.05, help="std of the random LoRA B matrices of the two test adapters")
    ap.add_argument("--loop-output-tokens", type=int, default=6_000)
    ap.add_argument("--max-trainer-peak-gb", type=float, default=55.0, help="limit for check 5; 55 GB leaves room next to vLLM's 40 %% of a 98 GB card")
    return Smoke(ap.parse_args(argv)).run()


if __name__ == "__main__":
    sys.exit(main())
