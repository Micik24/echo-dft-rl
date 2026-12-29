"""CPU tests of the trainer loop, checkpoints, the forward-physics probe and the evaluator.

The trainer tests use a 2-layer Qwen3 with LoRA and scripted rollouts, so that rewards vary within
a group without a real model having to play well.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from conftest import RL, make_tiny_lm
from rl import eval as rl_eval
from rl import train as rl_train
from rl.chat import MockTokenizer
from rl.env import EpisodeSampler, GameConfig, SamplerConfig
from rl.pool import KEYS, MasterPool, make_synthetic_records
from rl.probe import baseline_means, baseline_medians, build_probe_items, flat_probe_metrics, parse_free_run, parse_single, probe_metrics, run_probe, run_probe_sampled
from rl.rollout import Generation, HFPolicy, answer_policy
from rl.train import Telemetry, TrainConfig, Trainer, dry_run, load_pool, parse_args

SPLIT_ARGS = ["--frac-val", "0.10", "--frac-test-id", "0.15"]


@pytest.fixture(params=["mock", "qwen3"])
def any_tok(request):
    return MockTokenizer() if request.param == "mock" else request.getfixturevalue("hf_tok")


@pytest.fixture()
def pool_file(tmp_path, syn_pool):
    path = tmp_path / "pool.jsonl"
    syn_pool.write_jsonl(path)
    return path


# ================================================================================================
# trainer
# ================================================================================================

def tiny_cfg(out_dir, echo_weight, iters=2, **kw) -> TrainConfig:
    base = dict(
        out_dir=str(out_dir), pool="in-memory", seed=0, echo_weight=echo_weight, iters=iters, tasks_per_iter=2, group_size=4,
        train_device="cpu", lr=2e-3, warmup_steps=3, max_grad_norm=1.0, temperature=0.8, pool_compounds=4,
        max_output_tokens=4_000, per_turn_max_tokens=400, max_turns=24, min_turn_tokens=16, max_context_tokens=8_000, max_seq_len=8_000,
        concurrency=1, probe_every=1, probe_items=2, probe_k="0,1", probe_nll_items=2, val_every=1, val_tasks=3,
        diag_seqs=2, save_rollouts=2, keep_last=5, head_chunk=96,
    )
    base.update(kw)
    return TrainConfig(**base)


def run_trainer(cfg, tok, pool, script=lambda ctx, seed: seed % 4, model_seed=0):
    """Train with scripted rollouts: ``script(ctx, seed)`` = number of wrong runs before the right one."""
    model = make_tiny_lm(tok.vocab_size, seed=model_seed)
    synced = []

    def sync_policy(it, adapter_dir):
        assert (adapter_dir / "adapter" / "adapter_model.safetensors").exists()        # the sampler gets weights that are on disk
        synced.append(it)

        def at(temperature):
            if temperature == 0.0:      # the probe decodes greedily with the model itself
                return lambda ctx, seed: HFPolicy(model, tok, temperature=0.0)
            return lambda ctx, seed: answer_policy(tok, ctx, wrong_first=script(ctx, seed))
        return at

    trainer = Trainer(cfg, tok, pool, model, sync_policy)
    trainer.run()
    return trainer, model, synced


def metrics_of(out_dir):
    return [json.loads(line) for line in (Path(out_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def adapter_of(out_dir, it):
    from safetensors.torch import load_file
    return load_file(str(Path(out_dir) / "checkpoints" / f"it{it:06d}" / "adapter" / "adapter_model.safetensors"))


def rollouts_of(out_dir, it):
    return [json.loads(line) for line in (Path(out_dir) / "rollouts" / f"it{it:06d}.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture()
def both_arms(short_prompts, tmp_path, syn_pool):
    tok = MockTokenizer()
    runs = {}
    for name, lam in (("A", 0.0), ("B", 0.05)):
        cfg = tiny_cfg(tmp_path / name, lam)
        trainer, model, synced = run_trainer(cfg, tok, syn_pool)
        runs[name] = dict(dir=tmp_path / name, metrics=metrics_of(tmp_path / name), synced=synced, cfg=cfg)
    return runs


def test_trainer_runs_both_arms_end_to_end(both_arms):
    for name, run in both_arms.items():
        m = run["metrics"]
        assert [x["iter"] for x in m] == [0, 1, 2] and m[2].get("final") is True and run["synced"] == [0, 1, 2]
        assert json.loads((run["dir"] / "checkpoints" / "latest.json").read_text()) == {"iter": 2}
        for it in (0, 1, 2):
            assert set(adapter_of(run["dir"], it))
        for x in m[:2]:
            for key in ("game/reward_mean", "game/solve_rate", "game/mean_runs", "game/format_error_rate", "game/score_0_100",
                        "loss/total", "loss/pg", "loss/echo", "loss/echo_unscaled", "policy/entropy", "policy/kl_step", "policy/kl_to_base",
                        "policy/clip_frac", "obs/ce_t1", "obs/value_ce_t1", "obs/value_top1", "opt/grad_norm", "opt/lr", "tokens/action",
                        "tokens/obs", "tokens/obs_value", "time/rollout_s", "time/update_s", "echo_weight",
                        "val/reward_mean", "val/solve_rate", "probe/k0/pressure_GPa_parse_fail", "probe/k1/band_gap_eV_baseline_mae",
                        "probe/k0/value_nll_per_token", "probe/k1/value_nll_per_token"):
                assert key in x, (name, key)
            assert x["game/n"] == 8 and x["opt/steps"] == 1.0 and x["opt/grad_norm"] > 0 and x["game/format_error_rate"] == 0.0
            assert 0 < x["game/reward_mean"] <= 1 and x["game/solve_rate"] == 1.0 and x["policy/entropy"] > 0
            assert x["tokens/obs_value"] > 0 and x["tokens/obs"] > x["tokens/obs_value"] and x["tokens/truncated_seqs"] == 0
            assert x["probe/k0/value_nll_per_token"] > 0 and math.isfinite(x["policy/kl_step"]) and x["policy/kl_step"] != 0.0
        assert m[0]["opt/lr"] < m[1]["opt/lr"]                                    # warm-up
        assert m[2]["val/n"] == 3 and "probe/k0/value_nll_per_token" in m[2] and "loss/pg" not in m[2]
        assert (run["dir"] / "rollouts" / "it000001.jsonl").exists()

    a, b = both_arms["A"]["metrics"], both_arms["B"]["metrics"]
    # Model A: the ECHO term is exactly zero in every update (and still measured)
    assert all(x["loss/echo"] == 0.0 and x["loss/echo_unscaled"] > 0 and x["loss/total"] == x["loss/pg"] for x in a[:2])
    # Model B: lambda times the same quantity
    assert all(x["loss/echo"] == pytest.approx(0.05 * x["loss/echo_unscaled"], rel=1e-5) and x["loss/echo"] > 0 for x in b[:2])
    assert all(x["loss/total"] == pytest.approx(x["loss/pg"] + x["loss/echo"], rel=1e-5, abs=1e-9) for x in b[:2])
    # before the first update the two arms are the same model on the same data
    for key in ("loss/pg", "loss/echo_unscaled", "obs/value_ce_t1", "policy/entropy", "tokens/action", "tokens/obs", "game/reward_mean",
                "probe/k0/value_nll_per_token", "adv/abs_mean"):
        assert a[0][key] == pytest.approx(b[0][key], rel=1e-6), key
    # ... and they have diverged after it
    wa, wb = adapter_of(both_arms["A"]["dir"], 1), adapter_of(both_arms["B"]["dir"], 1)
    w0a, w0b = adapter_of(both_arms["A"]["dir"], 0), adapter_of(both_arms["B"]["dir"], 0)
    assert all(torch.equal(w0a[k], w0b[k]) for k in w0a)
    assert any(not torch.equal(wa[k], w0a[k]) for k in wa) and any(not torch.allclose(wa[k], wb[k], atol=1e-7) for k in wa)


def test_both_arms_see_identical_tasks_prompts_and_seeds(both_arms):
    for it in (0, 1):
        ra, rb = rollouts_of(both_arms["A"]["dir"], it), rollouts_of(both_arms["B"]["dir"], it)
        assert len(ra) == len(rb) == 8
        for x, y in zip(ra, rb):
            for key in ("episode_id", "group", "rollout", "seed", "reward", "run_ids", "seq_len", "class_counts", "meta"):
                assert x[key] == y[key], key
        assert ra[0]["stream"]["ids"] == rb[0]["stream"]["ids"] and ra[0]["stream"]["cls"] == rb[0]["stream"]["cls"] and ra[0]["text"] == rb[0]["text"]
        assert len({r["group"] for r in ra}) == 2 and sorted(r["rollout"] for r in ra) == [0, 0, 1, 1, 2, 2, 3, 3]
        assert len({r["seed"] for r in ra}) == 8
    assert rollouts_of(both_arms["A"]["dir"], 0)[0]["episode_id"] != rollouts_of(both_arms["A"]["dir"], 1)[0]["episode_id"]
    # the saved config differs in one field only
    ca, cb = asdict(both_arms["A"]["cfg"]), asdict(both_arms["B"]["cfg"])
    assert {k for k in ca if ca[k] != cb[k]} == {"echo_weight", "out_dir"}


def test_training_games_use_only_the_train_split(short_prompts, tmp_path, syn_pool):
    """No held-out compound may appear in a training game, as the answer or as a candidate; validation and
    probe games hide a "val" compound among training compounds and never show a test compound."""
    tok = MockTokenizer()
    trainer = Trainer(tiny_cfg(tmp_path / "s", 0.05, pool_compounds=8), tok, syn_pool, make_tiny_lm(tok.vocab_size), lambda it, d: None)

    def splits_in(spec):
        return {syn_pool.by_uid[u].split for u in spec.meta["uid_of"].values()}

    seen = set()
    for it in range(8):
        jobs = trainer.train_jobs(it, lambda ctx, seed: None)
        assert len(jobs) == 8 and len({j[3] for j in jobs}) == 2
        for ctx, _make, _seed, episode_id, _g in jobs:
            assert ctx.spec.meta["split"] == "train" and syn_pool.by_uid[ctx.spec.meta["answer_uid"]].split == "train"
            assert splits_in(ctx.spec) == {"train"} and len(ctx.spec.meta["uid_of"]) >= 8
            seen.add(episode_id)
    assert len(seen) == 16                                           # new tasks every iteration
    assert trainer.val_sampler is not None and trainer.probe_sampler is not None
    for sampler in (trainer.val_sampler, trainer.probe_sampler):
        for j in range(8):
            spec = sampler.identify(j, tag="val")
            assert spec.meta["split"] == "val" and splits_in(spec) == {"train", "val"}
    assert trainer.baseline == baseline_means(syn_pool, ("train",))  # the probe's reference prediction uses training data only


@pytest.mark.parametrize("echo_weight", [0.0, 0.05])
def test_trainer_update_equals_the_dense_reference(short_prompts, tmp_path, syn_pool, echo_weight):
    """The whole path rollouts -> groups -> advantages -> weights -> chunked backward -> clip -> AdamW, against the
    dense batch loss of masking.reference_batch_loss evaluated on the saved rollouts with plain autograd."""
    from rl.masking import CLS_ACTION, OBS_SCOPES, reference_batch_loss

    tok = MockTokenizer()
    cfg = tiny_cfg(tmp_path / "r", echo_weight, iters=1, probe_every=0, val_every=0, save_rollouts=8)
    run_trainer(cfg, tok, syn_pool)
    recs, m = rollouts_of(tmp_path / "r", 0), metrics_of(tmp_path / "r")[0]
    assert len(recs) == 8 and all("stream" in r for r in recs)

    model = make_tiny_lm(tok.vocab_size, seed=0)                  # the trainer's model before its first update
    w0, w1 = adapter_of(tmp_path / "r", 0), adapter_of(tmp_path / "r", 1)
    params = {n.replace(".default", ""): q for n, q in model.named_parameters() if q.requires_grad}
    assert set(params) == set(w0) and all(torch.equal(params[k].detach(), w0[k]) for k in w0)

    lc = cfg.loss_config()
    n = max(len(r["stream"]["ids"]) for r in recs)
    ids, cls = torch.zeros(len(recs), n, dtype=torch.long), torch.zeros(len(recs), n, dtype=torch.long)
    for i, r in enumerate(recs):
        ids[i, : len(r["stream"]["ids"])] = torch.tensor(r["stream"]["ids"])
        cls[i, : len(r["stream"]["cls"])] = torch.tensor(r["stream"]["cls"])
    action = cls == CLS_ACTION
    obs = torch.zeros_like(action)
    for c in OBS_SCOPES[lc.obs_scope]:
        obs |= cls == c
    rewards = torch.tensor([r["reward"] for r in recs], dtype=torch.float64)
    adv = torch.zeros(len(recs), dtype=torch.float64)
    for g in {r["group"] for r in recs}:                           # GRPO: within the rollouts of one task
        idx = [i for i, r in enumerate(recs) if r["group"] == g]
        assert len(idx) == 4 and float(rewards[idx].std()) > 0
        adv[idx] = (rewards[idx] - rewards[idx].mean()) / (rewards[idx].std() + 1e-6)

    total, pg, echo = reference_batch_loss(model(input_ids=ids).logits, ids, action, obs, adv.float(), lc)
    assert m["loss/pg"] == pytest.approx(pg.item(), rel=1e-4, abs=1e-7) and m["loss/echo"] == pytest.approx(echo.item(), rel=1e-4, abs=1e-9)
    assert m["loss/total"] == pytest.approx(total.item(), rel=1e-4, abs=1e-7) and m["adv/abs_mean"] == pytest.approx(float(adv.abs().mean()), rel=1e-5)
    assert m["tokens/action"] == int(action.sum()) and m["tokens/obs"] == int(obs.sum())

    total.backward()
    norm = math.sqrt(sum(float(q.grad.double().pow(2).sum()) for q in params.values()))
    assert m["opt/grad_norm"] == pytest.approx(norm, rel=1e-3)
    scale = min(1.0, cfg.max_grad_norm / (norm + 1e-6))
    lr = cfg.lr / cfg.warmup_steps                                 # first warm-up step
    assert m["opt/lr"] == pytest.approx(2 * lr)                    # the scheduler has already advanced when the metrics are written
    checked = 0
    for k, q in params.items():
        g = q.grad * scale
        big = g.abs() > 1e-5                                       # AdamW's first step is lr * g / (|g| + 1e-8)
        step = w1[k] - w0[k]
        assert torch.equal(torch.sign(step[big]), -torch.sign(g[big])), k
        assert torch.allclose(step[big].abs(), torch.full_like(step[big], lr), rtol=2e-2), k
        checked += int(big.sum())
    assert checked > 500


@pytest.mark.parametrize("echo_weight", [0.0, 0.05])
def test_resume_equals_an_uninterrupted_run(short_prompts, tmp_path, syn_pool, echo_weight):
    tok = MockTokenizer()
    run_trainer(tiny_cfg(tmp_path / "straight", echo_weight, iters=3), tok, syn_pool)

    first, _, synced = run_trainer(tiny_cfg(tmp_path / "resumed", echo_weight, iters=1), tok, syn_pool)
    assert first.start_iter == 0 and synced == [0, 1]
    # a crash can leave a half-written checkpoint and an unfinished metrics line behind
    (tmp_path / "resumed" / "checkpoints" / ".tmp_it000002" / "adapter").mkdir(parents=True)
    second, _, synced = run_trainer(tiny_cfg(tmp_path / "resumed", echo_weight, iters=3), tok, syn_pool)     # a fresh process: new model object
    assert second.start_iter == 1 and synced == [1, 2, 3]

    for it in (1, 2, 3):
        a, b = adapter_of(tmp_path / "straight", it), adapter_of(tmp_path / "resumed", it)
        assert set(a) == set(b) and all(torch.allclose(a[k], b[k], atol=1e-7, rtol=1e-5) for k in a), it
    ms, mr = metrics_of(tmp_path / "straight"), metrics_of(tmp_path / "resumed")
    assert [x["iter"] for x in mr] == [0, 1, 2, 3] == [x["iter"] for x in ms]            # no duplicate lines after the resume
    for x, y in zip(ms, mr):
        for key in ("loss/pg", "loss/echo", "opt/lr", "opt/grad_norm", "game/reward_mean", "probe/k0/value_nll_per_token"):
            assert (key in x) == (key in y) and (key not in x or x[key] == pytest.approx(y[key], rel=1e-4, abs=1e-8)), (x["iter"], key)
    assert rollouts_of(tmp_path / "straight", 2)[0]["stream"]["ids"] == rollouts_of(tmp_path / "resumed", 2)[0]["stream"]["ids"]


def test_a_batch_without_reward_differences(short_prompts, tmp_path, syn_pool):
    """Every rollout of every group gets the same reward: Model A has nothing to learn from, Model B still learns the physics."""
    tok = MockTokenizer()
    same = lambda ctx, seed: 1
    run_trainer(tiny_cfg(tmp_path / "A", 0.0, iters=1, probe_every=0, val_every=0), tok, syn_pool, script=same)
    run_trainer(tiny_cfg(tmp_path / "B", 0.05, iters=1, probe_every=0, val_every=0), tok, syn_pool, script=same)
    a, b = metrics_of(tmp_path / "A")[0], metrics_of(tmp_path / "B")[0]
    assert a["adv/zero_variance_groups"] == 1.0 and a["adv/abs_mean"] == 0.0 and a["loss/pg"] == 0.0 and a["loss/echo"] == 0.0
    assert a["opt/steps"] == 0.0 and a["opt/grad_norm"] == 0.0
    assert all(torch.equal(v, adapter_of(tmp_path / "A", 1)[k]) for k, v in adapter_of(tmp_path / "A", 0).items())
    assert b["opt/steps"] == 1.0 and b["loss/pg"] == 0.0 and b["loss/echo"] > 0
    assert any(not torch.equal(v, adapter_of(tmp_path / "B", 1)[k]) for k, v in adapter_of(tmp_path / "B", 0).items())


def test_several_steps_per_batch_use_the_log_probs_from_before_the_update(short_prompts, tmp_path, syn_pool):
    tok = MockTokenizer()
    run_trainer(tiny_cfg(tmp_path / "mb", 0.05, iters=1, minibatches=2, probe_every=0, val_every=0, lr=5e-3, warmup_steps=1), tok, syn_pool)
    m = metrics_of(tmp_path / "mb")[0]
    assert m["opt/steps"] == 2.0 and m["policy/approx_kl"] != 0.0 and math.isfinite(m["loss/total"])
    one = tmp_path / "one"
    run_trainer(tiny_cfg(one, 0.05, iters=1, probe_every=0, val_every=0), tok, syn_pool)
    assert metrics_of(one)[0]["policy/approx_kl"] == 0.0 and metrics_of(one)[0]["policy/clip_frac"] == 0.0      # one step: every ratio is 1


def test_gradients_are_clipped_before_the_step(short_prompts, tmp_path, syn_pool):
    tok = MockTokenizer()
    cfg = tiny_cfg(tmp_path / "c", 0.05, iters=1, probe_every=0, val_every=0, max_grad_norm=1e-3)
    trainer = Trainer(cfg, tok, syn_pool, make_tiny_lm(tok.vocab_size),
                      lambda it, d: (lambda temperature: (lambda ctx, seed: answer_policy(tok, ctx, wrong_first=seed % 4))))
    at_step = []
    trainer.opt.register_step_pre_hook(
        lambda opt, args, kwargs: at_step.append(math.sqrt(sum(float(q.grad.double().pow(2).sum()) for q in trainer.params if q.grad is not None))))
    trainer.run()
    m = metrics_of(tmp_path / "c")[0]
    assert len(at_step) == 1 and at_step[0] == pytest.approx(1e-3, rel=1e-3)       # what the optimizer saw
    assert m["opt/grad_norm"] > 5e-3                                               # what is logged: the norm before clipping


def test_checkpoints_are_pruned_and_written_atomically(short_prompts, tmp_path, syn_pool):
    tok = MockTokenizer()
    cfg = tiny_cfg(tmp_path / "p", 0.05, iters=4, keep_last=2, keep_every=3, probe_every=0, val_every=0, save_rollouts=0)
    run_trainer(cfg, tok, syn_pool)
    kept = sorted(d.name for d in (tmp_path / "p" / "checkpoints").iterdir() if d.is_dir())
    assert kept == ["it000000", "it000003", "it000004"]                              # first, every third, the last two
    assert not list((tmp_path / "p" / "checkpoints").glob(".tmp*")) and not (tmp_path / "p" / "rollouts").exists()
    for d in kept:
        assert {"adapter_config.json", "adapter_model.safetensors"} <= {p.name for p in (tmp_path / "p" / "checkpoints" / d / "adapter").iterdir()}
        assert (tmp_path / "p" / "checkpoints" / d / "state.pt").exists()


def test_too_many_failed_rollouts_stop_the_run(short_prompts, tmp_path, syn_pool):
    tok = MockTokenizer()
    model = make_tiny_lm(tok.vocab_size)

    class Down:
        def generate(self, prompt_ids, max_tokens, seed):
            raise ConnectionError("vLLM is gone")

    trainer = Trainer(tiny_cfg(tmp_path / "x", 0.0, probe_every=0, val_every=0), tok, syn_pool, model,
                      lambda it, d: (lambda temperature: (lambda ctx, seed: Down())))
    with pytest.raises(RuntimeError, match="rollouts failed at iteration 0"):
        trainer.run()
    assert not (tmp_path / "x" / "checkpoints" / "it000001").exists()


def test_telemetry_drops_redone_iterations_and_writes_valid_json(tmp_path):
    t = Telemetry(tmp_path)
    for it in range(4):
        t.log(it, {"a": float(it), "nan": math.nan, "inf": math.inf, "nested": {"k": 1}})
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 4 and all("NaN" not in line and "Infinity" not in line for line in lines)
    assert json.loads(lines[0])["nan"] is None and json.loads(lines[0])["inf"] is None
    Telemetry(tmp_path, resume_iter=2).log(2, {"a": 20.0})
    assert [(x["iter"], x["a"]) for x in map(json.loads, (tmp_path / "metrics.jsonl").read_text().splitlines())] == [(0, 0.0), (1, 1.0), (2, 20.0)]


def test_command_line_config():
    cfg = parse_args(["--pool", "p.jsonl", "--out-dir", "runs/B", "--echo-weight", "0.05", "--no-thinking", "--obs-temperature", "1.0",
                      "--pool-compounds", "50", "--launch-vllm", "--obs-scope", "qe_values"])
    assert (cfg.echo_weight, cfg.thinking, cfg.obs_temperature, cfg.pool_compounds, cfg.launch_vllm) == (0.05, False, 1.0, 50, True)
    lc = cfg.loss_config()
    assert (lc.echo_weight, lc.obs_scope, lc.temperature, lc.t_obs, lc.reduction, lc.echo_norm) == (0.05, "qe_values", 0.8, 1.0, "sequence_mean", "selected")
    d = parse_args(["--pool", "p.jsonl"])
    assert d.echo_weight == 0.0 and d.obs_temperature is None and d.loss_config().t_obs == 0.8 and d.model == "Qwen/Qwen3-8B"
    assert (d.game_config().max_runs, d.clip_low, d.clip_high, d.minibatches, d.grad_checkpointing) == (8, 0.2, 0.2, 1, True)
    assert set(rl_train._FROZEN) <= set(asdict(d)) and "echo_weight" in rl_train._FROZEN and "out_dir" not in rl_train._FROZEN


def test_dry_run_report(syn_pool):
    cfg = TrainConfig(pool="x", tasks_per_iter=3, group_size=4, pool_compounds=8, echo_weight=0.05)
    rep = dry_run(cfg, syn_pool, MockTokenizer())
    assert rep["batch"] == {"trajectories": 12, "tasks": 3, "group_size": 4}
    assert rep["weights"]["sum_w_pg_x_n_action"] == pytest.approx(1.0) and rep["weights"]["sum_w_obs_x_n_obs"] == pytest.approx(1.0, rel=1e-3)
    assert rep["tokens"]["obs_value"] < rep["tokens"]["obs_selected"] < rep["tokens"]["full_obs"] and rep["tokens"]["action"] > 0
    assert rep["seq_len"]["min"] > rep["prompt_tokens"]["max"] and rep["loss_config"]["echo_weight"] == 0.05
    assert set(rep["splits"]) == {"train", "val", "test_id", "test_rearranged", "test_perovskite"}


def test_train_main_dry_run_and_resume_guard(hf_tok, pool_file, tmp_path, capsys):
    """The real entry point with the real Qwen3 tokenizer, up to (not including) the model."""
    args = ["--pool", str(pool_file), "--out-dir", str(tmp_path / "run"), "--tasks-per-iter", "2", "--group-size", "3", "--pool-compounds", "30", *SPLIT_ARGS]
    assert rl_train.main([*args, "--dry-run"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["batch"]["trajectories"] == 6 and 2_500 < rep["prompt_tokens"]["min"] <= rep["prompt_tokens"]["max"] < 6_000
    assert rep["tokens"]["obs_value"] > 0 and not (tmp_path / "run" / "config.json").exists()
    # an existing run directory refuses a different experiment arm
    (tmp_path / "run" / "config.json").write_text(json.dumps(asdict(parse_args([*args, "--echo-weight", "0.0"]))))
    with pytest.raises(SystemExit, match="different settings"):
        rl_train.main([*args, "--echo-weight", "0.05"])


def test_forbidden_pool_overlap_is_refused(tmp_path, syn_pool, pool_file):
    train_entry = next(e for e in syn_pool.entries if e.split == "train")
    held_out = next(e for e in syn_pool.entries if e.split == "test_perovskite")
    for name, e, ok in (("clash.jsonl", train_entry, False), ("fine.jsonl", held_out, True)):
        other = tmp_path / name
        MasterPool([e]).write_jsonl(other)
        cfg = TrainConfig(pool=str(pool_file), forbid_pool=str(other), frac_val=0.10, frac_test_id=0.15)
        if ok:
            assert len(load_pool(cfg).entries) == len(syn_pool.entries)
        else:
            with pytest.raises(SystemExit, match="refusing to train"):
                load_pool(cfg)


def test_v1_compounds_are_kept_out_of_training(bench, tmp_path):
    """--forbid-pool with the frozen Crystal-Bench v1.0 pool rejects any training pool that shares a compound with it."""
    v1 = tmp_path / "v1.jsonl"
    bench.pool.write_jsonl(v1)
    mine = tmp_path / "train.jsonl"
    recs = make_synthetic_records(30, seed=9)
    leak = bench.pool.entries[100]
    recs.append({"id": 10_000, "lattice": leak.lattice, "a": leak.a, "atoms": leak.atoms, **leak.value_dict(), "split": "train"})
    with open(mine, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with pytest.raises(SystemExit, match="refusing to train"):
        load_pool(TrainConfig(pool=str(mine), forbid_pool=str(v1)))


# ================================================================================================
# forward-physics probe
# ================================================================================================

def test_parse_predictions():
    full = ' 4.15,\n "band_gap_eV": 0.0,\n "magnetic_moment": 1.5,\n "band_width_eV": -2.0,\n "result": "no match"'
    assert parse_free_run(full) == dict(pressure_GPa=4.15, band_gap_eV=0.0, magnetic_moment=1.5, band_width_eV=-2.0)
    assert parse_free_run(' -3,\n "band_gap_eV": 1e1,\n "band_width_eV":2') == dict(pressure_GPa=-3.0, band_gap_eV=10.0, magnetic_moment=None, band_width_eV=2.0)
    assert parse_free_run("I think it is about four") == {k: None for k in KEYS}
    assert parse_free_run(' 1e999,\n "band_gap_eV": NaN') == {k: None for k in KEYS}
    assert parse_single(" 12.5,\n") == 12.5 and parse_single("-0.25") == -0.25 and parse_single(" 7\n") == 7.0
    assert parse_single(" twelve,") is None and parse_single(" 4.15 GPa") is None and parse_single("") is None


def test_probe_items(any_tok, syn_pool):
    tok = any_tok
    sampler = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=10, answer_splits=("val",), distractor_splits=("train",), min_answer_split_frac=0.25, seed="p"))
    items = build_probe_items(sampler, tok, GameConfig.training(), n_items=4, k_values=(0, 1, 3))
    assert [(it.index, it.k) for it in items] == [(i, k) for i in range(4) for k in (0, 1, 3)]
    again = build_probe_items(sampler, tok, GameConfig.training(), n_items=4, k_values=(0, 1, 3))
    assert [it.prompt_ids for it in again] == [it.prompt_ids for it in items]              # deterministic
    by_index: dict[int, dict[int, object]] = {}
    for it in items:
        by_index.setdefault(it.index, {})[it.k] = it
        target = syn_pool.by_uid[it.meta["target_uid"]]
        assert target.split == "val" and it.truth == target.value_dict()
        prompt = tok.decode(it.prompt_ids)
        assert prompt.endswith('<tool_response>\n{\n "id": %d,\n "pressure_GPa":' % it.meta["target_id"])
        assert prompt.count("<tool_response>") == it.k + 1 == len(it.meta["context_ids"]) + 1 and it.meta["target_id"] not in it.meta["context_ids"]
        assert it.stream.ids[: len(it.prompt_ids)] == it.prompt_ids                      # the prompt is a prefix of the true sequence
        tail = tok.decode(it.stream.ids[len(it.prompt_ids):])
        assert parse_free_run(tail) == it.truth and '"result": "no match"' in tail       # the probed crystal is never the game's answer
        for n, key in enumerate(KEYS):
            tf = tok.decode(it.tf_prompt_ids[key])
            assert tf.endswith(f' "{key}":') and it.stream.ids[: len(it.tf_prompt_ids[key])] == it.tf_prompt_ids[key]
            assert all(f' "{k}": {json.dumps(it.truth[k])},\n' in tf[len(prompt) - 20:] for k in KEYS[:n])
            assert parse_single(tok.decode(it.stream.ids[len(it.tf_prompt_ids[key]):][:14])) == it.truth[key]
        assert [vs.key for vs in it.target_spans] == list(KEYS)
        assert [float(tok.decode(it.stream.ids[vs.start:vs.end])) for vs in it.target_spans] == [it.truth[k] for k in KEYS]
        assert len(it.stream.value_spans) == 4 * (it.k + 1)
    for group in by_index.values():        # nested contexts: k=3 extends k=1 extends k=0
        assert group[1].meta["context_ids"] == group[3].meta["context_ids"][:1] and group[0].meta["context_ids"] == []
        n0 = group[0].stream.segments[0].end
        assert group[0].prompt_ids[:n0] == group[1].prompt_ids[:n0] == group[3].prompt_ids[:n0]
        assert len({it.meta["target_id"] for it in group.values()}) == 1 and len({json.dumps(it.truth) for it in group.values()}) == 1


def test_probe_scoring_with_known_answers(mock_tok, syn_pool):
    tok = mock_tok
    sampler = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=10, answer_splits=("test_id",), distractor_splits=("train",), min_answer_split_frac=0.25, seed="p"))
    items = build_probe_items(sampler, tok, GameConfig.training(), n_items=6, k_values=(0, 2))
    base = baseline_means(syn_pool, ("train",))
    train = [e for e in syn_pool.entries if e.split == "train"]
    assert base["pressure_GPa"] == pytest.approx(sum(e.values[0] for e in train) / len(train))
    truth_of = {}
    for it in items:
        truth_of[tuple(it.prompt_ids)] = it.stream.ids[len(it.prompt_ids):]
        for key in KEYS:
            truth_of[tuple(it.tf_prompt_ids[key])] = it.stream.ids[len(it.tf_prompt_ids[key]):]

    class Oracle:           # "generates" the true continuation
        def generate(self, prompt_ids, max_tokens, seed):
            return Generation(list(truth_of[tuple(prompt_ids)][:max_tokens]), None, "length")

    class Mute:
        def generate(self, prompt_ids, max_tokens, seed):
            return Generation(tok.encode(" I cannot know that.") + [tok.im_end_id], None, "stop")

    for mode in ("free", "teacher_forced"):
        preds = run_probe(items, Oracle(), tok, mode=mode, concurrency=4)
        assert preds == [it.truth for it in items]
        m = probe_metrics(items, preds, base)
        assert set(m["by_k"]) == {"0", "2"} and m["n_items"] == 12
        for row in m["by_k"].values():
            assert row["n"] == 6 and row["all_four_parsed"] == 1.0 and row["metal_vs_insulator_acc"] == 1.0 and row["magnetic_acc"] == 1.0
            for key in KEYS:
                assert row[key]["mae"] == 0.0 and row[key]["parse_fail"] == 0.0 and row[key]["skill"] == 1.0 and row[key]["baseline_mae"] > 0
    with pytest.raises(ValueError):
        run_probe(items, Oracle(), tok, mode="guess")

    silent = probe_metrics(items, run_probe(items, Mute(), tok, concurrency=1), base)
    for row in silent["by_k"].values():
        assert row["all_four_parsed"] == 0.0 and math.isnan(row["metal_vs_insulator_acc"])
        for key in KEYS:           # not answering is scored as the mean prediction, never better
            assert math.isnan(row[key]["mae"]) and row[key]["parse_fail"] == 1.0 and row[key]["skill"] == pytest.approx(0.0)
            assert row[key]["mae_imputed"] == pytest.approx(row[key]["baseline_mae"])

    off = [{**it.truth, "pressure_GPa": it.truth["pressure_GPa"] + 2.0, "band_gap_eV": None} for it in items]
    m = probe_metrics(items, off, base)
    assert m["by_k"]["0"]["pressure_GPa"]["mae"] == pytest.approx(2.0) and m["by_k"]["0"]["band_gap_eV"]["parse_fail"] == 1.0
    assert m["by_k"]["0"]["magnetic_moment"]["mae"] == 0.0 and m["by_k"]["0"]["all_four_parsed"] == 0.0
    flat = flat_probe_metrics(m)
    assert flat["probe/k0/pressure_GPa_mae"] == pytest.approx(2.0) and "probe/k2/band_width_eV_skill" in flat and "probe/k2/magnetic_acc" in flat


def test_probe_median_baseline_copy_rates_and_sampled_median(mock_tok, syn_pool, tmp_path, pool_file):
    import hashlib, statistics as st

    tok = mock_tok
    sampler = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=10, answer_splits=("test_id",), distractor_splits=("train",), min_answer_split_frac=0.25, seed="p"))
    items = build_probe_items(sampler, tok, GameConfig.training(), n_items=6, k_values=(0, 2))

    # 1. answer_values & context_values are recorded with zero change to prompt_ids / tf_prompt_ids
    for it in items:
        assert set(it.meta["answer_values"]) == set(KEYS)
        assert len(it.meta["context_values"]) == it.k
        assert it.stream.ids[: len(it.prompt_ids)] == it.prompt_ids
        for key in KEYS:
            assert it.stream.ids[: len(it.tf_prompt_ids[key])] == it.tf_prompt_ids[key]
    # Re-building with the same sampler produces identical token ids (deterministic, no extra rng draws)
    items2 = build_probe_items(sampler, tok, GameConfig.training(), n_items=6, k_values=(0, 2))
    assert [it.prompt_ids for it in items] == [it.prompt_ids for it in items2]
    assert [it.tf_prompt_ids for it in items] == [it.tf_prompt_ids for it in items2]
    assert hashlib.sha256(json.dumps([it.prompt_ids for it in items]).encode()).hexdigest() == hashlib.sha256(json.dumps([it.prompt_ids for it in items2]).encode()).hexdigest()

    # 2. baseline_medians & skill_vs_median leave baseline_means / mae_imputed untouched
    means = baseline_means(syn_pool, ("train",))
    meds = baseline_medians(syn_pool, ("train",))
    train = [e for e in syn_pool.entries if e.split == "train"]
    for i, key in enumerate(KEYS):
        assert meds[key] == pytest.approx(st.median(e.values[i] for e in train))
    m_med = probe_metrics(items, [dict(meds) for _ in items], means, median_baseline=meds)
    m_plain = probe_metrics(items, [dict(meds) for _ in items], means)
    for k_str, row in m_med["by_k"].items():
        for key in KEYS:
            if row[key]["median_baseline_mae"] > 0:
                assert row[key]["skill_vs_median"] == pytest.approx(0.0)
            else:
                assert math.isnan(row[key]["skill_vs_median"])
            assert row[key]["baseline_mae"] == pytest.approx(m_plain["by_k"][k_str][key]["baseline_mae"])
            assert row[key]["mae_imputed"] == pytest.approx(m_plain["by_k"][k_str][key]["mae_imputed"])

    # 2b. Standalone eval_probe_nll matches dense log-softmax on target spans
    from rl.eval_probe_nll import score_items_nll
    tiny = make_tiny_lm(tok.vocab_size, seed=7)
    nll_res = score_items_nll(tiny, items[:2], head_chunk=8)
    assert nll_res["n_items"] == 2 and nll_res["by_k"]["0"]["value_nll_per_token"] > 0
    it0 = items[0]
    ids = torch.tensor([it0.stream.ids], dtype=torch.long)
    with torch.no_grad():
        lg = tiny(input_ids=ids).logits[0]
    ref_nlls = []
    for vs in it0.target_spans:
        for p in range(vs.start, vs.end):
            ref_nlls.append(float(-torch.log_softmax(lg[p - 1].float(), -1)[it0.stream.ids[p]]))
    assert nll_res["items"][0]["value_nll_per_token"] == pytest.approx(sum(ref_nlls) / len(ref_nlls), rel=1e-5)

    # 3. copy_answer_rate & copy_context_rate detect verbatim copying
    copy_ans = [dict(it.meta["answer_values"]) for it in items]
    mc = probe_metrics(items, copy_ans, means, median_baseline=meds)
    for row in mc["by_k"].values():
        for key in KEYS:
            assert row[key]["copy_answer_rate"] == pytest.approx(1.0)
    k2_items = [it for it in items if it.k == 2]
    copy_ctx = [dict(it.meta["context_values"][0]) for it in k2_items]
    mc2 = probe_metrics(k2_items, copy_ctx, means, median_baseline=meds)
    for key in KEYS:
        assert mc2["by_k"]["2"][key]["copy_context_rate"] == pytest.approx(1.0)

    # 4. run_probe_sampled: deterministic fixed seeds & recovers median under bimodal draws
    class BimodalPolicy:
        def generate(self, prompt_ids, max_tokens, seed):
            # 30% mode at 1.0, 40% at 6.0, 30% at 12.0 -> greedy mode could pick 1.0, median is 6.0
            vals = [1.0, 1.0, 1.0, 6.0, 6.0, 6.0, 6.0, 12.0, 12.0, 12.0]
            v = vals[seed % len(vals)]
            return Generation(tok.encode(f" {v}") + [tok.im_end_id], None, "stop")

    med_preds_1, raw_1 = run_probe_sampled(items[:2], BimodalPolicy(), tok, mode="teacher_forced", n_samples=25, concurrency=2)
    med_preds_2, raw_2 = run_probe_sampled(items[:2], BimodalPolicy(), tok, mode="teacher_forced", n_samples=25, concurrency=2)
    assert med_preds_1 == med_preds_2 and raw_1 == raw_2
    assert all(len(raw_1[0][k]) == 25 for k in KEYS)
    assert all(med_preds_1[0][k] == pytest.approx(6.0) for k in KEYS)

    # 5. rl.eval probe with --probe-n-samples saves probe.json AND probe_sampled.json labeled added_after_step=40
    out = tmp_path / "ev_probe_samp"
    assert rl_eval.main(eval_args(out, pool_file, "probe", "--k", "0,2", "--probe-n-samples", "5", "--probe-sample-k", "0")) == 0
    greedy = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    samp = json.loads((out / "probe_sampled.json").read_text(encoding="utf-8"))
    assert "baseline_medians" in greedy and samp["added_after_step"] == 40 and samp["k"] == [0] and samp["n_samples"] == 5
    first_item = json.loads((out / "probe_test_id_items.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "answer_values" in first_item["meta"] and "context_values" in first_item["meta"]
    first_samp = json.loads((out / "probe_test_id_sampled.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(first_samp["samples"]["pressure_GPa"]) == 5


# ================================================================================================
# evaluator
# ================================================================================================

def eval_args(out, pool_file, *extra):
    return [*extra, "--out-dir", str(out), "--pool", str(pool_file), "--policy", "random", "--tokenizer", "mock", "--concurrency", "2",
            "--n-tasks", "6", "--n-items", "4", "--pool-compounds", "8", "--save-streams", "1", *SPLIT_ARGS]


def test_eval_rungs_probe_and_design_with_a_random_policy(tmp_path, pool_file, syn_pool):
    out = tmp_path / "ev"
    assert rl_eval.main(eval_args(out, pool_file, "all", "--k", "0,2", "--n-samples", "2")) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"rungs", "probe", "design"}

    assert set(summary["rungs"]) == {"id", "rearranged", "perovskite"}
    for rung, split in rl_eval.RUNGS.items():
        r = summary["rungs"][rung]
        assert r["n"] == 12 and r["n_tasks"] == 6 and r["n_errors"] == 0 and 0 <= r["score_0_100"] <= 100
        assert r["score_0_100"] == pytest.approx((9 - r["mean_runs"]) * 100 / 8) and r["format_error_rate"] == 0.0
        assert set(r["ci"]) == {"mean_runs_ci95", "score_ci95", "solved_pct_ci95"}
        assert r["ci"]["score_ci95"][0] - 0.06 <= r["score_0_100"] <= r["ci"]["score_ci95"][1] + 0.06
        assert sum(v["n"] for v in r["by_structure"].values()) == 12 == sum(v["n"] for v in r["by_magnet"].values())
        assert set(r["by_magnet"]) <= {"nonmagnetic", "weak_magnet", "strong_magnet"} and r["weak_magnet_max_muB"] == 0.5
        episodes = [json.loads(line) for line in (out / f"rung_{rung}_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(episodes) == 12 and "stream" in episodes[0] and "stream" not in episodes[1]
        assert all(e["meta"]["split"] == split and "uid_of" not in e["meta"] for e in episodes)
        assert all(syn_pool.by_uid[e["meta"]["answer_uid"]].split == split for e in episodes)
    assert summary["rungs"]["perovskite"]["by_structure"].keys() == {"perovskite"}

    probe = summary["probe"]
    assert probe["k"] == [0, 2] and set(probe["splits"]) == {"test_id", "test_rearranged", "test_perovskite"}
    for split, m in probe["splits"].items():       # the stand-in "model" predicts the training mean: skill is exactly zero
        assert m["n_items"] == 8 and all(m["by_k"][k][key]["skill"] == pytest.approx(0.0) for k in ("0", "2") for key in KEYS)
        assert len((out / f"probe_{split}_items.jsonl").read_text(encoding="utf-8").splitlines()) == 8

    for rung in rl_eval.RUNGS:
        d = summary["design"][rung]
        assert d["n"] == 12 and d["mean_matching_inputs"] >= 1 and d["mean_pool_inputs"] > d["mean_matching_inputs"]
    # same seed, same result
    assert rl_eval.main(eval_args(tmp_path / "ev2", pool_file, "rungs", "--n-samples", "2")) == 0
    assert json.loads((tmp_path / "ev2" / "rungs.json").read_text())["id"]["mean_runs"] == summary["rungs"]["id"]["mean_runs"]


def test_magnet_classes():
    assert [rl_eval.magnet_class(m, 0.5) for m in (0.0, 0.004, 0.01, 0.49, 0.5, 3.0, -0.2)] == \
        ["nonmagnetic", "nonmagnetic", "weak_magnet", "weak_magnet", "strong_magnet", "strong_magnet", "weak_magnet"]


def _fake_v1(tmp_path, pool, n_tasks=5):
    """inputs.csv + results.jsonl + answers.json in the Crystal-Bench layout, built from a synthetic pool."""
    inputs, results, answers = tmp_path / "inputs.csv", tmp_path / "results.jsonl", tmp_path / "answers.json"
    with open(inputs, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "lattice", "a_angstrom", "atoms"])
        for e in pool.entries:
            w.writerow([e.uid, e.lattice, f"{e.a:.3f}", e.atoms])
    with open(results, "w", encoding="utf-8", newline="\n") as f:
        for r in pool.to_records():
            f.write(json.dumps({**r, "split": None}) + "\n")
    picks = [pool.entries[7 * i + 3] for i in range(n_tasks)]
    ans = [{"task": ("control-%02d" if i == 0 else "crystal-%02d") % i, "name": f"n{i}", "id": e.uid, "level": "hard" if i % 2 else "easy", "structure": e.structure,
            "version": e.version, "atoms": [[p.split()[0], [float(x) for x in p.split()[1:]]] for p in e.atoms.split("; ")], "a": e.a, **e.value_dict()}
           for i, e in enumerate(picks)]
    answers.write_text(json.dumps(ans), encoding="utf-8")
    return inputs, results, answers, ans


def test_eval_v1_writes_the_harbor_layout(tmp_path, syn_pool):
    inputs, results, answers, ans = _fake_v1(tmp_path, syn_pool)
    out = tmp_path / "ev"
    args = ["v1", "--out-dir", str(out), "--v1-inputs", str(inputs), "--v1-results", str(results), "--v1-answers", str(answers), "--policy", "random",
            "--tokenizer", "mock", "--concurrency", "1", "--job-name", "v1-job", "--v1-pool-compounds", "6", "--max-context-tokens", "200000"]
    assert rl_eval.main(args) == 0
    s = json.loads((out / "v1.json").read_text(encoding="utf-8"))
    assert s["n"] == 5 and s["reduced_pool_compounds"] == 6 and set(s["by_split"]) == {"control", "main"} and s["by_split"]["control"]["n"] == 1
    assert set(s["by_level"]) == {"easy", "hard"} and sum(v["n"] for v in s["by_magnet"].values()) == 5 and s["prompt_tokens"] > 1000
    for x in ans:
        d = out / "v1-job" / f"{x['task']}__rl"
        det = json.loads((d / "verifier" / "details.json").read_text())
        res = json.loads((d / "result.json").read_text())
        traj = json.loads((d / "agent" / "trajectory.json").read_text())
        assert set(det) == {"runs", "solved", "ids", "max_runs", "events", "sig"} and det["runs"] == len(det["ids"]) == len(set(det["ids"])) <= 8
        assert det["solved"] == (x["id"] in det["ids"]) and (not det["solved"] or det["ids"][-1] == x["id"])       # original ids are kept
        assert res["task_name"] == x["task"] and res["agent_result"]["n_output_tokens"] > 0 and res["exception_info"] is None
        assert traj["schema_version"] == "ATIF-v1.0-crystals-api" and traj["steps"][0]["source"] == "user"
        assert traj["final_metrics"]["termination_reason"] in ("solved", "max_runs")
        assert sum(len(st["tool_calls"]) for st in traj["steps"][1:]) == det["runs"]
    # the main / control filters
    assert rl_eval.main([*args[:2], str(tmp_path / "ev_main"), *args[3:], "--v1-split", "main"]) == 0
    assert json.loads((tmp_path / "ev_main" / "v1.json").read_text())["n"] == 4


def test_eval_v1_output_is_scored_by_the_benchmark_scorer(bench, tmp_path):
    """Four frozen v1.0 tasks, full 413-compound prompt, random guesses; benchmark/crystals/score.py reads the result."""
    out = tmp_path / "ev"
    assert rl_eval.main(["v1", "--out-dir", str(out), "--v1-inputs", str(bench.inputs), "--v1-results", str(bench.results), "--v1-answers", str(bench.answers),
                         "--policy", "random", "--tokenizer", "mock", "--concurrency", "2", "--job-name", "v1-rl-test", "--limit", "4",
                         "--max-context-tokens", "400000", "--n-samples", "2"]) == 0
    mine = json.loads((out / "v1.json").read_text(encoding="utf-8"))
    assert mine["n"] == 8 and mine["n_tasks"] == 4 and mine["reduced_pool_compounds"] is None

    answers, secrets = bench.score.load_answers_and_secrets(bench.answers, None)
    rows = bench.score.collect_rows("v1-rl-test", out, answers, {})
    theirs = bench.score.summarize_rows(rows)
    assert len(rows) == 8 and theirs["n_scored"] == 8 and theirs["n_unique_games"] == 4 and theirs["max_runs"] == 8
    assert theirs["integrity_issues"] == [] and theirs["suspicious_trials"] == [] and {r["sig_status"] for r in rows} == {"UNSIGNED_OK"}
    assert theirs["mean_runs"] == round(mine["mean_runs"], 2) and theirs["score_0_100"] == round(mine["score_0_100"], 1)
    assert theirs["solved_pct"] == round(100 * mine["solve_rate"], 1) and theirs["ci"]
    assert all(r["agent"] == "rl.eval:random" and r["model"] == "local/base" and r["tool_counts"].get("qe_run", 0) >= r["runs"] for r in rows)
    # the task in the saved trajectory is the frozen task prompt
    first = sorted((out / "v1-rl-test").iterdir())[0]
    task = json.loads((first / "agent" / "trajectory.json").read_text(encoding="utf-8"))["steps"][0]["message"]
    assert task == bench.api.build_task_prompt(answers[first.name.split("__")[0]], 8)


# ================================================================================================
# GPU preflight helpers (the part of rl/gpu_smoke.py that can run on a CPU)
# ================================================================================================

def test_truncation_test_catches_hidden_top_k_and_top_p():
    from rl.gpu_smoke import truncation_stats, truncation_verdict

    g = torch.Generator().manual_seed(0)
    t = 0.8
    logits = torch.randn(600, 300, generator=g) * 2.5
    p = torch.softmax(logits / t, -1)

    def sample(probs):
        return torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=g).squeeze(-1)

    honest = truncation_stats(logits, sample(p), t)
    assert truncation_verdict(honest) == {"top_k": "PASS", "top_p": "PASS"}
    for name in ("top_k", "top_p"):          # observed tail counts agree with the expected ones
        exp, obs = honest[f"expected_outside_{name}"], honest[f"outside_{name}"]
        assert exp > 10 and abs(obs - exp) < 5 * math.sqrt(exp), (name, exp, obs)
    assert honest["n"] == 600

    sp, order = p.sort(-1, descending=True)
    topk = torch.zeros_like(p).scatter(-1, order[:, :20], sp[:, :20])
    stats_k = truncation_stats(logits, sample(topk), t)
    assert stats_k["outside_top_k"] == 0 and truncation_verdict(stats_k)["top_k"] == "FAIL"

    keep = (sp.cumsum(-1) - sp) < 0.95
    topp = torch.zeros_like(p).scatter(-1, order, sp * keep)
    stats_p = truncation_stats(logits, sample(topp), t)
    assert stats_p["outside_top_p"] == 0 and truncation_verdict(stats_p)["top_p"] == "FAIL"

    # too few tokens to tell: inconclusive, never a silent pass
    few = truncation_stats(logits[:3], sample(p[:3]), t)
    assert set(truncation_verdict(few, min_expected=50.0).values()) == {"WARN"}
    # a peaked distribution sampled greedily has no tail to miss
    peak = logits.argmax(-1)
    sharp = truncation_stats(torch.nn.functional.one_hot(peak, 300).float() * 100, peak, t)
    assert sharp["outside_top_k"] == 0 == sharp["outside_top_p"] and sharp["expected_outside_top_p"] < 1e-6
    assert set(truncation_verdict(sharp).values()) == {"WARN"}


def test_preflight_scoring_helpers_agree_with_the_sampler(short_prompts, mock_tok):
    from rl.gpu_smoke import action_logit_chunks, mean_abs, score, seq_from_generation, set_lora_b

    tok = mock_tok
    model = make_tiny_lm(tok.vocab_size, seed=3)
    prompt = tok.encode("<|im_start|>user\nIdentify the hidden input.<|im_end|>\n<|im_start|>assistant\n")
    t = 0.8
    gen = HFPolicy(model, tok, temperature=t).generate(prompt, 40, seed=5)
    seq = seq_from_generation(prompt, gen.token_ids, gen.logprobs)
    assert seq.masks.n_action == len(gen.token_ids) and seq.masks.n_obs == 0 and seq.ids[: len(prompt)] == prompt
    assert seq.rows.tolist() == [len(prompt) - 1 + i for i in range(len(gen.token_ids))]
    lp_t, lp_1 = score(model, seq, t, head_chunk=16)
    assert mean_abs(lp_t, seq.sampler_logp) < 1e-4 < mean_abs(lp_1, seq.sampler_logp)        # HFPolicy reports tempered log-probs
    rows = [(lg, tg) for lg, tg in action_logit_chunks(model, seq, chunk=7)]
    logits, targets = torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])
    assert targets.tolist() == gen.token_ids
    assert torch.allclose(torch.log_softmax(logits / t, -1).gather(-1, targets[:, None])[:, 0], lp_t, atol=1e-5)
    # a missing sampler log-prob is skipped, not treated as zero
    holes = seq_from_generation(prompt, gen.token_ids, [None] + list(gen.logprobs[1:]))
    assert math.isnan(float(holes.sampler_logp[0])) and mean_abs(lp_t, holes.sampler_logp) < 1e-4
    assert math.isnan(mean_abs(lp_t, seq_from_generation(prompt, gen.token_ids).sampler_logp))

    # set_lora_b(None) turns the adapter into the base model; a seed gives a reproducible different model
    set_lora_b(model, None, 0.0)
    zero = score(model, seq, 1.0, 16)[1]
    with model.disable_adapter():
        base = score(model, seq, 1.0, 16)[1]
    assert torch.allclose(zero, base, atol=1e-6)
    set_lora_b(model, 1, 0.05)
    one = score(model, seq, 1.0, 16)[1]
    set_lora_b(model, 2, 0.05)
    two = score(model, seq, 1.0, 16)[1]
    set_lora_b(model, 1, 0.05)
    assert torch.equal(score(model, seq, 1.0, 16)[1], one) and mean_abs(one, two) > 1e-3 and mean_abs(one, base) > 1e-3


def test_preflight_command_line_defaults():
    from rl import gpu_smoke

    smoke = gpu_smoke.Smoke(argparse_ns := __import__("argparse").Namespace(
        out="x/preflight.json", pool="", model="Qwen/Qwen3-8B", port=8000, vllm_bin="/v/bin/vllm", vllm_gpu_frac=0.4, vllm_gpus="",
        max_seq_len=26_000, pool_compounds=40, loop_output_tokens=6_000, samples=6, sample_tokens=400, lora_noise=0.02))
    cfg = smoke.cfg
    assert (cfg.echo_weight, cfg.iters, cfg.tasks_per_iter, cfg.group_size, cfg.vllm_bin) == (0.05, 1, 2, 4, "/v/bin/vllm")
    assert Path(cfg.out_dir).name == "loop" and Path(cfg.out_dir).parent.name == "preflight_work" and argparse_ns.pool == ""
    assert cfg.loss_config().temperature == TrainConfig().temperature and cfg.max_seq_len == TrainConfig().max_seq_len


# ================================================================================================
# shell script and hygiene
# ================================================================================================

def test_setup_script_is_valid_bash_and_never_rents_or_prints_secrets():
    script = RL / "setup_gpu.sh"
    text = script.read_text(encoding="utf-8")
    assert "\r" not in text and text.startswith("#!/usr/bin/env bash")
    bash = shutil.which("bash")
    if bash:
        r = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    for forbidden in ("vastai create", "create instance", "vastai search", "set api-key", "cat \"$VAST", "echo \"$VAST_API_KEY", "set -x"):
        assert forbidden not in code, forbidden
    assert "vastai stop instance" in code and "timeout" in code and "rsync" in code


def test_test_run_leaves_no_files_outside_rl():
    import sys

    assert sys.dont_write_bytecode                           # no .pyc next to the benchmark sources we import
    assert not (RL.parent / ".pytest_cache").exists()        # pytest's cache lives in rl/ (pytest.ini)
