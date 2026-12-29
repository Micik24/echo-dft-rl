"""Evaluator: pilot rungs, frozen Crystal-Bench v1.0, recalibration probe, design-window tasks.

    python -m rl.eval rungs  --pool POOL.jsonl --served-model itNNN --out-dir evals/A      # ID / rearranged / perovskite
    python -m rl.eval probe  --pool POOL.jsonl --served-model itNNN --out-dir evals/A      # MAE vs k = 0..4
    python -m rl.eval design --pool POOL.jsonl --served-model itNNN --out-dir evals/A      # zero-shot design window
    python -m rl.eval v1     --v1-inputs .../inputs.csv --v1-results .../results.jsonl --v1-answers .../answers.json \\
                             --served-model itNNN --out-dir evals/A                         # 50 frozen tasks, Harbor layout
    python -m rl.eval all    ...                                                            # the first three (+ v1 if paths are given)

``--served-model`` is the model name on the vLLM server ("base" or a loaded LoRA adapter);
``--lora DIR`` loads an adapter directory into the server first under that name.
``--policy random`` replaces the model with a random-guess baseline and needs no GPU.

The three rungs
  id           answers from ``test_id``          new compounds of crystal kinds seen in training
  rearranged   answers from ``test_rearranged``  atoms on another structure's sites (held out as a kind)
  perovskite   answers from ``test_perovskite``  a structure family that was never in training
Candidate pools mix held-out compounds with training compounds (``--heldout-frac``).

Crystal-Bench v1.0 uses the full 413-compound table and the original ids. Its prompt is about
33.7k Qwen3 tokens, so the server must run with ``--max-model-len 40960`` and very little room is
left for the game itself; see README.md. Results are written in the layout that
``benchmark/crystals/score.py`` reads.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .chat import HFTokenizer, MockTokenizer, TokenizerLike
from .env import EpisodeSampler, EpisodeSpec, GameConfig, SamplerConfig, TaskContext, full_pool_spec
from .pool import KEYS, MasterPool, SplitRule
from .probe import baseline_means, baseline_medians, build_probe_items, probe_metrics, run_probe, run_probe_sampled
from .rollout import Policy, RolloutConfig, Trajectory, VLLMPolicy, VLLMServer, derive_seed, random_guess_policy, run_batch, summarize, trajectory_record, write_harbor_trial

RUNGS = {"id": "test_id", "rearranged": "test_rearranged", "perovskite": "test_perovskite"}


# --- shared helpers ----------------------------------------------------------------------------

def bootstrap_ci(by_task: dict[str, list[Trajectory]], n_boot: int = 5000, seed: int = 20261217) -> dict[str, list[float]]:
    """Task-clustered bootstrap 95% CIs (same scheme and seed as benchmark/crystals/score.py)."""
    names = sorted(by_task)
    if len(names) < 2:
        return {}
    max_r = by_task[names[0]][0].max_runs
    task_runs = {n: st.mean(t.effective_runs for t in by_task[n]) for n in names}
    task_solved = {n: st.mean(1.0 if t.solved else 0.0 for t in by_task[n]) for n in names}
    rng = random.Random(seed)
    means, scores, solveds = [], [], []
    k = len(names)
    for _ in range(n_boot):
        pick = [names[rng.randrange(k)] for _ in range(k)]
        mr = st.mean(task_runs[n] for n in pick)
        means.append(mr)
        scores.append((max_r + 1.0 - mr) * 100.0 / max_r)
        solveds.append(100.0 * st.mean(task_solved[n] for n in pick))
    means.sort(), scores.sort(), solveds.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    return {"mean_runs_ci95": [round(means[lo], 2), round(means[hi], 2)], "score_ci95": [round(scores[lo], 1), round(scores[hi], 1)],
            "solved_pct_ci95": [round(solveds[lo], 1), round(solveds[hi], 1)]}


def breakdown(trajs: Sequence[Trajectory], key: Callable[[Trajectory], str]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Trajectory]] = {}
    for t in trajs:
        if t.error is None:
            groups.setdefault(str(key(t)), []).append(t)
    out = {}
    for g, ts in sorted(groups.items()):
        s = summarize(ts)
        out[g] = {"n": s["n"], "score_0_100": round(s["score_0_100"], 1), "solve_rate": round(s["solve_rate"], 3), "mean_runs": round(s["mean_runs"], 2),
                  "first_run_rate": round(s["first_run_rate"], 3)}
    return out


def magnet_class(m: float, weak_max: float) -> str:
    """nonmagnetic (|M| < 0.005) | weak_magnet (below ``weak_max`` muB) | strong_magnet."""
    if abs(m) < 0.005:
        return "nonmagnetic"
    return "weak_magnet" if abs(m) < weak_max else "strong_magnet"


def report(trajs: Sequence[Trajectory], weak_magnet_max: float = 0.5) -> dict[str, Any]:
    by_task: dict[str, list[Trajectory]] = {}
    for t in trajs:
        if t.error is None:
            by_task.setdefault(t.group, []).append(t)
    s = summarize(trajs)
    s["n_tasks"] = len(by_task)
    s["ci"] = bootstrap_ci(by_task) if by_task else {}
    s["by_structure"] = breakdown(trajs, lambda t: t.meta.get("structure", ""))
    s["by_version"] = breakdown(trajs, lambda t: t.meta.get("version", ""))
    s["by_klass"] = breakdown(trajs, lambda t: t.meta.get("klass", ""))
    # magnetism of the hidden answer (identification) or of the anchor crystal (design window)
    s["by_magnet"] = breakdown([t for t in trajs if "values" in t.meta], lambda t: magnet_class(t.meta["values"]["magnetic_moment"], weak_magnet_max))
    s["weak_magnet_max_muB"] = weak_magnet_max
    return s


class Runner:
    """Holds the tokenizer, budgets and policy choice shared by all sub-commands."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.tok: TokenizerLike = MockTokenizer() if args.tokenizer == "mock" else HFTokenizer.from_pretrained(args.tokenizer)
        self.game_cfg = GameConfig(max_runs=args.max_runs, max_output_tokens=args.max_output_tokens, per_turn_max_tokens=args.per_turn_max_tokens,
                                   max_turns=args.max_turns, min_turn_tokens=args.min_turn_tokens)
        self.rollout_cfg = RolloutConfig(enable_thinking=args.thinking, max_context_tokens=args.max_context_tokens)
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        if args.policy == "vllm":
            server = VLLMServer(args.vllm_url)
            server.wait_ready(args.wait_s)
            if args.lora:
                server.load_lora(args.served_model, str(Path(args.lora).resolve()))

    def policy(self, ctx: TaskContext, seed: int, temperature: float | None = None) -> Policy:
        a = self.args
        if a.policy == "random":
            return random_guess_policy(self.tok, ctx, seed)
        return VLLMPolicy(a.vllm_url, a.served_model, self.tok, temperature=a.temperature if temperature is None else temperature)

    def play(self, specs: Sequence[EpisodeSpec], tag: str) -> list[Trajectory]:
        a = self.args
        jobs = []
        for spec in specs:
            ctx = TaskContext(spec, self.game_cfg)
            for g in range(a.n_samples):
                seed = derive_seed(a.seed, tag, spec.episode_id, g)
                jobs.append((ctx, self.policy, seed, spec.episode_id, g))
        t0 = time.time()
        trajs = run_batch(jobs, self.tok, self.rollout_cfg, a.concurrency)
        print(f"[{tag}] {len(trajs)} games in {time.time() - t0:.0f} s", flush=True)
        return trajs

    def save(self, name: str, summary: dict[str, Any], trajs: Sequence[Trajectory] | None = None) -> None:
        (self.out / f"{name}.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        if trajs is not None:
            with open(self.out / f"{name}_episodes.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for i, t in enumerate(trajs):
                    f.write(json.dumps(trajectory_record(t, with_stream=i < self.args.save_streams), default=float) + "\n")


def load_pilot_pool(args: argparse.Namespace) -> MasterPool:
    return MasterPool.from_jsonl(args.pool).with_splits(SplitRule(seed=args.split_seed, frac_val=args.frac_val, frac_test_id=args.frac_test_id))


def heldout_sampler(pool: MasterPool, split: str, args: argparse.Namespace) -> EpisodeSampler | None:
    if not pool.compounds_in(split):
        return None
    return EpisodeSampler(pool, SamplerConfig(n_compounds=args.pool_compounds, answer_splits=(split,), distractor_splits=("train",),
                                              min_answer_split_frac=args.heldout_frac, seed=f"eval:{args.seed}"))


# --- sub-commands ------------------------------------------------------------------------------

def cmd_rungs(r: Runner, pool: MasterPool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rung, split in RUNGS.items():
        sampler = heldout_sampler(pool, split, r.args)
        if sampler is None:
            out[rung] = {"skipped": f"no compounds in split {split}"}
            continue
        trajs = r.play([sampler.identify(i, tag=f"rung-{rung}") for i in range(r.args.n_tasks)], f"rung-{rung}")
        out[rung] = report(trajs, r.args.weak_magnet_max)
        r.save(f"rung_{rung}", out[rung], trajs)
        print(f"  {rung:11s} score {out[rung]['score_0_100']:.1f}/100  solved {100 * out[rung]['solve_rate']:.0f}%  mean runs {out[rung]['mean_runs']:.2f}", flush=True)
    r.save("rungs", out)
    return out


def cmd_design(r: Runner, pool: MasterPool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rung, split in RUNGS.items():
        sampler = heldout_sampler(pool, split, r.args)
        if sampler is None:
            out[rung] = {"skipped": f"no compounds in split {split}"}
            continue
        specs = [sampler.design(i, tag=f"design-{rung}", max_match_frac=r.args.max_match_frac) for i in range(r.args.n_tasks)]
        trajs = r.play(specs, f"design-{rung}")
        out[rung] = report(trajs, r.args.weak_magnet_max)
        out[rung]["mean_matching_inputs"] = st.mean(s.meta["n_matching_inputs"] for s in specs)
        out[rung]["mean_pool_inputs"] = st.mean(len(s.rows) for s in specs)
        r.save(f"design_{rung}", out[rung], trajs)
        print(f"  design/{rung:11s} score {out[rung]['score_0_100']:.1f}/100  solved {100 * out[rung]['solve_rate']:.0f}%", flush=True)
    r.save("design", out)
    return out


def cmd_probe(r: Runner, pool: MasterPool) -> dict[str, Any]:
    a = r.args
    ks = [int(k) for k in a.k.split(",") if k != ""]
    base = baseline_means(pool, ("train",))
    med_base = baseline_medians(pool, ("train",))
    out: dict[str, Any] = {"mode": a.probe_mode, "k": ks, "baseline_means": base, "baseline_medians": med_base, "splits": {}}
    built_by_split: dict[str, list[Any]] = {}
    for split in [s for s in a.probe_splits.split(",") if s]:
        sampler = heldout_sampler(pool, split, a)
        if sampler is None:
            out["splits"][split] = {"skipped": "no compounds"}
            continue
        items = build_probe_items(sampler, r.tok, r.game_cfg, a.n_items, ks, tag=f"probe-{split}", enable_thinking=a.thinking)
        built_by_split[split] = items
        if a.policy == "random":      # CPU smoke test: "predict" the baseline means
            preds = [dict(base) for _ in items]
        else:
            preds = run_probe(items, VLLMPolicy(a.vllm_url, a.served_model, r.tok, temperature=0.0, want_logprobs=False), r.tok, mode=a.probe_mode, concurrency=a.concurrency)
        m = probe_metrics(items, preds, base, median_baseline=med_base)
        out["splits"][split] = m
        with open(r.out / f"probe_{split}_items.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for it, p in zip(items, preds):
                f.write(json.dumps({"item": it.item_id, "k": it.k, "truth": it.truth, "pred": p, "meta": {k: v for k, v in it.meta.items() if k != "uid_of"}}) + "\n")
        for k, row in m["by_k"].items():
            print(f"  probe/{split:16s} k={k}  " + "  ".join(f"{key.split('_')[0]} MAE {row[key]['mae']:.3f} (skill {row[key].get('skill', math.nan):+.2f})" for key in KEYS), flush=True)
    # Save plain greedy probe BEFORE running any post-step-40 additions so new code cannot jeopardize pre-registered results.
    r.save("probe", out)

    if a.probe_n_samples > 0:
        sample_ks = [int(k) for k in a.probe_sample_k.split(",") if k != ""] if a.probe_sample_k else list(ks)
        sout: dict[str, Any] = {
            "added_after_step": 40,
            "mode": a.probe_mode,
            "n_samples": a.probe_n_samples,
            "temperature": a.probe_sample_temp,
            "k": sample_ks,
            "baseline_means": base,
            "baseline_medians": med_base,
            "splits": {},
        }
        for split, all_items in built_by_split.items():
            sub_items = [it for it in all_items if it.k in sample_ks]
            if not sub_items:
                continue
            if a.policy == "random":
                meds = [dict(base) for _ in sub_items]
                raws = [{k: [base[k]] * a.probe_n_samples for k in KEYS} for _ in sub_items]
            else:
                pol = VLLMPolicy(a.vllm_url, a.served_model, r.tok, temperature=a.probe_sample_temp, top_p=1.0, top_k=-1, want_logprobs=False)
                meds, raws = run_probe_sampled(sub_items, pol, r.tok, mode=a.probe_mode, n_samples=a.probe_n_samples, concurrency=a.concurrency)
            sm = probe_metrics(sub_items, meds, base, median_baseline=med_base)
            sout["splits"][split] = sm
            with open(r.out / f"probe_{split}_sampled.jsonl", "w", encoding="utf-8", newline="\n") as f:
                for it, med, raw in zip(sub_items, meds, raws):
                    f.write(json.dumps({"item": it.item_id, "k": it.k, "truth": it.truth, "median": med, "samples": raw,
                                        "meta": {k: v for k, v in it.meta.items() if k != "uid_of"}}) + "\n")
            for k, row in sm["by_k"].items():
                print(f"  probe-med/{split:12s} k={k}  " + "  ".join(f"{key.split('_')[0]} MAE {row[key]['mae']:.3f} (vsMed {row[key].get('skill_vs_median', math.nan):+.2f})" for key in KEYS), flush=True)
        r.save("probe_sampled", sout)
        out["sampled_median"] = sout
    return out


def cmd_v1(r: Runner) -> dict[str, Any]:
    a = r.args
    pool = MasterPool.from_csv_results(a.v1_inputs, a.v1_results)
    answers = json.loads(Path(a.v1_answers).read_text(encoding="utf-8"))
    name_of = lambda x: x.get("task") or x["name"]
    if a.v1_split == "main":
        answers = [x for x in answers if name_of(x).startswith("crystal-")]
    elif a.v1_split == "control":
        answers = [x for x in answers if name_of(x).startswith("control-")]
    if a.limit:
        answers = answers[: a.limit]
    specs, by_name = [], {}
    for x in answers:
        name = name_of(x)
        meta = {"task": name, "level": x.get("level", ""), "structure": x.get("structure", ""), "version": x.get("version", ""),
                "tier": "control" if name.startswith("control-") else x.get("version", "")}
        if a.v1_pool_compounds:      # reduced-pool variant: NOT comparable with the published leaderboard
            rng = random.Random(f"v1-reduced:{a.seed}:{name}")
            ans = pool.by_uid[int(x["id"])]
            others = [ck for ck in sorted(pool.compounds) if ck != ans.ckey]
            keep = {ans.ckey, *rng.sample(others, min(a.v1_pool_compounds - 1, len(others)))}
            sub = MasterPool([e for e in pool.entries if e.ckey in keep])
            spec = full_pool_spec(sub, int(x["id"]), name, meta)
        else:
            spec = full_pool_spec(pool, int(x["id"]), name, meta)
        specs.append(spec)
        by_name[name] = x
    trajs = r.play(specs, "v1")
    job = r.out / (a.job_name or "v1-local")
    for t in trajs:
        suffix = "rl" if a.n_samples == 1 else f"rl{t.rollout}"
        write_harbor_trial(str(job / f"{t.episode_id}__{suffix}"), t.episode_id, t, agent_name=f"rl.eval:{a.policy}", model_name=f"local/{a.served_model}")
    s = report(trajs, a.weak_magnet_max)
    s["by_tier"] = breakdown(trajs, lambda t: t.meta["tier"])
    s["by_level"] = breakdown(trajs, lambda t: t.meta["level"])
    s["by_split"] = breakdown(trajs, lambda t: "control" if t.episode_id.startswith("control-") else "main")
    s["reduced_pool_compounds"] = a.v1_pool_compounds or None
    s["prompt_tokens"] = trajs[0].stream.segments[0].end if trajs else None
    s["job_dir"] = str(job)
    r.save("v1", s, trajs)
    print(f"  v1.0  score {s['score_0_100']:.1f}/100  solved {100 * s['solve_rate']:.0f}%  mean runs {s['mean_runs']:.2f}  (prompt {s['prompt_tokens']} tokens)", flush=True)
    print(f"  official scoring: python benchmark/crystals/score.py {job.name} --jobs-dir {r.out} --answers {a.v1_answers} --out {r.out / 'score_v1.json'}", flush=True)
    return s


# --- command line ------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["rungs", "probe", "design", "v1", "all"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pool", default="", help="pilot pool JSONL (rungs / probe / design)")
    ap.add_argument("--split-seed", default="pilot-v1")
    ap.add_argument("--frac-val", type=float, default=0.05)
    ap.add_argument("--frac-test-id", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    # model
    ap.add_argument("--policy", choices=["vllm", "random"], default="vllm")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B", help="HF tokenizer name/path, or 'mock'")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served-model", default="base")
    ap.add_argument("--lora", default="", help="adapter directory to load into the server as --served-model")
    ap.add_argument("--wait-s", type=float, default=600.0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--concurrency", type=int, default=64)
    # games
    ap.add_argument("--n-tasks", type=int, default=100)
    ap.add_argument("--n-samples", type=int, default=1, help="rollouts per task")
    ap.add_argument("--pool-compounds", type=int, default=40)
    ap.add_argument("--heldout-frac", type=float, default=0.25, help="share of each candidate pool drawn from the held-out split")
    ap.add_argument("--max-runs", type=int, default=8)
    ap.add_argument("--max-output-tokens", type=int, default=16_000)
    ap.add_argument("--per-turn-max-tokens", type=int, default=2_048)
    ap.add_argument("--max-turns", type=int, default=24)
    ap.add_argument("--min-turn-tokens", type=int, default=128)
    ap.add_argument("--max-context-tokens", type=int, default=24_000)
    ap.add_argument("--save-streams", type=int, default=5, help="full token streams saved per result file")
    # probe
    ap.add_argument("--k", default="0,1,2,3,4")
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--probe-mode", choices=["free", "teacher_forced"], default="free")
    ap.add_argument("--probe-splits", default="test_id,test_rearranged,test_perovskite")
    ap.add_argument("--probe-n-samples", type=int, default=0, help="post-step-40 sampled-median readout (>0 runs after greedy probe is saved)")
    ap.add_argument("--probe-sample-temp", type=float, default=1.0)
    ap.add_argument("--probe-sample-k", default="", help="subset of --k for sampled median (empty = all --k)")
    # design window
    ap.add_argument("--max-match-frac", type=float, default=0.10)
    # Crystal-Bench v1.0
    ap.add_argument("--v1-inputs", default="")
    ap.add_argument("--v1-results", default="")
    ap.add_argument("--v1-answers", default="")
    ap.add_argument("--v1-split", choices=["all", "main", "control"], default="all")
    ap.add_argument("--v1-pool-compounds", type=int, default=0, help="reduced candidate pool (0 = the full frozen table)")
    ap.add_argument("--weak-magnet-max", type=float, default=0.5, help="0 < |M| < this is a weak magnet")
    ap.add_argument("--job-name", default="")
    ap.add_argument("--limit", type=int, default=0)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    r = Runner(args)
    out: dict[str, Any] = {}
    want_v1 = args.command == "v1" or (args.command == "all" and args.v1_inputs)
    if args.command in ("rungs", "probe", "design", "all"):
        if not args.pool:
            raise SystemExit("--pool is required for rungs / probe / design")
        pool = load_pilot_pool(args)
        if args.command in ("rungs", "all"):
            out["rungs"] = cmd_rungs(r, pool)
        if args.command in ("probe", "all"):
            out["probe"] = cmd_probe(r, pool)
        if args.command in ("design", "all"):
            out["design"] = cmd_design(r, pool)
    if want_v1:
        if not (args.v1_inputs and args.v1_results and args.v1_answers):
            raise SystemExit("--v1-inputs, --v1-results and --v1-answers are required for v1")
        if args.max_context_tokens < 40_000 and not args.v1_pool_compounds:
            print("  note: the full v1.0 prompt is about 33.7k tokens; pass --max-context-tokens 40000 (server: --max-model-len 40960)", flush=True)
        out["v1"] = cmd_v1(r)
    r.save("summary", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
