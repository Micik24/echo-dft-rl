"""Policies and the episode runner.

A policy turns a token-id prompt into sampled token ids:

    VLLMPolicy      vLLM OpenAI-compatible server, raw /v1/completions with a token-id prompt
    HFPolicy        a Hugging Face causal LM sampled in-process (tiny models in the CPU tests)
    ScriptedPolicy  fixed assistant texts (tests, baselines)

``run_episode`` plays one game and returns a Trajectory whose TokenStream is the training
sequence. The chat endpoint is deliberately not used: the server would re-render the conversation
with its own template on every turn, and the training sequence must be exactly the tokens the
sampler saw.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, Sequence

from .chat import TokenizerLike, parse_tool_calls, render_assistant_tool_call, render_prompt, split_thinking
from .env import CrystalGame, QeRecord, TaskContext, openai_tools
from .masking import TokenStream


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def derive_seed(*parts: Any) -> int:
    """Stable 31-bit seed from arbitrary parts (identical across machines and Python versions)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


# --- policies ----------------------------------------------------------------------------------

@dataclass
class Generation:
    token_ids: list[int]
    logprobs: list[float | None] | None = None
    finish_reason: str = "stop"          # "stop" (the model ended its turn) | "length" (token cap)
    stop_token_id: int | None = None     # which stop token ended the turn, if the engine says
    retokenized: bool = False            # ids were recovered by re-encoding text (not exact)


class Policy(Protocol):
    def generate(self, prompt_ids: Sequence[int], max_tokens: int, seed: int) -> Generation: ...


class ScriptedPolicy:
    """Plays back assistant texts. ``script(turn, prompt_ids) -> str`` or a list of texts."""

    def __init__(self, tokenizer: TokenizerLike, script: Callable[[int, Sequence[int]], str] | Sequence[str]) -> None:
        self.tok = tokenizer
        self.script = script
        self.turn = 0

    def generate(self, prompt_ids: Sequence[int], max_tokens: int, seed: int) -> Generation:
        if callable(self.script):
            text = self.script(self.turn, prompt_ids)
        else:
            text = self.script[self.turn] if self.turn < len(self.script) else "I give up."
        self.turn += 1
        ids = self.tok.encode(text)
        if len(ids) >= max_tokens:
            return Generation(ids[:max_tokens], None, "length")
        return Generation(ids + [self.tok.im_end_id], None, "stop", self.tok.im_end_id)


def random_guess_policy(tokenizer: TokenizerLike, ctx: TaskContext, seed: int) -> ScriptedPolicy:
    """Baseline: every turn runs a random id that has not been run yet."""
    rng = random.Random(f"random-guess:{seed}")
    ids = [r[0] for r in ctx.spec.rows]
    rng.shuffle(ids)
    return ScriptedPolicy(tokenizer, lambda turn, _p: render_assistant_tool_call("qe_run", {"id": ids[turn % len(ids)]}))


def answer_policy(tokenizer: TokenizerLike, ctx: TaskContext, wrong_first: int = 0) -> ScriptedPolicy:
    """Test helper: ``wrong_first`` non-matching runs, then a matching one."""
    wrong = [r[0] for r in ctx.spec.rows if not ctx.is_match(r[0])][:wrong_first]
    right = next(r[0] for r in ctx.spec.rows if ctx.is_match(r[0]))
    seq = wrong + [right]
    return ScriptedPolicy(tokenizer, lambda turn, _p: render_assistant_tool_call("qe_run", {"id": seq[min(turn, len(seq) - 1)]}))


class HFPolicy:
    """Ancestral sampling from a Hugging Face causal LM at a given temperature (no top-k / top-p)."""

    def __init__(self, model: Any, tokenizer: TokenizerLike, temperature: float = 1.0) -> None:
        self.model = model
        self.tok = tokenizer
        self.temperature = temperature

    def generate(self, prompt_ids: Sequence[int], max_tokens: int, seed: int) -> Generation:
        import torch

        dev = next(self.model.parameters()).device
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        stops = (self.tok.im_end_id, self.tok.eot_id)
        ids: list[int] = []
        lps: list[float | None] = []
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model(input_ids=torch.tensor([list(prompt_ids)], device=dev), use_cache=True)
                cache_kw = "cache" if "cache" in out else "past_key_values"     # the name changed between transformers versions
                for _ in range(max_tokens):
                    logits = out.logits[0, -1].float().cpu()
                    if self.temperature <= 0:
                        nxt = int(logits.argmax())
                        lp = float(torch.log_softmax(logits, -1)[nxt])
                    else:
                        logp = torch.log_softmax(logits / self.temperature, -1)
                        nxt = int(torch.multinomial(logp.exp(), 1, generator=gen))
                        lp = float(logp[nxt])
                    ids.append(nxt)
                    lps.append(lp)
                    if nxt in stops:
                        return Generation(ids, lps, "stop", nxt)
                    out = self.model(input_ids=torch.tensor([[nxt]], device=dev), use_cache=True, **{cache_kw: out[cache_kw]})
        finally:
            self.model.train(was_training)
        return Generation(ids, lps, "length")


class VLLMPolicy:
    """vLLM OpenAI-compatible server, raw completions endpoint, token ids in and out.

    Every sampling parameter is sent explicitly. Qwen3's generation_config.json carries
    top_k=20 / top_p=0.95 / temperature=0.6, and vLLM applies those as defaults to requests that
    omit them; the trainer assumes the behaviour policy is softmax(logits / temperature) with no
    truncation, so nothing may be left to defaults (also start the server with
    ``--generation-config vllm``).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        tokenizer: TokenizerLike,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        timeout: float = 900.0,
        max_retries: int = 4,
        want_logprobs: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/completions"
        self.model = model
        self.tok = tokenizer
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.timeout = timeout
        self.max_retries = max_retries
        self.want_logprobs = want_logprobs
        self.extra_body = dict(extra_body or {})

    def _payload(self, prompt_ids: Sequence[int], max_tokens: int, seed: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": [int(i) for i in prompt_ids],
            "max_tokens": int(max_tokens),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "seed": int(seed),
            "n": 1,
            "stream": False,
            "stop_token_ids": [self.tok.im_end_id, self.tok.eot_id],
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "add_special_tokens": False,
            "return_token_ids": True,              # newer vLLM: choices[].token_ids
            "return_tokens_as_token_ids": True,    # older vLLM: logprobs.tokens == "token_id:123"
        }
        if self.want_logprobs:
            body["logprobs"] = 1
        body.update(self.extra_body)
        return body

    def generate(self, prompt_ids: Sequence[int], max_tokens: int, seed: int) -> Generation:
        import requests

        payload = self._payload(prompt_ids, max_tokens, seed)
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                r = requests.post(self.url, json=payload, timeout=self.timeout)
                if r.status_code >= 500 or r.status_code == 429:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                if r.status_code != 200:
                    raise ValueError(f"vLLM rejected the request (HTTP {r.status_code}): {r.text[:500]}")
                return self.parse_choice(r.json()["choices"][0])
            except ValueError:
                raise
            except Exception as exc:   # connection errors, timeouts, 5xx
                last = exc
                time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(f"vLLM request failed after {self.max_retries + 1} attempts: {last}")

    def parse_choice(self, choice: dict[str, Any]) -> Generation:
        """Extract exact token ids (and sampler log-probs) from one completions choice."""
        lp = choice.get("logprobs") or {}
        tok_strs = lp.get("tokens") or []
        tok_lps = lp.get("token_logprobs") or []
        ids: list[int] | None = None
        retok = False
        if choice.get("token_ids") is not None:
            ids = [int(i) for i in choice["token_ids"]]
        elif tok_strs and all(isinstance(t, str) and t.startswith("token_id:") for t in tok_strs):
            ids = [int(t.split(":", 1)[1]) for t in tok_strs]
        else:
            ids = self.tok.encode(choice.get("text") or "")
            retok = True
        logprobs: list[float | None] | None = None
        if tok_lps:
            logprobs = [None if x is None else float(x) for x in tok_lps][: len(ids)]
            logprobs += [None] * (len(ids) - len(logprobs))
        finish = "length" if choice.get("finish_reason") == "length" else "stop"
        sr = choice.get("stop_reason")
        return Generation(ids, logprobs, finish, int(sr) if isinstance(sr, int) and not isinstance(sr, bool) else None, retok)


# --- vLLM server helper ------------------------------------------------------------------------

class VLLMServer:
    """Start / reach a vLLM server and hot-swap LoRA adapters on it."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000/v1") -> None:
        self.base_url = base_url.rstrip("/")
        self.root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.proc: subprocess.Popen | None = None

    @staticmethod
    def command(model: str, port: int, max_model_len: int, gpu_memory_utilization: float, max_lora_rank: int,
                served_name: str = "base", extra: Sequence[str] = (), executable: str = "vllm") -> list[str]:
        return [
            executable, "serve", model,
            "--served-model-name", served_name,
            "--port", str(port),
            "--dtype", "bfloat16",
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--generation-config", "vllm",          # do not inherit top_k / top_p / temperature from the model repo
            "--enable-lora", "--max-lora-rank", str(max_lora_rank), "--max-loras", "2",
            "--enable-prefix-caching",
            "--seed", "0",
            *extra,
        ]

    def launch(self, cmd: Sequence[str], log_path: str, env: dict[str, str] | None = None, wait_s: float = 1800.0) -> None:
        e = dict(os.environ)
        e["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        e.update(env or {})
        log = open(log_path, "ab")
        self.proc = subprocess.Popen(list(cmd), stdout=log, stderr=subprocess.STDOUT, env=e)
        self.wait_ready(wait_s)

    def wait_ready(self, wait_s: float = 1800.0) -> None:
        import requests

        t0 = time.time()
        while time.time() - t0 < wait_s:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {self.proc.returncode} while starting; see its log")
            try:
                if requests.get(self.root + "/health", timeout=5).status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(3.0)
        raise TimeoutError(f"vLLM did not become healthy within {wait_s:.0f} s")

    def models(self) -> list[str]:
        import requests

        return [m["id"] for m in requests.get(self.base_url + "/models", timeout=30).json().get("data", [])]

    def load_lora(self, name: str, path: str) -> None:
        import requests

        r = requests.post(self.base_url + "/load_lora_adapter", json={"lora_name": name, "lora_path": path}, timeout=600)
        if r.status_code != 200:
            raise RuntimeError(f"load_lora_adapter({name}) failed: HTTP {r.status_code} {r.text[:500]}")

    def unload_lora(self, name: str) -> None:
        import requests

        try:
            requests.post(self.base_url + "/unload_lora_adapter", json={"lora_name": name}, timeout=120)
        except Exception:
            pass

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


# --- episode runner ----------------------------------------------------------------------------

@dataclass
class RolloutConfig:
    enable_thinking: bool = True
    max_context_tokens: int = 24_000      # the episode ends ("context_cap") when the stream gets this long
    max_tool_calls_per_turn: int = 16


@dataclass
class Trajectory:
    episode_id: str
    group: str
    rollout: int
    seed: int
    stream: TokenStream
    reward: float
    solved: bool
    runs: int
    max_runs: int
    termination: str
    turns: int
    output_tokens: int
    format_errors: int
    tool_counts: dict[str, int]
    qe: list[QeRecord]
    run_ids: list[int]
    events: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    retokenized_turns: int = 0
    truncated_turns: int = 0
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    ended_at: str = ""

    @property
    def effective_runs(self) -> int:
        """Crystal-Bench r: runs to solve, or max_runs + 1 when unsolved."""
        return self.runs if self.solved else self.max_runs + 1


def _normalize(gen: Generation, tok: TokenizerLike) -> tuple[list[int], list[float | None] | None, bool]:
    """(ids, logprobs, ended): ids end with the stop token iff the model ended its turn."""
    stops = (tok.im_end_id, tok.eot_id)
    ids = list(gen.token_ids)
    lps = None if gen.logprobs is None else list(gen.logprobs)
    for i, t in enumerate(ids):          # nothing may follow a stop token
        if t in stops:
            ids = ids[: i + 1]
            lps = None if lps is None else lps[: i + 1]
            break
    ended = bool(ids) and ids[-1] in stops
    if gen.finish_reason == "stop" and not ended:
        # the engine stopped on a stop token but left it out of the returned ids: it WAS sampled
        ids.append(gen.stop_token_id if gen.stop_token_id in stops else tok.im_end_id)
        if lps is not None:
            lps.append(None)
        ended = True
    return ids, lps, ended


def run_episode(ctx: TaskContext, policy: Policy, tokenizer: TokenizerLike, cfg: RolloutConfig, seed: int = 0,
                group: str | None = None, rollout: int = 0) -> Trajectory:
    """Play one game to the end and return its trajectory."""
    started = utc_now()
    game = CrystalGame(ctx)
    stream = TokenStream(tokenizer, cfg.enable_thinking)
    stream.append_prompt(render_prompt(ctx.system_prompt, openai_tools(), ctx.task_prompt, cfg.enable_thinking))
    steps: list[dict[str, Any]] = [{"step_id": 0, "timestamp": started, "source": "user", "message": ctx.task_prompt}]
    qe: list[QeRecord] = []
    retok = trunc = 0
    error: str | None = None

    while True:
        cap = game.next_turn_cap()
        if cap is None:
            break
        room = cfg.max_context_tokens - len(stream)
        if room < game.cfg.min_turn_tokens:
            game.abort("context_cap")
            break
        try:
            gen = policy.generate(stream.ids, min(cap, room), derive_seed(seed, game.turn))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            game.abort("error")
            break
        ids, lps, ended = _normalize(gen, tokenizer)
        if not ids:
            error = "empty generation"
            game.abort("error")
            break
        retok += int(gen.retokenized)
        trunc += int(not ended)
        stream.append_action(ids, lps)
        if ids[-1] != tokenizer.im_end_id:
            stream.append_forced_end()       # cut off by the token cap, or ended with <|endoftext|>
        text = tokenizer.decode(ids[:-1] if ended else ids)
        reasoning, content, _closed = split_thinking(text)
        calls = parse_tool_calls(content, cfg.max_tool_calls_per_turn)
        res = game.step(calls, output_tokens=len(ids), stop_reason="stop" if ended else "max_tokens")

        qe.extend(r.qe for r in res.tool_results if r.qe is not None)
        steps.append({
            "step_id": game.turn, "timestamp": utc_now(), "source": "agent",
            "message": content, "reasoning_content": reasoning,
            "stop_reason": ("tool_use" if calls else "stop") if ended else "max_tokens",
            "usage": {"input": len(stream) - len(ids), "output": len(ids), "thinking": 0, "cache_write": 0, "cache_read": 0},
            "tool_calls": [{"function_name": str(c.name) if c.error is None else "invalid", "arguments": c.arguments, "call_id": f"t{game.turn}c{i}"} for i, c in enumerate(calls)],
            "observation": {"results": [{"call_id": f"t{game.turn}c{i}", "name": r.name, "content": r.content, "is_error": r.is_error} for i, r in enumerate(res.tool_results)]},
        })
        if res.tool_results:
            # the last tool turn is appended too: it is never model input, but it is a real
            # observation (the only one in a first-run solve) and trailing tokens cannot change
            # the log-probability of any earlier token
            stream.append_tool_turn(res.tool_results, final=res.done)
        elif res.nudge is not None:
            stream.append_user_turn(res.nudge)
        if res.done:
            break

    return Trajectory(
        episode_id=ctx.spec.episode_id, group=group or ctx.spec.episode_id, rollout=rollout, seed=seed, stream=stream,
        reward=game.score(), solved=game.solved, runs=game.runs, max_runs=game.oracle.max_runs,
        termination=game.termination_reason, turns=game.turn, output_tokens=game.output_tokens,
        format_errors=game.format_errors, tool_counts=dict(game.tool_counts), qe=qe, run_ids=list(game.oracle.runs),
        events=list(game.oracle.events), steps=steps, retokenized_turns=retok, truncated_turns=trunc, error=error,
        meta=dict(ctx.spec.meta), started_at=started, ended_at=utc_now(),
    )


PolicyFactory = Callable[[TaskContext, int], Policy]      # (task, episode seed) -> a fresh policy
Job = tuple[TaskContext, PolicyFactory, int, str, int]      # (task, factory, seed, group id, rollout index)


def run_batch(jobs: Sequence[Job], tokenizer: TokenizerLike, cfg: RolloutConfig, concurrency: int = 64) -> list[Trajectory]:
    """Run many episodes concurrently; the order of ``jobs`` is kept."""
    def one(job: Job) -> Trajectory:
        ctx, make_policy, seed, group, rollout = job
        return run_episode(ctx, make_policy(ctx, seed), tokenizer, cfg, seed=seed, group=group, rollout=rollout)

    if concurrency <= 1:
        return [one(j) for j in jobs]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, jobs))


# --- summaries ---------------------------------------------------------------------------------

def summarize(trajs: Sequence[Trajectory]) -> dict[str, Any]:
    """Game metrics over a set of trajectories (Crystal-Bench conventions)."""
    ok = [t for t in trajs if t.error is None]
    n = len(ok)
    if not n:
        return {"n": 0, "n_errors": len(trajs)}
    eff = [t.effective_runs for t in ok]
    max_r = ok[0].max_runs
    turns = sum(t.turns for t in ok)
    calls = sum(sum(t.tool_counts.values()) for t in ok)
    term: dict[str, int] = {}
    tools: dict[str, int] = {}
    for t in ok:
        term[t.termination] = term.get(t.termination, 0) + 1
        for k, v in t.tool_counts.items():
            tools[k] = tools.get(k, 0) + v
    mean_r = sum(eff) / n
    solved = [t for t in ok if t.solved]
    return {
        "n": n,
        "n_errors": len(trajs) - n,
        "reward_mean": sum(t.reward for t in ok) / n,
        "score_0_100": (max_r + 1 - mean_r) * 100.0 / max_r,
        "solve_rate": len(solved) / n,
        "first_run_rate": sum(1 for t in ok if t.solved and t.runs == 1) / n,
        "mean_runs": mean_r,                                  # unsolved counts as max_runs + 1
        "mean_runs_when_solved": (sum(t.runs for t in solved) / len(solved)) if solved else math.nan,
        "mean_qe_runs_used": sum(t.runs for t in ok) / n,
        "mean_turns": turns / n,
        "mean_output_tokens": sum(t.output_tokens for t in ok) / n,
        "mean_seq_len": sum(len(t.stream) for t in ok) / n,
        "max_seq_len": max(len(t.stream) for t in ok),
        "format_error_rate": sum(t.format_errors for t in ok) / max(calls, 1),          # per tool call
        "format_error_episode_rate": sum(1 for t in ok if t.format_errors) / n,
        "no_tool_call_rate": term.get("no_tool_call", 0) / n,
        "truncated_turn_rate": sum(t.truncated_turns for t in ok) / max(turns, 1),
        "retokenized_turns": sum(t.retokenized_turns for t in ok),
        "termination": dict(sorted(term.items())),
        "tool_calls_per_episode": {k: v / n for k, v in sorted(tools.items())},
    }


def trajectory_record(t: Trajectory, with_stream: bool = False) -> dict[str, Any]:
    """JSON-serializable record of one trajectory."""
    rec = {
        "episode_id": t.episode_id, "group": t.group, "rollout": t.rollout, "seed": t.seed,
        "reward": t.reward, "solved": t.solved, "runs": t.runs, "max_runs": t.max_runs, "termination": t.termination,
        "turns": t.turns, "output_tokens": t.output_tokens, "seq_len": len(t.stream), "format_errors": t.format_errors,
        "tool_counts": t.tool_counts, "run_ids": t.run_ids, "error": t.error,
        "qe": [q.__dict__ for q in t.qe], "class_counts": t.stream.class_counts(),
        "meta": {k: v for k, v in t.meta.items() if k != "uid_of"},
    }
    if with_stream:
        rec["stream"] = t.stream.to_dict()
        rec["text"] = t.stream.text()
    return rec


def write_harbor_trial(trial_dir: str, task_name: str, t: Trajectory, agent_name: str, model_name: str) -> None:
    """Write one game in the layout benchmark/crystals/score.py reads (verifier/details.json etc.)."""
    os.makedirs(os.path.join(trial_dir, "verifier"), exist_ok=True)
    os.makedirs(os.path.join(trial_dir, "agent"), exist_ok=True)
    details = {"runs": t.runs, "solved": t.solved, "ids": t.run_ids, "max_runs": t.max_runs, "events": t.events, "sig": ""}
    n_in = max((s.get("usage", {}).get("input", 0) for s in t.steps), default=0)
    traj = {
        "schema_version": "ATIF-v1.0-crystals-api",
        "agent": {"name": agent_name, "model_name": model_name, "effort": "local"},
        "steps": t.steps,
        "final_metrics": {
            "total_prompt_tokens": n_in, "total_completion_tokens": t.output_tokens, "thinking_tokens": 0,
            "cache_write_tokens": 0, "cache_read_tokens": 0, "total_cost_usd": 0.0, "termination_reason": t.termination,
        },
    }
    err = t.termination if t.termination in ("token_cap", "error", "refusal", "no_tool_call", "context_cap") else ""
    result = {
        "task_name": task_name, "started_at": t.started_at, "ended_at": t.ended_at,
        "agent_result": {"n_input_tokens": n_in, "n_output_tokens": t.output_tokens, "n_thinking_tokens": 0,
                         "n_cache_write_tokens": 0, "n_cache_read_tokens": 0, "cost_usd": 0.0},
        "exception_info": {"exception_type": err} if err else None,
    }
    for rel, obj in (("verifier/details.json", details), ("agent/trajectory.json", traj), ("result.json", result)):
        with open(os.path.join(trial_dir, rel), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)
