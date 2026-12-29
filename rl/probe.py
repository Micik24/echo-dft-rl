"""Forward-physics probe: how well does the model predict what qe_run will return?

Each probe item is a real game context, in exactly the format the model is trained on:

    system prompt + pool table + task prompt
    k earlier turns:   assistant calls qe_run(id_j)  ->  the true DFT response      (k = 0..4)
    probe turn:        assistant calls qe_run(id_T)  ->  '{\\n "id": id_T,\\n "pressure_GPa":'

and the model continues the tool response. Its numbers for (P, Eg, |M|, W) are compared with the
DFT values of crystal T. T is never the hidden answer of that game, so its numbers appear nowhere
in the context; the model has to look T up in the pool table and predict.

  * mode "free"            one greedy continuation, all four numbers parsed from it (the model's
                           own P conditions its Eg, and so on)
  * mode "teacher_forced"  four continuations, each starting after the true text of the lines
                           before it (the same conditioning as the ECHO training loss)

The k context runs are other crystals of the same episode pool (never T's compound), and the
items are nested: the k = 2 item extends the k = 1 item by one run. MAE as a function of k is
therefore a paired comparison and measures in-context recalibration.

Model A never trains on these tokens, Model B does; the probe treats both identically.
``ProbeItem.stream`` holds the same context with the true response appended, for a teacher-forced
NLL of the value tokens (computed by the trainer, see train.py).
"""
from __future__ import annotations

import math
import re
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Sequence

from .chat import TokenizerLike, neutralize, parse_tool_calls, render_assistant_tool_call, render_prompt, render_tool_turn, split_thinking
from .env import CrystalGame, EpisodeSampler, EpisodeSpec, GameConfig, TaskContext, openai_tools
from .masking import AlignmentError, TokenStream, ValueSpan, locate_dft_lines
from .pool import KEYS, MasterPool
from .rollout import Policy, derive_seed

_NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


@dataclass
class ProbeItem:
    item_id: str
    index: int
    k: int
    prompt_ids: list[int]                       # ends right after '"pressure_GPa":'
    tf_prompt_ids: dict[str, list[int]]         # per key: ends right after that key's '":'
    truth: dict[str, float]
    stream: TokenStream                         # full context + the true response
    target_spans: list[ValueSpan]               # the four value spans of the probed response
    meta: dict[str, Any] = field(default_factory=dict)


def _scripted_turn(tok: TokenizerLike, game: CrystalGame, stream: TokenStream, qe_id: int):
    """Append a canonical assistant qe_run turn and play it; returns the StepResult."""
    text = render_assistant_tool_call("qe_run", {"id": qe_id})
    ids = tok.encode(text) + [tok.im_end_id]
    stream.append_action(ids)
    _, content, _ = split_thinking(text)
    return game.step(parse_tool_calls(content), output_tokens=len(ids), stop_reason="stop")


def build_probe_items(
    sampler: EpisodeSampler,
    tokenizer: TokenizerLike,
    game_cfg: GameConfig,
    n_items: int,
    k_values: Sequence[int] = (0, 1, 2, 3, 4),
    tag: str = "probe",
    enable_thinking: bool = True,
) -> list[ProbeItem]:
    """Deterministic probe set: item ``index`` depends only on (sampler seed, tag, index)."""
    k_max = max(k_values)
    assert k_max + 1 <= game_cfg.max_runs, "context runs + the probed run must fit in the run budget"
    items: list[ProbeItem] = []
    for index in range(n_items):
        rng, target, entries = sampler._draw(tag, index)
        rows, results, uid_of, target_id = sampler._build(rng, entries, target)
        new_id = {uid: i for i, uid in uid_of.items()}
        others = [e for e in entries if e.ckey != target.ckey]
        if len(others) < k_max + 1:
            continue
        answer = rng.choice(others)
        context = rng.sample([e for e in others if e.uid != answer.uid], k_max)
        spec = EpisodeSpec(
            episode_id=f"{tag}-{index:06d}", rows=rows, results=results, mode="identify", answer_id=new_id[answer.uid],
            meta={"tag": tag, "index": index, "target_uid": target.uid, "split": target.split,
                  "structure": target.structure, "version": target.version},
        )
        ctx = TaskContext(spec, game_cfg)
        prompt = render_prompt(ctx.system_prompt, openai_tools(), ctx.task_prompt, enable_thinking)
        for k in k_values:
            game = CrystalGame(ctx)
            stream = TokenStream(tokenizer, enable_thinking)
            stream.append_prompt(prompt)
            for e in context[:k]:
                res = _scripted_turn(tokenizer, game, stream, new_id[e.uid])
                assert not res.done and res.tool_results[0].qe is not None
                stream.append_tool_turn(res.tool_results, final=False)
            res = _scripted_turn(tokenizer, game, stream, target_id)
            result = res.tool_results[0]
            assert result.qe is not None and not result.qe.match and result.qe.id == target_id
            body = neutralize(result.content)
            text, spans = render_tool_turn([body], enable_thinking, final=True)
            lines = locate_dft_lines(body, result.qe.values)
            full_ids = tokenizer.encode(text)
            base = list(stream.ids)
            tf: dict[str, list[int]] = {}
            for key, _ls, vs, _ve, _le in lines:
                head = tokenizer.encode(text[: spans[0][0] + vs])
                if full_ids[: len(head)] != head:
                    raise AlignmentError(f"probe prefix for {key} is not a token prefix of the full tool response")
                tf[key] = base + head
            n_before = len(stream.value_spans)
            stream.append_tool_turn(res.tool_results, final=True)
            items.append(ProbeItem(
                item_id=f"{tag}-{index:06d}-k{k}", index=index, k=k, prompt_ids=tf[KEYS[0]], tf_prompt_ids=tf,
                truth=dict(result.qe.values), stream=stream, target_spans=stream.value_spans[n_before:],
                meta={**spec.meta, "target_id": target_id, "context_ids": [new_id[e.uid] for e in context[:k]],
                      "answer_values": {key: float(answer.values[i]) for i, key in enumerate(KEYS)},
                      "context_values": [{key: float(e.values[i]) for i, key in enumerate(KEYS)} for e in context[:k]]},
            ))
    return items


def parse_free_run(text: str) -> dict[str, float | None]:
    """Numbers from a continuation that starts right after '"pressure_GPa":'."""
    out: dict[str, float | None] = {k: None for k in KEYS}
    m = re.match(r"\s*(" + _NUM + r")\s*(?:,|\n|$)", text)
    if m:
        out[KEYS[0]] = _to_float(m.group(1))
    for key in KEYS[1:]:
        m = re.search(r'"' + key + r'"\s*:\s*(' + _NUM + r")", text)
        if m:
            out[key] = _to_float(m.group(1))
    return out


def parse_single(text: str) -> float | None:
    m = re.match(r"\s*(" + _NUM + r")\s*(?:,|\n|$)", text)
    return _to_float(m.group(1)) if m else None


def _to_float(s: str) -> float | None:
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def run_probe(items: Sequence[ProbeItem], policy: Policy, tokenizer: TokenizerLike, mode: str = "free",
              concurrency: int = 32, max_tokens_free: int = 72, max_tokens_single: int = 14) -> list[dict[str, float | None]]:
    """Greedy predictions for every item. ``policy`` must decode greedily (temperature 0)."""
    def text_of(ids: Sequence[int]) -> str:
        stops = (tokenizer.im_end_id, tokenizer.eot_id)
        return tokenizer.decode([i for i in ids if i not in stops])

    def one(it: ProbeItem) -> dict[str, float | None]:
        if mode == "free":
            g = policy.generate(it.prompt_ids, max_tokens_free, derive_seed("probe", it.item_id))
            return parse_free_run(text_of(g.token_ids))
        out: dict[str, float | None] = {}
        for key in KEYS:
            g = policy.generate(it.tf_prompt_ids[key], max_tokens_single, derive_seed("probe", it.item_id, key))
            out[key] = parse_single(text_of(g.token_ids))
        return out

    if mode not in ("free", "teacher_forced"):
        raise ValueError(f"unknown probe mode {mode!r}")
    if concurrency <= 1:
        return [one(it) for it in items]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, items))


def run_probe_sampled(
    items: Sequence[ProbeItem],
    policy: Policy,
    tokenizer: TokenizerLike,
    mode: str = "teacher_forced",
    n_samples: int = 25,
    concurrency: int = 32,
    max_tokens_free: int = 72,
    max_tokens_single: int = 14,
) -> tuple[list[dict[str, float | None]], list[dict[str, list[float | None]]]]:
    """Sampled-median predictions (post-step-40 diagnostic): ``n_samples`` draws per item/output with fixed seeds."""
    if mode not in ("free", "teacher_forced"):
        raise ValueError(f"unknown probe mode {mode!r}")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")

    def text_of(ids: Sequence[int]) -> str:
        stops = (tokenizer.im_end_id, tokenizer.eot_id)
        return tokenizer.decode([i for i in ids if i not in stops])

    def run_task(task: tuple[int, str | None, int, Sequence[int], int, int]) -> tuple[int, str | None, int, Any]:
        idx, key, s, prompt_ids, max_tok, seed = task
        g = policy.generate(prompt_ids, max_tok, seed)
        txt = text_of(g.token_ids)
        return idx, key, s, (parse_free_run(txt) if key is None else parse_single(txt))

    tasks: list[tuple[int, str | None, int, Sequence[int], int, int]] = []
    for idx, it in enumerate(items):
        if mode == "free":
            for s in range(n_samples):
                tasks.append((idx, None, s, it.prompt_ids, max_tokens_free, derive_seed("probe-sample", it.item_id, s)))
        else:
            for key in KEYS:
                for s in range(n_samples):
                    tasks.append((idx, key, s, it.tf_prompt_ids[key], max_tokens_single, derive_seed("probe-sample", it.item_id, key, s)))

    raw: list[dict[str, list[float | None]]] = [{k: [None] * n_samples for k in KEYS} for _ in items]
    if concurrency <= 1:
        results = [run_task(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            results = list(ex.map(run_task, tasks))
    for idx, key, s, val in results:
        if key is None:
            for k in KEYS:
                raw[idx][k][s] = val[k]
        else:
            raw[idx][key][s] = val

    medians: list[dict[str, float | None]] = []
    for r in raw:
        med: dict[str, float | None] = {}
        for k in KEYS:
            valid = [v for v in r[k] if v is not None]
            med[k] = float(st.median(valid)) if valid else None
        medians.append(med)
    return medians, raw


def baseline_means(pool: MasterPool, splits: Sequence[str] = ("train",)) -> dict[str, float]:
    """Mean of each output over the given splits: the 'knows nothing about the crystal' prediction."""
    want = set(splits)
    es = [e for e in pool.entries if e.split in want] or pool.entries
    return {k: sum(e.values[i] for e in es) / len(es) for i, k in enumerate(KEYS)}


def baseline_medians(pool: MasterPool, splits: Sequence[str] = ("train",)) -> dict[str, float]:
    """Median of each output over the given splits: the MAE-optimal constant prediction."""
    want = set(splits)
    es = [e for e in pool.entries if e.split in want] or pool.entries
    return {k: float(st.median(e.values[i] for e in es)) for i, k in enumerate(KEYS)}


def probe_metrics(
    items: Sequence[ProbeItem],
    preds: Sequence[dict[str, float | None]],
    baseline: dict[str, float] | None = None,
    median_baseline: dict[str, float] | None = None,
) -> dict[str, Any]:
    """MAE per output and per k.

    mae                  over the predictions that parsed
    mae_imputed          parse failures replaced by the baseline mean (pre-registered definition)
    baseline_mae         MAE of always predicting the baseline mean on the same items
    skill                1 - mae_imputed / baseline_mae   (0 = no better than the mean, 1 = exact)
    median_baseline_mae  MAE of always predicting the training median (best constant for MAE)
    skill_vs_median      1 - mae_imputed_median / median_baseline_mae
    copy_answer_rate     share of parsed predictions equal to the hidden prompt answer's value
    copy_context_rate    share of parsed predictions equal to any prior context run's value
    """
    assert len(items) == len(preds)
    out: dict[str, Any] = {"n_items": len(items), "by_k": {}}
    for k in sorted({it.k for it in items}):
        sel = [(it, p) for it, p in zip(items, preds) if it.k == k]
        row: dict[str, Any] = {"n": len(sel)}
        for key in KEYS:
            errs, errs_imp, base_errs = [], [], []
            med_errs_imp, med_base_errs = [], []
            copy_ans_hits, copy_ans_n = 0, 0
            copy_ctx_hits, copy_ctx_n = 0, 0
            for it, p in sel:
                truth = it.truth[key]
                b = baseline[key] if baseline else None
                mb = median_baseline[key] if median_baseline else None
                pred = p.get(key)
                if pred is not None:
                    err = abs(pred - truth)
                    errs.append(err)
                    errs_imp.append(err)
                    med_errs_imp.append(err)
                    av = it.meta.get("answer_values")
                    if av is not None and key in av:
                        copy_ans_n += 1
                        if abs(pred - av[key]) <= 1e-6:
                            copy_ans_hits += 1
                    cvs = it.meta.get("context_values")
                    if cvs:
                        copy_ctx_n += 1
                        if any(abs(pred - cv[key]) <= 1e-6 for cv in cvs if key in cv):
                            copy_ctx_hits += 1
                else:
                    if b is not None:
                        errs_imp.append(abs(b - truth))
                    if mb is not None:
                        med_errs_imp.append(abs(mb - truth))
                if b is not None:
                    base_errs.append(abs(b - truth))
                if mb is not None:
                    med_base_errs.append(abs(mb - truth))
            entry: dict[str, Any] = {
                "mae": sum(errs) / len(errs) if errs else math.nan,
                "parse_fail": 1.0 - len(errs) / max(len(sel), 1),
            }
            if baseline:
                bm = sum(base_errs) / max(len(base_errs), 1)
                imp = sum(errs_imp) / max(len(errs_imp), 1)
                entry.update(mae_imputed=imp, baseline_mae=bm, skill=(1.0 - imp / bm) if bm > 0 else math.nan)
            if median_baseline:
                mbm = sum(med_base_errs) / max(len(med_base_errs), 1)
                mimp = sum(med_errs_imp) / max(len(med_errs_imp), 1)
                entry.update(median_baseline_mae=mbm, skill_vs_median=(1.0 - mimp / mbm) if mbm > 0 else math.nan)
            if copy_ans_n:
                entry["copy_answer_rate"] = copy_ans_hits / copy_ans_n
            if copy_ctx_n:
                entry["copy_context_rate"] = copy_ctx_hits / copy_ctx_n
            row[key] = entry
        gap = [(p["band_gap_eV"], it.truth["band_gap_eV"]) for it, p in sel if p.get("band_gap_eV") is not None]
        mag = [(p["magnetic_moment"], it.truth["magnetic_moment"]) for it, p in sel if p.get("magnetic_moment") is not None]
        row["metal_vs_insulator_acc"] = sum((a <= 0.0) == (b <= 0.0) for a, b in gap) / len(gap) if gap else math.nan
        row["magnetic_acc"] = sum((abs(a) >= 0.1) == (b >= 0.1) for a, b in mag) / len(mag) if mag else math.nan
        row["all_four_parsed"] = sum(all(p.get(key) is not None for key in KEYS) for _, p in sel) / max(len(sel), 1)
        out["by_k"][str(k)] = row
    return out


def flat_probe_metrics(m: dict[str, Any], prefix: str = "probe") -> dict[str, float]:
    """Flatten ``probe_metrics`` output into scalar log keys such as probe/k0/pressure_GPa_mae."""
    flat: dict[str, float] = {}
    for k, row in m["by_k"].items():
        for key in KEYS:
            for name, v in row[key].items():
                flat[f"{prefix}/k{k}/{key}_{name}"] = float(v)
        for name in ("metal_vs_insulator_acc", "magnetic_acc", "all_four_parsed"):
            flat[f"{prefix}/k{k}/{name}"] = float(row[name])
    return flat
