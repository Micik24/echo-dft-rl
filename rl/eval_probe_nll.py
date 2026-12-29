"""Standalone teacher-forced token NLL scorer for the forward-physics probe (eval-only).

Reuses the exact same model-loading and value-span cross-entropy math as ``rl/train.py``
(plain temperature=1.0 NLL over the four DFT number spans of the probed crystal), saving
both aggregate NLL per (split, k) and per-item NLLs.

Run after vLLM exits (so PyTorch has the GPU) on Base (no ``--lora``), Model A, and Model B:

    python -m rl.eval_probe_nll --pool rl/data/pool.jsonl --out evals/A/probe_nll.json \\
        --model Qwen/Qwen3-8B --lora rl/runs/A/checkpoints/it000050/adapter
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .chat import HFTokenizer, MockTokenizer, TokenizerLike
from .env import EpisodeSampler, GameConfig, SamplerConfig
from .pool import KEYS, MasterPool, SplitRule
from .probe import ProbeItem, build_probe_items
from .train import _autocast, model_parts


@torch.no_grad()
def score_items_nll(model: Any, items: Sequence[ProbeItem], head_chunk: int = 256) -> dict[str, Any]:
    """Exact teacher-forced T=1.0 NLL over ``item.target_spans`` (same math as Trainer._probe_nll)."""
    dev = next(model.parameters()).device
    trunk, head = model_parts(model)
    was_training = model.training
    model.eval()
    by_k_sum: dict[int, float] = {}
    by_k_cnt: dict[int, int] = {}
    by_k_key_sum: dict[tuple[int, str], float] = {}
    by_k_key_cnt: dict[tuple[int, str], int] = {}
    per_item: list[dict[str, Any]] = []
    try:
        for it in items:
            ids = torch.tensor(it.stream.ids, dtype=torch.long, device=dev)
            span_rows: list[int] = []
            span_keys: list[str] = []
            for vs in it.target_spans:
                for p in range(vs.start, vs.end):
                    span_rows.append(p - 1)
                    span_keys.append(vs.key)
            if not span_rows:
                continue
            row_t = torch.tensor(span_rows, dtype=torch.long, device=dev)
            tgt_t = ids[row_t + 1]
            with _autocast(dev):
                h = trunk(input_ids=ids[:-1][None], use_cache=False).last_hidden_state[0].index_select(0, row_t)
            nlls: list[float] = []
            for s in range(0, len(span_rows), head_chunk):
                sl = slice(s, min(s + head_chunk, len(span_rows)))
                with _autocast(dev):
                    lg = head(h[sl])
                loss_tok = F.cross_entropy(lg.float(), tgt_t[sl], reduction="none")
                nlls.extend(float(v) for v in loss_tok.cpu())
            tot = sum(nlls)
            cnt = len(nlls)
            by_k_sum[it.k] = by_k_sum.get(it.k, 0.0) + tot
            by_k_cnt[it.k] = by_k_cnt.get(it.k, 0) + cnt
            key_nll: dict[str, float] = {}
            for key in KEYS:
                vals = [v for v, kk in zip(nlls, span_keys) if kk == key]
                if vals:
                    key_nll[key] = sum(vals) / len(vals)
                    by_k_key_sum[(it.k, key)] = by_k_key_sum.get((it.k, key), 0.0) + sum(vals)
                    by_k_key_cnt[(it.k, key)] = by_k_key_cnt.get((it.k, key), 0) + len(vals)
            per_item.append({"item": it.item_id, "k": it.k, "n_tokens": cnt, "value_nll_per_token": tot / cnt, "by_key": key_nll})
    finally:
        model.train(was_training)

    by_k: dict[str, Any] = {}
    for k in sorted(by_k_cnt):
        row: dict[str, Any] = {
            "n_tokens": by_k_cnt[k],
            "value_nll_per_token": by_k_sum[k] / max(by_k_cnt[k], 1),
            "by_key": {
                key: (by_k_key_sum[(k, key)] / by_k_key_cnt[(k, key)]) if by_k_key_cnt.get((k, key), 0) else math.nan
                for key in KEYS
            },
        }
        by_k[str(k)] = row
    return {"n_items": len(per_item), "by_k": by_k, "items": per_item}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--lora", default="", help="path to adapter directory (omit for base model)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B")
    ap.add_argument("--split-seed", default="pilot-v1")
    ap.add_argument("--frac-val", type=float, default=0.05)
    ap.add_argument("--frac-test-id", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-compounds", type=int, default=40)
    ap.add_argument("--heldout-frac", type=float, default=1.0)
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--k", default="0,1,2,3,4")
    ap.add_argument("--probe-splits", default="test_id,test_rearranged,test_perovskite")
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--head-chunk", type=int, default=256)
    args = ap.parse_args(argv)

    t0 = time.time()
    tok: TokenizerLike = MockTokenizer() if args.tokenizer == "mock" else HFTokenizer.from_pretrained(args.tokenizer)
    pool = MasterPool.from_jsonl(args.pool).with_splits(SplitRule(seed=args.split_seed, frac_val=args.frac_val, frac_test_id=args.frac_test_id))
    ks = [int(k) for k in args.k.split(",") if k != ""]
    game_cfg = GameConfig.training()

    if args.lora:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(args.device)
        model = PeftModel.from_pretrained(base, args.lora)
    else:
        from transformers import AutoModelForCausalLM

        dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(args.device)
    model.eval()

    out: dict[str, Any] = {"model": args.model, "lora": args.lora or None, "k": ks, "heldout_frac": args.heldout_frac, "n_items": args.n_items, "splits": {}}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for split in [s for s in args.probe_splits.split(",") if s]:
        if not pool.compounds_in(split):
            out["splits"][split] = {"skipped": "no compounds"}
            continue
        sampler = EpisodeSampler(pool, SamplerConfig(n_compounds=args.pool_compounds, answer_splits=(split,), distractor_splits=("train",),
                                                     min_answer_split_frac=args.heldout_frac, seed=f"eval:{args.seed}"))
        items = build_probe_items(sampler, tok, game_cfg, args.n_items, ks, tag=f"probe-{split}", enable_thinking=args.thinking)
        res = score_items_nll(model, items, head_chunk=args.head_chunk)
        out["splits"][split] = {"n_items": res["n_items"], "by_k": res["by_k"]}
        items_path = out_path.parent / f"probe_nll_{split}_items.jsonl"
        with open(items_path, "w", encoding="utf-8", newline="\n") as f:
            for row in res["items"]:
                f.write(json.dumps(row) + "\n")
        print(f"[probe-nll/{split}] " + "  ".join(f"k={k}:{v['value_nll_per_token']:.4f}" for k, v in res["by_k"].items()), flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
