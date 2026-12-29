"""CPU tests of the environment, the token masks and the loss.

Sections
  1. pool loading and splits
  2. parity with Crystal-Bench v1.0 (crystals_mcp.py / eval_api.py), read-only
  3. reward and termination rules
  4. episode sampler, design-window mode
  5. chat format and tool-call parsing
  6. token alignment and masks (mock tokenizer and the real Qwen3 tokenizer)
  7. gradient isolation and loss arithmetic on plain tensors
  8. a tiny Qwen3 model: chunked backward, sampler/trainer agreement, rollout -> loss -> step
"""
from __future__ import annotations

import json
import math
import random

import pytest
import torch

from conftest import SMALL_GAME, ShortContext, make_tiny_lm
from rl.chat import (CONTROL_STRINGS, IM_END, MockTokenizer, assert_matches_hf_template, neutralize, parse_tool_calls,
                     render_assistant_tool_call, render_prompt, render_tool_turn, split_thinking)
from rl.env import (DESIGN_MATCH_TEXT, MATCH_TEXT, TOOLS, TWIN_TOL, CrystalGame, DesignWindow, EpisodeSampler, GameConfig, QeRecord,
                    SamplerConfig, TaskContext, ToolCall, ToolResult, build_design_system_prompt, build_system_prompt, build_task_prompt,
                    episode_score, execute_tool_call, full_pool_spec, openai_tools)
from rl.masking import (CLS_ACTION, CLS_NUDGE, CLS_OBS_QE_KEY, CLS_OBS_QE_OTHER, CLS_OBS_QE_VALUE, CLS_OBS_TOOL, CLS_PROMPT,
                        CLS_TEMPLATE, OBS_SCOPES, AlignmentError, LossConfig, TokenStream, build_masks, check_isolation,
                        group_advantages, locate_dft_lines, reference_batch_loss, rows_loss, sequence_loss, sequence_weights,
                        target_rows)
from rl.pool import KEYS, MasterPool, PoolIndex, SplitRule, make_synthetic_records
from rl.rollout import (Generation, HFPolicy, RolloutConfig, ScriptedPolicy, VLLMPolicy, VLLMServer, _normalize, answer_policy,
                        derive_seed, random_guess_policy, run_batch, run_episode, summarize)
from rl.train import model_parts, prepare_seq, seq_forward_backward, trainable_params


# ================================================================================================
# helpers
# ================================================================================================

def make_ctx(pool, n=10, index=0, cfg=None, seed="t", cls=TaskContext, **sampler_kw):
    spec = EpisodeSampler(pool, SamplerConfig(n_compounds=n, seed=seed, **sampler_kw)).identify(index)
    return cls(spec, cfg or GameConfig())


def wrong_ids(ctx):
    return [r[0] for r in ctx.spec.rows if not ctx.is_match(r[0])]


def qe(i):
    return [ToolCall("qe_run", {"id": i})]


def call(name, args, reasoning="Compare volumes."):
    return render_assistant_tool_call(name, args, reasoning)


@pytest.fixture(params=["mock", "qwen3"])
def any_tok(request):
    return MockTokenizer() if request.param == "mock" else request.getfixturevalue("hf_tok")


# ================================================================================================
# 1. pool loading and splits
# ================================================================================================

NACL = dict(lattice="fcc", a=5.0, atoms=[["Na", [0, 0, 0]], ["Cl", [0.5, 0.5, 0.5]]],
            pressure_GPa=1.234, band_gap_eV=5.006, magnetic_moment=-0.004, band_width_eV=3.0)


def test_pool_jsonl_round_trip(tmp_path, syn_pool):
    path = tmp_path / "pool.jsonl"
    syn_pool.write_jsonl(path)
    assert MasterPool.from_jsonl(path).entries == syn_pool.entries


def test_loader_skips_unusable_lines_and_reads_flags():
    recs = [
        {**NACL, "id": 1},
        {**NACL, "id": 2, "a": 5.1, "ok": False},
        {**NACL, "id": 3, "a": 5.2, "dropped": "twin"},
        {**NACL, "id": 4, "a": 5.3, "jump": True},
        {**NACL, "id": None, "a": 5.4},
        {**NACL, "id": 6, "a": 5.5, "band_gap_eV": None},
        {**NACL, "id": 7, "a": 5.6, "twin": True},
        {**NACL, "id": 8, "a": 5.7, "playable": False},
        {"id": 9, "lattice": "fcc", "a_angstrom": 5.8123456, "atoms": "Na 0 0 0; Cl 0.5 0.5 0.5", **{k: NACL[k] for k in KEYS}},
    ]
    pool = MasterPool.from_records(recs)
    assert [e.uid for e in pool.entries] == [1, 7, 8, 9]
    e1 = pool.by_uid[1]
    assert e1.values == (1.23, 5.01, 0.0, 3.0)
    assert str(e1.values[2]) == "0.0"                    # never "-0.0" in a prompt
    assert e1.atoms == pool.by_uid[9].atoms == "Na 0 0 0; Cl 0.5 0.5 0.5"
    assert pool.by_uid[9].a == 5.812
    assert [pool.by_uid[i].answerable for i in (1, 7, 8, 9)] == [True, False, False, True]
    assert len(pool.compounds) == 1


def test_loader_assigns_ids_only_when_the_file_has_none():
    recs = make_synthetic_records(6, seed=1)
    for r in recs:
        del r["id"]
    assert [e.uid for e in MasterPool.from_records(recs).entries] == list(range(1, len(recs) + 1))
    with pytest.raises(ValueError, match="Duplicate ids"):
        MasterPool.from_records([{**NACL, "id": 1}, {**NACL, "id": 1, "a": 5.1}])


def test_rule_based_split(syn_pool):
    for e in syn_pool.entries:
        if e.structure == "perovskite":
            assert e.split == "test_perovskite"
        elif "rearranged" in e.version:
            assert e.split == "test_rearranged"
        else:
            assert e.split in ("train", "val", "test_id")
    # a split is a property of the compound label, so no label is on two sides
    by_group: dict[str, set] = {}
    for e in syn_pool.entries:
        if e.split in ("train", "val", "test_id"):
            by_group.setdefault(e.group, set()).add(e.split)
    assert all(len(s) == 1 for s in by_group.values())
    # and it does not depend on which other compounds are in the file
    half = MasterPool.from_records(make_synthetic_records(96, seed=0)[:150]).with_splits(SplitRule(frac_val=0.10, frac_test_id=0.15))
    assert all(e.split == syn_pool.by_uid[e.uid].split for e in half.entries)


def test_pilot_pool_format_loads_and_gets_a_validation_split():
    """dft/verify.py writes explicit train / test_* labels and no "val"."""
    recs = make_synthetic_records(120, seed=5)
    for r in recs:
        r["split"] = "test_perovskite" if r["structure"] == "perovskite" else "test_rearranged" if r["version"] == "rearranged" else "train"
        r["klass"] = "other"
        r["playable"] = True
    pool = MasterPool.from_records(recs).with_splits(SplitRule(frac_val=0.2))
    counts = pool.split_counts()
    assert set(counts) == {"train", "val", "test_perovskite", "test_rearranged"}
    labelled = {r["id"]: r["split"] for r in recs}
    for e in pool.entries:
        assert e.split == labelled[e.uid] or (labelled[e.uid] == "train" and e.split == "val")
        assert e.klass == "other"
    for members in pool.compounds.values():
        assert len({m.split for m in members}) == 1
    # the carve-out is a hash of the compound label: the same in any subset of the file
    sub = MasterPool.from_records(recs[:100]).with_splits(SplitRule(frac_val=0.2))
    assert all(e.split == pool.by_uid[e.uid].split for e in sub.entries)
    # an explicit "val" label switches the carve-out off
    recs[0]["split"] = "val"
    again = MasterPool.from_records(recs).with_splits(SplitRule(frac_val=0.2))
    assert sum(e.split == "val" for e in again.entries) == 1


# ================================================================================================
# 2. parity with Crystal-Bench v1.0
# ================================================================================================

def test_v1_pool_is_loaded_exactly(bench):
    assert len(bench.pool.entries) == 1210 and len(bench.pool.compounds) == 413
    mine = PoolIndex([(e.uid, e.lattice, e.a, e.atoms) for e in bench.pool.entries])
    assert mine.rows == bench.ref_index.rows
    assert mine.compounds == bench.ref_index.compounds
    assert mine.by_id == bench.ref_index.by_id
    for e in bench.pool.entries:
        ref = bench.ref_results[e.uid]
        assert e.value_dict() == ref and [repr(v) for v in e.values] == [repr(ref[k]) for k in KEYS]
    assert all(e.answerable for e in bench.pool.entries)


def test_v1_prompts_and_tool_schemas_are_identical(bench):
    assert TOOLS == bench.mcp.TOOLS
    ctx = TaskContext(full_pool_spec(bench.pool, bench.pool.entries[0].uid, "x"), GameConfig())
    assert ctx.system_prompt == bench.api.build_system_prompt(bench.ref_index, 8, 200_000)
    assert TaskContext(full_pool_spec(bench.pool, bench.pool.entries[0].uid, "x"), GameConfig(max_runs=5, max_output_tokens=9_000)).system_prompt \
        == bench.api.build_system_prompt(bench.ref_index, 5, 9_000)
    answers = json.loads(bench.answers.read_text(encoding="utf-8"))
    assert len(answers) == 50
    for x in answers:
        spec = full_pool_spec(bench.pool, int(x["id"]), x["task"])
        assert build_task_prompt(spec.results[spec.answer_id], 8) == bench.api.build_task_prompt(x, 8)


def _oracles(bench, answer_id, cfg=None):
    ctx = TaskContext(full_pool_spec(bench.pool, answer_id, "parity"), cfg or GameConfig())
    game = CrystalGame(ctx)
    ref = bench.api.LocalGameOracle(bench.ref_index, bench.ref_results, answer_id, ctx.cfg.max_runs)
    return ctx, game, ref


def test_v1_query_pool_fuzz(bench):
    rng = random.Random(0)
    ids = [e.uid for e in bench.pool.entries]
    elements = sorted({el for c in bench.ref_index.compounds for el in c["elements"]})
    props = {
        "grouped": lambda: rng.choice([True, False]),
        "ids": lambda: rng.sample(ids, rng.randint(0, 6)) + rng.choice([[], [10 ** 6], ["7"]]),
        "elements_all": lambda: rng.sample(elements, rng.randint(1, 2)),
        "elements_any": lambda: rng.sample(elements, rng.randint(1, 3)),
        "elements_none": lambda: rng.sample(elements, rng.randint(1, 3)),
        "lattice": lambda: rng.choice(["fcc", "sc", "bcc"]),
        "prototype": lambda: rng.choice(["rocksalt", "zincblende", "cscl", "fluorite", "halfheusler", "perovskite", "nope"]),
        "n_atoms": lambda: rng.choice([2, 3, 5, 4]),
        "valence_parity": lambda: rng.choice(["odd", "even", "ODD"]),
        "valence_min": lambda: rng.randint(2, 30),
        "valence_max": lambda: rng.randint(2, 40),
        "a_min": lambda: rng.uniform(3, 7),
        "a_max": lambda: rng.uniform(3, 8),
        "nn_min": lambda: rng.uniform(1.5, 3.5),
        "nn_max": lambda: rng.uniform(1.5, 4.0),
        "vol_min": lambda: rng.uniform(15, 120),
        "vol_max": lambda: rng.uniform(15, 300),
        "formula_contains": lambda: rng.choice(["O", "ti", "Fe", "zz", "Na 0", ""]),
        "sort_by": lambda: rng.choice(["id", "a", "a_min", "a_max", "nn_dist", "cell_vol", "valence_e", "formula", "bogus"]),
        "descending": lambda: rng.choice([True, False]),
        "limit": lambda: rng.choice([1, 5, 60, 450, 1000, 0, -3, "7", None]),
        "offset": lambda: rng.choice([0, 3, 100, -1, "2"]),
    }
    assert set(props) == set(TOOLS[0]["inputSchema"]["properties"])
    _, game, ref = _oracles(bench, ids[0])
    n_rows = 0
    for _ in range(600):
        args = {k: props[k]() for k in rng.sample(sorted(props), rng.randint(0, 5))}
        mine = execute_tool_call(game.oracle, "query_pool", args, False)
        theirs = bench.api.execute_tool_call(ref, "query_pool", args, False)
        assert mine[:3] == theirs, args
        n_rows += mine[0].count('"formula"')
    assert n_rows > 1000        # the fuzz returned real rows, not only empty results


def test_v1_calc_parity(bench):
    cases = [
        {"expressions": {"a": "1+2", "b": "a*3", "c": "b/7"}},
        {"expressions": {"x": "sqrt(2)", "y": "cbrt(27)", "z": "log(e)", "w": "B*Bp"}, "vars": {"B": 160, "Bp": 4.2}},
        {"expressions": {"eta": "a0/a", "P": "1.5*B*(eta**7 - eta**5)"}, "vars": {"B": 160, "a0": 4.2, "a": 4.1}},
        {"expressions": {"r": "solve('x**2-2', 'x', 0, 2)", "s": "solve('x-10', 'x', 0, 2)"}},
        {"expressions": {"bad": "__import__('os')", "attr": "(1).real", "name": "undefined_name + 1"}},
        {"expressions": {"d": "1/0", "big": "9**9**9", "neg": "(-8)**0.5", "ln": "log(-1)"}},
        {"expressions": '{"a": "2**10"}', "vars": '{"k": 3}'},
        {"expressions": {f"e{i}": str(i) for i in range(100)}},
        {"expressions": {"c": "1 if 2 > 1 else 0", "m": "min(3, 4) + max(1, 2) + abs(-3) + pi", "f": "7 // 2 + 7 % 2"}},
        {"expressions": {"long": "1+" * 300 + "1"}},
        {"expressions": {"s": "sin(1) + cos(1) + exp(1) + log10(100) + pow(2, 3)"}},
        {},
        {"expressions": []},
        {"expressions": "not json"},
        {"vars": {"a": "x"}, "expressions": {"y": "a+1"}},
    ]
    _, game, ref = _oracles(bench, bench.pool.entries[0].uid)
    for args in cases:
        assert execute_tool_call(game.oracle, "calc", args, False)[:3] == bench.api.execute_tool_call(ref, "calc", args, False), args


def _random_turns(rng, ids, answer, n_turns):
    turns = []
    for _ in range(n_turns):
        kind = rng.random()
        out = rng.choice([40, 300, 900, 2500, 6000])
        if kind < 0.55:
            rid = rng.choice([rng.choice(ids), rng.choice(ids), rng.choice(ids), str(rng.choice(ids)), float(rng.choice(ids)),
                              answer if rng.random() < 0.25 else rng.choice(ids), 10 ** 7, "abc", None, True, -3, 2.5])
            calls = [("qe_run", {"id": rid})]
            if rng.random() < 0.2:
                calls.append(("qe_run", {"id": rng.choice(ids)}))
            if rng.random() < 0.2:
                calls.insert(0, ("query_pool", {"limit": 2, "lattice": "sc"}))
            turns.append((calls, "tool_use", out))
        elif kind < 0.68:
            turns.append(([("query_pool", {"ids": rng.sample(ids, 3), "grouped": False})], "tool_use", out))
        elif kind < 0.76:
            turns.append(([("calc", {"expressions": {"x": "2**0.5", "y": "x*3"}})], "tool_use", out))
        elif kind < 0.82:
            turns.append(([("lookup", {"id": 1}), ("qe_run", None)], "tool_use", out))
        elif kind < 0.92:
            turns.append(([], "stop", out))
        else:
            turns.append(([], "max_tokens", out))
    return turns


def test_v1_whole_game_parity_with_process_parsed_turn(bench, tmp_path):
    """Random games through eval_api.process_parsed_turn and through CrystalGame: same text, same outcome."""
    api = bench.api

    class Adapter(api.ProviderAdapter):
        name = "fake"

        def __init__(self):
            self.model, self.effort = "fake", "none"

        def append_tool_results(self, history, tool_results):
            history.append(("tools", [(t["content"], t["is_error"]) for t in tool_results]))

        def append_user_nudge(self, history, text):
            history.append(("nudge", text))

    rng = random.Random(1)
    all_ids = [e.uid for e in bench.pool.entries]
    seen_reasons: dict[str, int] = {}
    for answer in rng.sample(all_ids, 6):
        for g_i in range(40):
            cfg = GameConfig(max_runs=8, max_output_tokens=rng.choice([200_000, 20_000, 9_000]), per_turn_max_tokens=64_000,
                             max_turns=rng.choice([32, 32, 6]))
            ctx, game, ref_oracle = _oracles(bench, answer, cfg)
            ids = rng.sample(all_ids, 11) + [answer]
            adapter = Adapter()
            g = api.GameState({"task": "parity", "id": answer}, tmp_path / "unused", ref_oracle, [], cfg.max_output_tokens, "fake", "fake", "none", False)
            for calls, stop, out_tokens in _random_turns(rng, ids, answer, 40):
                cap = game.next_turn_cap()
                ref_cap = min(cfg.per_turn_max_tokens, g.remaining_output_budget())
                if ref_cap < 512:       # run_live_game
                    g.done, g.termination_reason = True, "token_cap"
                assert (cap is None) == g.done
                if cap is None:
                    break
                assert cap == ref_cap
                n_hist = len(g.history)
                parsed = {"assistant_history_items": [], "text": "", "reasoning_summary": "", "stop_reason": stop,
                          "tool_calls": [{"id": f"c{i}", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)],
                          "usage": {"input": 0, "output": out_tokens, "thinking": 0, "cache_write": 0, "cache_read": 0}}
                api.process_parsed_turn(g, adapter, parsed, cfg.max_turns)
                res = game.step([ToolCall(n, a) for n, a in calls], out_tokens, "max_tokens" if stop == "max_tokens" else "stop")
                new = g.history[n_hist:]
                ref_tools = next((x[1] for x in new if x[0] == "tools"), [])
                ref_nudge = next((x[1] for x in new if x[0] == "nudge"), None)
                assert [(r.content, r.is_error) for r in res.tool_results] == ref_tools
                assert res.nudge == ref_nudge
                assert (res.done, res.termination_reason) == (g.done, g.termination_reason)
                if res.done:
                    break
            assert game.termination_reason == g.termination_reason
            mine, theirs = game.oracle.score_dict(), g.oracle.score_dict()
            for d in (mine, theirs):
                for ev in d["events"]:
                    ev.pop("ts")
            assert mine == theirs
            assert game.score() == episode_score(theirs["solved"], theirs["runs"], 8)
            assert game.format_errors == 0
            seen_reasons[game.termination_reason] = seen_reasons.get(game.termination_reason, 0) + 1
    # every way a v1.0 game can end was exercised ("" = still running when the script ran out)
    assert {"solved", "max_runs", "no_tool_call", "token_cap", "max_turns"} <= set(seen_reasons), seen_reasons
    assert not (tmp_path / "unused").exists()


# ================================================================================================
# 3. reward and termination rules
# ================================================================================================

def test_score_formula():
    assert [episode_score(True, r) for r in range(1, 9)] == [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]
    assert episode_score(False, 8) == 0.0 and episode_score(False, 3) == 0.0


@pytest.mark.parametrize("r", range(1, 9))
def test_solving_on_run_r_scores_nine_minus_r_over_eight(syn_pool, r):
    ctx = make_ctx(syn_pool)
    game, wrong = CrystalGame(ctx), wrong_ids(ctx)
    for k in range(r - 1):
        res = game.step(qe(wrong[k]), 50, "stop")
        assert not res.done and '"result": "no match"' in res.tool_results[0].content
    res = game.step(qe(ctx.spec.answer_id), 50, "stop")
    assert res.done and res.termination_reason == "solved" and game.solved      # stops at once, no further model turn
    assert game.runs == r and game.score() == (9 - r) / 8
    assert game.next_turn_cap() is None
    body = json.loads(res.tool_results[0].content.split("\n[Budget")[0])
    assert list(body) == ["id", *KEYS, "result", "runs_used", "runs_left", "input"]
    assert body["result"] == MATCH_TEXT and body["runs_used"] == r and body["runs_left"] == 8 - r
    assert {k: body[k] for k in KEYS} == ctx.spec.results[ctx.spec.answer_id]
    with pytest.raises(AssertionError):
        game.step(qe(wrong[0]), 1, "stop")


def test_eight_wrong_runs_end_the_game_with_zero(syn_pool):
    ctx = make_ctx(syn_pool)
    game, wrong = CrystalGame(ctx), wrong_ids(ctx)
    for k in range(8):
        res = game.step(qe(wrong[k]), 50, "stop")
        assert res.done == (k == 7)
    assert res.termination_reason == "max_runs" and not game.solved and game.runs == 8 and game.score() == 0.0
    # the oracle itself refuses a ninth new id
    assert game.oracle.qe_run(wrong[8]) == {"error": "All 8 runs are used."}
    assert game.oracle.qe_run(wrong[0])["runs_used"] == 8        # a repeat is still answered


def test_at_most_one_qe_run_per_turn(syn_pool):
    ctx = make_ctx(syn_pool)
    game, wrong = CrystalGame(ctx), wrong_ids(ctx)
    res = game.step(qe(wrong[0]) + qe(wrong[1]) + qe(ctx.spec.answer_id), 50, "stop")
    first, second, third = res.tool_results
    assert first.qe is not None and not first.is_error
    for extra in (second, third):
        assert extra.is_error and extra.qe is None and extra.content.startswith("Error: at most one qe_run is allowed per turn")
    assert game.runs == 1 and not game.solved and not res.done
    assert game.oracle.runs == [wrong[0]]
    # other tools in the same turn are all executed, and a failed qe_run does not use up the slot
    res = game.step([ToolCall("query_pool", {"limit": 1}), ToolCall("calc", {"expressions": {"x": "1+1"}}),
                     ToolCall("qe_run", {"id": 10 ** 9}), ToolCall("qe_run", {"id": wrong[1]})], 50, "stop")
    assert [r.is_error for r in res.tool_results] == [False, False, True, False]
    assert "Unknown input id" in res.tool_results[2].content and game.runs == 2
    assert game.tool_counts == {"qe_run": 5, "query_pool": 1, "calc": 1}


def test_repeats_and_bad_ids_are_free(syn_pool):
    ctx = make_ctx(syn_pool)
    game, wrong = CrystalGame(ctx), wrong_ids(ctx)
    game.step(qe(wrong[0]), 10, "stop")
    res = game.step(qe(wrong[0]), 10, "stop")
    assert game.runs == 1 and res.tool_results[0].qe.new is False and res.tool_results[0].qe.runs_used == 1
    for bad in (10 ** 9, "abc", None, True, -1, 2.5, [1]):
        res = game.step(qe(bad), 10, "stop")
        assert res.tool_results[0].is_error and res.tool_results[0].qe is None and game.runs == 1
    for ok in (str(wrong[1]), float(wrong[2]), f" {wrong[3]} "):
        assert game.step(qe(ok), 10, "stop").tool_results[0].qe is not None
    assert game.runs == 4
    res = game.step([ToolCall("launch", {})], 10, "stop")
    assert res.tool_results[0].content.startswith("Error: unknown tool 'launch'") and res.tool_results[0].is_error


def test_budget_footer(syn_pool):
    ctx = make_ctx(syn_pool)
    game = CrystalGame(ctx)
    res = game.step(qe(wrong_ids(ctx)[0]), 1234, "stop")
    assert res.tool_results[0].content.endswith("\n[Budget: qe_runs 1/8 (7 left) | output_tokens 1,234/200,000 (198,766 left)]")
    res = game.step([ToolCall("query_pool", {"limit": 1})], 1000, "stop")
    assert res.tool_results[0].content.endswith("\n[Budget: qe_runs 1/8 (7 left) | output_tokens 2,234/200,000 (197,766 left)]")


def test_turns_without_a_tool_call(syn_pool):
    ctx = make_ctx(syn_pool)
    game = CrystalGame(ctx)
    res = game.step([], 100, "stop")
    assert not res.done and res.nudge.startswith("The game is still active (0/8 runs used, not yet matched; 199,900 output tokens left)")
    res = game.step([], 100, "stop")
    assert res.done and res.termination_reason == "no_tool_call" and res.nudge is None and game.score() == 0.0

    game = CrystalGame(ctx)
    for _ in range(2):      # two cut-off turns get the cut-off message
        res = game.step([], 100, "max_tokens")
        assert not res.done and res.nudge.startswith("Your previous response hit the per-turn output limit without calling a tool.")
    res = game.step([], 100, "max_tokens")      # the third falls through to the one generic reminder
    assert not res.done and res.nudge.startswith("The game is still active")
    res = game.step([], 100, "max_tokens")
    assert res.done and res.termination_reason == "no_tool_call"


def test_token_cap_and_turn_cap(syn_pool):
    ctx = make_ctx(syn_pool, cfg=GameConfig(max_output_tokens=1000, per_turn_max_tokens=600, min_turn_tokens=512))
    game = CrystalGame(ctx)
    assert game.next_turn_cap() == 600
    assert not game.step([ToolCall("query_pool", {"limit": 1})], 600, "stop").done
    assert game.next_turn_cap() is None and game.termination_reason == "token_cap"      # 400 left < 512

    game = CrystalGame(ctx)
    res = game.step([ToolCall("query_pool", {"limit": 1})], 1000, "stop")
    assert res.done and res.termination_reason == "token_cap"
    game = CrystalGame(ctx)
    res = game.step([], 1000, "stop")
    assert res.done and res.termination_reason == "token_cap" and res.nudge is None

    ctx = make_ctx(syn_pool, cfg=GameConfig(max_turns=3))
    game = CrystalGame(ctx)
    for k in range(3):
        res = game.step([ToolCall("query_pool", {"limit": 1})], 10, "stop")
    assert res.done and res.termination_reason == "max_turns" and game.turn == 3
    # a match on the last allowed turn still counts
    game = CrystalGame(ctx)
    game.step([ToolCall("query_pool", {"limit": 1})], 10, "stop")
    game.step([ToolCall("query_pool", {"limit": 1})], 10, "stop")
    assert game.step(qe(ctx.spec.answer_id), 10, "stop").termination_reason == "solved" and game.score() == 1.0


def test_unparseable_tool_calls_get_an_error_response(syn_pool):
    ctx = make_ctx(syn_pool)
    game = CrystalGame(ctx)
    res = game.step([ToolCall(error="could not parse tool call JSON"), ToolCall("qe_run", [1, 2]), ToolCall("qe_run", '{"id": %d}' % wrong_ids(ctx)[0])], 10, "stop")
    a, b, c = res.tool_results
    assert a.is_error and a.format_error and a.name == "invalid" and a.content.startswith("Error: could not parse tool call JSON\n[Budget")
    assert b.is_error and b.format_error and "must be a JSON object" in b.content
    assert c.qe is not None and not c.format_error        # arguments given as a JSON string are accepted
    assert game.format_errors == 2 and not res.done and game.runs == 1


# ================================================================================================
# 4. episode sampler and design-window mode
# ================================================================================================

def test_sampler_is_a_pure_function_of_seed_tag_index(syn_pool):
    cfg = SamplerConfig(n_compounds=12, seed="7")
    s1, s2 = EpisodeSampler(syn_pool, cfg), EpisodeSampler(syn_pool, cfg)
    for i in range(25):
        a, b = s1.identify(i), s2.identify(i)
        assert (a.rows, a.results, a.answer_id, a.meta) == (b.rows, b.results, b.answer_id, b.meta)
        entries = [syn_pool.by_uid[u] for u in a.meta["uid_of"].values()]
        assert all(e.split == "train" for e in entries)                      # no held-out crystal in a training prompt
        assert 10 <= len({e.ckey for e in entries}) <= 12
        assert [r[0] for r in a.rows] == list(range(1, len(a.rows) + 1))     # fresh ids 1..N
        assert a.results[a.answer_id] == syn_pool.by_uid[a.meta["answer_uid"]].value_dict()
        for row in a.rows:
            e = syn_pool.by_uid[a.meta["uid_of"][row[0]]]
            assert row == (row[0], e.lattice, e.a, e.atoms) and a.results[row[0]] == e.value_dict()
        ans = [a.results[a.answer_id][k] for k in KEYS]
        for i_d, v in a.results.items():                                     # nothing indistinguishable from the answer
            assert i_d == a.answer_id or not all(abs(v[k] - x) < t for k, x, t in zip(KEYS, ans, TWIN_TOL))
    assert s1.identify(0).rows != s1.identify(1).rows
    assert s1.identify(0, tag="val").rows != s1.identify(0, tag="train").rows
    assert EpisodeSampler(syn_pool, SamplerConfig(n_compounds=12, seed="8")).identify(0).rows != s1.identify(0).rows


def test_answer_ids_carry_no_information(syn_pool):
    s = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=10, seed="u"))
    pos = [(sp.answer_id - 1) / (len(sp.rows) - 1) for sp in (s.identify(i) for i in range(400))]
    assert 0.44 < sum(pos) / len(pos) < 0.56 and min(pos) < 0.1 and max(pos) > 0.9


def test_pool_size_is_configurable(syn_pool):
    n_train = len(syn_pool.compounds_in("train"))
    for n in (5, 30, None, 10 ** 6):
        spec = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=n, seed="s")).identify(0)
        got = len({syn_pool.by_uid[u].ckey for u in spec.meta["uid_of"].values()})
        want = n_train if n is None or n >= n_train else n
        assert want - 2 <= got <= want
    spec = full_pool_spec(syn_pool, syn_pool.entries[4].uid, "full")
    assert [r[0] for r in spec.rows] == [e.uid for e in syn_pool.entries] and spec.answer_id == syn_pool.entries[4].uid


def test_heldout_sampler_mixes_heldout_answers_with_train_distractors(syn_pool):
    for split in ("val", "test_id", "test_rearranged", "test_perovskite"):
        s = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=12, answer_splits=(split,), distractor_splits=("train",),
                                                   min_answer_split_frac=0.25, seed="0"))
        for i in range(8):
            spec = s.identify(i)
            entries = [syn_pool.by_uid[u] for u in spec.meta["uid_of"].values()]
            assert syn_pool.by_uid[spec.meta["answer_uid"]].split == split == spec.meta["split"]
            assert {e.split for e in entries} <= {"train", split}
            n_held = len({e.ckey for e in entries if e.split == split})
            assert 1 <= n_held <= max(3, len(syn_pool.compounds_in(split)))
            assert any(e.split == "train" for e in entries)


def test_flagged_twins_are_distractors_but_never_the_answer():
    recs = make_synthetic_records(20, seed=3)
    for r in recs:
        r["split"] = "train"
        r["twin"] = r["id"] % 3 != 0
    pool = MasterPool.from_records(recs).with_splits(SplitRule(frac_val=0.0))
    s = EpisodeSampler(pool, SamplerConfig(n_compounds=8))
    twin_in_pool = False
    for i in range(80):
        spec = s.identify(i)
        assert pool.by_uid[spec.meta["answer_uid"]].answerable
        twin_in_pool |= any(not pool.by_uid[u].answerable for u in spec.meta["uid_of"].values())
    assert twin_in_pool


def test_design_window_bounds():
    w = DesignWindow((("band_gap_eV", 1.0, 2.0), ("magnetic_moment", 0.5, None), ("pressure_GPa", None, 3.0)))
    v = dict(pressure_GPa=3.0, band_gap_eV=1.0, magnetic_moment=0.5, band_width_eV=9.0)
    assert w.satisfied(v)                                   # bounds are inclusive
    assert not w.satisfied({**v, "band_gap_eV": 2.01}) and not w.satisfied({**v, "magnetic_moment": 0.49}) and not w.satisfied({**v, "pressure_GPa": 3.01})
    assert w.rows() == [("Band gap", "between 1.00 and 2.00 eV"), ("Magnetic moment", "at least 0.50 μB per primitive cell"), ("Pressure", "at most 3.00 GPa")]
    assert DesignWindow((("band_gap_eV", 0.0, 0.0),)).rows() == [("Band gap", "exactly 0.00 eV")]


def test_design_window_game(syn_pool):
    s = EpisodeSampler(syn_pool, SamplerConfig(n_compounds=20, seed="d"))
    n_multi = 0
    for i in range(20):
        spec = s.design(i)
        ctx = TaskContext(spec, GameConfig())
        matches = [r[0] for r in spec.rows if ctx.is_match(r[0])]
        assert spec.meta["anchor_id"] in matches and len(matches) == spec.meta["n_matching_inputs"] >= 1
        assert len(matches) <= max(1, int(0.10 * len(spec.rows))) or len(spec.window.bounds) == 4
        n_multi += len(matches) > 1
        assert ctx.system_prompt.startswith("# Crystal Design-Window Task") and "identify that exact integer input ID" not in ctx.system_prompt
        assert "| Output | Requirement |" in ctx.task_prompt and "Any input that meets them counts." in ctx.task_prompt
        game = CrystalGame(ctx)
        non = [r[0] for r in spec.rows if not ctx.is_match(r[0])]
        res = game.step(qe(non[0]), 10, "stop")
        assert not res.done and '"result": "no match"' in res.tool_results[0].content
        res = game.step(qe(matches[-1]), 10, "stop")        # any input inside the window wins, not only the anchor
        assert res.done and game.solved and DESIGN_MATCH_TEXT in res.tool_results[0].content and res.tool_results[0].qe.match
        assert game.score() == 0.875
    assert n_multi >= 1
    # apart from the three goal sentences the design prompt is the identification prompt, pool table included
    index = TaskContext(s.identify(0), GameConfig()).pool
    ident, design = build_system_prompt(index, 8, 200_000).splitlines(), build_design_system_prompt(index, 8, 200_000).splitlines()
    assert len(ident) == len(design) and sum(a != b for a, b in zip(ident, design)) == 3


# ================================================================================================
# 5. chat format and parsing
# ================================================================================================

def test_parse_tool_calls():
    one = '<tool_call>\n{"name": "qe_run", "arguments": {"id": 17}}\n</tool_call>'
    assert [(c.name, c.arguments, c.error) for c in parse_tool_calls(one)] == [("qe_run", {"id": 17}, None)]
    two = one + '\n<tool_call>{"name":"calc","arguments":{"expressions":{"x":"1"}}}</tool_call> trailing words'
    assert [c.name for c in parse_tool_calls(two)] == ["qe_run", "calc"]
    assert parse_tool_calls("no call here") == []
    bad_json, not_obj, no_name, open_only = (parse_tool_calls(t) for t in (
        "<tool_call>{name: qe_run}</tool_call>", "<tool_call>[1, 2]</tool_call>",
        '<tool_call>{"arguments": {"id": 1}}</tool_call>', '<tool_call>\n{"name": "qe_run", "arguments": {"id": 1}}'))
    for calls in (bad_json, not_obj, no_name, open_only):
        assert len(calls) == 1 and calls[0].error and calls[0].name is None
    assert "unterminated" in open_only[0].error
    mixed = parse_tool_calls(one + "<tool_call>{oops}</tool_call>" + one)
    assert [c.error is None for c in mixed] == [True, False, True]
    many = parse_tool_calls(one * 20, max_calls=16)
    assert len(many) == 17 and many[-1].error.startswith("too many tool calls") and all(c.error is None for c in many[:16])
    assert parse_tool_calls('<tool_call>{"name": "qe_run"}</tool_call>')[0].arguments == {}


def test_split_thinking():
    assert split_thinking("<think>\nabc\n</think>\n\nanswer") == ("abc", "answer", True)
    assert split_thinking("abc\n</think>\n\nanswer") == ("abc", "answer", True)          # generation prompt already opened <think>
    assert split_thinking("<think>\ncut off mid thought <tool_call>") == ("cut off mid thought <tool_call>", "", False)
    assert split_thinking("plain answer") == ("", "plain answer", True)
    # a tool call written inside an unclosed think block is not a tool call
    assert parse_tool_calls(split_thinking('<think>\n<tool_call>{"name": "qe_run", "arguments": {"id": 1}}</tool_call>')[1]) == []


def test_neutralize_breaks_every_control_string(any_tok):
    control_ids = {any_tok.encode(s)[0] for s in CONTROL_STRINGS if len(any_tok.encode(s)) == 1}
    assert {any_tok.im_end_id, any_tok.im_start_id, any_tok.eot_id} <= control_ids
    for s in CONTROL_STRINGS:
        out = neutralize(f"a{s}b{s}")
        assert s not in out and not control_ids & set(any_tok.encode(out)), s
    assert neutralize("plain <text> | a|b") == "plain <text> | a|b"


def test_render_tool_turn_spans():
    text, spans = render_tool_turn(["BODY one", "second\nbody"], enable_thinking=True)
    assert [text[a:b] for a, b in spans] == ["BODY one", "second\nbody"]
    assert text == ("\n<|im_start|>user\n<tool_response>\nBODY one\n</tool_response>\n<tool_response>\nsecond\nbody\n</tool_response>"
                    "<|im_end|>\n<|im_start|>assistant\n")
    assert render_tool_turn(["x"], True, final=True)[0].endswith("</tool_response><|im_end|>\n")
    assert render_tool_turn(["x"], False)[0].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_mock_tokenizer_is_lossless_with_tiling_offsets(mock_tok):
    rng = random.Random(0)
    alphabet = 'abc XYZ 0123456789 .,-:"{}[]\n_μÅ' + "".join(CONTROL_STRINGS[:4])
    for _ in range(50):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 200))) + ' "pressure_GPa": -4.15,\n'
        ids, offs = mock_tok.encode_with_offsets(text)
        assert mock_tok.decode(ids) == text and offs[0][0] == 0 and offs[-1][1] == len(text)
        assert all(a[1] == b[0] for a, b in zip(offs, offs[1:])) and max(ids) < mock_tok.vocab_size
    assert mock_tok.encode(IM_END) == [mock_tok.im_end_id]
    # the merges that matter for alignment behave like Qwen3's: '":' and ',\n' are tokens, ' -' joins space and minus
    assert [mock_tok.decode([i]) for i in mock_tok.encode(' "band_gap_eV": -12.30,\n')] == \
        [' "', "band", "_gap", "_e", "V", '":', " -", "1", "2", ".", "3", "0", ",\n"]


def test_prompt_rendering_equals_the_qwen3_chat_template(hf_tok, syn_pool):
    ctx = make_ctx(syn_pool, n=8)
    assert_matches_hf_template(hf_tok.tok, ctx.system_prompt, openai_tools(), ctx.task_prompt)
    design = TaskContext(EpisodeSampler(syn_pool, SamplerConfig(n_compounds=8)).design(0), GameConfig())
    assert_matches_hf_template(hf_tok.tok, design.system_prompt, openai_tools(), design.task_prompt)
    # the check does fail when the two renderings differ: without tools the stock template drops the "# Tools" block
    with pytest.raises(AssertionError, match="differs from the tokenizer chat template"):
        assert_matches_hf_template(hf_tok.tok, ctx.system_prompt, [], ctx.task_prompt)


def test_whole_episode_text_equals_the_qwen3_chat_template(hf_tok, syn_pool):
    """The append-only stream of a multi-turn game is what apply_chat_template renders for the same messages."""
    ctx = make_ctx(syn_pool, n=8, cfg=GameConfig.training())
    w, reasoning = wrong_ids(ctx), "The pressure is positive, so a is below equilibrium."
    script = [call("qe_run", {"id": w[0]}, reasoning), call("query_pool", {"ids": [w[1], w[2]], "grouped": False}, reasoning),
              call("qe_run", {"id": w[1]}, reasoning), call("qe_run", {"id": ctx.spec.answer_id}, reasoning)]
    traj = run_episode(ctx, ScriptedPolicy(hf_tok, script), hf_tok, RolloutConfig())
    assert traj.solved and traj.runs == 3
    messages = [{"role": "system", "content": ctx.system_prompt}, {"role": "user", "content": ctx.task_prompt}]
    for step in traj.steps[1:]:
        messages.append({"role": "assistant", "content": "", "reasoning_content": reasoning,
                         "tool_calls": [{"type": "function", "function": {"name": c["function_name"], "arguments": c["arguments"]}} for c in step["tool_calls"]]})
        messages += [{"role": "tool", "content": r["content"]} for r in step["observation"]["results"]]
    want = hf_tok.tok.apply_chat_template(messages, tools=openai_tools(), add_generation_prompt=False, tokenize=False, enable_thinking=True)
    assert traj.stream.text() == want
    # and tokenizing piece by piece gives the same ids as tokenizing the whole conversation at once
    assert traj.stream.ids == hf_tok.encode(want)


# ================================================================================================
# 6. token alignment and masks
# ================================================================================================

def _scripted_game(tok, pool):
    ctx = make_ctx(pool, n=10, cfg=GameConfig.training())
    w, a = wrong_ids(ctx), ctx.spec.answer_id
    two_calls = call("qe_run", {"id": w[0]}) + '\n<tool_call>\n' + json.dumps({"name": "qe_run", "arguments": {"id": w[1]}}) + "\n</tool_call>"
    script = [
        call("query_pool", {"limit": 3}),
        call("calc", {"expressions": {"x": "1+1"}}),
        call("qe_run", {"id": w[0]}),
        two_calls,                                                   # repeat of w[0] (free) + a second qe_run (refused)
        "<think>\nNot sure yet.\n</think>\n\nLet me think about it.",   # no tool call -> reminder
        call("qe_run", {"id": 999999}),                              # unknown id
        call("qe_run", {"id": a}),
    ]
    return ctx, script, run_episode(ctx, ScriptedPolicy(tok, script), tok, RolloutConfig(), seed=1)


def _runs(cls, start, end, wanted):
    """Maximal runs [a, b) of positions in [start, end) whose class is in ``wanted``."""
    out, a = [], None
    for t in range(start, end + 1):
        inside = t < end and cls[t] in wanted
        if inside and a is None:
            a = t
        if not inside and a is not None:
            out.append((a, t))
            a = None
    return out


def test_token_classes_of_a_multi_turn_game(any_tok, syn_pool):
    tok = any_tok
    ctx, script, traj = _scripted_game(tok, syn_pool)
    st = traj.stream
    assert traj.solved and traj.runs == 2 and traj.reward == 0.875 and traj.termination == "solved" and traj.format_errors == 0
    assert tok.decode(st.ids) == st.text() and len(st.ids) == len(st.cls) == len(st.sampler_logprobs)
    assert all(math.isnan(x) for x in st.sampler_logprobs)

    kinds = [s.kind for s in st.segments]
    assert kinds == ["prompt", "action", "tool_turn", "action", "tool_turn", "action", "tool_turn", "action", "tool_turn",
                     "action", "user_turn", "action", "tool_turn", "action", "tool_turn"]
    assert st.segments[0].start == 0 and st.segments[-1].end == len(st)
    assert all(a.end == b.start for a, b in zip(st.segments, st.segments[1:]))

    prompt = render_prompt(ctx.system_prompt, openai_tools(), ctx.task_prompt, True)
    seg = st.segments[0]
    assert st.ids[: seg.end] == tok.encode(prompt) and set(st.cls[: seg.end]) == {CLS_PROMPT}

    actions = [s for s in st.segments if s.kind == "action"]
    for s, text in zip(actions, script):                              # sampled ids are stored verbatim
        assert st.ids[s.start:s.end] == tok.encode(text) + [tok.im_end_id] and set(st.cls[s.start:s.end]) == {CLS_ACTION}
    assert sum(c == CLS_ACTION for c in st.cls) == sum(s.end - s.start for s in actions)

    for s in st.segments:
        if s.kind == "tool_turn":
            assert not {CLS_PROMPT, CLS_ACTION, CLS_NUDGE} & set(st.cls[s.start:s.end])
            assert st.cls[s.start] == CLS_TEMPLATE
        if s.kind == "user_turn":
            assert set(st.cls[s.start:s.end]) == {CLS_TEMPLATE, CLS_NUDGE}
            (a, b), = _runs(st.cls, s.start, s.end, {CLS_NUDGE})
            assert tok.decode(st.ids[a:b]).startswith("The game is still active (1/8 runs used")
    tool_turns = [s for s in st.segments if s.kind == "tool_turn"]

    # query_pool and calc responses: OBS_TOOL only
    for s, step in zip(tool_turns[:2], traj.steps[1:3]):
        assert set(st.cls[s.start:s.end]) == {CLS_TEMPLATE, CLS_OBS_TOOL}
        (a, b), = _runs(st.cls, s.start, s.end, {CLS_OBS_TOOL})
        body = step["observation"]["results"][0]["content"]
        assert body[1:-1] in tok.decode(st.ids[a:b]) and len(tok.decode(st.ids[a:b])) <= len(body) + 2

    # the three successful qe_run responses: four DFT lines each, tokens ending exactly on the span borders
    qe_turns = [tool_turns[2], tool_turns[3], tool_turns[5]]
    assert len(traj.qe) == 3 and len(st.value_spans) == 12
    assert [q.new for q in traj.qe] == [True, False, True] and [q.match for q in traj.qe] == [False, False, True]
    for n, (s, rec) in enumerate(zip(qe_turns, traj.qe)):
        (a, b), = _runs(st.cls, s.start, s.end, {CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE})
        assert tok.decode(st.ids[a:b]) == "".join(f' "{k}": {json.dumps(v)},\n' for k, v in rec.values.items())
        keys_only = "".join(tok.decode([i]) for i, c in zip(st.ids[a:b], st.cls[a:b]) if c == CLS_OBS_QE_KEY)
        assert keys_only == "".join(f' "{k}":,\n' for k in KEYS)
        for vs, key in zip(st.value_spans[4 * n: 4 * n + 4], KEYS):
            assert a <= vs.start < vs.end <= b and vs.key == key and vs.value == rec.values[key]
            assert (vs.qe_id, vs.new, vs.match, vs.runs_used) == (rec.id, rec.new, rec.match, rec.runs_used)
            text = tok.decode(st.ids[vs.start:vs.end])
            assert text == " " + json.dumps(rec.values[key]) and float(text) == rec.values[key]
            assert set(st.cls[vs.start:vs.end]) == {CLS_OBS_QE_VALUE}
        other = "".join(tok.decode(st.ids[x:y]) for x, y in _runs(st.cls, s.start, s.end, {CLS_OBS_QE_OTHER}))
        assert '"runs_used"' in other and "[Budget: qe_runs" in other and '"input"' in other and '"pressure_GPa"' not in other

    # the refused second qe_run and the unknown id: whole body is OBS_QE_OTHER, no DFT targets
    refused = _runs(st.cls, tool_turns[3].start, tool_turns[3].end, {CLS_OBS_QE_OTHER})
    assert "at most one qe_run is allowed per turn" in tok.decode(st.ids[refused[-1][0]:refused[-1][1]])
    s = tool_turns[4]
    assert set(st.cls[s.start:s.end]) == {CLS_TEMPLATE, CLS_OBS_QE_OTHER} and "Unknown input id" in tok.decode(st.ids[s.start:s.end])

    # the final tool turn has no generation prompt after it
    assert tok.decode(st.ids[-2:]).endswith(IM_END + "\n") and not st.text().endswith("assistant\n")
    assert sum(st.class_counts().values()) == len(st) and st.describe(0, 5).count("\n") == 4

    # masks for every scope
    counts = st.class_counts()
    sizes = {}
    for scope, classes in OBS_SCOPES.items():
        m = build_masks(st.cls, scope)
        assert m.n_action == counts["ACTION"] and not bool((m.action & m.obs).any())
        assert m.n_obs == sum(st.cls.count(c) for c in classes)
        assert m.n_full_obs == sum(st.cls.count(c) for c in (CLS_OBS_TOOL, CLS_OBS_QE_OTHER, CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE))
        sizes[scope] = m.n_obs
    assert 0 < sizes["qe_values"] < sizes["qe_dft_lines"] < sizes["qe_response"] < sizes["all_tool_responses"]
    values = build_masks(st.cls, "qe_values").obs
    assert values.nonzero().flatten().tolist() == [t for vs in st.value_spans for t in range(vs.start, vs.end)]


def test_number_formats_align(any_tok):
    """Every number shape the oracle can print ends on token borders, for both tokenizers."""
    tok = any_tok
    rng = random.Random(0)
    shapes = [lambda: round(rng.uniform(-60, 300), 2), lambda: 0.0, lambda: round(rng.uniform(0, 9), 2), lambda: float(rng.randint(-20, 200)),
              lambda: rng.choice([0.01, 0.1, -0.01, -0.1, 1234.56, -99.99, 100.0, 10.5, 7.0, 0.05, 2.0, 0.5])]
    stream = TokenStream(tok)
    stream.append_prompt("x")
    for n in range(300):
        vals = {k: rng.choice(shapes)() + 0.0 for k in KEYS}
        res = {"id": rng.randint(1, 1500), **vals, "result": "no match", "runs_used": 3, "runs_left": 5,
               "input": {"prototype": "rocksalt", "lattice": "fcc", "formula": "NaCl", "a": 5.64, "atoms": "Na 0 0 0; Cl 0.5 0.5 0.5", "valence_e": 8}}
        body = json.dumps(res, indent=1) + "\n[Budget: qe_runs 3/8 (5 left) | output_tokens 1,234/16,000 (14,766 left)]"
        stream.append_tool_turn([ToolResult("qe_run", body, False, qe=QeRecord(res["id"], vals, False, True, 3))])
        for vs in stream.value_spans[-4:]:
            assert tok.decode(stream.ids[vs.start:vs.end]) == " " + json.dumps(vals[vs.key])
    assert len(stream.value_spans) == 1200


@pytest.mark.parametrize("merges", [['": '], [f"{d},\n" for d in "0123456789"], [',\n "']],
                         ids=["key-colon+space", "last-digit+comma", "previous-line-end+indent"])
def test_a_tokenizer_that_merges_across_a_span_border_is_refused(syn_pool, merges):
    tok = MockTokenizer(extra_merges=merges)
    ctx = make_ctx(syn_pool, n=6, cfg=GameConfig.training())
    with pytest.raises(AlignmentError):
        run_episode(ctx, answer_policy(tok, ctx, wrong_first=1), tok, RolloutConfig())


def test_a_merge_inside_a_number_is_fine(syn_pool):
    """' 4' + '.15' still starts and ends on the borders of the number, so nothing is wrong with it."""
    tok = MockTokenizer(extra_merges=[f" {d}" for d in "0123456789"] + ["0.", ".0", "12"])
    ctx = make_ctx(syn_pool, n=6, cfg=GameConfig.training())
    traj = run_episode(ctx, answer_policy(tok, ctx, wrong_first=1), tok, RolloutConfig())
    assert len(traj.stream.value_spans) == 8
    for vs in traj.stream.value_spans:
        assert tok.decode(traj.stream.ids[vs.start:vs.end]) == " " + json.dumps(vs.value)


def test_locate_dft_lines():
    vals = dict(pressure_GPa=4.15, band_gap_eV=0.0, magnetic_moment=1.5, band_width_eV=-2.0)
    body = json.dumps({"id": 3, **vals, "result": "no match", "input": {"a": 4.15, "atoms": "Na 0 0 0"}}, indent=1)
    lines = locate_dft_lines(body, vals)
    assert [k for k, *_ in lines] == list(KEYS)
    for key, ls, vs, ve, le in lines:
        assert body[ls:vs] == f' "{key}":' and body[vs:ve] == " " + json.dumps(vals[key]) and body[ve:le] == ",\n"
    assert lines[0][1] == body.index(' "pressure_GPa"') and all(a[4] == b[1] for a, b in zip(lines, lines[1:]))
    with pytest.raises(AlignmentError):
        locate_dft_lines(body, {**vals, "band_gap_eV": 0.01})                     # text and oracle value disagree
    with pytest.raises(AlignmentError):
        locate_dft_lines(json.dumps({"id": 3, **{k: vals[k] for k in reversed(KEYS)}, "result": "x"}, indent=1), vals)
    with pytest.raises(AlignmentError):
        locate_dft_lines(json.dumps({"error": "Unknown input id 9 (not counted)."}, indent=1), vals)
    with pytest.raises(AlignmentError):                                           # a foreign line between the DFT lines
        locate_dft_lines(body.replace(' "magnetic_moment"', ' "note": 1,\n "magnetic_moment"'), vals)


def test_masks_and_the_next_token_shift():
    cls = [0, 0, 1, 2, 2, 1, 4, 4, 1, 2, 5, 6, 7, 7, 6, 5, 1, 2, 2]
    m = build_masks(cls, "qe_dft_lines")
    assert m.action.tolist() == [c == CLS_ACTION for c in cls] and m.obs.tolist() == [c in (6, 7) for c in cls]
    assert (m.n_action, m.n_obs, m.n_full_obs) == (5, 4, 8)
    rows, targets = target_rows(m.action)
    assert targets.tolist() == [3, 4, 9, 17, 18] and rows.tolist() == [2, 3, 8, 16, 17]       # logits row t-1 predicts token t
    rows, targets = target_rows(m.obs)
    assert targets.tolist() == [11, 12, 13, 14] and rows.tolist() == [10, 11, 12, 13]
    assert build_masks(cls, "qe_values").obs.nonzero().flatten().tolist() == [12, 13]
    assert build_masks(cls, "all_tool_responses").n_obs == 8
    with pytest.raises(ValueError):
        build_masks(cls, "everything")
    with pytest.raises(ValueError):
        target_rows(torch.tensor([True, False]))
    with pytest.raises(AssertionError):
        build_masks([CLS_ACTION, 0, 0])            # the first token cannot be a target


# ================================================================================================
# 7. gradient isolation and loss arithmetic
# ================================================================================================

def _random_cls(rng, length):
    cls = [CLS_PROMPT] * 3
    while len(cls) < length - 6:
        cls += [rng.choice(range(1, 8))] * rng.randint(1, 4)
    return cls[: length - 6] + [CLS_ACTION, CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE, CLS_ACTION, CLS_OBS_TOOL, CLS_OBS_QE_OTHER]


def _row_flags(masks, t):
    act = torch.zeros(t, dtype=torch.bool)
    act[target_rows(masks.action)[0]] = True
    obs = torch.zeros(t, dtype=torch.bool)
    obs[target_rows(masks.obs)[0]] = True
    return act, obs


@pytest.mark.parametrize("scope", sorted(OBS_SCOPES))
@pytest.mark.parametrize("seed", range(4))
def test_gradient_isolation(scope, seed):
    """d L_GRPO / d (observation logits) == 0 and d L_ECHO / d (action logits) == 0, exactly."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    t, v = 70, 17
    cls = _random_cls(rng, t)
    ids = torch.randint(0, v, (t,))
    logits = torch.randn(t, v, requires_grad=True)
    masks = build_masks(cls, scope)
    cfg = LossConfig(echo_weight=0.05, obs_scope=scope, temperature=0.8)
    out = sequence_loss(logits, ids, masks, advantage=-1.3, w_pg=0.7, w_obs=0.4, cfg=cfg, cls=cls)
    g_pg, = torch.autograd.grad(out.pg, logits, retain_graph=True)
    g_echo, = torch.autograd.grad(out.echo, logits, retain_graph=True)
    g_total, = torch.autograd.grad(out.total, logits)
    act, obs = _row_flags(masks, t)
    assert not bool((act & obs).any())                       # no logit row serves both losses

    assert float(g_pg[obs].abs().max()) == 0.0               # policy loss: nothing on observation rows
    assert float(g_pg[~act].abs().max()) == 0.0              # ... nor on any row that is not an action row
    assert float(g_echo[act].abs().max()) == 0.0             # ECHO loss: nothing on action rows
    assert float(g_echo[~obs].abs().max()) == 0.0            # ... nor on any row that is not a selected observation row
    assert bool((g_pg[act].abs().sum(-1) > 0).all())         # every action row is trained by the policy loss
    assert bool((g_echo[obs].abs().sum(-1) > 0).all())       # every selected observation row by the ECHO loss
    assert torch.allclose(g_total, g_pg + g_echo, atol=1e-7)

    rep = check_isolation(logits.detach(), ids, masks, cfg, advantage=-1.3)
    assert rep["pg_grad_on_non_action_rows"] == 0.0 and rep["echo_grad_on_non_obs_rows"] == 0.0
    assert rep["pg_grad_on_action_rows"] > 0 and rep["echo_grad_on_obs_rows"] > 0 and rep["zero_weight_grad_equals_pg"] == 1.0


@pytest.mark.parametrize("scope", sorted(OBS_SCOPES))
def test_echo_weight_zero_is_exactly_the_policy_loss(scope):
    rng = random.Random(3)
    torch.manual_seed(3)
    t, v = 70, 17
    cls = _random_cls(rng, t)
    ids = torch.randint(0, v, (t,))
    base = torch.randn(t, v)
    masks = build_masks(cls, scope)
    act, obs = _row_flags(masks, t)
    kw = dict(obs_scope=scope, temperature=0.8)

    leaf0 = base.clone().requires_grad_(True)
    out0 = sequence_loss(leaf0, ids, masks, 0.9, 0.7, 0.4, LossConfig(echo_weight=0.0, **kw), cls=cls)
    assert float(out0.echo) == 0.0 and not out0.echo.requires_grad             # exactly zero, not "small"
    assert not out0.echo_unscaled.requires_grad and float(out0.echo_unscaled) > 0   # still measured, outside the graph
    assert torch.equal(out0.total, out0.pg)
    g0, = torch.autograd.grad(out0.total, leaf0)
    assert float(g0[obs].abs().max()) == 0.0 and float(g0[~act].abs().max()) == 0.0

    leaf1 = base.clone().requires_grad_(True)
    out1 = sequence_loss(leaf1, ids, masks, 0.9, 0.7, 0.4, LossConfig(echo_weight=0.05, **kw), cls=cls)
    g_pg1, = torch.autograd.grad(out1.pg, leaf1, retain_graph=True)
    g1, = torch.autograd.grad(out1.total, leaf1)
    assert torch.equal(g0, g_pg1)                              # the policy gradient is bit-identical in both arms
    assert torch.equal(out0.pg, out1.pg)
    assert float(out1.echo.detach()) == pytest.approx(0.05 * float(out0.echo_unscaled), rel=1e-6)
    assert torch.equal(g1[act], g0[act]) and float(g1[obs].abs().max()) > 0   # switching ECHO on touches observation rows only
    assert out0.stats["obs_ce_sum"] == pytest.approx(out1.stats["obs_ce_sum"])

    with torch.no_grad():                                      # the weight switch never re-enables grad for a caller
        out = sequence_loss(base, ids, masks, 0.9, 0.7, 0.4, LossConfig(echo_weight=0.05, **kw))
    assert not out.total.requires_grad


def test_gradient_equals_the_closed_form_row_by_row():
    """Checks the t-1 shift, both temperatures, the weights and the signs against hand-written formulas."""
    rng = random.Random(5)
    torch.manual_seed(5)
    t, v = 40, 11
    cls = _random_cls(rng, t)
    ids = torch.randint(0, v, (t,))
    logits = torch.randn(t, v, dtype=torch.float32, requires_grad=True)
    lam, t_pg, t_obs, adv, w_pg, w_obs = 0.05, 0.8, 1.0, 1.7, 0.3, 0.2
    cfg = LossConfig(echo_weight=lam, temperature=t_pg, obs_temperature=t_obs)
    masks = build_masks(cls, cfg.obs_scope)
    out = sequence_loss(logits, ids, masks, adv, w_pg, w_obs, cfg)
    out.total.backward()

    expected = torch.zeros(t, v, dtype=torch.float64)
    pg = echo = 0.0
    lg = logits.detach().double()
    for pos in range(1, t):
        onehot = torch.zeros(v, dtype=torch.float64)
        onehot[ids[pos]] = 1.0
        if cls[pos] == CLS_ACTION:
            p = torch.softmax(lg[pos - 1] / t_pg, -1)
            expected[pos - 1] += -adv * w_pg * (onehot - p) / t_pg          # d/dz of -A * w * exp(logp - logp_old) at ratio 1
            pg += -adv * w_pg
        elif cls[pos] in (CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE):
            p = torch.softmax(lg[pos - 1] / t_obs, -1)
            expected[pos - 1] += lam * w_obs * (p - onehot) / t_obs         # d/dz of lambda * w * cross-entropy
            echo += lam * w_obs * -math.log(float(p[ids[pos]]))
    assert torch.allclose(logits.grad.double(), expected, atol=1e-6)
    assert float(out.pg.detach()) == pytest.approx(pg, rel=1e-5) and float(out.echo.detach()) == pytest.approx(echo, rel=1e-5)
    untouched = [r for r in range(t) if r + 1 >= t or cls[r + 1] not in (CLS_ACTION, CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE)]
    assert float(logits.grad[untouched].abs().max()) == 0.0


def _random_batch(seed, b=5, v=23):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    lengths = [rng.randint(14, 40) for _ in range(b)]
    t = max(lengths)
    cls = [_random_cls(rng, n) for n in lengths]
    cls[1] = [c if c != CLS_OBS_QE_KEY and c != CLS_OBS_QE_VALUE else CLS_TEMPLATE for c in cls[1]]     # a trajectory without ECHO targets
    cls[2] = [c if c != CLS_ACTION else CLS_TEMPLATE for c in cls[2]]                                  # and one without actions
    ids = torch.randint(0, v, (b, t))
    logits = torch.randn(b, t, v)
    adv = torch.tensor([1.2, -0.7, 0.4, 0.0, -1.9])[:b]
    return lengths, cls, ids, logits, adv


@pytest.mark.parametrize("reduction", ["sequence_mean", "token_mean"])
@pytest.mark.parametrize("echo_norm", ["selected", "full_observation"])
@pytest.mark.parametrize("obs_temperature", [None, 1.0])
@pytest.mark.parametrize("with_old", [False, True])
def test_streaming_loss_equals_the_dense_reference(reduction, echo_norm, obs_temperature, with_old):
    """Per-trajectory, chunked accumulation == the batch formula written the echo-rl / SkyRL way."""
    lengths, cls, ids, base, adv = _random_batch(11)
    b, t, v = base.shape
    cfg = LossConfig(echo_weight=0.05, reduction=reduction, echo_norm=echo_norm, temperature=0.8, obs_temperature=obs_temperature)
    masks = [build_masks(c, cfg.obs_scope) for c in cls]
    am, om = torch.zeros(b, t, dtype=torch.bool), torch.zeros(b, t, dtype=torch.bool)
    for i, m in enumerate(masks):
        am[i, : lengths[i]], om[i, : lengths[i]] = m.action, m.obs
    old = None
    if with_old:      # several optimizer steps per batch: ratios differ from 1 and some are clipped
        logp = torch.log_softmax(base[:, :-1] / cfg.temperature, -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        old = torch.zeros(b, t)
        old[:, 1:] = logp + 0.3 * torch.randn(b, t - 1)

    dense = base.clone().requires_grad_(True)
    ref_total, ref_pg, ref_echo = reference_batch_loss(dense, ids, am, om, adv, cfg, n_full_obs=torch.tensor([m.n_full_obs for m in masks]), old_logp=old)
    g_ref, = torch.autograd.grad(ref_total, dense)

    w_pg, w_obs = sequence_weights([m.n_action for m in masks], [m.n_obs for m in masks], [m.n_full_obs for m in masks], cfg)
    leaf = base.clone().requires_grad_(True)
    total = pg = echo = 0.0
    clipped = 0.0
    for i, m in enumerate(masks):
        rows_a, tg_a = target_rows(m.action)
        rows_o, tg_o = target_rows(m.obs)
        rows, tpos = torch.cat([rows_a, rows_o]), torch.cat([tg_a, tg_o])
        is_action = torch.cat([torch.ones_like(rows_a, dtype=torch.bool), torch.zeros_like(rows_o, dtype=torch.bool)])
        for s in range(0, len(rows), 5):                    # chunks of 5 rows, as the trainer's output-head chunks
            sl = slice(s, s + 5)
            res = rows_loss(leaf[i, rows[sl]], ids[i, tpos[sl]], is_action[sl], float(adv[i]), w_pg[i], w_obs[i], cfg,
                            old_logp=None if old is None else old[i, tpos[sl]])
            total, pg, echo = total + res.total, pg + float(res.pg.detach()), echo + float(res.echo.detach())
            clipped += res.stats.get("clipped", 0.0)
    g, = torch.autograd.grad(total, leaf)
    assert float(total.detach()) == pytest.approx(float(ref_total.detach()), rel=1e-5, abs=1e-6)
    assert pg == pytest.approx(float(ref_pg.detach()), rel=1e-5, abs=1e-6) and echo == pytest.approx(float(ref_echo.detach()), rel=1e-5, abs=1e-6)
    assert torch.allclose(g, g_ref, atol=1e-6, rtol=1e-4)
    assert float(g_ref.abs().sum()) > 0 and (clipped > 0) == with_old


def test_reference_loss_normalizers_by_hand():
    """One number per normalization, computed by hand from per-token values."""
    lengths, cls, ids, logits, adv = _random_batch(2, b=3)
    b, t, _ = logits.shape
    masks = [build_masks(c, "qe_dft_lines") for c in cls]
    ce = -torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)       # [b, t-1], column j scores token j+1
    per_seq_ce = [sum(float(ce[i, p - 1]) for p in range(1, lengths[i]) if cls[i][p] in (6, 7)) for i in range(b)]
    n_act = [m.n_action for m in masks]
    lam = 0.05
    for reduction, echo_norm, want_echo in [
        ("sequence_mean", "selected", lam * sum(c / (m.n_obs + 1e-3) for c, m in zip(per_seq_ce, masks)) / b),
        ("sequence_mean", "full_observation", lam * sum(c / (m.n_full_obs + 1e-3) for c, m in zip(per_seq_ce, masks)) / b),
        ("token_mean", "selected", lam * sum(per_seq_ce) / (sum(m.n_obs for m in masks) + 1e-3)),
        ("token_mean", "full_observation", lam * sum(per_seq_ce) / (sum(m.n_full_obs for m in masks) + 1e-3)),
    ]:
        cfg = LossConfig(echo_weight=lam, reduction=reduction, echo_norm=echo_norm, temperature=1.0)
        w_pg, w_obs = sequence_weights(n_act, [m.n_obs for m in masks], [m.n_full_obs for m in masks], cfg)
        echo = pg = 0.0
        for i, m in enumerate(masks):
            out = sequence_loss(logits[i, : lengths[i]], ids[i, : lengths[i]], m, float(adv[i]), w_pg[i], w_obs[i], cfg)
            echo, pg = echo + float(out.echo), pg + float(out.pg)
        assert echo == pytest.approx(want_echo, rel=1e-5)
        # with one step per batch every ratio is 1, so the policy term is minus the weighted advantage
        want_pg = (-sum(float(a) * (1 if n else 0) for a, n in zip(adv, n_act)) / b) if reduction == "sequence_mean" \
            else -sum(float(a) * n for a, n in zip(adv, n_act)) / sum(n_act)
        assert pg == pytest.approx(want_pg, rel=1e-5, abs=1e-7)


def test_sequence_weights():
    cfg = LossConfig(echo_weight=0.05)
    w_pg, w_obs = sequence_weights([10, 40, 0], [8, 0, 16], [100, 50, 200], cfg)
    assert w_pg == [1 / 30, 1 / 120, 1 / 3] and w_obs == pytest.approx([1 / (3 * 8.001), 1 / (3 * 0.001), 1 / (3 * 16.001)])
    w_pg, w_obs = sequence_weights([10, 40, 0], [8, 0, 16], [100, 50, 200], LossConfig(echo_weight=0.05, echo_norm="full_observation"))
    assert w_obs == pytest.approx([1 / (3 * 100.001), 1 / (3 * 50.001), 1 / (3 * 200.001)])
    w_pg, w_obs = sequence_weights([10, 40, 0], [8, 0, 16], [100, 50, 200], LossConfig(echo_weight=0.05, reduction="token_mean"))
    assert w_pg == [1 / 50] * 3 and w_obs == pytest.approx([1 / 24.001] * 3)
    for bad in (dict(reduction="mean"), dict(echo_norm="x"), dict(obs_scope="x"), dict(echo_weight=-0.1)):
        with pytest.raises(ValueError):
            LossConfig(**bad)


def test_group_advantages_match_skyrl_arithmetic():
    rewards = [1.0, 0.0, 0.5, 0.875, 0.875, 0.25, 0.25, 0.25, 0.75, 0.125]
    groups = ["a", "b", "a", "b", "c", "c", "a", "c", "d", "b"]          # interleaved on purpose
    adv = group_advantages(rewards, groups)
    for g in set(groups):
        idx = [i for i, x in enumerate(groups) if x == g]
        r = torch.tensor([rewards[i] for i in idx], dtype=torch.float64)
        want = r / (1.0 + 1e-6) if len(idx) == 1 else (r - r.mean()) / (r.std() + 1e-6)      # torch.std is the unbiased one
        assert [adv[i] for i in idx] == pytest.approx(want.tolist(), rel=1e-9, abs=1e-12)
    assert group_advantages([0.5, 0.5, 0.5], ["g"] * 3) == [0.0, 0.0, 0.0]                   # no signal -> no policy update
    assert group_advantages([1.0, 0.0], ["g", "g"], norm_by_std=False) == [0.5, -0.5]
    a = group_advantages([1.0, 0.0, 0.0, 0.0], ["g"] * 4)
    assert a[0] > 0 > a[1] and sum(a) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("ratio,adv,clipped", [(1.5, 1.0, True), (1.5, -1.0, False), (0.5, 1.0, False), (0.5, -1.0, True), (1.1, 1.0, False), (0.9, -1.0, False)])
def test_ppo_clipping(ratio, adv, clipped):
    torch.manual_seed(0)
    logits = torch.randn(1, 9, requires_grad=True)
    target = torch.tensor([4])
    logp = torch.log_softmax(logits.detach(), -1)[0, 4]
    out = rows_loss(logits, target, torch.tensor([True]), adv, 1.0, 1.0, LossConfig(), old_logp=(logp - math.log(ratio)).unsqueeze(0))
    out.total.backward()
    want = -min(ratio * adv, min(max(ratio, 0.8), 1.2) * adv)
    assert float(out.pg) == pytest.approx(want, rel=1e-5)
    assert (float(logits.grad.abs().sum()) == 0.0) == clipped and out.stats["clipped"] == float(clipped)
    assert out.stats["approx_kl_sum"] == pytest.approx(-math.log(ratio), rel=1e-4)


def test_log_probs_use_the_sampling_temperature():
    torch.manual_seed(0)
    logits, ids = torch.randn(6, 13), torch.randint(0, 13, (6,))
    out = rows_loss(logits, ids, torch.tensor([True] * 4 + [False] * 2), 1.0, 1.0, 1.0, LossConfig(echo_weight=0.05, temperature=0.8), collect_logp=True)
    assert torch.allclose(out.action_logp, torch.log_softmax(logits[:4] / 0.8, -1).gather(-1, ids[:4, None]).squeeze(-1))
    assert torch.allclose(out.action_logp_t1, torch.log_softmax(logits[:4], -1).gather(-1, ids[:4, None]).squeeze(-1))
    tempered = -torch.log_softmax(logits[4:] / 0.8, -1).gather(-1, ids[4:, None]).sum()
    plain = -torch.log_softmax(logits[4:], -1).gather(-1, ids[4:, None]).sum()
    assert out.stats["obs_ce_sum"] == pytest.approx(float(tempered), rel=1e-5) and out.stats["obs_ce_t1_sum"] == pytest.approx(float(plain), rel=1e-5)
    out1 = rows_loss(logits, ids, torch.tensor([True] * 4 + [False] * 2), 1.0, 1.0, 1.0, LossConfig(echo_weight=0.05, temperature=0.8, obs_temperature=1.0))
    assert float(out1.echo) == pytest.approx(0.05 * float(plain), rel=1e-5) and float(out.echo) == pytest.approx(0.05 * float(tempered), rel=1e-5)
    assert out.stats["entropy_sum"] == pytest.approx(float(-(torch.softmax(logits[:4] / 0.8, -1) * torch.log_softmax(logits[:4] / 0.8, -1)).sum()), rel=1e-5)


# ================================================================================================
# rollout plumbing
# ================================================================================================

def test_normalize_generation(mock_tok):
    e, eot = mock_tok.im_end_id, mock_tok.eot_id
    assert _normalize(Generation([5, 6, e], [-.1, -.2, -.3], "stop"), mock_tok) == ([5, 6, e], [-.1, -.2, -.3], True)
    assert _normalize(Generation([5, 6], [-.1, -.2], "stop", e), mock_tok) == ([5, 6, e], [-.1, -.2, None], True)      # engine left the stop token out
    assert _normalize(Generation([5, 6], None, "stop", eot), mock_tok) == ([5, 6, eot], None, True)
    assert _normalize(Generation([5, 6], None, "length"), mock_tok) == ([5, 6], None, False)
    assert _normalize(Generation([5, e, 7, 8], [-.1, -.2, -.3, -.4], "length"), mock_tok) == ([5, e], [-.1, -.2], True)  # nothing may follow a stop token


def test_vllm_request_and_response_parsing(mock_tok):
    p = VLLMPolicy("http://127.0.0.1:8000/v1/", "it000003", mock_tok, temperature=0.8)
    body = p._payload([1, 2, 3], 2048, seed=7)
    assert p.url == "http://127.0.0.1:8000/v1/completions" and body["model"] == "it000003" and body["prompt"] == [1, 2, 3]
    # nothing about sampling is left to server or model-repo defaults
    assert (body["temperature"], body["top_p"], body["top_k"], body["min_p"], body["repetition_penalty"]) == (0.8, 1.0, -1, 0.0, 1.0)
    assert body["stop_token_ids"] == [mock_tok.im_end_id, mock_tok.eot_id] and body["skip_special_tokens"] is False
    assert body["add_special_tokens"] is False and body["seed"] == 7 and body["max_tokens"] == 2048 and body["logprobs"] == 1

    g = p.parse_choice({"token_ids": [11, 12, mock_tok.im_end_id], "finish_reason": "stop", "stop_reason": None,
                        "logprobs": {"tokens": ["a", "b", "c"], "token_logprobs": [-0.5, -1.5, -0.1]}})
    assert (g.token_ids, g.logprobs, g.finish_reason, g.retokenized) == ([11, 12, mock_tok.im_end_id], [-0.5, -1.5, -0.1], "stop", False)
    g = p.parse_choice({"text": "ab", "finish_reason": "stop", "stop_reason": mock_tok.im_end_id,
                        "logprobs": {"tokens": ["token_id:11", "token_id:12"], "token_logprobs": [-0.5, None]}})
    assert (g.token_ids, g.logprobs, g.stop_token_id, g.retokenized) == ([11, 12], [-0.5, None], mock_tok.im_end_id, False)
    assert _normalize(g, mock_tok)[0] == [11, 12, mock_tok.im_end_id]
    g = p.parse_choice({"text": "calc", "finish_reason": "length"})
    assert g.token_ids == mock_tok.encode("calc") and g.retokenized and g.finish_reason == "length" and g.logprobs is None

    cmd = VLLMServer.command("Qwen/Qwen3-8B", 8000, 32768, 0.4, 32)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-8B"] and "--enable-lora" in cmd
    assert cmd[cmd.index("--generation-config") + 1] == "vllm" and cmd[cmd.index("--max-lora-rank") + 1] == "32"


def test_seeds_are_stable():
    assert derive_seed(0, "train", 3, 1, 2) == derive_seed(0, "train", 3, 1, 2) != derive_seed(0, "train", 3, 1, 3)
    assert derive_seed("a", 1) == 1598358734 and 0 <= derive_seed(1) < 2 ** 31       # pinned: the same on every machine


def test_rollout_edge_cases(mock_tok, syn_pool):
    tok = mock_tok
    ctx = make_ctx(syn_pool, n=6, cfg=GameConfig(max_runs=8, max_output_tokens=2000, per_turn_max_tokens=60, max_turns=24, min_turn_tokens=16))

    class Failing:
        def generate(self, prompt_ids, max_tokens, seed):
            raise RuntimeError("server down")

    t = run_episode(ctx, Failing(), tok, RolloutConfig())
    assert t.error == "RuntimeError: server down" and t.termination == "error" and t.reward == 0.0
    assert summarize([t]) == {"n": 0, "n_errors": 1}

    # a turn cut off by its token cap gets a forced, unsampled <|im_end|> and the cut-off message
    long_text = "<think>\n" + "pondering " * 40
    t = run_episode(ctx, ScriptedPolicy(tok, [long_text, call("qe_run", {"id": ctx.spec.answer_id}, "")]), tok, RolloutConfig())
    kinds = [s.kind for s in t.stream.segments]
    assert kinds[:4] == ["prompt", "action", "forced_end", "user_turn"] and t.truncated_turns >= 1
    act, forced = t.stream.segments[1], t.stream.segments[2]
    assert act.end - act.start == 60 and tok.im_end_id not in t.stream.ids[act.start:act.end]
    assert t.stream.ids[forced.start] == tok.im_end_id and t.stream.cls[forced.start] == CLS_TEMPLATE
    assert "hit the per-turn output limit" in t.stream.text()

    class EndsWithEndoftext:
        def generate(self, prompt_ids, max_tokens, seed):
            return Generation(tok.encode("I give up.") + [tok.eot_id], None, "stop", tok.eot_id)

    t = run_episode(ctx, EndsWithEndoftext(), tok, RolloutConfig())
    assert [s.kind for s in t.stream.segments][:3] == ["prompt", "action", "forced_end"] and t.termination == "no_tool_call"
    assert t.stream.cls[t.stream.segments[1].end - 1] == CLS_ACTION and t.stream.ids[t.stream.segments[1].end - 1] == tok.eot_id

    n_prompt = len(tok.encode(render_prompt(ctx.system_prompt, openai_tools(), ctx.task_prompt, True)))
    t = run_episode(ctx, answer_policy(tok, ctx, wrong_first=7), tok, RolloutConfig(max_context_tokens=n_prompt + 700))
    assert t.termination == "context_cap" and not t.solved and 1 <= t.runs < 7 and t.error is None and t.reward == 0.0
    assert len(t.stream) > n_prompt + 700 - 16          # the game ran until the room left was below min_turn_tokens

    # thinking switched off: the generation prompt carries the empty think block
    t = run_episode(ctx, answer_policy(tok, ctx), tok, RolloutConfig(enable_thinking=False))
    assert tok.decode(t.stream.ids[: t.stream.segments[0].end]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and t.solved


def test_summary_uses_crystal_bench_conventions(mock_tok, syn_pool):
    ctx = make_ctx(syn_pool, n=12, cfg=GameConfig.training())
    jobs = [(ctx, (lambda c, s, k=k: answer_policy(mock_tok, c, wrong_first=k)), k, "task", k) for k in (0, 2, 7, 8)]
    trajs = run_batch(jobs, mock_tok, RolloutConfig(), concurrency=4)
    assert [(t.solved, t.runs, t.reward, t.termination) for t in trajs] == [(True, 1, 1.0, "solved"), (True, 3, 0.75, "solved"), (True, 8, 0.125, "solved"), (False, 8, 0.0, "max_runs")]
    s = summarize(trajs)
    assert s["mean_runs"] == (1 + 3 + 8 + 9) / 4 and s["score_0_100"] == pytest.approx((9 - 5.25) * 100 / 8)      # unsolved counts as 9 runs
    assert s["reward_mean"] == pytest.approx((1.0 + 0.75 + 0.125 + 0.0) / 4)
    assert s["reward_mean"] == pytest.approx(s["score_0_100"] / 100)          # mean reward is the Crystal-Bench score
    assert s["solve_rate"] == 0.75 and s["first_run_rate"] == 0.25 and s["format_error_rate"] == 0.0 and s["termination"] == {"max_runs": 1, "solved": 3}
    guess, picks = random_guess_policy(mock_tok, ctx, 5), []
    for _ in range(6):
        text = mock_tok.decode(guess.generate([], 500, 0).token_ids[:-1])
        picks.append(parse_tool_calls(split_thinking(text)[1])[0].arguments["id"])
    assert len(set(picks)) == 6 and set(picks) <= {r[0] for r in ctx.spec.rows}


# ================================================================================================
# 8. a tiny Qwen3 model
# ================================================================================================

MODEL_GAME = GameConfig(max_runs=8, max_output_tokens=4_000, per_turn_max_tokens=400, max_turns=24, min_turn_tokens=16)


def _short_traj(tok, pool, index=0, wrong_first=1, n=4):
    ctx = make_ctx(pool, n=n, index=index, cfg=MODEL_GAME, cls=ShortContext)
    return run_episode(ctx, answer_policy(tok, ctx, wrong_first=wrong_first), tok, RolloutConfig(max_context_tokens=8000), group=ctx.spec.episode_id)


def _grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def test_chunked_two_stage_backward_equals_direct_autograd(short_prompts, mock_tok, syn_pool):
    model = make_tiny_lm(mock_tok.vocab_size).train()
    traj = _short_traj(mock_tok, syn_pool, wrong_first=2)
    cfg = LossConfig(echo_weight=0.05, temperature=0.8)
    seq = prepare_seq(traj, cfg, 10 ** 6)
    assert seq.masks.n_action > 20 and seq.masks.n_obs > 20 and not seq.truncated
    ids = torch.tensor([seq.ids])

    decoder, head = model_parts(model)
    logits = head(decoder(input_ids=ids, use_cache=False).last_hidden_state[0])
    assert torch.allclose(logits, model(input_ids=ids).logits[0], atol=1e-5)          # decoder + head is the whole model
    direct = sequence_loss(logits, ids[0], seq.masks, 0.7, 0.01, 0.02, cfg, cls=seq.cls)
    direct.total.backward()
    want = _grads(model)
    model.zero_grad(set_to_none=True)

    got_stats = seq_forward_backward(model, seq, 0.7, 0.01, 0.02, cfg, head_chunk=7)   # 7 rows per chunk: many chunks
    got = _grads(model)
    assert got_stats["had_grad"] and got_stats["loss"] == pytest.approx(float(direct.total), rel=1e-5)
    assert got_stats["pg"] == pytest.approx(float(direct.pg), rel=1e-5) and got_stats["echo"] == pytest.approx(float(direct.echo), rel=1e-5)
    assert set(got) == set(want) and len(got) == len(trainable_params(model)) > 0
    for n in want:
        assert torch.allclose(got[n], want[n], atol=1e-7, rtol=2e-4), n
    assert all(float(g.abs().sum()) > 0 for n, g in got.items())                      # gradients reach every adapter matrix
    assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)
    assert got_stats["stats"]["n_action"] == seq.masks.n_action and got_stats["stats"]["n_obs"] == seq.masks.n_obs

    # one big chunk gives the same thing
    model.zero_grad(set_to_none=True)
    seq_forward_backward(model, seq, 0.7, 0.01, 0.02, cfg, head_chunk=10 ** 6)
    for n, g in _grads(model).items():
        assert torch.allclose(g, want[n], atol=1e-7, rtol=2e-4), n


def test_chunked_backward_with_stored_old_log_probs(short_prompts, mock_tok, syn_pool):
    """Several optimizer steps per batch (not the default): the stored pre-update log-probs must line up with the
    action rows in every head chunk, and clipped tokens must be the same ones as in the direct computation."""
    model = make_tiny_lm(mock_tok.vocab_size).train()
    traj = _short_traj(mock_tok, syn_pool, wrong_first=2)
    cfg = LossConfig(echo_weight=0.05, temperature=0.8)
    seq = prepare_seq(traj, cfg, 10 ** 6)
    now = seq_forward_backward(model, seq, 0.0, 0.0, 0.0, cfg, head_chunk=7, backward=False, collect_logp=True)["action_logp"]
    assert now.numel() == seq.masks.n_action > 20
    g = torch.Generator().manual_seed(0)
    old = now + 0.6 * (torch.rand(now.shape, generator=g) - 0.5)       # ratios between 0.74 and 1.35: some get clipped
    old_full = torch.zeros(len(seq.ids))
    old_full[seq.masks.action] = old

    ids = torch.tensor([seq.ids])
    direct = sequence_loss(model(input_ids=ids).logits[0], ids[0], seq.masks, 0.7, 0.01, 0.02, cfg, old_logp_full=old_full, cls=seq.cls)
    direct.total.backward()
    want = _grads(model)
    assert 0 < direct.stats["clipped"] < seq.masks.n_action
    for chunk in (7, 10 ** 6):
        model.zero_grad(set_to_none=True)
        got = seq_forward_backward(model, seq, 0.7, 0.01, 0.02, cfg, head_chunk=chunk, old_logp=old)
        assert got["loss"] == pytest.approx(float(direct.total.detach()), rel=1e-5) and got["stats"]["clipped"] == direct.stats["clipped"]
        assert got["stats"]["approx_kl_sum"] == pytest.approx(float((old - now).sum()), rel=1e-4, abs=1e-5)
        for n, gr in _grads(model).items():
            assert torch.allclose(gr, want[n], atol=1e-7, rtol=2e-4), (chunk, n)


def test_sampler_and_trainer_log_probs_agree(short_prompts, mock_tok, syn_pool):
    """Tokens sampled turn by turn with a KV cache get the same log-probs in one forward pass over the finished stream."""
    model = make_tiny_lm(mock_tok.vocab_size, seed=1)
    cfg = GameConfig(max_runs=8, max_output_tokens=600, per_turn_max_tokens=40, max_turns=8, min_turn_tokens=8)
    ctx = make_ctx(syn_pool, n=4, cfg=cfg, cls=ShortContext)
    traj = run_episode(ctx, HFPolicy(model, mock_tok, temperature=0.8), mock_tok, RolloutConfig(max_context_tokens=8000), seed=3)
    assert traj.turns >= 2 and traj.error is None
    loss_cfg = LossConfig(temperature=0.8)
    seq = prepare_seq(traj, loss_cfg, 10 ** 6)
    out = seq_forward_backward(model.train(), seq, 0.0, 0.0, 0.0, loss_cfg, head_chunk=64, backward=False, collect_logp=True)
    assert seq.masks.n_action == traj.output_tokens and bool(torch.isfinite(seq.sampler_logp).all())
    assert torch.allclose(out["action_logp"], seq.sampler_logp, atol=2e-4)
    assert float((out["action_logp_t1"] - seq.sampler_logp).abs().mean()) > 1e-3     # at temperature 1 they would not match
    # a different temperature in the loss would be caught by the same comparison
    hot = seq_forward_backward(model, seq, 0.0, 0.0, 0.0, LossConfig(temperature=1.0), head_chunk=64, backward=False, collect_logp=True)
    assert not torch.allclose(hot["action_logp"], seq.sampler_logp, atol=2e-4)
    # same seed -> the same episode
    again = run_episode(ctx, HFPolicy(model, mock_tok, temperature=0.8), mock_tok, RolloutConfig(max_context_tokens=8000), seed=3)
    assert again.stream.ids == traj.stream.ids


def test_policy_gradient_cannot_see_the_last_observation(short_prompts, mock_tok, syn_pool):
    """Model A: tokens of the final tool response come after every action, so they cannot change the policy loss."""
    model = make_tiny_lm(mock_tok.vocab_size).train()
    traj = _short_traj(mock_tok, syn_pool, wrong_first=1)
    last = traj.stream.segments[-1]
    assert last.kind == "tool_turn" and all(s.end <= last.start for s in traj.stream.segments if s.kind == "action")

    def grads(cfg, corrupt):
        seq = prepare_seq(traj, cfg, 10 ** 6)
        if corrupt:
            digit = {mock_tok.encode(d)[0]: mock_tok.encode(str((int(d) + 3) % 10))[0] for d in "0123456789"}
            seq.ids = [digit.get(t, t) if i >= last.start and seq.cls[i] == CLS_OBS_QE_VALUE else t for i, t in enumerate(seq.ids)]
        model.zero_grad(set_to_none=True)
        out = seq_forward_backward(model, seq, 1.0, 0.01, 0.01, cfg, head_chunk=64)
        return out, _grads(model)

    a_cfg, b_cfg = LossConfig(echo_weight=0.0, temperature=0.8), LossConfig(echo_weight=0.05, temperature=0.8)
    out0, g0 = grads(a_cfg, corrupt=False)
    out1, g1 = grads(a_cfg, corrupt=True)
    assert out0["pg"] == pytest.approx(out1["pg"], rel=1e-6) and out0["echo"] == out1["echo"] == 0.0
    assert all(torch.allclose(g0[n], g1[n], atol=1e-9, rtol=1e-5) for n in g0)
    out2, g2 = grads(b_cfg, corrupt=False)
    out3, g3 = grads(b_cfg, corrupt=True)
    assert out2["echo"] > 0 and out2["echo"] != pytest.approx(out3["echo"], rel=1e-6)   # Model B does see them
    assert any(not torch.allclose(g2[n], g3[n], atol=1e-9, rtol=1e-5) for n in g2)
    assert any(not torch.allclose(g0[n], g2[n], atol=1e-9, rtol=1e-5) for n in g0)


@pytest.mark.parametrize("advantage,echo_weight", [(1.0, 0.0), (-1.0, 0.0), (0.0, 0.05), (0.0, 0.0)])
def test_update_direction(short_prompts, mock_tok, syn_pool, advantage, echo_weight):
    """Signs: a positive advantage raises the log-prob of the sampled actions, a negative one lowers it,
    and the ECHO term lowers the cross-entropy of the DFT lines."""
    model = make_tiny_lm(mock_tok.vocab_size).train()
    traj = _short_traj(mock_tok, syn_pool, wrong_first=1)
    cfg = LossConfig(echo_weight=echo_weight, temperature=1.0)
    seq = prepare_seq(traj, cfg, 10 ** 6)
    w_pg, w_obs = sequence_weights([seq.masks.n_action], [seq.masks.n_obs], [seq.masks.n_full_obs], cfg)

    def measure():
        out = seq_forward_backward(model, seq, 0.0, 0.0, 1.0, cfg, backward=False, collect_logp=True)
        return float(out["action_logp"].mean()), out["stats"]["obs_ce_t1_sum"] / out["stats"]["n_obs"]

    logp0, ce0 = measure()
    before = [p.detach().clone() for p in trainable_params(model)]
    opt = torch.optim.Adam(trainable_params(model), lr=3e-3)
    stepped = 0
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        out = seq_forward_backward(model, seq, advantage, w_pg[0], w_obs[0], cfg, head_chunk=128)
        if out["had_grad"]:
            opt.step()
            stepped += 1
    logp1, ce1 = measure()
    changed = any(not torch.equal(a, b) for a, b in zip(before, trainable_params(model)))
    if advantage > 0:
        assert logp1 > logp0 + 1e-4
    elif advantage < 0:
        assert logp1 < logp0 - 1e-4
    elif echo_weight > 0:
        assert ce1 < ce0 - 1e-4
    else:                                   # Model A with a zero advantage: nothing to learn from, no update at all
        assert stepped == 0 and not changed and (logp1, ce1) == pytest.approx((logp0, ce0))
    assert changed == (stepped > 0)


@pytest.mark.parametrize("echo_weight", [0.0, 0.05])
def test_end_to_end_rollouts_loss_backward_step(short_prompts, mock_tok, syn_pool, echo_weight):
    """Scripted rollouts -> group advantages -> streaming batch loss -> backward -> optimizer step."""
    tok = mock_tok
    model = make_tiny_lm(tok.vocab_size).train()
    jobs = []
    for j in range(2):
        ctx = make_ctx(syn_pool, n=4, index=j, cfg=MODEL_GAME, cls=ShortContext)
        for g in range(3):
            jobs.append((ctx, (lambda c, s, k=(j + g) % 3: answer_policy(tok, c, wrong_first=k)), derive_seed(j, g), ctx.spec.episode_id, g))
    trajs = run_batch(jobs, tok, RolloutConfig(max_context_tokens=8000), concurrency=1)
    assert sorted(t.reward for t in trajs) == [0.75, 0.75, 0.875, 0.875, 1.0, 1.0]

    cfg = LossConfig(echo_weight=echo_weight, temperature=0.8)
    seqs = [prepare_seq(t, cfg, 10 ** 6) for t in trajs]
    adv = group_advantages([t.reward for t in trajs], [t.group for t in trajs])
    assert sum(adv) == pytest.approx(0.0, abs=1e-6) and max(adv) > 0.9
    w_pg, w_obs = sequence_weights([s.masks.n_action for s in seqs], [s.masks.n_obs for s in seqs], [s.masks.n_full_obs for s in seqs], cfg)

    params = trainable_params(model)
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=1e-3)
    opt.zero_grad(set_to_none=True)
    outs = [seq_forward_backward(model, s, a, wp, wo, cfg, head_chunk=96) for s, a, wp, wo in zip(seqs, adv, w_pg, w_obs)]
    total = sum(o["loss"] for o in outs)
    echo = sum(o["echo"] for o in outs)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    assert math.isfinite(total) and math.isfinite(grad_norm) and grad_norm > 0
    if echo_weight == 0.0:
        assert echo == 0.0 and all(o["echo"] == 0.0 for o in outs) and sum(o["echo_unscaled"] for o in outs) > 0
    else:
        assert echo == pytest.approx(echo_weight * sum(o["echo_unscaled"] for o in outs), rel=1e-5) and echo > 0

    # the same batch through the dense reference (padded logits) gives the same loss
    t_max = max(len(s.ids) for s in seqs)
    b = len(seqs)
    with torch.no_grad():
        logits = torch.zeros(b, t_max, tok.vocab_size)
        ids = torch.zeros(b, t_max, dtype=torch.long)
        am, om = torch.zeros(b, t_max, dtype=torch.bool), torch.zeros(b, t_max, dtype=torch.bool)
        for i, s in enumerate(seqs):
            n = len(s.ids)
            ids[i, :n] = torch.tensor(s.ids)
            logits[i, :n] = model(input_ids=ids[i:i + 1, :n]).logits[0]
            am[i, :n], om[i, :n] = s.masks.action, s.masks.obs
        ref_total, ref_pg, ref_echo = reference_batch_loss(logits, ids, am, om, torch.tensor(adv), cfg, n_full_obs=torch.tensor([s.masks.n_full_obs for s in seqs]))
    assert total == pytest.approx(float(ref_total), rel=1e-4, abs=1e-6) and echo == pytest.approx(float(ref_echo), rel=1e-4, abs=1e-9)

    opt.step()
    assert any(not torch.equal(a, p) for a, p in zip(before, params))
    assert all(bool(torch.isfinite(p).all()) for p in params)


def test_prepare_seq_truncates_only_the_tail(mock_tok, syn_pool):
    ctx = make_ctx(syn_pool, n=6, cfg=GameConfig.training())
    traj = run_episode(ctx, answer_policy(mock_tok, ctx, wrong_first=3), mock_tok, RolloutConfig())
    full = prepare_seq(traj, LossConfig(echo_weight=0.05), 10 ** 6)
    cut_at = traj.stream.segments[4].end - 3
    cut = prepare_seq(traj, LossConfig(echo_weight=0.05), cut_at)
    assert cut.truncated and not full.truncated and len(cut.ids) == cut_at and cut.ids == full.ids[:cut_at]
    assert int(cut.tpos.max()) < cut_at and cut.masks.n_action < full.masks.n_action
    assert cut.tpos.tolist() == [t for t in full.tpos.tolist() if t < cut_at]
    assert torch.equal(cut.rows, cut.tpos - 1) and len(cut.sampler_logp) == cut.masks.n_action
