"""Shared fixtures. Everything here runs on a CPU and offline.

  * ``benchmark/`` is read-only for this project. Its modules are imported straight from their
    files with bytecode writing switched off, and a session fixture checks afterwards that no
    file in the parts we read has changed and that no ``__pycache__`` appeared.
  * The real Qwen3-8B tokenizer is used when its files are in the local Hugging Face cache
    (``rl/.cache/hf`` by default); the tests that need it are skipped otherwise.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True      # must be set before any benchmark module is imported

RL = Path(__file__).resolve().parents[1]
ROOT = RL.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(RL / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest  # noqa: E402

from rl.chat import HFTokenizer, MockTokenizer  # noqa: E402
from rl.env import GameConfig, TaskContext  # noqa: E402
from rl.pool import MasterPool, SplitRule, make_synthetic_records  # noqa: E402

BENCH = Path(os.environ.get("CRYSTAL_BENCH_DIR", ROOT.parent / "benchmark"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _snapshot() -> dict[str, tuple[int, int]]:
    """(size, mtime_ns) of every file in the benchmark directories the tests read."""
    out: dict[str, tuple[int, int]] = {}
    for d in (BENCH / "crystals", BENCH / "crystals" / "game" / "environment", BENCH / "private" / "v1"):
        if d.is_dir():
            for p in d.iterdir():
                st = p.stat()
                out[str(p)] = (st.st_size if p.is_file() else -1, st.st_mtime_ns if p.is_file() else 0)
    return out


@pytest.fixture(scope="session", autouse=True)
def benchmark_untouched():
    before = _snapshot()
    yield
    after = _snapshot()
    assert after == before, "the tests changed something inside benchmark/ (it must stay read-only)"


@pytest.fixture(scope="session")
def bench():
    """Crystal-Bench v1.0 code and frozen data, read-only. Skipped when the checkout is absent."""
    paths = dict(
        api_path=BENCH / "crystals" / "eval_api.py", score_path=BENCH / "crystals" / "score.py",
        inputs=BENCH / "private" / "v1" / "inputs.csv", results=BENCH / "private" / "v1" / "results.jsonl",
        answers=BENCH / "private" / "v1" / "answers.json",
    )
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        pytest.skip(f"Crystal-Bench checkout not found: {missing[0]}")
    api = _load("cb_eval_api", paths["api_path"])
    score = _load("cb_score", paths["score_path"])
    pool = MasterPool.from_csv_results(paths["inputs"], paths["results"])
    return SimpleNamespace(api=api, mcp=api.MCP, score=score, pool=pool, ref_index=api.MCP.PoolIndex(str(paths["inputs"])),
                           ref_results=api.load_results_map(paths["results"]), **paths)


@pytest.fixture(scope="session")
def hf_tok():
    """The real Qwen3-8B tokenizer from the local cache."""
    try:
        return HFTokenizer.from_pretrained("Qwen/Qwen3-8B")
    except Exception as exc:  # not cached and offline
        pytest.skip(f"Qwen/Qwen3-8B tokenizer is not in the local cache: {type(exc).__name__}")


@pytest.fixture()
def mock_tok():
    return MockTokenizer()


@pytest.fixture(scope="session")
def syn_pool():
    """Synthetic pool with every split populated (train / val / test_id / test_rearranged / test_perovskite)."""
    pool = MasterPool.from_records(make_synthetic_records(96, seed=0)).with_splits(SplitRule(frac_val=0.10, frac_test_id=0.15))
    counts = pool.split_counts()
    for s in ("train", "val", "test_id", "test_rearranged", "test_perovskite"):
        assert counts.get(s, {}).get("compounds", 0) >= 2, counts
    return pool


SMALL_GAME = GameConfig(max_runs=8, max_output_tokens=4_000, per_turn_max_tokens=400, max_turns=24, min_turn_tokens=16)


class ShortContext(TaskContext):
    """A task with a one-line system prompt (keeps the CPU model tests fast; the game is unchanged)."""

    def __init__(self, spec, cfg):
        super().__init__(spec, cfg)
        self.system_prompt = "Identify the hidden input."


@pytest.fixture()
def short_prompts(monkeypatch):
    """Shrink prompts for tests that run a model: no tool schemas, no pool table."""
    import rl.probe
    import rl.rollout
    import rl.train

    monkeypatch.setattr(rl.rollout, "openai_tools", lambda: [])
    monkeypatch.setattr(rl.probe, "openai_tools", lambda: [])
    monkeypatch.setattr(rl.probe, "TaskContext", ShortContext)
    monkeypatch.setattr(rl.train, "TaskContext", ShortContext)
    return ShortContext


def make_tiny_lm(vocab_size: int = 768, seed: int = 0, lora: bool = True, checkpointing: bool = True, rank: int = 4):
    """A 2-layer Qwen3 with random weights (same architecture class as Qwen3-8B), optionally with LoRA."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from rl.train import LORA_TARGETS, enable_checkpointing

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=8192, tie_word_embeddings=False)
    model = Qwen3ForCausalLM(cfg)
    model.config.use_cache = False
    with torch.no_grad():          # default init gives nearly uniform predictions; make them peaked like a real model's
        model.get_output_embeddings().weight.mul_(10.0)
    if checkpointing:
        enable_checkpointing(model)
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
                                                 target_modules=LORA_TARGETS.split(","), task_type="CAUSAL_LM"))
        with torch.no_grad():      # LoRA B starts at zero; make it non-zero so that A gets gradient too
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.05)
    return model
