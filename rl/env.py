"""In-memory Crystal-Bench environment: the three tools, the prompts, the game rules and a
deterministic episode sampler.

Parity with Crystal-Bench v1.0 (benchmark/crystals/eval_api.py + crystals_mcp.py):
  * system prompt, pool table and task prompt: ``build_system_prompt`` / ``build_task_prompt``
  * tools: ``TOOLS`` (schemas), ``PoolIndex.query`` (pool.py), ``run_calc``, ``QeOracle.qe_run``
  * tool output text: ``execute_tool_call`` (query_pool compact JSON, calc/qe_run ``indent=1``)
  * budget footer appended to every tool response, max one qe_run per turn, 8 counted runs,
    re-running an id is free, immediate stop on a match or on the last run
  * continuation nudges and the token / turn caps: ``CrystalGame.step`` mirrors
    ``process_parsed_turn`` and ``CrystalGame.next_turn_cap`` mirrors ``run_live_game``
  * score: ``episode_score`` = (max_runs + 1 - runs) / max_runs if solved else 0

Additions that Crystal-Bench does not have:
  * a tool call whose JSON cannot be parsed gets an error tool response (API providers parse
    tool calls themselves, a local model's text has to be parsed here)
  * design-window mode (``mode="design"``): any input inside a target window ends the game
  * episode pools sampled from a larger master pool, with ids renumbered per episode
"""
from __future__ import annotations

import ast
import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .pool import KEYS, Entry, MasterPool, PoolIndex

# --- calc: verbatim from crystals_mcp.py -------------------------------------------------------

SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "pow": math.pow,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "floor": math.floor,
    "ceil": math.ceil,
}

SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

MAX_EXPR_CHARS = 500
MAX_AST_NODES = 150
MAX_BATCH = 80


def _eval_node(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        raise ValueError(f"Unknown variable: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        l = _eval_node(node.left, env)
        r = _eval_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Mod):
            return l % r
        if isinstance(node.op, ast.Pow):
            if abs(r) > 500 or (abs(l) > 1e6 and abs(r) > 20):
                raise ValueError("Exponent out of safe range")
            return l ** r
        raise ValueError("Unsupported binary operator")
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_node(comp, env)
            ok = (
                (left < right) if isinstance(op, ast.Lt) else
                (left <= right) if isinstance(op, ast.LtE) else
                (left > right) if isinstance(op, ast.Gt) else
                (left >= right) if isinstance(op, ast.GtE) else
                (left == right) if isinstance(op, ast.Eq) else
                (left != right) if isinstance(op, ast.NotEq) else
                None
            )
            if ok is None:
                raise ValueError("Unsupported comparison operator")
            if not ok:
                return 0.0
            left = right
        return 1.0
    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, env)
        return _eval_node(node.body, env) if cond else _eval_node(node.orelse, env)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct safe math function calls are allowed")
        fname = node.func.id
        if node.keywords:
            raise ValueError("Keyword arguments are not supported")
        if fname == "solve":
            if len(node.args) != 4:
                raise ValueError("solve(expr_str, var_name, lo, hi) takes 4 arguments")
            if not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                raise ValueError("First argument to solve() must be an expression string")
            if not (isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                raise ValueError("Second argument to solve() must be a variable name string")
            sub_expr = node.args[0].value
            var_name = node.args[1].value
            lo = _eval_node(node.args[2], env)
            hi = _eval_node(node.args[3], env)
            return _solve_1d(sub_expr, var_name, lo, hi, env)
        if fname not in SAFE_FUNCS:
            raise ValueError(f"Unsupported function: {fname!r}")
        eval_args = [_eval_node(a, env) for a in node.args]
        res = SAFE_FUNCS[fname](*eval_args)
        return float(res)
    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def _parse_safe(expr: str) -> ast.AST:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Empty expression")
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"Expression exceeds {MAX_EXPR_CHARS} characters")
    tree = ast.parse(expr.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError(f"Expression exceeds {MAX_AST_NODES} AST nodes")
    return tree.body


def _solve_1d(expr: str, var_name: str, lo: float, hi: float, base_env: dict[str, float]) -> float:
    if not var_name.isidentifier():
        raise ValueError(f"Invalid variable name: {var_name!r}")
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        raise ValueError(f"Invalid bracket [{lo}, {hi}] (require lo < hi)")
    body = _parse_safe(expr)
    # Disallow nested solve()
    for n in ast.walk(body):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "solve":
            raise ValueError("Nested solve() is not allowed")

    local_env = dict(base_env)

    def f(x: float) -> float:
        local_env[var_name] = x
        return _eval_node(body, local_env)

    flo, fhi = f(lo), f(hi)
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if (flo > 0) == (fhi > 0):
        raise ValueError(f"No sign change on [{lo}, {hi}]: f(lo)={flo:.6g}, f(hi)={fhi:.6g}")
    a, b, fa = lo, hi, flo
    for _ in range(80):
        mid = 0.5 * (a + b)
        if mid == a or mid == b or abs(b - a) <= 1e-12 * max(1.0, abs(mid)):
            return mid
        fmid = f(mid)
        if fmid == 0.0:
            return mid
        if (fa > 0) == (fmid > 0):
            a, fa = mid, fmid
        else:
            b = mid
    return 0.5 * (a + b)


def run_calc(args: dict[str, Any]) -> dict[str, Any]:
    env: dict[str, float] = dict(SAFE_CONSTS)
    raw_vars = args.get("vars") or {}
    if not isinstance(raw_vars, dict) or len(raw_vars) > 100:
        raise ValueError("'vars' must be an object with at most 100 numeric entries")
    for k, v in raw_vars.items():
        if not isinstance(k, str) or not k.isidentifier():
            raise ValueError(f"Invalid variable name: {k!r}")
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise ValueError(f"Variable {k!r} must be a finite number")
        env[k] = float(v)

    exprs = args.get("expressions")
    if exprs is None and "expression" in args:
        exprs = {"result": args["expression"]}
    if isinstance(exprs, list):
        items = [(f"e{i+1}", e) for i, e in enumerate(exprs)]
    elif isinstance(exprs, dict):
        items = list(exprs.items())
    else:
        raise ValueError("Provide 'expressions' as a dict {label: expr} or list [expr, ...]")

    if not items or len(items) > MAX_BATCH:
        raise ValueError(f"'expressions' must contain 1 to {MAX_BATCH} items")

    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for label, expr in items:
        lbl = str(label)
        try:
            val = _eval_node(_parse_safe(expr), env)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite result: {val}")
            results[lbl] = round(val, 8)
            if lbl.isidentifier() and lbl not in SAFE_FUNCS:
                env[lbl] = val
        except Exception as exc:
            errors[lbl] = str(exc)

    out: dict[str, Any] = {"results": results}
    if errors:
        out["errors"] = errors
    return out


# --- tool schemas: verbatim from crystals_mcp.TOOLS --------------------------------------------

TOOLS = [
    {
        "name": "query_pool",
        "description": (
            "Filter, search, and sort the Quantum ESPRESSO crystal inputs table. "
            "Returns compound-grouped rows (default) or individual entries, including prototype, "
            "lattice, atoms, outer-shell (s+p+d) valence electron count, primitive cell volume, "
            "nearest-neighbor distance, and all sampled lattice constants with their input IDs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "grouped": {"type": "boolean", "description": "If true (default), group rows by compound with all its #id:a entries. If false, return individual entries."},
                "ids": {"type": "array", "items": {"type": "integer"}, "description": "Look up exact input IDs."},
                "elements_all": {"type": "array", "items": {"type": "string"}, "description": "Compound must contain ALL of these element symbols (e.g. ['Ti', 'O'])."},
                "elements_any": {"type": "array", "items": {"type": "string"}, "description": "Compound must contain AT LEAST ONE of these element symbols."},
                "elements_none": {"type": "array", "items": {"type": "string"}, "description": "Compound must contain NONE of these element symbols."},
                "lattice": {"type": "string", "enum": ["fcc", "sc"], "description": "Bravais lattice filter."},
                "prototype": {"type": "string", "enum": ["rocksalt", "zincblende", "cscl", "fluorite", "halfheusler", "perovskite"], "description": "Crystal site prototype filter."},
                "n_atoms": {"type": "integer", "description": "Number of atoms in primitive cell (2, 3, or 5)."},
                "valence_parity": {"type": "string", "enum": ["odd", "even"], "description": "Parity of total valence electrons per primitive cell."},
                "valence_min": {"type": "integer", "description": "Minimum total valence electrons per primitive cell."},
                "valence_max": {"type": "integer", "description": "Maximum total valence electrons per primitive cell."},
                "a_min": {"type": "number", "description": "Minimum lattice constant a in angstrom."},
                "a_max": {"type": "number", "description": "Maximum lattice constant a in angstrom."},
                "nn_min": {"type": "number", "description": "Minimum nearest-neighbor distance in angstrom."},
                "nn_max": {"type": "number", "description": "Maximum nearest-neighbor distance in angstrom."},
                "vol_min": {"type": "number", "description": "Minimum primitive cell volume in A^3."},
                "vol_max": {"type": "number", "description": "Maximum primitive cell volume in A^3."},
                "formula_contains": {"type": "string", "description": "Case-insensitive substring match on formula or atoms string."},
                "sort_by": {"type": "string", "enum": ["id", "a", "a_min", "a_max", "nn_dist", "cell_vol", "valence_e", "formula"], "description": "Sort field."},
                "descending": {"type": "boolean", "description": "Sort descending if true."},
                "limit": {"type": "integer", "description": "Max rows to return (default 60, max 450)."},
                "offset": {"type": "integer", "description": "Pagination offset (default 0)."},
            },
        },
    },
    {
        "name": "calc",
        "description": (
            "Batch scalar calculator with 1D root-finding. Evaluate up to 80 named math expressions "
            "in one call (later expressions can reference earlier named results and shared 'vars'). "
            "Supports arithmetic (+,-,*,/,//,%,**), comparisons, conditionals (a if c else b), "
            "standard math functions (sqrt, cbrt, exp, log, log10, pow, sin, cos, abs, min, max, pi, e), "
            "and 1D bisection root-finding: solve('expr', 'var', lo, hi) where expr(var)=0 has a sign change on [lo, hi]."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "vars": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                    "description": "Optional shared numeric variables (e.g. {'B': 160, 'Bp': 4.2}).",
                },
                "expressions": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Named dict {label: expr_str} of up to 80 scalar expressions (e.g. {'eta': 'a0/a', 'P': '1.5*B*(eta**7 - eta**5)'}).",
                },
            },
            "required": ["expressions"],
        },
    },
    {
        "name": "qe_run",
        "description": (
            "Run Quantum ESPRESSO for one input ID from the crystal pool and return its four outputs "
            "(pressure_GPa, band_gap_eV, magnetic_moment, band_width_eV) and whether it matches the target. "
            "Every distinct ID counts as 1 of your 8 allowed runs; re-running a previous ID is free."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "description": "Integer input ID from the pool."},
            },
            "required": ["id"],
        },
    },
]


def openai_tools() -> list[dict[str, Any]]:
    """TOOLS in the {"type": "function", "function": {...}} shape that chat templates expect."""
    return [
        {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}}
        for t in TOOLS
    ]


# --- prompts: verbatim from eval_api.py --------------------------------------------------------

def build_pool_table(pool_idx: PoolIndex) -> str:
    return "\n".join(
        f"{c['prototype']} | {c['lattice']} | {c['atoms']} | Z={c['valence_e']} | "
        + ", ".join(f"#{e['id']}:{e['a']:.3f}" for e in c["entries"])
        for c in pool_idx.compounds
    )


def build_system_prompt(pool_idx: PoolIndex, max_runs: int, max_output_tokens: int) -> str:
    table = build_pool_table(pool_idx)
    return (
        f"# Crystal Identification Benchmark ({len(pool_idx.compounds)} compounds, {len(pool_idx.rows)} inputs)\n\n"
        f"You will be given four Quantum ESPRESSO DFT outputs for one hidden input from the candidate pool below. "
        f"Your goal is to identify that exact integer input ID in as few `qe_run` calls as possible.\n\n"
        f"## Rules & Tools\n"
        f"- **Run budget:** At most **{max_runs} counted `qe_run` calls**. Re-running an ID you already ran is free. "
        f"Your score is the number of distinct runs needed (1 is perfect; failing within {max_runs} runs counts as {max_runs + 1}).\n"
        f"- **One `qe_run` per turn:** Call `qe_run` at most once per turn so you can use its output before choosing your next guess "
        f"(extra `qe_run` calls in the same turn are rejected without counting). You may call `query_pool` and `calc` freely.\n"
        f"- **Output token budget:** At most **{max_output_tokens:,} total output tokens** (including reasoning/thinking tokens) across the entire game. "
        f"Every tool response reports your exact remaining `qe_run` count and remaining output tokens so you can pace your reasoning. "
        f"Exceeding this budget ends the game as unsolved.\n"
        f"- **Available tools:**\n"
        f"  - `qe_run(id)` — Runs input `id` and returns its four outputs plus whether it is an exact match.\n"
        f"  - `query_pool(...)` — Filter, sort, and inspect the pool by elements, lattice, prototype, atom count, "
        f"outer-shell `(s+p+d)` valence electrons, `a` range, nearest-neighbor distance, cell volume, or exact IDs.\n"
        f"  - `calc(expressions, vars?)` — Batch scalar calculator (up to 80 named math expressions per call, sequential chaining, "
        f"standard math functions, and 1D bisection root-finding `solve('expr', 'var', lo, hi)`).\n"
        f"- The game ends immediately as soon as `qe_run` returns a match or all {max_runs} runs are used.\n\n"
        f"## Physics & Pool Construction\n"
        f"- **DFT setup:** Quantum ESPRESSO (PBE, scalar-relativistic, GBRV ultrasoft pseudopotentials), ferromagnetic spin polarization allowed, "
        f"atoms and cell fixed exactly as listed (unrelaxed).\n"
        f"- **Observables:** Positive pressure means the crystal wants to expand. Band gap is `0.00` eV for metals. "
        f"Filled-band width runs from the highest occupied state (the Fermi level in a metal) down to the first gap of at least `0.5` eV without states.\n"
        f"- **Lattice sampling:** Each distinct compound in the pool is sampled at up to 3 random cubic lattice constants within `±5%` of that compound's own zero-pressure PBE equilibrium lattice constant.\n\n"
        f"## Candidate Pool ({len(pool_idx.compounds)} compounds, {len(pool_idx.rows)} inputs)\n\n"
        f"Format: `prototype | lattice | atoms | Z=valence_e | #id:a_angstrom, ...`\n\n"
        f"```text\n{table}\n```"
    )


def build_task_prompt(task: dict[str, Any], max_runs: int) -> str:
    return (
        f"One input from the candidate pool gave these Quantum ESPRESSO outputs:\n\n"
        f"| Output | Value |\n"
        f"|---|---|\n"
        f"| Pressure | {task['pressure_GPa']:.2f} GPa |\n"
        f"| Band gap | {task['band_gap_eV']:.2f} eV |\n"
        f"| Magnetic moment | {task['magnetic_moment']:.2f} μB per primitive cell |\n"
        f"| Width of the filled bands | {task['band_width_eV']:.2f} eV |\n\n"
        f"Find the exact input ID in as few `qe_run` calls as possible (at most {max_runs} runs, max 1 `qe_run` per turn)."
    )


# --- design-window mode (not part of Crystal-Bench v1.0) ---------------------------------------

_DESIGN_LABELS = {
    "pressure_GPa": ("Pressure", "GPa"),
    "band_gap_eV": ("Band gap", "eV"),
    "magnetic_moment": ("Magnetic moment", "μB per primitive cell"),
    "band_width_eV": ("Width of the filled bands", "eV"),
}

MATCH_TEXT = "MATCH - this is the input. You are done."
DESIGN_MATCH_TEXT = "MATCH - this input is inside the target window. You are done."


@dataclass(frozen=True)
class DesignWindow:
    """Inclusive bounds per output; None means unbounded on that side."""
    bounds: tuple[tuple[str, float | None, float | None], ...]

    def satisfied(self, values: dict[str, float]) -> bool:
        for key, lo, hi in self.bounds:
            v = values[key]
            if lo is not None and v < lo - 1e-9:
                return False
            if hi is not None and v > hi + 1e-9:
                return False
        return True

    def rows(self) -> list[tuple[str, str]]:
        out = []
        for key, lo, hi in self.bounds:
            label, unit = _DESIGN_LABELS[key]
            if lo is not None and hi is not None:
                req = f"exactly {lo:.2f} {unit}" if lo == hi else f"between {lo:.2f} and {hi:.2f} {unit}"
            elif lo is not None:
                req = f"at least {lo:.2f} {unit}"
            else:
                req = f"at most {hi:.2f} {unit}"
            out.append((label, req))
        return out


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise AssertionError(f"expected exactly one occurrence of {old!r} in the system prompt")
    return text.replace(old, new)


def build_design_system_prompt(pool_idx: PoolIndex, max_runs: int, max_output_tokens: int) -> str:
    """The identification prompt with only the goal sentences changed."""
    p = build_system_prompt(pool_idx, max_runs, max_output_tokens)
    p = _replace_once(p, "# Crystal Identification Benchmark", "# Crystal Design-Window Task")
    p = _replace_once(
        p,
        "You will be given four Quantum ESPRESSO DFT outputs for one hidden input from the candidate pool below. "
        "Your goal is to identify that exact integer input ID in as few `qe_run` calls as possible.",
        "You will be given a target window for the Quantum ESPRESSO DFT outputs. "
        "Your goal is to find any input ID in the candidate pool below whose outputs fall inside that window, "
        "in as few `qe_run` calls as possible.",
    )
    p = _replace_once(
        p,
        "Runs input `id` and returns its four outputs plus whether it is an exact match.",
        "Runs input `id` and returns its four outputs plus whether they are inside the target window.",
    )
    return p


def build_design_task_prompt(window: DesignWindow, max_runs: int) -> str:
    rows = "".join(f"| {label} | {req} |\n" for label, req in window.rows())
    return (
        f"Find one input in the candidate pool whose Quantum ESPRESSO outputs meet all of these requirements:\n\n"
        f"| Output | Requirement |\n"
        f"|---|---|\n"
        f"{rows}\n"
        f"Any input that meets them counts. Find one in as few `qe_run` calls as possible "
        f"(at most {max_runs} runs, max 1 `qe_run` per turn)."
    )


# --- episodes ----------------------------------------------------------------------------------

@dataclass
class GameConfig:
    """Defaults equal Crystal-Bench v1.0 (eval_api.py). Training uses much smaller token budgets."""
    max_runs: int = 8
    max_output_tokens: int = 200_000
    per_turn_max_tokens: int = 64_000
    max_turns: int = 32
    min_turn_tokens: int = 512     # run_live_game ends the game when fewer tokens than this remain

    @classmethod
    def training(cls, **kw: Any) -> "GameConfig":
        base = dict(max_runs=8, max_output_tokens=16_000, per_turn_max_tokens=2_048, max_turns=24, min_turn_tokens=128)
        base.update(kw)
        return cls(**base)


@dataclass
class EpisodeSpec:
    """One task: a candidate pool, the DFT outputs of every input, and what counts as solved."""
    episode_id: str
    rows: list[tuple[int, str, float, str]]            # (id, lattice, a, atoms), ascending id
    results: dict[int, dict[str, float]]               # id -> {KEYS}
    mode: str = "identify"                             # "identify" | "design"
    answer_id: int | None = None
    window: DesignWindow | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode == "identify":
            assert self.answer_id is not None and self.answer_id in self.results
        elif self.mode == "design":
            assert self.window is not None
            assert any(self.window.satisfied(v) for v in self.results.values()), "design window has no solution"
        else:
            raise ValueError(f"unknown mode {self.mode!r}")
        assert [r[0] for r in self.rows] == sorted(self.results), "rows and results must cover the same ids"


class TaskContext:
    """Everything about a task that all rollouts of it share (immutable once built)."""

    def __init__(self, spec: EpisodeSpec, cfg: GameConfig) -> None:
        self.spec = spec
        self.cfg = cfg
        self.pool = PoolIndex(spec.rows)
        if spec.mode == "identify":
            self.system_prompt = build_system_prompt(self.pool, cfg.max_runs, cfg.max_output_tokens)
            self.task_prompt = build_task_prompt(spec.results[spec.answer_id], cfg.max_runs)  # type: ignore[index]
        else:
            self.system_prompt = build_design_system_prompt(self.pool, cfg.max_runs, cfg.max_output_tokens)
            self.task_prompt = build_design_task_prompt(spec.window, cfg.max_runs)  # type: ignore[arg-type]

    def is_match(self, iid: int) -> bool:
        if self.spec.mode == "identify":
            return iid == self.spec.answer_id
        return self.spec.window.satisfied(self.spec.results[iid])  # type: ignore[union-attr]


class QeOracle:
    """Port of eval_api.LocalGameOracle (HMAC signing left out), plus the design-window match rule."""

    def __init__(self, ctx: TaskContext, clock: Callable[[], float] = time.time) -> None:
        self.ctx = ctx
        self.pool = ctx.pool
        self.results = ctx.spec.results
        self.max_runs = int(ctx.cfg.max_runs)
        self.runs: list[int] = []
        self.events: list[dict[str, Any]] = []
        self.solved = False
        self._clock = clock

    def qe_run(self, raw_id: Any) -> dict[str, Any]:
        if isinstance(raw_id, bool) or not isinstance(raw_id, (int, float, str)):
            return {"error": "Provide integer 'id' from the candidate pool (not counted)."}
        s = str(int(raw_id)) if isinstance(raw_id, float) and raw_id.is_integer() else str(raw_id).strip()
        if not s.isdigit() or int(s) not in self.results:
            return {"error": f"Unknown input id {raw_id!r} (not counted)."}
        iid = int(s)
        new = iid not in self.runs
        if new and self.solved:
            return {"error": "Already solved, no more runs needed."}
        if new and len(self.runs) >= self.max_runs:
            return {"error": f"All {self.max_runs} runs are used."}
        if new:
            self.runs.append(iid)
        match = self.ctx.is_match(iid)
        if match:
            self.solved = True
        self.events.append({
            "ts": round(self._clock(), 3),
            "id": iid,
            "match": match,
            "new": new,
            "runs_used": len(self.runs),
        })
        row = self.pool.by_id.get(iid)
        match_text = MATCH_TEXT if self.ctx.spec.mode == "identify" else DESIGN_MATCH_TEXT
        out = {
            "id": iid,
            **self.results[iid],
            "result": match_text if match else "no match",
            "runs_used": len(self.runs),
            "runs_left": self.max_runs - len(self.runs),
        }
        if row:
            out["input"] = {
                "prototype": row["prototype"],
                "lattice": row["lattice"],
                "formula": row["formula"],
                "a": row["a"],
                "atoms": row["atoms"],
                "valence_e": row["valence_e"],
            }
        return out

    def score_dict(self) -> dict[str, Any]:
        return {
            "runs": len(self.runs),
            "solved": self.solved,
            "ids": list(self.runs),
            "max_runs": self.max_runs,
            "events": list(self.events),
            "sig": "",
        }


@dataclass
class QeRecord:
    """Structured copy of one successful qe_run response (what the ECHO targets are built from)."""
    id: int
    values: dict[str, float]
    match: bool
    new: bool
    runs_used: int


def execute_tool_call(oracle: QeOracle, name: Any, arguments: Any, qe_used_this_turn: bool) -> tuple[str, bool, bool, QeRecord | None]:
    """Port of eval_api.execute_tool_call. Returns (text, is_error, used_qe, qe_record)."""
    try:
        if name == "query_pool":
            res = oracle.pool.query(arguments or {})
            return json.dumps(res, separators=(",", ":")), False, False, None
        if name == "calc":
            args = dict(arguments or {})
            if isinstance(args.get("expressions"), str):
                args["expressions"] = json.loads(args["expressions"])
            if isinstance(args.get("vars"), str):
                args["vars"] = json.loads(args["vars"])
            res = run_calc(args)
            return json.dumps(res, indent=1), False, False, None
        if name == "qe_run":
            if qe_used_this_turn:
                return (
                    "Error: at most one qe_run is allowed per turn so you can inspect feedback "
                    "before choosing your next guess (this extra call was not counted)."
                ), True, False, None
            res = oracle.qe_run((arguments or {}).get("id"))
            if "error" in res:
                return json.dumps(res, indent=1), True, False, None
            ev = oracle.events[-1]
            rec = QeRecord(id=res["id"], values={k: res[k] for k in KEYS}, match=ev["match"], new=ev["new"], runs_used=ev["runs_used"])
            return json.dumps(res, indent=1), False, True, rec
        return f"Error: unknown tool {name!r}", True, False, None
    except Exception as exc:
        return f"Error: {exc}", True, False, None


@dataclass
class ToolCall:
    """A parsed tool call. ``error`` is set when the call text could not be parsed."""
    name: Any = None
    arguments: Any = None
    error: str | None = None


@dataclass
class ToolResult:
    name: str
    content: str            # full text shown to the model, budget footer included
    is_error: bool
    qe: QeRecord | None = None
    format_error: bool = False


@dataclass
class StepResult:
    tool_results: list[ToolResult]
    nudge: str | None
    done: bool
    termination_reason: str


def episode_score(solved: bool, runs: int, max_runs: int = 8) -> float:
    """Crystal-Bench score of one game: (9 - r) / 8 for a solve on run r, 0 when unsolved."""
    return (max_runs + 1 - runs) / max_runs if solved else 0.0


class CrystalGame:
    """One game. ``step`` mirrors eval_api.process_parsed_turn."""

    def __init__(self, ctx: TaskContext, clock: Callable[[], float] = time.time) -> None:
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.oracle = QeOracle(ctx, clock)
        self.output_tokens = 0
        self.turn = 0
        self.cutoffs = 0
        self.nudges = 0
        self.done = False
        self.termination_reason = ""
        self.format_errors = 0
        self.tool_counts: dict[str, int] = {}

    # ---- budget helpers ----
    def remaining_output_budget(self) -> int:
        return max(0, self.cfg.max_output_tokens - self.output_tokens)

    def budget_line(self) -> str:
        o = self.oracle
        return (
            f"\n[Budget: qe_runs {len(o.runs)}/{o.max_runs} "
            f"({o.max_runs - len(o.runs)} left) | "
            f"output_tokens {self.output_tokens:,}/{self.cfg.max_output_tokens:,} "
            f"({self.remaining_output_budget():,} left)]"
        )

    def next_turn_cap(self) -> int | None:
        """Token cap for the next model turn, or None after ending the game on the token cap."""
        if self.done:
            return None
        cap = min(self.cfg.per_turn_max_tokens, self.remaining_output_budget())
        if cap < self.cfg.min_turn_tokens:
            self._end("token_cap")
            return None
        return cap

    def _end(self, reason: str) -> None:
        self.done = True
        self.termination_reason = reason

    def abort(self, reason: str) -> None:
        """End the game from outside (context window full, generation error)."""
        if not self.done:
            self._end(reason)

    # ---- one model turn ----
    def step(self, tool_calls: Sequence[ToolCall], output_tokens: int, stop_reason: str) -> StepResult:
        """Apply one model turn.

        tool_calls     calls parsed from the turn, in order
        output_tokens  tokens the model generated in this turn
        stop_reason    "stop" or "max_tokens" (the turn hit its token cap)
        """
        assert not self.done, "game is over"
        self.turn += 1
        self.output_tokens += int(output_tokens)
        o = self.oracle
        results: list[ToolResult] = []
        nudge: str | None = None

        if tool_calls:
            qe_used = False
            for tc in tool_calls:
                qe: QeRecord | None = None
                fmt_err = False
                if tc.error is not None:
                    out_txt, is_err, did_qe, fmt_err = f"Error: {tc.error}", True, False, True
                    name = "invalid"
                else:
                    args = tc.arguments
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            pass
                    if args is not None and not isinstance(args, dict):
                        out_txt, is_err, did_qe, fmt_err = "Error: tool call 'arguments' must be a JSON object", True, False, True
                    else:
                        out_txt, is_err, did_qe, qe = execute_tool_call(o, tc.name, args, qe_used)
                    name = tc.name if isinstance(tc.name, str) else "invalid"
                if did_qe:
                    qe_used = True
                if fmt_err:
                    self.format_errors += 1
                self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
                results.append(ToolResult(name=name, content=out_txt + self.budget_line(), is_error=is_err, qe=qe, format_error=fmt_err))
            # immediate stop on a match or on the last run
            if o.solved:
                self._end("solved")
                return StepResult(results, None, True, self.termination_reason)
            if len(o.runs) >= o.max_runs:
                self._end("max_runs")
                return StepResult(results, None, True, self.termination_reason)
        else:
            if self.remaining_output_budget() <= 0:
                self._end("token_cap")
                return StepResult(results, None, True, self.termination_reason)
            if stop_reason == "max_tokens" and self.cutoffs < 2:
                self.cutoffs += 1
                nudge = (
                    f"Your previous response hit the per-turn output limit without calling a tool. "
                    f"Continue concisely and call `qe_run`, `query_pool`, or `calc`. "
                    f"[Budget: qe_runs {len(o.runs)}/{o.max_runs} | "
                    f"output_tokens {self.output_tokens:,}/{self.cfg.max_output_tokens:,} ({self.remaining_output_budget():,} left)]"
                )
            elif self.nudges < 1:
                self.nudges += 1
                nudge = (
                    f"The game is still active ({len(o.runs)}/{o.max_runs} runs used, not yet matched; "
                    f"{self.remaining_output_budget():,} output tokens left). Call `qe_run` with your next candidate input ID."
                )
            else:
                self._end("no_tool_call")
                return StepResult(results, None, True, self.termination_reason)

        if self.remaining_output_budget() <= 0:
            self._end("token_cap")
        elif self.turn >= self.cfg.max_turns:
            self._end("max_turns")
        return StepResult(results, nudge, self.done, self.termination_reason)

    # ---- outcome ----
    @property
    def solved(self) -> bool:
        return self.oracle.solved

    @property
    def runs(self) -> int:
        return len(self.oracle.runs)

    def score(self) -> float:
        return episode_score(self.oracle.solved, len(self.oracle.runs), self.oracle.max_runs)


# --- deterministic episode sampler -------------------------------------------------------------

TWIN_TOL = (0.3, 0.03, 0.03, 0.05)   # Crystal-Bench v1.0 "near-identical twin" tolerance (GPa, eV, muB, eV)


def _is_twin(a: Sequence[float], b: Sequence[float], tol: Sequence[float]) -> bool:
    return all(abs(x - y) < t for x, y, t in zip(a, b, tol))


@dataclass
class SamplerConfig:
    n_compounds: int | None = 40                 # compounds per episode pool; None = every allowed compound
    answer_splits: tuple[str, ...] = ("train",)  # the hidden answer comes from these splits
    distractor_splits: tuple[str, ...] = ("train",)
    min_answer_split_frac: float = 0.0           # at least this share of the pool comes from answer_splits
    renumber_ids: bool = True                    # fresh random ids 1..N per episode (ids then carry no information)
    twin_tol: tuple[float, float, float, float] | None = TWIN_TOL
    seed: str = "0"


class EpisodeSampler:
    """Episode ``index`` of stream ``tag`` is a pure function of (seed, tag, index) and the pool.

    Nothing depends on model behaviour, so Model A and Model B see identical tasks.
    """

    def __init__(self, pool: MasterPool, cfg: SamplerConfig) -> None:
        self.pool = pool
        self.cfg = cfg
        self.answer_compounds = pool.compounds_in(*cfg.answer_splits)
        allowed = sorted(set(self.answer_compounds) | set(pool.compounds_in(*cfg.distractor_splits)))
        self.distractor_compounds = pool.compounds_in(*cfg.distractor_splits)
        self.allowed = allowed
        # a compound can hold the answer only if one of its entries may be an answer (not a flagged twin)
        self.answer_compounds = [c for c in self.answer_compounds if any(e.answerable for e in pool.compounds[c])]
        if not self.answer_compounds:
            raise ValueError(f"no answerable compounds in answer splits {cfg.answer_splits}; split counts: {pool.split_counts()}")

    def _rng(self, tag: str, index: int) -> random.Random:
        return random.Random(f"{self.cfg.seed}:{tag}:{index}")

    def _pick_pool(self, rng: random.Random, anchor_ck: tuple[str, str]) -> list[tuple[str, str]]:
        n = self.cfg.n_compounds
        if n is None or n >= len(self.allowed):
            return list(self.allowed)
        chosen = [anchor_ck]
        k_ans = max(0, math.ceil(self.cfg.min_answer_split_frac * n) - 1)
        ans_others = [c for c in self.answer_compounds if c != anchor_ck]
        chosen += rng.sample(ans_others, min(k_ans, len(ans_others)))
        taken = set(chosen)
        rest_src = self.distractor_compounds if self.distractor_compounds else self.allowed
        rest = [c for c in rest_src if c not in taken]
        need = n - len(chosen)
        if len(rest) < need:   # not enough distractors: fall back to everything allowed
            rest = [c for c in self.allowed if c not in taken]
        chosen += rng.sample(rest, min(need, len(rest)))
        return chosen

    def _build(self, rng: random.Random, entries: list[Entry], anchor: Entry) -> tuple[list, dict, dict[int, int], int]:
        if self.cfg.renumber_ids:
            order = list(entries)
            rng.shuffle(order)
            new_id = {e.uid: i for i, e in enumerate(order, start=1)}
        else:
            new_id = {e.uid: e.uid for e in entries}
        rows = sorted(((new_id[e.uid], e.lattice, e.a, e.atoms) for e in entries), key=lambda r: r[0])
        results = {new_id[e.uid]: e.value_dict() for e in entries}
        uid_of = {new_id[e.uid]: e.uid for e in entries}
        return rows, results, uid_of, new_id[anchor.uid]

    def _draw(self, tag: str, index: int) -> tuple[random.Random, Entry, list[Entry]]:
        rng = self._rng(tag, index)
        anchor_ck = rng.choice(self.answer_compounds)
        anchor = rng.choice([e for e in self.pool.compounds[anchor_ck] if e.answerable])
        entries: list[Entry] = []
        for ck in self._pick_pool(rng, anchor_ck):
            for e in self.pool.compounds[ck]:
                if e.uid != anchor.uid and self.cfg.twin_tol and _is_twin(e.values, anchor.values, self.cfg.twin_tol):
                    continue   # an entry indistinguishable from the answer would make the task ambiguous
                entries.append(e)
        return rng, anchor, entries

    def identify(self, index: int, tag: str = "train") -> EpisodeSpec:
        rng, anchor, entries = self._draw(tag, index)
        rows, results, uid_of, answer_id = self._build(rng, entries, anchor)
        return EpisodeSpec(
            episode_id=f"{tag}-{index:06d}", rows=rows, results=results, mode="identify", answer_id=answer_id,
            meta={"tag": tag, "index": index, "answer_uid": anchor.uid, "uid_of": uid_of, "split": anchor.split,
                  "structure": anchor.structure, "version": anchor.version, "klass": anchor.klass, "values": anchor.value_dict()},
        )

    def design(self, index: int, tag: str = "design", max_match_frac: float = 0.10) -> EpisodeSpec:
        rng, anchor, entries = self._draw(tag, index)
        rows, results, uid_of, anchor_id = self._build(rng, entries, anchor)
        window = make_design_window(rng, anchor.value_dict(), list(results.values()), max_match_frac)
        n_match = sum(window.satisfied(v) for v in results.values())
        return EpisodeSpec(
            episode_id=f"{tag}-{index:06d}", rows=rows, results=results, mode="design", window=window,
            meta={"tag": tag, "index": index, "anchor_uid": anchor.uid, "anchor_id": anchor_id, "uid_of": uid_of,
                  "split": anchor.split, "structure": anchor.structure, "version": anchor.version, "klass": anchor.klass,
                  "n_matching_inputs": n_match, "values": anchor.value_dict()},
        )


def make_design_window(rng: random.Random, anchor: dict[str, float], all_values: list[dict[str, float]], max_match_frac: float = 0.10) -> DesignWindow:
    """A window that the anchor satisfies and at most ``max_match_frac`` of the pool satisfies.

    Always constrains the band gap; constrains the magnetic moment from below when the anchor is
    magnetic; sometimes adds a pressure window. Tightens around the anchor if too many inputs match.
    """
    limit = max(1, int(max_match_frac * len(all_values)))

    def count(w: DesignWindow) -> int:
        return sum(w.satisfied(v) for v in all_values)

    eg, mm, pp = anchor["band_gap_eV"], anchor["magnetic_moment"], anchor["pressure_GPa"]
    for attempt in range(24):
        tight = attempt >= 12
        bounds: list[tuple[str, float | None, float | None]] = []
        if eg <= 0.0:
            bounds.append(("band_gap_eV", 0.0, 0.0))
        else:
            d = rng.choice([0.1, 0.25] if tight else [0.25, 0.5, 1.0])
            bounds.append(("band_gap_eV", round(max(0.01, eg - d), 2), round(eg + d, 2)))
        if mm >= 0.1:
            bounds.append(("magnetic_moment", round(max(0.1, math.floor(mm * 2) / 2 if not tight else mm - 0.1), 2), None))
        elif tight or rng.random() < 0.5:
            bounds.append(("magnetic_moment", None, 0.05))
        if tight or rng.random() < 0.3:
            p = rng.choice([1.0, 2.0] if tight else [2.0, 5.0, 10.0])
            bounds.append(("pressure_GPa", round(pp - p, 2), round(pp + p, 2)))
        w = DesignWindow(tuple(bounds))
        if w.satisfied(anchor) and count(w) <= limit:
            return w
    # last resort: a narrow box around the anchor on all four outputs
    w = DesignWindow(tuple((k, round(anchor[k] - t, 2), round(anchor[k] + t, 2)) for k, t in zip(KEYS, (1.0, 0.1, 0.1, 0.25))))
    assert w.satisfied(anchor)
    return w


def full_pool_spec(pool: MasterPool, answer_uid: int, episode_id: str, meta: dict[str, Any] | None = None) -> EpisodeSpec:
    """The whole master pool with its original ids (frozen Crystal-Bench v1.0 tasks)."""
    rows = [(e.uid, e.lattice, e.a, e.atoms) for e in pool.entries]
    results = {e.uid: e.value_dict() for e in pool.entries}
    e = pool.by_uid[answer_uid]
    m = {"answer_uid": answer_uid, "split": e.split, "structure": e.structure, "version": e.version, "klass": e.klass, "values": e.value_dict()}
    m.update(meta or {})
    return EpisodeSpec(episode_id=episode_id, rows=rows, results=results, mode="identify", answer_id=answer_uid, meta=m)
