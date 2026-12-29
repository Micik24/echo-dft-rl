"""Token classes, action / observation masks, and the GRPO + ECHO loss.

This file is the whole definition of "which token is trained by which loss". It has three parts.

1. TokenStream — the append-only token sequence of one episode
----------------------------------------------------------------
An episode is ONE token sequence that only ever grows:

    prompt | action_1 | tool turn_1 | action_2 | tool turn_2 | ... | action_n | final tool turn

  * ``prompt``      system prompt + tool schemas + task prompt + generation prompt (rendered text,
                    tokenized once)
  * ``action_k``    the token ids the sampler returned for model turn k, verbatim, including the
                    ``<|im_end|>`` that ended the turn. Never re-tokenized.
  * ``tool turn_k`` the harness text that follows: wrapper + tool response bodies + the next
                    generation prompt, tokenized once as a whole.

Because nothing is ever rewritten, every sampled token was sampled given exactly the tokens that
precede it in the final sequence. One forward pass over the finished sequence therefore gives the
log-probability of every action token under the same context the sampler used. Earlier <think>
blocks stay in context (the stock Qwen3 template keeps them inside a tool-call chain, and
microsoft/echo-rl uses ``thinking_handling: keep_all``).

Every token gets one class (``cls[t]``):

    0 PROMPT        system / tools / task prompt and its template tokens
    1 TEMPLATE      harness-written chat-template tokens after the prompt (<|im_start|>user,
                    <tool_response> wrappers, generation prompts, a forced <|im_end|>)
    2 ACTION        sampled by the policy (reasoning, text, tool calls, the closing <|im_end|>)
    3 NUDGE         body of a harness continuation message
    4 OBS_TOOL      body of a query_pool / calc / error tool response (budget footer included)
    5 OBS_QE_OTHER  qe_run response body outside the four DFT lines (id, result, runs, input
                    block, budget footer), and the whole body of a qe_run error
    6 OBS_QE_KEY    the four DFT lines minus their numbers: ' "pressure_GPa":' and the ',\\n'
    7 OBS_QE_VALUE  the four DFT numbers, each with its leading space: ' 4.15', ' -12.3', ' 0.0'

A token's class is the class of its FIRST character. For the DFT lines the stream additionally
checks that token boundaries coincide with the span boundaries and raises AlignmentError
otherwise, so a tokenizer that merges a digit with a neighbouring character cannot go unnoticed.

2. Masks
--------
    action_mask[t] = (cls[t] == ACTION)
    obs_mask[t]    = (cls[t] in OBS_SCOPES[scope])

    scope "qe_dft_lines" (default)  {OBS_QE_KEY, OBS_QE_VALUE}  the four DFT output lines
    scope "qe_values"               {OBS_QE_VALUE}              the numbers only
    scope "qe_response"             {5, 6, 7}                   the whole qe_run response
    scope "all_tool_responses"      {4, 5, 6, 7}                every tool response body; this is
                                    the literal analogue of echo-rl's world_loss_target=env_only

The masks index the token that is PREDICTED. Its log-probability comes from the logits one
position earlier: logp[t] = log_softmax(logits[t-1] / T)[ids[t]]. ``target_rows`` is the only
place where that shift happens. The two masks are disjoint by construction.

3. Loss (defaults reproduce microsoft/echo-rl @ f4c3c7e, configs/qwen3_8b_rl_wm05.yaml)
--------------------------------------------------------------------------------------
For a batch of B trajectories, A_i = action tokens of trajectory i, O'_i = selected observation
tokens, Adv_i = group-relative advantage (one scalar per trajectory):

    L = (1/B) * sum_i [   (1 / max(|A_i|, 1)) * sum_{t in A_i} -min(r_t * Adv_i, clip(r_t, 1-e_lo, 1+e_hi) * Adv_i)
                        + lambda * (1 / (Z_i + 1e-3)) * sum_{t in O'_i} -logp_obs[t]  ]

    r_t      = exp(logp[t] - logp_old[t])                      (logp_old = logp.detach() when there is one
                                                                optimizer step per rollout batch, so r_t = 1)
    logp[t]  = log_softmax(logits[t-1] / T_sample)[ids[t]]     (T_sample = rollout temperature)
    logp_obs = the same with T_obs (default T_obs = T_sample, as echo-rl computes it; 1.0 = plain CE)
    Z_i      = |O'_i|   (echo_norm="selected", default)   or   all tool-response body tokens of
               trajectory i (echo_norm="full_observation", echo-rl's released setting)
    Adv_i    = (R_i - mean_g) / (std_g + 1e-6), mean/std over the G rollouts of the same task,
               std unbiased (ddof=1); a group of one gets mean 0, std 1 (SkyRL)

  * echo-rl: world_modeling/loss.py:67-72 (sequence_mean branch), fsdp_worker.py:25,72 (1/B),
    SkyRL ppo_utils.py: sequence_mean advantage scaling, ppo_policy_loss, grpo advantage.
  * ``reduction="token_mean"`` pools over the batch instead: 1/sum_i|A_i| and 1/(sum_i Z_i + 1e-3).
  * lambda == 0: the observation term is not part of the graph at all (it is still evaluated
    without gradient, for logging).

Gradient isolation, as checked in tests/test_masks_and_env.py and by ``check_isolation``:
    d L_PG   / d logits[t-1] == 0   for every t that is not an action token
    d L_ECHO / d logits[t-1] == 0   for every t that is not a selected observation token
    lambda == 0  =>  L_ECHO == 0 exactly and d L / d logits == d L_PG / d logits
These are statements about logit rows (prediction targets). Observation tokens remain INPUTS to
later action predictions, so hidden states at observation positions do receive policy gradient;
that is context, not a leak.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .chat import TokenizerLike, neutralize, render_tool_turn, render_user_turn
from .env import ToolResult
from .pool import KEYS

CLS_PROMPT, CLS_TEMPLATE, CLS_ACTION, CLS_NUDGE, CLS_OBS_TOOL, CLS_OBS_QE_OTHER, CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE = range(8)
CLASS_NAMES = ("PROMPT", "TEMPLATE", "ACTION", "NUDGE", "OBS_TOOL", "OBS_QE_OTHER", "OBS_QE_KEY", "OBS_QE_VALUE")

OBS_SCOPES: dict[str, tuple[int, ...]] = {
    "qe_values": (CLS_OBS_QE_VALUE,),
    "qe_dft_lines": (CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE),
    "qe_response": (CLS_OBS_QE_OTHER, CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE),
    "all_tool_responses": (CLS_OBS_TOOL, CLS_OBS_QE_OTHER, CLS_OBS_QE_KEY, CLS_OBS_QE_VALUE),
}
FULL_OBSERVATION_CLASSES = OBS_SCOPES["all_tool_responses"]


class AlignmentError(AssertionError):
    """Token boundaries do not coincide with the DFT span boundaries."""


# ================================================================================================
# 1. Token stream
# ================================================================================================

# One top-level DFT line of json.dumps(res, indent=1):  ' "pressure_GPa": 4.15,\n'
_DFT_LINE_RE = re.compile(r'(?m)^( "(' + "|".join(KEYS) + r')":)( -?\d+(?:\.\d+)?)(,\n)')


def locate_dft_lines(body: str, values: dict[str, float]) -> list[tuple[str, int, int, int, int]]:
    """Character spans of the four DFT lines in a qe_run response body.

    Returns [(key, line_start, value_start, value_end, line_end)] in KEYS order, where
    body[value_start:value_end] is the number with its leading space and line_end is just after
    the ',\\n'. Raises AlignmentError unless there are exactly four contiguous lines carrying
    exactly ``values``.
    """
    ms = list(_DFT_LINE_RE.finditer(body))
    if [m.group(2) for m in ms] != list(KEYS):
        raise AlignmentError(f"expected the DFT lines {KEYS} in order, found {[m.group(2) for m in ms]}")
    out = []
    for i, m in enumerate(ms):
        if i and m.start() != ms[i - 1].end():
            raise AlignmentError("DFT lines are not contiguous")
        if float(m.group(3)) != float(values[m.group(2)]):
            raise AlignmentError(f"{m.group(2)}: text {m.group(3)!r} does not equal the oracle value {values[m.group(2)]!r}")
        out.append((m.group(2), m.start(), m.start(3), m.end(3), m.end()))
    return out


@dataclass
class ValueSpan:
    """Token span [start, end) of one DFT number in the stream."""
    start: int
    end: int
    key: str
    value: float
    qe_id: int
    runs_used: int
    new: bool
    match: bool


@dataclass
class Segment:
    kind: str      # "prompt" | "action" | "forced_end" | "tool_turn" | "user_turn"
    start: int
    end: int


class TokenStream:
    """Append-only token sequence of one episode with a class per token."""

    def __init__(self, tokenizer: TokenizerLike, enable_thinking: bool = True) -> None:
        self.tok = tokenizer
        self.enable_thinking = enable_thinking
        self.ids: list[int] = []
        self.cls: list[int] = []
        self.sampler_logprobs: list[float] = []     # NaN except where the sampler reported one
        self.segments: list[Segment] = []
        self.value_spans: list[ValueSpan] = []

    def __len__(self) -> int:
        return len(self.ids)

    def _extend(self, kind: str, ids: Sequence[int], cls: Sequence[int], logprobs: Sequence[float] | None = None) -> int:
        assert len(ids) == len(cls)
        start = len(self.ids)
        self.ids.extend(int(i) for i in ids)
        self.cls.extend(int(c) for c in cls)
        if logprobs is None:
            self.sampler_logprobs.extend([math.nan] * len(ids))
        else:
            assert len(logprobs) == len(ids)
            self.sampler_logprobs.extend(float("nan") if lp is None else float(lp) for lp in logprobs)
        self.segments.append(Segment(kind, start, len(self.ids)))
        return start

    # ---- harness-written parts ----
    def append_prompt(self, text: str) -> None:
        assert not self.ids, "the prompt must come first"
        ids = self.tok.encode(text)
        self._extend("prompt", ids, [CLS_PROMPT] * len(ids))

    def append_forced_end(self) -> None:
        """Close a turn that hit its token cap. This <|im_end|> was not sampled, so it is TEMPLATE."""
        self._extend("forced_end", [self.tok.im_end_id], [CLS_TEMPLATE])

    def _classify(self, text: str, char_cls: list[int]) -> tuple[list[int], list[tuple[int, int]], list[int]]:
        ids, offs = self.tok.encode_with_offsets(text)
        if offs and (offs[0][0] != 0 or offs[-1][1] != len(text) or any(a[1] != b[0] for a, b in zip(offs, offs[1:]))):
            raise AlignmentError("tokenizer offsets do not tile the text")
        cls = [char_cls[s] if s < len(char_cls) else CLS_TEMPLATE for s, _ in offs]
        return ids, offs, cls

    @staticmethod
    def _check_cover(offs: list[tuple[int, int]], s: int, e: int, what: str) -> tuple[int, int]:
        """Tokens must start exactly at s and end exactly at e; returns the token index range."""
        idx = [i for i, (a, _) in enumerate(offs) if s <= a < e]
        if not idx or offs[idx[0]][0] != s or offs[idx[-1]][1] != e:
            raise AlignmentError(f"{what}: token boundaries do not coincide with characters [{s}, {e})")
        return idx[0], idx[-1] + 1

    def append_tool_turn(self, results: Sequence[ToolResult], final: bool = False) -> None:
        """Wrapper + tool response bodies (+ next generation prompt unless ``final``)."""
        assert results, "a tool turn needs at least one tool response"
        bodies = [neutralize(r.content) for r in results]
        text, spans = render_tool_turn(bodies, self.enable_thinking, final=final)
        char_cls = [CLS_TEMPLATE] * len(text)
        dft: list[tuple[ToolResult, list[tuple[str, int, int, int, int]]]] = []
        for r, body, (b0, b1) in zip(results, bodies, spans):
            is_qe = r.name == "qe_run"
            char_cls[b0:b1] = [CLS_OBS_QE_OTHER if is_qe else CLS_OBS_TOOL] * (b1 - b0)
            if r.qe is not None:
                lines = [(k, b0 + ls, b0 + vs, b0 + ve, b0 + le) for k, ls, vs, ve, le in locate_dft_lines(body, r.qe.values)]
                for _, ls, vs, ve, le in lines:
                    char_cls[ls:le] = [CLS_OBS_QE_KEY] * (le - ls)
                    char_cls[vs:ve] = [CLS_OBS_QE_VALUE] * (ve - vs)
                dft.append((r, lines))
        ids, offs, cls = self._classify(text, char_cls)
        base = len(self.ids)
        for r, lines in dft:
            self._check_cover(offs, lines[0][1], lines[-1][4], "DFT block")
            for key, ls, vs, ve, le in lines:
                self._check_cover(offs, ls, vs, f"{key} key")
                t0, t1 = self._check_cover(offs, vs, ve, f"{key} value")
                self._check_cover(offs, ve, le, f"{key} line end")
                assert all(c == CLS_OBS_QE_VALUE for c in cls[t0:t1])
                self.value_spans.append(ValueSpan(base + t0, base + t1, key, float(r.qe.values[key]), r.qe.id, r.qe.runs_used, r.qe.new, r.qe.match))  # type: ignore[union-attr]
        self._extend("tool_turn", ids, cls)

    def append_user_turn(self, body: str) -> None:
        """A harness continuation message (after a turn without a tool call) + generation prompt."""
        text, (b0, b1) = render_user_turn(neutralize(body), self.enable_thinking)
        char_cls = [CLS_TEMPLATE] * len(text)
        char_cls[b0:b1] = [CLS_NUDGE] * (b1 - b0)
        ids, _, cls = self._classify(text, char_cls)
        self._extend("user_turn", ids, cls)

    # ---- sampled part ----
    def append_action(self, ids: Sequence[int], logprobs: Sequence[float] | None = None) -> None:
        """Token ids exactly as the sampler produced them (terminating <|im_end|> included if sampled)."""
        assert self.ids, "an action cannot come before the prompt"
        assert len(ids) > 0, "empty action"
        self._extend("action", ids, [CLS_ACTION] * len(ids), logprobs)

    # ---- views ----
    def text(self) -> str:
        return self.tok.decode(self.ids)

    def class_counts(self) -> dict[str, int]:
        return {name: self.cls.count(i) for i, name in enumerate(CLASS_NAMES)}

    def describe(self, start: int = 0, end: int | None = None) -> str:
        """Human-readable token / class listing for audits."""
        end = len(self.ids) if end is None else end
        return "\n".join(f"{t:6d}  {CLASS_NAMES[self.cls[t]]:<13s} {self.tok.decode([self.ids[t]])!r}" for t in range(start, end))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ids": self.ids, "cls": self.cls,
            "sampler_logprobs": [None if math.isnan(x) else x for x in self.sampler_logprobs],
            "segments": [[s.kind, s.start, s.end] for s in self.segments],
            "value_spans": [vs.__dict__ for vs in self.value_spans],
        }


# ================================================================================================
# 2. Masks
# ================================================================================================

@dataclass
class Masks:
    action: Any            # torch.BoolTensor [T]; True where the token is an action target
    obs: Any               # torch.BoolTensor [T]; True where the token is an observation target
    n_action: int
    n_obs: int
    n_full_obs: int        # all tool-response body tokens (classes 4-7), for echo_norm="full_observation"


def build_masks(cls: Sequence[int], scope: str = "qe_dft_lines") -> Masks:
    import torch

    if scope not in OBS_SCOPES:
        raise ValueError(f"unknown obs scope {scope!r}; choose from {sorted(OBS_SCOPES)}")
    c = torch.as_tensor(list(cls), dtype=torch.long)
    action = c == CLS_ACTION
    obs = torch.zeros_like(action)
    for k in OBS_SCOPES[scope]:
        obs |= c == k
    full = torch.zeros_like(action)
    for k in FULL_OBSERVATION_CLASSES:
        full |= c == k
    assert not bool((action & obs).any()), "action and observation masks overlap"
    assert c.numel() == 0 or not bool(action[0] or obs[0]), "the first token cannot be a prediction target"
    return Masks(action=action, obs=obs, n_action=int(action.sum()), n_obs=int(obs.sum()), n_full_obs=int(full.sum()))


def target_rows(mask: Any) -> tuple[Any, Any]:
    """(rows, targets): logits row ``t-1`` predicts the token at position ``t`` for every True ``t``.

    This is the single place where the next-token shift is applied.
    """
    import torch

    targets = torch.nonzero(mask, as_tuple=False).flatten()
    if targets.numel() and int(targets[0]) == 0:
        raise ValueError("position 0 cannot be a prediction target")
    return targets - 1, targets


# ================================================================================================
# 3. Loss
# ================================================================================================

@dataclass
class LossConfig:
    echo_weight: float = 0.0              # lambda; 0.0 = Model A, 0.05 = Model B
    obs_scope: str = "qe_dft_lines"
    reduction: str = "sequence_mean"      # "sequence_mean" (echo-rl) | "token_mean"
    echo_norm: str = "selected"           # "selected" | "full_observation" (echo-rl's released setting)
    clip_low: float = 0.2
    clip_high: float = 0.2
    temperature: float = 1.0              # rollout sampling temperature; policy log-probs use logits / T
    obs_temperature: float | None = None  # None = same as ``temperature`` (echo-rl); 1.0 = plain CE
    norm_eps: float = 1e-3                # echo-rl adds 1e-3 to the observation denominator

    def __post_init__(self) -> None:
        if self.reduction not in ("sequence_mean", "token_mean"):
            raise ValueError(f"unknown reduction {self.reduction!r}")
        if self.echo_norm not in ("selected", "full_observation"):
            raise ValueError(f"unknown echo_norm {self.echo_norm!r}")
        if self.obs_scope not in OBS_SCOPES:
            raise ValueError(f"unknown obs_scope {self.obs_scope!r}")
        if self.echo_weight < 0:
            raise ValueError("echo_weight must be >= 0")

    @property
    def t_obs(self) -> float:
        return self.temperature if self.obs_temperature is None else self.obs_temperature


def group_advantages(rewards: Sequence[float], group_ids: Sequence[Any], norm_by_std: bool = True, eps: float = 1e-6) -> list[float]:
    """GRPO advantages: (R - group mean) / (group std + eps), std unbiased; a group of one -> R - 0 over 1.

    Same arithmetic as SkyRL's compute_grpo_outcome_advantage.
    """
    groups: dict[Any, list[int]] = {}
    for i, g in enumerate(group_ids):
        groups.setdefault(g, []).append(i)
    adv = [0.0] * len(rewards)
    for idx in groups.values():
        rs = [float(rewards[i]) for i in idx]
        if len(rs) == 1:
            mean, std = 0.0, 1.0
        else:
            mean = sum(rs) / len(rs)
            std = math.sqrt(sum((r - mean) ** 2 for r in rs) / (len(rs) - 1))
        for i, r in zip(idx, rs):
            adv[i] = (r - mean) / (std + eps) if norm_by_std else (r - mean)
    return adv


def sequence_weights(n_action: Sequence[int], n_obs: Sequence[int], n_full_obs: Sequence[int], cfg: LossConfig) -> tuple[list[float], list[float]]:
    """Per-trajectory weights (w_pg_i, w_obs_i) such that

        L = sum_i [ w_pg_i * sum_{t in A_i} pg_t  +  lambda * w_obs_i * sum_{t in O'_i} ce_t ].

    They depend only on token counts of the WHOLE batch, so the loss can be accumulated one
    trajectory (or one chunk of rows) at a time and still equal the batch loss exactly.
    """
    b = len(n_action)
    assert b == len(n_obs) == len(n_full_obs) and b > 0
    z = list(n_obs) if cfg.echo_norm == "selected" else list(n_full_obs)
    if cfg.reduction == "sequence_mean":
        w_pg = [1.0 / (b * max(int(a), 1)) for a in n_action]
        w_obs = [1.0 / (b * (float(zi) + cfg.norm_eps)) for zi in z]
    else:
        w_pg = [1.0 / max(int(sum(n_action)), 1)] * b
        w_obs = [1.0 / (float(sum(z)) + cfg.norm_eps)] * b
    return w_pg, w_obs


@dataclass
class RowsLoss:
    """Loss contribution of a set of logit rows. ``total`` is the only tensor with a graph."""
    total: Any
    pg: Any
    echo: Any            # lambda * weighted CE (exactly 0, graph-free, when lambda == 0)
    echo_unscaled: Any   # weighted CE without lambda (graph-free when lambda == 0)
    stats: dict[str, float] = field(default_factory=dict)
    action_logp: Any = None      # detached log-probs of the action rows at the sampling temperature
    action_logp_t1: Any = None   # the same at temperature 1 (what an engine reports as raw log-probs)


def rows_loss(
    logits_rows: Any,          # [m, V] logits at positions t-1 of the m selected targets
    targets: Any,              # [m]    token ids at positions t
    is_action: Any,            # [m]    bool: action target (else observation target)
    advantage: float,
    w_pg: float,
    w_obs: float,
    cfg: LossConfig,
    old_logp: Any | None = None,   # [m] log-probs under the sampling policy (ignored on observation rows)
    row_cls: Any | None = None,    # [m] token class of each target, for the per-class diagnostics
    collect_logp: bool = False,    # also return the detached per-row action log-probs
) -> RowsLoss:
    """GRPO surrogate on action rows + ECHO cross-entropy on observation rows.

    Every row contributes an independent additive term, so calling this on chunks of rows and
    summing gives the same value and gradient as one call.
    """
    import torch

    logits_rows = logits_rows.float()
    is_action = is_action.bool()
    is_obs = ~is_action
    zero = logits_rows.new_zeros(())

    # ---- policy term: action rows only ----
    pg = zero
    stats: dict[str, float] = {}
    act_logp = act_logp_t1 = None
    if bool(is_action.any()):
        la = logits_rows[is_action]
        logp_all = torch.log_softmax(la / cfg.temperature, dim=-1)
        logp = logp_all.gather(-1, targets[is_action].unsqueeze(-1)).squeeze(-1)
        old = logp.detach() if old_logp is None else old_logp[is_action].to(logp.dtype)
        ratio = torch.exp(torch.clamp(logp - old, -20.0, 20.0))
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_low, 1.0 + cfg.clip_high) * advantage
        tok_loss = -torch.min(surr1, surr2)
        pg = w_pg * tok_loss.sum()
        with torch.no_grad():
            stats["n_action"] = float(logp.numel())
            stats["logp_sum"] = float(logp.sum())
            stats["entropy_sum"] = float(-(logp_all.exp() * logp_all).sum())
            stats["clipped"] = float((surr2 < surr1).sum())      # tokens where the clipped branch is the active one
            stats["approx_kl_sum"] = float((old - logp).sum())
            if collect_logp:
                act_logp = logp.detach()
                act_logp_t1 = act_logp if cfg.temperature == 1.0 else torch.log_softmax(la, dim=-1).gather(-1, targets[is_action].unsqueeze(-1)).squeeze(-1).detach()

    # ---- observation term: observation rows only ----
    echo_unscaled = zero
    echo = zero
    if bool(is_obs.any()):
        with torch.set_grad_enabled(torch.is_grad_enabled() and cfg.echo_weight > 0):
            lo = logits_rows[is_obs]
            tgt = targets[is_obs]
            ce = -torch.log_softmax(lo / cfg.t_obs, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            echo_unscaled = w_obs * ce.sum()
        if cfg.echo_weight > 0:
            echo = cfg.echo_weight * echo_unscaled
        with torch.no_grad():
            lsm1 = torch.log_softmax(lo, dim=-1)                       # plain T=1 cross-entropy, for logging
            ce1 = -lsm1.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            hit = lsm1.argmax(-1) == tgt
            stats["n_obs"] = float(ce.numel())
            stats["obs_ce_sum"] = float(ce.sum())
            stats["obs_ce_t1_sum"] = float(ce1.sum())
            if row_cls is not None:
                isv = row_cls[is_obs] == CLS_OBS_QE_VALUE
                stats["n_obs_value"] = float(isv.sum())
                stats["obs_value_ce_t1_sum"] = float(ce1[isv].sum())
                stats["obs_value_top1_sum"] = float(hit[isv].sum())

    total = pg + echo if cfg.echo_weight > 0 else pg
    return RowsLoss(total=total, pg=pg, echo=echo, echo_unscaled=echo_unscaled, stats=stats, action_logp=act_logp, action_logp_t1=act_logp_t1)


def sequence_loss(logits: Any, ids: Any, masks: Masks, advantage: float, w_pg: float, w_obs: float, cfg: LossConfig, old_logp_full: Any | None = None, cls: Any | None = None) -> RowsLoss:
    """Convenience wrapper for a full [T, V] logits tensor of one trajectory.

    ``old_logp_full`` is indexed by token position (same convention as the masks).
    """
    import torch

    rows_a, tg_a = target_rows(masks.action)
    rows_o, tg_o = target_rows(masks.obs)
    rows = torch.cat([rows_a, rows_o])
    tpos = torch.cat([tg_a, tg_o])
    is_action = torch.cat([torch.ones_like(rows_a, dtype=torch.bool), torch.zeros_like(rows_o, dtype=torch.bool)])
    old = None if old_logp_full is None else old_logp_full[tpos]
    row_cls = None if cls is None else torch.as_tensor(cls, dtype=torch.long)[tpos]
    return rows_loss(logits[rows], ids[tpos], is_action, advantage, w_pg, w_obs, cfg, old_logp=old, row_cls=row_cls)


def reference_batch_loss(
    logits: Any,            # [B, T, V] (padded)
    ids: Any,               # [B, T]
    action_mask: Any,       # [B, T] bool, token-position convention
    obs_mask: Any,          # [B, T] bool
    advantages: Any,        # [B]
    cfg: LossConfig,
    n_full_obs: Any | None = None,   # [B]
    old_logp: Any | None = None,     # [B, T], token-position convention
) -> tuple[Any, Any, Any]:
    """Dense, independent re-statement of the batch loss in the style of echo-rl / SkyRL.

    Used in the tests as the specification that the streaming implementation must match.
    Returns (total, pg, echo_scaled).
    """
    import torch

    b = logits.shape[0]
    logits = logits.float()
    tgt = ids[:, 1:].unsqueeze(-1)
    logp = torch.log_softmax(logits[:, :-1] / cfg.temperature, dim=-1).gather(-1, tgt).squeeze(-1)   # [B, T-1]; column t-1 scores token t
    am = action_mask[:, 1:].float()
    om = obs_mask[:, 1:].float()

    adv = advantages.float().unsqueeze(-1) * am
    if cfg.reduction == "sequence_mean":      # SkyRL apply_loss_reduction_to_advantages_minibatch
        adv = adv / (b * am.sum(dim=-1, keepdim=True).clamp(min=1))
    else:
        adv = adv / am.sum().clamp(min=1)
    old = logp.detach() if old_logp is None else old_logp[:, 1:].to(logp.dtype)
    ratio = torch.exp(torch.clamp(logp - old, -20.0, 20.0))
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - cfg.clip_low, 1.0 + cfg.clip_high) * adv
    pg = (-torch.min(surr1, surr2) * am).sum()   # SkyRL ppo_policy_loss + reduce_loss

    world_ce = -torch.log_softmax(logits[:, :-1] / cfg.t_obs, dim=-1).gather(-1, tgt).squeeze(-1)
    z = om.sum(dim=-1) if cfg.echo_norm == "selected" else n_full_obs.float()
    if cfg.reduction == "sequence_mean":      # echo-rl loss.py sequence_mean branch, times 1/B (fsdp_worker)
        world = ((world_ce * om) / (z.unsqueeze(-1) + cfg.norm_eps)).sum() / b
    else:
        world = (world_ce * om).sum() / (z.sum() + cfg.norm_eps)
    echo = cfg.echo_weight * world
    return pg + echo, pg, echo


def check_isolation(logits: Any, ids: Any, masks: Masks, cfg: LossConfig, advantage: float = 1.0) -> dict[str, float]:
    """Measure, on real tensors, how much gradient reaches logit rows that must get none.

    Returns the largest absolute gradient entry on forbidden rows for each term (all must be 0.0)
    plus the gradient mass on the allowed rows (must be > 0 when the term has targets).
    Raises AssertionError on any violation.
    """
    import torch

    t = logits.shape[0]
    cfg_on = LossConfig(**{**cfg.__dict__, "echo_weight": cfg.echo_weight if cfg.echo_weight > 0 else 0.05})
    leaf = logits.detach().float().clone().requires_grad_(True)
    out = sequence_loss(leaf, ids, masks, advantage, 1.0, 1.0, cfg_on)
    g_pg = torch.autograd.grad(out.pg, leaf, retain_graph=True, allow_unused=True)[0]
    g_echo = torch.autograd.grad(out.echo, leaf, allow_unused=True)[0]
    g_pg = torch.zeros_like(leaf) if g_pg is None else g_pg
    g_echo = torch.zeros_like(leaf) if g_echo is None else g_echo

    act_rows = torch.zeros(t, dtype=torch.bool)
    act_rows[target_rows(masks.action)[0]] = True
    obs_rows = torch.zeros(t, dtype=torch.bool)
    obs_rows[target_rows(masks.obs)[0]] = True
    rep = {
        "pg_grad_on_non_action_rows": float(g_pg[~act_rows].abs().max()) if bool((~act_rows).any()) else 0.0,
        "echo_grad_on_non_obs_rows": float(g_echo[~obs_rows].abs().max()) if bool((~obs_rows).any()) else 0.0,
        "pg_grad_on_action_rows": float(g_pg[act_rows].abs().sum()),
        "echo_grad_on_obs_rows": float(g_echo[obs_rows].abs().sum()),
    }
    assert rep["pg_grad_on_non_action_rows"] == 0.0, rep
    assert rep["echo_grad_on_non_obs_rows"] == 0.0, rep
    assert not bool((act_rows & obs_rows).any()), "a logit row is both an action and an observation row"

    cfg_off = LossConfig(**{**cfg.__dict__, "echo_weight": 0.0})
    leaf0 = logits.detach().float().clone().requires_grad_(True)
    out0 = sequence_loss(leaf0, ids, masks, advantage, 1.0, 1.0, cfg_off)
    assert float(out0.echo) == 0.0 and not out0.echo.requires_grad and not out0.echo_unscaled.requires_grad
    if masks.n_action and advantage != 0.0:
        g0 = torch.autograd.grad(out0.total, leaf0)[0]
        assert torch.equal(g0, g_pg), "with echo_weight == 0 the gradient must equal the policy gradient"
        rep["zero_weight_grad_equals_pg"] = 1.0
    return rep
