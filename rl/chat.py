"""Qwen3 ChatML text format, tool-call parsing and tokenizer adapters.

The harness owns the text format. Prompts are rendered here as plain strings, tokenized once, and
then only ever appended to (see masking.TokenStream). ``render_prompt`` reproduces the stock
``Qwen/Qwen3-8B`` chat template for [system, user] + tools + generation prompt; the tests and
``assert_matches_hf_template`` (called by train.py / eval.py at start-up) compare it with
``tokenizer.apply_chat_template`` so a template change cannot go unnoticed.

Tool calls use Qwen3's native Hermes format, the one the stock template teaches in the system
prompt:

    <tool_call>
    {"name": "qe_run", "arguments": {"id": 17}}
    </tool_call>

microsoft/echo-rl uses a custom XML template (<function=bash><parameter=command>) written for
shell commands; the three Crystal-Bench tools take JSON objects, so the native format is kept.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Protocol, Sequence

from .env import ToolCall

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"

# Strings that the Qwen3 tokenizer maps to single control tokens. Environment text is passed
# through ``neutralize`` so that text echoed from the model can never turn into one of them.
CONTROL_STRINGS = (
    ENDOFTEXT, IM_START, IM_END, TOOL_CALL_OPEN, TOOL_CALL_CLOSE, TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE,
    THINK_OPEN, THINK_CLOSE,
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
    "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
)

_TOOLS_HEADER = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
_TOOLS_FOOTER = (
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
)
EMPTY_THINK = "<think>\n\n</think>\n\n"


def generation_prompt(enable_thinking: bool) -> str:
    """What the template appends for add_generation_prompt=True."""
    return IM_START + "assistant\n" + ("" if enable_thinking else EMPTY_THINK)


def render_prompt(system_prompt: str, tools: Sequence[dict[str, Any]], user_prompt: str, enable_thinking: bool = True) -> str:
    """[system, user] + tools + generation prompt, exactly as the stock Qwen3 template renders it."""
    tool_lines = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools)
    return (
        IM_START + "system\n" + system_prompt + "\n\n" + _TOOLS_HEADER + tool_lines + _TOOLS_FOOTER + IM_END + "\n"
        + IM_START + "user\n" + user_prompt + IM_END + "\n"
        + generation_prompt(enable_thinking)
    )


def neutralize(text: str) -> str:
    """Break any control-token string inside environment text (``<|im_end|>`` -> ``< |im_end|>``)."""
    for s in CONTROL_STRINGS:
        if s in text:
            text = text.replace(s, s[0] + " " + s[1:])
    return text


def render_tool_turn(bodies: Sequence[str], enable_thinking: bool, final: bool = False) -> tuple[str, list[tuple[int, int]]]:
    """Text that follows an assistant turn's <|im_end|> when the turn made tool calls.

    All tool responses of one turn share a single user message, as in the stock template:
        \\n<|im_start|>user\\n<tool_response>\\nBODY\\n</tool_response>[\\n<tool_response>...]<|im_end|>\\n
    followed by the next generation prompt unless ``final``.
    Returns (text, [(start, end) character span of each body inside text]).
    """
    text = "\n" + IM_START + "user"
    spans: list[tuple[int, int]] = []
    for body in bodies:
        text += "\n" + TOOL_RESPONSE_OPEN + "\n"
        start = len(text)
        text += body
        spans.append((start, len(text)))
        text += "\n" + TOOL_RESPONSE_CLOSE
    text += IM_END + "\n"
    if not final:
        text += generation_prompt(enable_thinking)
    return text, spans


def render_user_turn(body: str, enable_thinking: bool) -> tuple[str, tuple[int, int]]:
    """A plain user message (continuation nudge) after an assistant turn, plus the generation prompt."""
    head = "\n" + IM_START + "user\n"
    text = head + body + IM_END + "\n" + generation_prompt(enable_thinking)
    return text, (len(head), len(head) + len(body))


# --- parsing model output ----------------------------------------------------------------------

def split_thinking(text: str) -> tuple[str, str, bool]:
    """(reasoning, content, thinking_closed).

    Content is what follows the last </think>. A <think> that is never closed means the whole
    turn is reasoning (the turn was cut off inside it), so there is no content and no tool call.
    """
    if THINK_CLOSE in text:
        head, _, tail = text.rpartition(THINK_CLOSE)
        reasoning = head.split(THINK_OPEN, 1)[-1] if THINK_OPEN in head else head
        return reasoning.strip("\n"), tail.lstrip("\n"), True
    if THINK_OPEN in text:
        return text.split(THINK_OPEN, 1)[-1].strip("\n"), "", False
    return "", text, True


_TOOL_CALL_RE = re.compile(re.escape(TOOL_CALL_OPEN) + r"(.*?)" + re.escape(TOOL_CALL_CLOSE), re.S)
_FORMAT_HINT = 'Expected <tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'


def parse_tool_calls(content: str, max_calls: int = 16) -> list[ToolCall]:
    """Hermes-style tool calls in ``content`` (the text after </think>), in order.

    A block that is not a JSON object with a string "name" becomes a ToolCall with ``error`` set;
    the environment answers it with an error tool response. An opening tag without a closing tag
    is reported the same way.
    """
    calls: list[ToolCall] = []
    last_end = 0
    for m in _TOOL_CALL_RE.finditer(content):
        last_end = m.end()
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            calls.append(ToolCall(error=f"could not parse tool call JSON ({exc}). {_FORMAT_HINT}"))
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            calls.append(ToolCall(error=f"tool call must be a JSON object with a string \"name\". {_FORMAT_HINT}"))
            continue
        calls.append(ToolCall(name=obj["name"], arguments=obj.get("arguments", {})))
    if TOOL_CALL_OPEN in content[last_end:]:
        calls.append(ToolCall(error=f"unterminated <tool_call> block. {_FORMAT_HINT}"))
    if len(calls) > max_calls:
        dropped = len(calls) - max_calls
        calls = calls[:max_calls] + [ToolCall(error=f"too many tool calls in one turn ({dropped} ignored; at most {max_calls})")]
    return calls


def render_assistant_tool_call(name: str, arguments: dict[str, Any], reasoning: str = "") -> str:
    """Canonical assistant turn text (without the trailing <|im_end|>) for scripted turns."""
    return (
        THINK_OPEN + "\n" + reasoning.strip("\n") + "\n" + THINK_CLOSE + "\n\n"
        + TOOL_CALL_OPEN + "\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n" + TOOL_CALL_CLOSE
    )


# --- tokenizers --------------------------------------------------------------------------------

class TokenizerLike(Protocol):
    im_start_id: int
    im_end_id: int
    eot_id: int
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...
    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


class HFTokenizer:
    """Thin adapter over a Hugging Face fast tokenizer (no special tokens are ever added implicitly)."""

    def __init__(self, tok: Any) -> None:
        if not getattr(tok, "is_fast", False):
            raise ValueError("a fast tokenizer is required (character offsets)")
        self.tok = tok
        self.im_start_id = int(tok.convert_tokens_to_ids(IM_START))
        self.im_end_id = int(tok.convert_tokens_to_ids(IM_END))
        self.eot_id = int(tok.convert_tokens_to_ids(ENDOFTEXT))
        self.vocab_size = len(tok)
        for name, s in (("im_start", IM_START), ("im_end", IM_END), ("endoftext", ENDOFTEXT)):
            if self.encode(s) != [getattr(self, {"im_start": "im_start_id", "im_end": "im_end_id", "endoftext": "eot_id"}[name])]:
                raise ValueError(f"{s} is not a single token in this tokenizer")

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kw: Any) -> "HFTokenizer":
        from transformers import AutoTokenizer
        return cls(AutoTokenizer.from_pretrained(name_or_path, **kw))

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [(int(s), int(e)) for s, e in enc["offset_mapping"]]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def assert_matches_hf_template(tok: Any, system_prompt: str, tools: Sequence[dict[str, Any]], user_prompt: str) -> None:
    """Fail loudly if ``render_prompt`` and the tokenizer's own chat template disagree."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    for thinking in (True, False):
        want = tok.apply_chat_template(messages, tools=list(tools), add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
        got = render_prompt(system_prompt, tools, user_prompt, enable_thinking=thinking)
        if want != got:
            n = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
            raise AssertionError(
                f"render_prompt differs from the tokenizer chat template (enable_thinking={thinking}) at char {n}: "
                f"template {want[max(0, n - 40):n + 40]!r} vs ours {got[max(0, n - 40):n + 40]!r}"
            )


class MockTokenizer:
    """Deterministic greedy longest-match tokenizer for CPU tests (lossless, with offsets).

    Its merges imitate what matters about Qwen3's tokenizer for alignment: control strings are
    single tokens, digits are single tokens, and punctuation merges across the places where the
    span rules could go wrong (``",\\n"``, ``" -"``, ``"}\\n"``, ``'":'``).
    ``extra_merges`` lets a test add hostile merges that straddle a value boundary.
    """

    _MERGES = (
        '":', ' "', ",\n", " -", "}\n", "{\n", "]\n", '",\n', "\n\n",
        "pressure", "_G", "Pa", "band", "_gap", "_width", "_e", "magnetic", "_moment", "result", "no", " match",
        "runs", "_used", "_left", "input", "prototype", "lattice", "formula", "atoms", "valence",
        "qe", "_run", "query", "_pool", "calc", "name", "arguments", "id", "system", "user", "assistant",
        "Budget", "output", "_tokens", "Error", "the", " the", "ing", "tion",
    )

    def __init__(self, extra_merges: Sequence[str] = (), vocab_size: int = 768) -> None:
        self.vocab_size = vocab_size
        self._lock = threading.Lock()
        self._tok2id: dict[str, int] = {}
        self._id2tok: dict[int, str] = {}
        for s in (*CONTROL_STRINGS, *self._MERGES, *extra_merges):
            self._add(s)
        for c in "\n" + "".join(chr(i) for i in range(32, 127)):
            self._add(c)
        self._max_len = max(len(s) for s in self._tok2id)
        self.im_start_id = self._tok2id[IM_START]
        self.im_end_id = self._tok2id[IM_END]
        self.eot_id = self._tok2id[ENDOFTEXT]

    def _add(self, s: str) -> int:
        with self._lock:
            if s not in self._tok2id:
                i = len(self._tok2id)
                if i >= self.vocab_size:
                    raise ValueError("MockTokenizer vocabulary is full")
                self._id2tok[i] = s
                self._tok2id[s] = i
            return self._tok2id[s]

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        i, n = 0, len(text)
        while i < n:
            for ln in range(min(self._max_len, n - i), 0, -1):
                tid = self._tok2id.get(text[i:i + ln])
                if tid is not None:
                    break
            else:
                ln, tid = 1, self._add(text[i])   # unseen character (e.g. "μ"): give it its own id
            ids.append(tid)
            offs.append((i, i + ln))
            i += ln
        return ids, offs

    def encode(self, text: str) -> list[int]:
        return self.encode_with_offsets(text)[0]

    def decode(self, ids: Sequence[int]) -> str:
        # ids nobody ever encoded can still be sampled by a model; they decode to a placeholder
        return "".join(self._id2tok.get(int(i), "\ufffd") for i in ids)
