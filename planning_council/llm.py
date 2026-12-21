"""Calling Claude.

Every agent call is a `CallSpec`; a backend runs a list of them (in parallel)
and returns schema-validated outputs plus usage and cost.

* Calls without tools use structured outputs (`output_config.format`), so the
  reply is guaranteed to match the schema.
* Calls with server tools (web search, code execution) instead get a strict
  `submit` tool and are asked to finish by calling it; if a reply ends without
  calling it, the model is nudged once or twice.
* `pause_turn` (long server-tool turns) is resumed automatically.
* `SyncBackend` streams each call (safe for large max_tokens) and opts into
  server-side refusal fallback. `BatchBackend` sends each step through the
  Message Batches API at half price, and retries refusals synchronously.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import anthropic
from pydantic import BaseModel

from .config import AgentConfig
from .schema import ReplyInvalid, repair_request, strict_schema, validate_reply

FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}
WEB_SEARCH_TOOL = "web_search_20260318"
CODE_EXECUTION_TOOL = "code_execution_20260521"
MAX_RESUMES = 5
MAX_NUDGES = 2
MAX_REPAIRS = 2

# USD per million tokens: (input, output, cache read). Cache writes are priced
# from input (1.25x for the 5-minute TTL, 2x for 1 hour). Estimates only.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
WEB_SEARCH_USD = 0.01  # per search


class AgentError(RuntimeError):
    """An agent call failed in a way retrying won't fix."""


class AgentRefusal(AgentError):
    """The model declined the request (stop_reason == 'refusal')."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    web_searches: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        for f in ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens", "web_searches", "cost_usd"):
            setattr(self, f, getattr(self, f) + getattr(other, f))


@dataclass
class CallSpec:
    key: str
    agent: AgentConfig
    system: list[dict[str, Any]]
    content: list[dict[str, Any]]
    output: type[BaseModel]
    tools: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)  # role, round, critic... (used by test fakes and logs)


@dataclass
class CallResult:
    output: BaseModel
    usage: Usage
    tool_calls: Counter
    model: str
    filled: list[str] = field(default_factory=list)  # fields the model omitted, filled with empty values


class LLM(Protocol):
    def run(self, specs: list[CallSpec]) -> dict[str, CallResult]: ...


def usage_of(resp: Any, cache_ttl: str, batch: bool) -> Usage:
    u = resp.usage
    inp = u.input_tokens or 0
    out = u.output_tokens or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    stu = getattr(u, "server_tool_use", None)
    ws = (getattr(stu, "web_search_requests", 0) or 0) if stu else 0
    p_in, p_out, p_cr = PRICES.get(resp.model, PRICES["claude-opus-5-5"])
    write_mult = 2.0 if cache_ttl == "1h" else 1.25
    tokens = (inp * p_in + out * p_out + cw * p_in * write_mult + cr * p_cr) / 1e6
    if batch:
        tokens *= 0.5
    return Usage(inp, out, cw, cr, ws, tokens + ws * WEB_SEARCH_USD)


def _plain(block: Any) -> Any:
    return block.to_dict() if hasattr(block, "to_dict") else block


class Exchange:
    """One agent call in progress, possibly spanning several API requests."""

    def __init__(self, spec: CallSpec, *, web_max_uses: int, cache_ttl: str):
        self.spec = spec
        self.web_max_uses = web_max_uses
        self.cache_ttl = cache_ttl
        self.submit_mode = bool(spec.tools)
        content = list(spec.content)
        if self.submit_mode:
            content.append({"type": "text", "text": "When you are done, call the `submit` tool with your final result."})
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
        self.container: str | None = None
        self.usage = Usage()
        self.tool_calls: Counter = Counter()
        self.resumes = 0
        self.nudges = 0
        self.repairs = 0
        self.filled: list[str] = []
        self.model = spec.agent.model
        self.result: BaseModel | None = None
        self.error: AgentError | None = None
        self.schema = strict_schema(spec.output)

    @property
    def finished(self) -> bool:
        return self.result is not None or self.error is not None

    def params(self) -> dict[str, Any]:
        a = self.spec.agent
        p: dict[str, Any] = {
            "model": a.model,
            "max_tokens": a.max_tokens,
            "system": self.spec.system,
            "messages": self.messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": a.effort},
        }
        tools: list[dict[str, Any]] = []
        if "web_search" in self.spec.tools:
            tools.append({"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": self.web_max_uses})
        if "code_execution" in self.spec.tools:
            tools.append({"type": CODE_EXECUTION_TOOL, "name": "code_execution"})
        if self.submit_mode:
            tools.append({
                "name": "submit",
                "description": "Submit your final structured result. Call it exactly once, as your last action.",
                "strict": True,
                "input_schema": self.schema,
            })
            p["tools"] = tools
        else:
            p["output_config"]["format"] = {"type": "json_schema", "schema": self.schema}
        if self.container:
            p["container"] = self.container
        return p

    def absorb(self, resp: Any, *, batch: bool = False) -> None:
        self.usage.add(usage_of(resp, self.cache_ttl, batch))
        self.model = resp.model
        for b in resp.content:
            if b.type == "server_tool_use":
                self.tool_calls[b.name] += 1
        container = getattr(resp, "container", None)
        if container is not None and getattr(container, "id", None):
            self.container = container.id

        stop = resp.stop_reason
        if stop == "refusal":
            details = getattr(resp, "stop_details", None)
            cat = getattr(details, "category", None) if details else None
            self.error = AgentRefusal(f"{self.spec.key}: the model declined (category: {cat})")
            return
        if stop == "pause_turn":
            self.resumes += 1
            if self.resumes > MAX_RESUMES:
                self.error = AgentError(f"{self.spec.key}: still paused after {MAX_RESUMES} resumes")
                return
            self.messages = self.messages + [{"role": "assistant", "content": [_plain(b) for b in resp.content]}]
            return
        if stop == "max_tokens":
            self.error = AgentError(f"{self.spec.key}: hit max_tokens ({self.spec.agent.max_tokens}); raise it in council.toml")
            return

        assistant = {"role": "assistant", "content": [_plain(b) for b in resp.content]}
        if self.submit_mode:
            call = next((b for b in resp.content if b.type == "tool_use" and b.name == "submit"), None)
            if call is not None:
                self._accept(call.input, assistant, tool_use_id=call.id)
                return
            if self.nudges >= MAX_NUDGES:
                self.error = AgentError(f"{self.spec.key}: never called the submit tool")
                return
            self.nudges += 1
            self.messages = self.messages + [
                {"role": "assistant", "content": [_plain(b) for b in resp.content]},
                {"role": "user", "content": "Now call the `submit` tool with your final result."},
            ]
            return

        texts = [b.text for b in resp.content if b.type == "text"]
        data: Any = None
        for candidate in ([texts[-1]] if texts else []) + ["".join(texts)]:
            try:
                data = json.loads(candidate)
                break
            except json.JSONDecodeError:
                continue
        self._accept(data, assistant)

    def _accept(self, data: Any, assistant: dict[str, Any], tool_use_id: str | None = None) -> None:
        try:
            self.result, self.filled = validate_reply(self.spec.output, self.schema, data)
            return
        except ReplyInvalid as exc:
            problem = str(exc)
        if self.repairs >= MAX_REPAIRS:
            self.error = AgentError(f"{self.spec.key}: invalid output {MAX_REPAIRS + 1} times: {problem[:300]}")
            return
        self.repairs += 1
        ask = repair_request(problem[:600], self.schema)
        if tool_use_id:  # a tool_use must be answered by a tool_result
            content: Any = [{"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True,
                             "content": ask + " Call the `submit` tool again."}]
        else:
            content = ask
        self.messages = self.messages + [assistant, {"role": "user", "content": content}]

    def to_result(self) -> CallResult:
        assert self.result is not None
        return CallResult(self.result, self.usage, self.tool_calls, self.model, self.filled)


def _wrap_api_error(key: str, exc: Exception) -> AgentError:
    if isinstance(exc, anthropic.AuthenticationError):
        return AgentError("Authentication failed. Run `ant auth login` or set ANTHROPIC_API_KEY.")
    if isinstance(exc, anthropic.BadRequestError):
        return AgentError(f"{key}: bad request: {exc.message}")
    if isinstance(exc, anthropic.RateLimitError):
        return AgentError(f"{key}: still rate limited after retries")
    if isinstance(exc, anthropic.APIStatusError):
        return AgentError(f"{key}: API error {exc.status_code}: {exc.message}")
    if isinstance(exc, anthropic.APIConnectionError):
        return AgentError(f"{key}: network error: {exc}")
    return AgentError(f"{key}: {exc}")


class SyncBackend:
    def __init__(self, *, fallbacks: bool = True, web_max_uses: int = 5, cache_ttl: str = "1h",
                 client: anthropic.Anthropic | None = None, max_workers: int = 6):
        self.client = client or anthropic.Anthropic(max_retries=4)
        self.fallbacks = fallbacks
        self.web_max_uses = web_max_uses
        self.cache_ttl = cache_ttl
        self.max_workers = max_workers

    def _send(self, ex: Exchange) -> Any:
        p = ex.params()
        if self.fallbacks and p["model"] in FALLBACK_MODELS:
            with self.client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **p) as s:
                return s.get_final_message()
        with self.client.messages.stream(**p) as s:
            return s.get_final_message()

    def drive(self, ex: Exchange) -> Exchange:
        while not ex.finished:
            try:
                ex.absorb(self._send(ex))
            except anthropic.APIError as exc:
                ex.error = _wrap_api_error(ex.spec.key, exc)
        return ex

    def new_exchange(self, spec: CallSpec) -> Exchange:
        return Exchange(spec, web_max_uses=self.web_max_uses, cache_ttl=self.cache_ttl)

    def run(self, specs: list[CallSpec]) -> dict[str, CallResult]:
        exchanges = [self.new_exchange(s) for s in specs]
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(exchanges)))) as pool:
            list(pool.map(self.drive, exchanges))
        return _collect(exchanges)


def _collect(exchanges: list[Exchange]) -> dict[str, CallResult]:
    errors = [ex.error for ex in exchanges if ex.error is not None]
    if errors:
        raise errors[0]
    return {ex.spec.key: ex.to_result() for ex in exchanges}


class BatchBackend:
    """Economy mode: each step is one Message Batch (50% price, slower)."""

    def __init__(self, sync: SyncBackend, *, poll_seconds: int = 30,
                 progress: Callable[[str], None] | None = None):
        self.sync = sync
        self.client = sync.client
        self.poll_seconds = poll_seconds
        self.progress = progress or (lambda msg: None)

    def run(self, specs: list[CallSpec]) -> dict[str, CallResult]:
        exchanges = {self._custom_id(s.key, i): self.sync.new_exchange(s) for i, s in enumerate(specs)}
        retries: Counter = Counter()
        while pending := [cid for cid, ex in exchanges.items() if not ex.finished]:
            try:
                batch = self.client.messages.batches.create(
                    requests=[{"custom_id": cid, "params": exchanges[cid].params()} for cid in pending]
                )
                self.progress(f"batch {batch.id}: {len(pending)} request(s) submitted")
                while batch.processing_status != "ended":
                    time.sleep(self.poll_seconds)
                    batch = self.client.messages.batches.retrieve(batch.id)
                for r in self.client.messages.batches.results(batch.id):
                    ex = exchanges[r.custom_id]
                    kind = r.result.type
                    if kind == "succeeded":
                        ex.absorb(r.result.message, batch=True)
                    elif kind == "errored" and r.result.error.error.type == "invalid_request_error":
                        ex.error = AgentError(f"{ex.spec.key}: invalid request: {r.result.error.error.message}")
                    else:  # server error, canceled, expired: retry a few times
                        retries[r.custom_id] += 1
                        if retries[r.custom_id] > 2:
                            ex.error = AgentError(f"{ex.spec.key}: batch request {kind} three times")
            except anthropic.APIError as exc:
                raise _wrap_api_error("batch", exc) from exc
        # Batches can't use server-side fallbacks: retry refusals synchronously, where they can.
        for cid, ex in exchanges.items():
            if isinstance(ex.error, AgentRefusal) and self.sync.fallbacks:
                self.progress(f"{ex.spec.key}: refused in batch; retrying with fallback")
                fresh = self.sync.drive(self.sync.new_exchange(ex.spec))
                fresh.usage.add(ex.usage)
                exchanges[cid] = fresh
        return _collect(list(exchanges.values()))

    @staticmethod
    def _custom_id(key: str, i: int) -> str:
        return (f"{i:03d}-" + re.sub(r"[^a-zA-Z0-9_-]", "-", key))[:64]
