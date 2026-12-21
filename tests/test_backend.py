"""SyncBackend against a local mock of the Messages API (streaming SSE). No network, no cost.

Checks the real request bodies the SDK sends and the continuation logic:
structured output, refusal fallback opt-in, pause_turn resume with container,
and the nudge when a tool-using call forgets to call `submit`.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import pytest

from planning_council.config import AgentConfig
from planning_council.llm import AgentRefusal, CallSpec, SyncBackend
from planning_council.models import Comparison


def sse(message_extra: dict, blocks: list[dict], stop_reason: str) -> bytes:
    msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
           "stop_reason": None, "stop_sequence": None,
           "usage": {"input_tokens": 1000, "output_tokens": 1, "cache_read_input_tokens": 500, "cache_creation_input_tokens": 0},
           **message_extra}
    events = [("message_start", {"type": "message_start", "message": msg})]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}}))
        else:
            start = {k: v for k, v in b.items() if k != "input"} | {"input": {}}
            events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": start}))
            events.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                   "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    events.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                     "usage": {"output_tokens": 200}}))
    events.append(("message_stop", {"type": "message_stop"}))
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


class Mock:
    def __init__(self, responses: list[bytes]):
        self.responses = list(responses)
        self.requests: list[tuple[str, dict, dict]] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                mock.requests.append((self.path, dict(self.headers), body))
                payload = mock.responses.pop(0)
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()


@pytest.fixture
def mock_api():
    mocks = []

    def make(responses):
        m = Mock(responses)
        mocks.append(m)
        client = anthropic.Anthropic(api_key="test-key", base_url=m.url, max_retries=0)
        return m, client

    yield make
    for m in mocks:
        m.close()


def spec(tools=()):
    return CallSpec("judge", AgentConfig(effort="low", max_tokens=8000),
                    [{"type": "text", "text": "shared", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                    [{"type": "text", "text": "compare"}], Comparison, tools=tools)


def test_structured_output_request_and_parse(mock_api):
    m, client = mock_api([sse({}, [{"type": "text", "text": '{"reasoning": "A is cheaper", "winner": "first"}'}], "end_turn")])
    res = SyncBackend(client=client, fallbacks=True).run([spec()])["judge"]
    assert res.output.winner == "first"
    path, headers, body = m.requests[0]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["effort"] == "low"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in headers.get("anthropic-beta", headers.get("Anthropic-Beta", ""))
    assert body["system"][0]["cache_control"]["ttl"] == "1h"
    assert "tools" not in body
    # 1000 input @ $4/M + 500 cache read @ $0.20/M + 200 output @ $20/M
    assert res.usage.cost_usd == pytest.approx(0.004 + 0.0001 + 0.004)


def test_submit_mode_resumes_pause_and_nudges(mock_api):
    container = {"container": {"id": "cntr_123", "expires_at": "2026-12-20T12:00:00Z"}}
    m, client = mock_api([
        sse(container, [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "bash_code_execution",
                         "input": {"command": "python -c 'print(1)'"}}], "pause_turn"),
        sse({}, [{"type": "text", "text": "I checked it."}], "end_turn"),
        sse({}, [{"type": "tool_use", "id": "toolu_1", "name": "submit",
                  "input": {"reasoning": "verified", "winner": "second"}}], "tool_use"),
    ])
    res = SyncBackend(client=client, fallbacks=False).run([spec(tools=("code_execution",))])["judge"]
    assert res.output.winner == "second"
    assert res.tool_calls["bash_code_execution"] == 1
    bodies = [b for _, _, b in m.requests]
    names = [t.get("name") for t in bodies[0]["tools"]]
    assert names == ["code_execution", "submit"] and bodies[0]["tools"][1]["strict"] is True
    assert "format" not in bodies[0]["output_config"]
    assert "fallbacks" not in bodies[0]
    # resume: same request plus the paused assistant turn, and the container id
    assert bodies[1]["messages"][-1]["role"] == "assistant" and bodies[1]["container"] == "cntr_123"
    # nudge: a user message asking for the submit call
    assert bodies[2]["messages"][-1] == {"role": "user", "content": "Now call the `submit` tool with your final result."}


def test_refusal_raises(mock_api):
    m, client = mock_api([sse({}, [], "refusal")])
    with pytest.raises(AgentRefusal):
        SyncBackend(client=client, fallbacks=False).run([spec()])


def test_batch_backend_round_trip():
    """BatchBackend: create -> poll -> results, with the 50% discount applied."""
    from planning_council.llm import BatchBackend

    requests_seen: list[dict] = []
    message = {"id": "msg_b", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
               "content": [{"type": "text", "text": '{"reasoning": "r", "winner": "tie"}'}],
               "stop_reason": "end_turn", "stop_sequence": None,
               "usage": {"input_tokens": 1000, "output_tokens": 200}}

    class Handler(BaseHTTPRequestHandler):
        def _json(self, obj, ctype="application/json"):
            data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def batch(self):
            base = f"http://127.0.0.1:{self.server.server_address[1]}"
            return {"id": "msgbatch_1", "type": "message_batch", "processing_status": "ended",
                    "request_counts": {"processing": 0, "succeeded": 1, "errored": 0, "canceled": 0, "expired": 0},
                    "created_at": "2026-12-20T00:00:00Z", "expires_at": "2026-12-21T00:00:00Z",
                    "ended_at": "2026-12-20T00:01:00Z", "archived_at": None, "cancel_initiated_at": None,
                    "results_url": f"{base}/results/msgbatch_1"}

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests_seen.extend(body["requests"])
            self._json(self.batch())

        def do_GET(self):
            if self.path.startswith("/results/"):
                line = {"custom_id": requests_seen[0]["custom_id"], "result": {"type": "succeeded", "message": message}}
                self._json((json.dumps(line) + "\n").encode(), "application/binary")
            else:
                self._json(self.batch())

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = anthropic.Anthropic(api_key="test-key", base_url=f"http://127.0.0.1:{server.server_address[1]}", max_retries=0)
        backend = BatchBackend(SyncBackend(client=client), poll_seconds=0)
        res = backend.run([spec()])["judge"]
    finally:
        server.shutdown()
    assert res.output.winner == "tie"
    params = requests_seen[0]["params"]
    assert "fallbacks" not in params and "stream" not in params
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert res.usage.cost_usd == pytest.approx((0.004 + 0.004) * 0.5)


def test_anthropic_submit_repair_uses_tool_result(mock_api):
    m, client = mock_api([
        sse({}, [{"type": "tool_use", "id": "toolu_1", "name": "submit", "input": {"reasoning": "r"}}], "tool_use"),
        sse({}, [{"type": "tool_use", "id": "toolu_2", "name": "submit", "input": {"reasoning": "r", "winner": "first"}}], "tool_use"),
    ])
    res = SyncBackend(client=client, fallbacks=False).run([spec(tools=("code_execution",))])["judge"]
    assert res.output.winner == "first"
    reply = [b for _, _, b in m.requests][1]["messages"][-1]["content"][0]
    assert reply["type"] == "tool_result" and reply["tool_use_id"] == "toolu_1" and reply["is_error"]
    assert "winner" in reply["content"]
