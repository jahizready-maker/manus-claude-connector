"""End-to-end tests: a fake Manus API + the real connector over HTTP + a real MCP client.

Run from the manus-connector folder:  python -m pytest -q tests
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time

import httpx
import pytest
import uvicorn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import mock_manus  # noqa: E402

SECRET = "s" * 8 + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"  # 36 chars, test only


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app, port):
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    srv = uvicorn.Server(cfg)
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(100):
        if srv.started:
            return srv
        time.sleep(0.05)
    raise RuntimeError("server did not start")


@pytest.fixture(scope="module")
def servers():
    mport, cport = _free_port(), _free_port()
    mbase = f"http://127.0.0.1:{mport}"
    mock_manus.reset(mbase)
    m = _serve(mock_manus.app, mport)
    os.environ["MANUS_API_KEY"] = mock_manus.API_KEY
    os.environ["MANUS_API_BASE"] = mbase
    os.environ.pop("MANUS_ALLOWED_PROFILES", None)
    import server  # noqa: E402  (reads env lazily)
    c = _serve(server.build_app(SECRET), cport)
    yield {"connector": f"http://127.0.0.1:{cport}", "server": server}
    c.should_exit = True
    m.should_exit = True


async def _call(base: str, tool: str, args: dict | None = None):
    from mcp.client.client import Client
    async with Client(f"{base}/{SECRET}/mcp") as client:
        return await client.call_tool(tool, args or {})


def _data(result):
    assert not result.is_error, result.content
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


# ---------------------------------------------------------------- access control
def test_health_and_gate(servers):
    base = servers["connector"]
    assert httpx.get(f"{base}/health").text == "ok"
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
    hdr = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
    assert httpx.post(f"{base}/mcp", json=init, headers=hdr).status_code == 404           # no secret
    assert httpx.post(f"{base}/wrong{SECRET[5:]}/mcp", json=init, headers=hdr).status_code == 404
    assert httpx.post(f"{base}/mcp", json=init, headers={**hdr, "authorization": "Bearer nope"}).status_code == 404
    ok_bearer = httpx.post(f"{base}/mcp", json=init, headers={**hdr, "authorization": f"Bearer {SECRET}"})
    assert ok_bearer.status_code == 200, ok_bearer.text
    ok_path = httpx.post(f"{base}/{SECRET}/mcp", json=init, headers=hdr)
    assert ok_path.status_code == 200, ok_path.text


def test_short_secret_refused(servers):
    with pytest.raises(SystemExit):
        servers["server"].build_app("short")


# ---------------------------------------------------------------- tools
@pytest.mark.anyio
async def test_list_tools(servers):
    from mcp.client.client import Client
    async with Client(f"{servers['connector']}/{SECRET}/mcp") as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"manus_create_task", "manus_send_message", "manus_get_task", "manus_read_messages",
                     "manus_read_attachment", "manus_list_tasks", "manus_stop_task", "manus_credits"}


@pytest.mark.anyio
async def test_create_get_send_flow(servers):
    base = servers["connector"]
    created = _data(await _call(base, "manus_create_task", {
        "prompt": "Review this patch", "title": "Patch review", "agent_profile": "lite",
        "files": [{"filename": "brain.patch", "content": "diff --git a/a b/a\n+x\n"}],
    }))
    tid = created["task_id"]
    assert created["task_url"].endswith(tid)

    kind, body = mock_manus.STATE["calls"][-1]
    assert kind == "task.create"
    assert body["share_visibility"] == "private"
    assert body["agent_profile"] == "lite"
    parts = body["message"]["content"]
    assert parts[0] == {"type": "text", "text": "Review this patch"}
    fid = parts[1]["file_id"]
    assert mock_manus.STATE["uploads"][fid] == b"diff --git a/a b/a\n+x\n"   # bytes reached storage

    got = _data(await _call(base, "manus_get_task", {"task_id": tid}))
    assert got["task"]["status"] == "stopped" and got["task"]["credit_usage"] == 42
    types = [m["type"] for m in got["messages_oldest_first"]]
    assert types == ["user_message", "status_update", "assistant_message", "status_update"]  # no tool_used
    reply = got["messages_oldest_first"][2]
    assert reply["content"] == "Done. Patch attached."
    assert {a["filename"] for a in reply["attachments"]} == {"fix.patch", "chart.png"}

    sent = _data(await _call(base, "manus_send_message", {"task_id": tid, "text": "Use branch main"}))
    assert sent["task_id"] == tid
    got = _data(await _call(base, "manus_get_task", {"task_id": tid, "max_messages": 2}))
    assert got["task"]["status"] == "waiting"
    last = got["messages_oldest_first"][-1]
    assert last["waiting_for"] == "messageAskUser" and last["waiting_description"] == "Which branch?"
    assert got["older_messages_cursor"] == "older"


@pytest.mark.anyio
async def test_read_attachment(servers):
    base = servers["connector"]
    tid = _data(await _call(base, "manus_create_task", {"prompt": "make a patch"}))["task_id"]
    text = _data(await _call(base, "manus_read_attachment", {"task_id": tid, "filename": "fix.patch"}))
    assert text["content"].startswith("diff --git") and text["truncated"] is False
    img = _data(await _call(base, "manus_read_attachment", {"task_id": tid, "filename": "chart.png"}))
    assert "content" not in img and img["url"].endswith("chart.png")
    missing = await _call(base, "manus_read_attachment", {"task_id": tid, "filename": "nope.txt"})
    assert missing.is_error and "No attachment" in missing.content[0].text


@pytest.mark.anyio
async def test_read_messages_verbose(servers):
    base = servers["connector"]
    tid = _data(await _call(base, "manus_create_task", {"prompt": "x"}))["task_id"]
    r = _data(await _call(base, "manus_read_messages", {"task_id": tid, "include_steps": True}))
    assert "tool_used" in [m["type"] for m in r["messages"]]


@pytest.mark.anyio
async def test_list_stop_credits(servers):
    base = servers["connector"]
    tasks = _data(await _call(base, "manus_list_tasks", {"limit": 2}))
    assert len(tasks["tasks"]) == 2 and tasks["next_cursor"] == "c2"
    tid = tasks["tasks"][0]["id"]
    assert _data(await _call(base, "manus_stop_task", {"task_id": tid}))["status"] == "stopped"
    assert mock_manus.STATE["calls"][-1] == ("task.stop", {"task_id": tid})
    assert _data(await _call(base, "manus_credits"))["total_credits"] == 1234


@pytest.mark.anyio
async def test_errors_are_readable(servers):
    base = servers["connector"]
    r = await _call(base, "manus_get_task", {"task_id": "doesnotexist"})
    assert r.is_error and "not_found" in r.content[0].text

    os.environ["MANUS_ALLOWED_PROFILES"] = "lite,standard"
    try:
        r = await _call(base, "manus_create_task", {"prompt": "x", "agent_profile": "max-ultra"})
        assert r.is_error and "not allowed" in r.content[0].text
    finally:
        os.environ.pop("MANUS_ALLOWED_PROFILES")

    r = await _call(base, "manus_create_task", {"prompt": "x", "file_urls": ["http://insecure"]})
    assert r.is_error and "https" in r.content[0].text


@pytest.mark.anyio
async def test_bad_key(servers):
    srv = servers["server"]
    old = srv._client
    srv._client = None
    os.environ["MANUS_API_KEY"] = "bad-key-zq81x"
    try:
        r = await _call(servers["connector"], "manus_credits")
        assert r.is_error and "unauthenticated" in r.content[0].text
        assert "zq81x" not in r.content[0].text  # key never echoed
    finally:
        await srv._client.aclose()
        srv._client = old
        os.environ["MANUS_API_KEY"] = mock_manus.API_KEY


@pytest.fixture
def anyio_backend():
    return "asyncio"
