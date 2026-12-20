"""A fake Manus API v2 for tests. Shapes follow open.manus.ai/docs/v2 (Dec 2026)."""

from __future__ import annotations

import itertools
import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

API_KEY = "test-key"
STATE: dict = {"tasks": {}, "files": {}, "uploads": {}, "calls": [], "base": ""}
_ids = itertools.count(1)


def reset(base: str) -> None:
    STATE.update(tasks={}, files={}, uploads={}, calls=[], base=base)


def _err(status: int, code: str, msg: str) -> JSONResponse:
    return JSONResponse({"ok": False, "request_id": "req_x", "error": {"code": code, "message": msg}}, status)


def _auth(request: Request) -> JSONResponse | None:
    if request.headers.get("x-manus-api-key") != API_KEY:
        return _err(401, "unauthenticated", "invalid api key")
    return None


def _event(kind: str, payload: dict) -> dict:
    return {"id": f"ev{next(_ids)}", "type": kind, "timestamp": int(time.time() * 1000), kind: payload}


async def task_create(request: Request):
    if (e := _auth(request)):
        return e
    body = await request.json()
    STATE["calls"].append(("task.create", body))
    content = body["message"]["content"]
    text = content if isinstance(content, str) else " ".join(p.get("text", "") for p in content if p["type"] == "text")
    if not text.strip():
        return _err(400, "invalid_argument", "message.content must contain a non-empty text or file part.")
    tid = f"T{next(_ids):021d}"
    atts = [{"type": "file", "filename": "fix.patch", "content_type": "text/x-patch",
             "url": f"{STATE['base']}/dl/{tid}/fix.patch"},
            {"type": "image", "filename": "chart.png", "content_type": "image/png",
             "url": f"{STATE['base']}/dl/{tid}/chart.png"}]
    STATE["tasks"][tid] = {
        "task": {"id": tid, "status": "stopped", "title": body.get("title") or "generated", "task_type": "standard",
                 "task_url": f"https://manus.im/app/{tid}", "credit_usage": 42, "created_at": 1, "updated_at": 2,
                 "share_visibility": body.get("share_visibility", "private")},
        "events": [
            _event("user_message", {"content": text, "message_type": "text", "attachments": []}),
            _event("status_update", {"agent_status": "running", "brief": "working"}),
            _event("tool_used", {"tool": "browser", "status": "success", "brief": "opened page"}),
            _event("assistant_message", {"content": "Done. Patch attached.", "attachments": atts}),
            _event("status_update", {"agent_status": "stopped", "brief": "finished"}),
        ],
    }
    return JSONResponse({"ok": True, "request_id": "r1", "task_id": tid, "task_title": STATE["tasks"][tid]["task"]["title"],
                         "task_url": f"https://manus.im/app/{tid}", "share_visibility": "private"})


async def task_send(request: Request):
    if (e := _auth(request)):
        return e
    body = await request.json()
    STATE["calls"].append(("task.sendMessage", body))
    t = STATE["tasks"].get(body["task_id"])
    if not t:
        return _err(404, "not_found", "task not found")
    content = body["message"]["content"]
    text = content if isinstance(content, str) else content[0]["text"]
    t["events"].append(_event("user_message", {"content": text, "message_type": "text", "attachments": []}))
    t["events"].append(_event("status_update", {"agent_status": "waiting", "status_detail": {
        "waiting_for_event_type": "messageAskUser", "waiting_description": "Which branch?"}}))
    t["task"]["status"] = "waiting"
    return JSONResponse({"ok": True, "request_id": "r2", "task_id": body["task_id"]})


async def task_detail(request: Request):
    if (e := _auth(request)):
        return e
    t = STATE["tasks"].get(request.query_params.get("task_id"))
    if not t:
        return _err(404, "not_found", "task not found")
    return JSONResponse({"ok": True, "request_id": "r3", "task": t["task"]})


async def task_list(request: Request):
    if (e := _auth(request)):
        return e
    data = [t["task"] for t in STATE["tasks"].values()][::-1]
    limit = int(request.query_params.get("limit", 20))
    return JSONResponse({"ok": True, "request_id": "r4", "data": data[:limit], "has_more": len(data) > limit,
                         **({"next_cursor": "c2"} if len(data) > limit else {})})


async def task_messages(request: Request):
    if (e := _auth(request)):
        return e
    q = request.query_params
    t = STATE["tasks"].get(q.get("task_id"))
    if not t:
        return _err(404, "not_found", "task not found")
    evs = list(t["events"])
    if q.get("verbose") != "true":
        evs = [e for e in evs if e["type"] in ("user_message", "assistant_message", "error_message",
                                               "status_update", "user_stop", "structured_output_result")]
    if q.get("order", "desc") == "desc":
        evs = evs[::-1]
    limit = int(q.get("limit", 50))
    return JSONResponse({"ok": True, "request_id": "r5", "task_id": q["task_id"], "messages": evs[:limit],
                         "has_more": len(evs) > limit, **({"next_cursor": "older"} if len(evs) > limit else {})})


async def task_stop(request: Request):
    if (e := _auth(request)):
        return e
    body = await request.json()
    STATE["calls"].append(("task.stop", body))
    return JSONResponse({"ok": True, "request_id": "r6"})


async def credits(request: Request):
    if (e := _auth(request)):
        return e
    return JSONResponse({"ok": True, "request_id": "r7", "total_credits": 1234, "periodic_credits": 1000,
                         "addon_credits": 234, "free_credits": 0, "refresh_credits": 0,
                         "next_refresh_time": "0", "current_period_end": "1767225600"})


async def file_upload(request: Request):
    if (e := _auth(request)):
        return e
    body = await request.json()
    fid = f"file_{next(_ids)}"
    STATE["files"][fid] = {"filename": body["filename"], "status": "pending"}
    return JSONResponse({"ok": True, "request_id": "r8",
                         "file": {"id": fid, "filename": body["filename"], "status": "pending", "created_at": "1"},
                         "upload_url": f"{STATE['base']}/s3/{fid}", "upload_expires_at": "9999999999"})


async def s3_put(request: Request):
    # Presigned URL: must NOT carry the API key.
    if request.headers.get("x-manus-api-key"):
        return PlainTextResponse("api key leaked to storage", 400)
    fid = request.path_params["fid"]
    STATE["uploads"][fid] = await request.body()
    STATE["files"][fid]["status"] = "uploaded"
    return Response(status_code=200)


async def download(request: Request):
    if request.headers.get("x-manus-api-key"):
        return PlainTextResponse("api key leaked to storage", 400)
    name = request.path_params["name"]
    if name.endswith(".patch"):
        return PlainTextResponse("diff --git a/x.py b/x.py\n+print('hi')\n", media_type="text/x-patch")
    return Response(b"\x89PNG....", media_type="image/png")


app = Starlette(routes=[
    Route("/v2/task.create", task_create, methods=["POST"]),
    Route("/v2/task.sendMessage", task_send, methods=["POST"]),
    Route("/v2/task.detail", task_detail),
    Route("/v2/task.list", task_list),
    Route("/v2/task.listMessages", task_messages),
    Route("/v2/task.stop", task_stop, methods=["POST"]),
    Route("/v2/usage.availableCredits", credits),
    Route("/v2/file.upload", file_upload, methods=["POST"]),
    Route("/s3/{fid}", s3_put, methods=["PUT"]),
    Route("/dl/{tid}/{name}", download),
])
