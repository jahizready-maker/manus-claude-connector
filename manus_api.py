"""Thin async client for the Manus API v2 (https://open.manus.ai/docs/v2/introduction.md).

Only the endpoints the connector needs. The API key is read by the caller from an
environment variable and passed in here; it is never logged or returned.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.manus.ai"


class ManusError(Exception):
    """An error returned by the Manus API (or a transport failure)."""

    def __init__(self, code: str, message: str, status: int | None = None, request_id: str | None = None):
        self.code = code
        self.message = message
        self.status = status
        self.request_id = request_id
        super().__init__(f"{code}: {message}")


class ManusClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not api_key:
            raise ValueError("MANUS_API_KEY is empty")
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout,
            headers={"x-manus-api-key": api_key, "content-type": "application/json"},
            transport=transport,
        )
        # Separate client without the API key, for presigned upload URLs and
        # attachment downloads (those live on storage hosts, not api.manus.ai).
        self._plain = httpx.AsyncClient(timeout=timeout, transport=transport, follow_redirects=True)

    async def aclose(self) -> None:
        await self._client.aclose()
        await self._plain.aclose()

    # ------------------------------------------------------------------ core
    async def _call(self, method: str, path: str, *, params: dict | None = None,
                    body: dict | None = None, retry: bool = False) -> dict[str, Any]:
        """Call one endpoint. Reads (retry=True) back off on 429/5xx; writes are
        never retried, so a lost response can't create a second paid task."""
        attempts = 4 if retry else 1
        delay = 1.0
        for attempt in range(attempts):
            try:
                resp = await self._client.request(method, path, params=_clean(params), json=body)
            except httpx.HTTPError as exc:
                if attempt + 1 < attempts:
                    await asyncio.sleep(delay + random.random())
                    delay *= 2
                    continue
                raise ManusError("unavailable", f"could not reach Manus API: {type(exc).__name__}") from None
            if retry and (resp.status_code == 429 or resp.status_code >= 500) and attempt + 1 < attempts:
                await asyncio.sleep(delay + random.random())
                delay *= 2
                continue
            return _parse(resp)
        raise ManusError("unavailable", "no response")  # pragma: no cover

    # --------------------------------------------------------------- tasks
    async def create_task(self, body: dict) -> dict:
        return await self._call("POST", "/v2/task.create", body=body)

    async def send_message(self, body: dict) -> dict:
        return await self._call("POST", "/v2/task.sendMessage", body=body)

    async def task_detail(self, task_id: str) -> dict:
        return await self._call("GET", "/v2/task.detail", params={"task_id": task_id}, retry=True)

    async def list_tasks(self, limit: int = 20, cursor: str | None = None, order: str = "desc") -> dict:
        return await self._call("GET", "/v2/task.list",
                                params={"limit": limit, "cursor": cursor, "order": order}, retry=True)

    async def list_messages(self, task_id: str, limit: int = 20, cursor: str | None = None,
                            order: str = "desc", verbose: bool = False) -> dict:
        return await self._call("GET", "/v2/task.listMessages", params={
            "task_id": task_id, "limit": limit, "cursor": cursor, "order": order,
            "verbose": "true" if verbose else None,
        }, retry=True)

    async def stop_task(self, task_id: str) -> dict:
        return await self._call("POST", "/v2/task.stop", body={"task_id": task_id})

    async def available_credits(self) -> dict:
        return await self._call("GET", "/v2/usage.availableCredits", retry=True)

    # --------------------------------------------------------------- files
    async def upload_file(self, filename: str, data: bytes) -> dict:
        """file.upload -> PUT bytes to the presigned URL. Returns the file object."""
        created = await self._call("POST", "/v2/file.upload", body={"filename": filename})
        upload_url = created.get("upload_url")
        file_obj = created.get("file") or {}
        if not upload_url or not file_obj.get("id"):
            raise ManusError("internal", "file.upload returned no upload_url or file id")
        try:
            put = await self._plain.put(upload_url, content=data)
        except httpx.HTTPError as exc:
            raise ManusError("unavailable", f"upload failed: {type(exc).__name__}") from None
        if put.status_code >= 300:
            raise ManusError("upload_failed", f"storage returned HTTP {put.status_code}", put.status_code)
        return file_obj

    async def download(self, url: str, max_bytes: int) -> tuple[bytes, str, bool]:
        """Download an attachment URL that Manus itself returned. Returns
        (data, content_type, truncated)."""
        try:
            async with self._plain.stream("GET", url) as resp:
                if resp.status_code >= 300:
                    raise ManusError("download_failed", f"HTTP {resp.status_code}", resp.status_code)
                chunks: list[bytes] = []
                size = 0
                truncated = False
                async for chunk in resp.aiter_bytes():
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > max_bytes:
                        truncated = True
                        break
                data = b"".join(chunks)[:max_bytes]
                return data, resp.headers.get("content-type", ""), truncated
        except httpx.HTTPError as exc:
            raise ManusError("unavailable", f"download failed: {type(exc).__name__}") from None


def _clean(params: dict | None) -> dict | None:
    if params is None:
        return None
    return {k: v for k, v in params.items() if v is not None}


def _parse(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        raise ManusError("bad_response", f"HTTP {resp.status_code}, body is not JSON", resp.status_code) from None
    if resp.status_code >= 400 or not data.get("ok", False):
        err = data.get("error") or {}
        raise ManusError(err.get("code", "error"), err.get("message", f"HTTP {resp.status_code}"),
                         resp.status_code, data.get("request_id"))
    return data
