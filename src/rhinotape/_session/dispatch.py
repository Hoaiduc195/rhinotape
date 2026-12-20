"""Route HTTPX calls to the active context and reference-count global patches."""

from __future__ import annotations

import contextvars
import threading
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from rhinotape.session import TapeSession

_active_session: contextvars.ContextVar[TapeSession | None] = contextvars.ContextVar(
    "rhinotape_active_session", default=None
)
_patch_lock = threading.Lock()
_patch_refcount = 0
_orig_sync_send: Any = httpx.Client.send
_orig_async_send: Any = httpx.AsyncClient.send


def _dispatched_sync_send(
    client: httpx.Client, request: httpx.Request, *args: Any, **kwargs: Any
) -> httpx.Response:
    with _patch_lock:
        orig = _orig_sync_send
    session = _active_session.get()
    if session is None:
        return orig(client, request, *args, **kwargs)  # type: ignore[no-any-return]
    stream = bool(kwargs.get("stream", False))
    return session.handle_sync(
        request,
        lambda req: orig(client, req, *args, **kwargs),
        stream=stream,
    )


async def _dispatched_async_send(
    client: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any
) -> httpx.Response:
    with _patch_lock:
        orig = _orig_async_send
    session = _active_session.get()
    if session is None:
        return await orig(client, request, *args, **kwargs)  # type: ignore[no-any-return]
    stream = bool(kwargs.get("stream", False))
    return await session.handle_async(
        request,
        lambda req: orig(client, req, *args, **kwargs),
        stream=stream,
    )


def _acquire_httpx_patch() -> None:
    global _patch_refcount, _orig_sync_send, _orig_async_send
    with _patch_lock:
        if _patch_refcount == 0:
            _orig_sync_send = httpx.Client.send
            _orig_async_send = httpx.AsyncClient.send
            httpx.Client.send = _dispatched_sync_send  # type: ignore[method-assign,assignment]
            httpx.AsyncClient.send = _dispatched_async_send  # type: ignore[method-assign,assignment]
        _patch_refcount += 1


def _release_httpx_patch() -> None:
    global _patch_refcount
    with _patch_lock:
        if _patch_refcount > 0:
            _patch_refcount -= 1
            if _patch_refcount == 0:
                httpx.Client.send = _orig_sync_send  # type: ignore[method-assign]
                httpx.AsyncClient.send = _orig_async_send  # type: ignore[method-assign]
