"""Resident search service: models stay loaded, clients talk JSON lines over a Unix socket.

Why a service: loading the embedders and the reranker takes tens of seconds, a query
takes a fraction of a second. A cold CLI call per query is unusable for an agent.

Design points (all covered by tests/test_service.py):

* the socket lives in a private directory (mode 0700) owned by the current user and
  is never replaced if it already exists;
* the peer's uid is checked on every connection;
* one query at a time, in a single worker thread, so a GPU is never shared by two
  requests; an expired request does not leave a queue behind;
* a deadline (default 35 s) bounds every request, input is bounded (query <= 500
  characters, one line, <= 16 KiB), and at most 16 clients are served at once;
* failures come back as ``{"status": "SEARCH_ERROR", "error": "<ExceptionName>"}``
  without echoing the input.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

MAX_BYTES = 16 * 1024
MAX_CLIENTS = 16
MAX_QUERY_SECONDS = 35.0


def error(reason: str) -> dict:
    return dict(status="SEARCH_ERROR", error=reason, items=[])


def bind(path: Path) -> socket.socket:
    info = path.parent.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("private runtime directory required")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(str(path))      # raises if the path exists: a socket is never replaced
        path.chmod(0o600)
        return sock
    except BaseException:
        sock.close()
        raise


class Reader:
    def __init__(self, pipeline, pool: ThreadPoolExecutor):
        self.pipeline, self.pool = pipeline, pool
        self.lock = asyncio.Lock()
        self.clients = 0

    def lookup(self, q: str, audience: str, end: float) -> dict:
        if monotonic() >= end:
            raise TimeoutError
        return self.pipeline.search(q, audience)

    async def process(self, data: object) -> dict:
        if not isinstance(data, dict):
            raise ValueError
        start = monotonic()
        deadline = data.get("deadline", start + MAX_QUERY_SECONDS)
        if type(deadline) not in (int, float) or deadline != deadline or deadline in (float("inf"), float("-inf")):
            raise ValueError
        end = min(deadline, start + MAX_QUERY_SECONDS)
        if end <= start:
            raise TimeoutError
        if data.get("op") == "status":
            return dict(status="READY", chunks=self.pipeline.store.count())
        q, audience = data.get("q"), data.get("audience")
        if data.get("op", "search") != "search" or type(q) is not str or len(q) > 500 \
                or audience not in ("human", "agent"):
            raise ValueError
        await asyncio.wait_for(self.lock.acquire(), end - monotonic())
        try:
            job = asyncio.get_running_loop().run_in_executor(self.pool, self.lookup, q, audience, end)
        except BaseException:
            self.lock.release()
            raise
        # A timeout ends the client's request, not the running job. Keep the lock until
        # the job really returns so expired work never builds a queue behind it.
        job.add_done_callback(self._done)
        return await asyncio.wait_for(asyncio.shield(job), end - monotonic())

    def _done(self, job) -> None:
        if not job.cancelled():
            job.exception()       # observe late failures without logging the input
        self.lock.release()

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.clients += 1
        try:
            sock = writer.get_extra_info("socket")
            cred = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            if struct.unpack("3i", cred)[1] != os.getuid():
                return
            try:
                if self.clients > MAX_CLIENTS:
                    raise BlockingIOError
                line = await asyncio.wait_for(reader.readline(), 1)
                if not line.endswith(b"\n") or len(line) > MAX_BYTES:
                    raise ValueError
                body = json.dumps(await self.process(json.loads(line.decode("utf-8"))),
                                  ensure_ascii=False, allow_nan=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001 (report the type only)
                body = json.dumps(error(type(exc).__name__)).encode("utf-8")
            writer.write(body + b"\n")
            await asyncio.wait_for(writer.drain(), 1)
        except (OSError, TimeoutError):
            pass
        finally:
            self.clients -= 1
            writer.close()


async def serve(pipeline, path: Path, ready: "asyncio.Event | None" = None) -> None:
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = Reader(pipeline, pool)
        with bind(path) as sock:
            async with await asyncio.start_unix_server(worker.handle, sock=sock, limit=MAX_BYTES) as server:
                if ready is not None:
                    ready.set()
                await server.serve_forever()


def query(path: Path, q: str, audience: str = "agent", timeout: float = 40.0) -> dict:
    """Blocking client."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall(json.dumps(dict(q=q, audience=audience)).encode() + b"\n")
        data = b""
        while not data.endswith(b"\n"):
            part = s.recv(65536)
            if not part:
                break
            data += part
    return json.loads(data)
