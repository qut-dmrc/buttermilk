# SPDX-License-Identifier: GPL-3.0-or-later
"""A real loopback HTTP server for wire-level tests (the network boundary, not buttermilk code).

Each request is answered by a test-supplied ``responder(request) -> Reply`` callable. A ``Reply`` can
send a normal response, delay it, reset the TCP connection, or truncate the body mid-stream, so tests
exercise the exact bytes httpx sees from a misbehaving server.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal


@dataclass
class WireRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


@dataclass
class Reply:
    status: int = 200
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    delay_s: float = 0.0
    mode: Literal["normal", "reset", "truncate"] = "normal"
    # Hold the response until the test sets this event, so ordering is driven by the test, not the clock.
    gate: threading.Event | None = None

    @classmethod
    def json(cls, payload: Any, status: int = 200, **kwargs: Any) -> Reply:
        headers = {"Content-Type": "application/json", **kwargs.pop("headers", {})}
        return cls(status=status, body=json.dumps(payload).encode("utf-8"), headers=headers, **kwargs)


Responder = Callable[[WireRequest], Reply]
GATE_TIMEOUT_S = 120.0


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _WireHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _handle(self) -> None:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            body = b""
            while size := int(self.rfile.readline().split(b";")[0], 16):
                body += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
        else:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length else b""
        req = WireRequest(method=self.command, path=self.path, headers={k.lower(): v for k, v in self.headers.items()}, body=body)
        with self.server.lock:
            self.server.requests.append(req)
        reply = self.server.responder(req)
        if reply.gate is not None and not reply.gate.wait(timeout=GATE_TIMEOUT_S):
            msg = f"test never released the gate for {req.path}"
            raise RuntimeError(msg)
        if reply.delay_s:
            time.sleep(reply.delay_s)
        if reply.mode == "reset":
            # SO_LINGER with zero timeout makes close() send RST instead of FIN.
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.connection.close()
            self.close_connection = True
            return
        self.send_response(reply.status)
        for key, value in reply.headers.items():
            self.send_header(key, value)
        if reply.mode == "truncate":
            self.send_header("Content-Length", str(len(reply.body) + 500))
            self.end_headers()
            self.wfile.write(reply.body)
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        self.send_header("Content-Length", str(len(reply.body)))
        self.end_headers()
        self.wfile.write(reply.body)

    do_GET = _handle  # noqa: N815
    do_POST = _handle  # noqa: N815


class _WireHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, responder: Responder) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.responder = responder
        self.requests: list[WireRequest] = []
        self.lock = threading.Lock()


@dataclass
class WireServer:
    base_url: str
    requests: list[WireRequest]
    _server: _WireHTTPServer

    def set_responder(self, responder: Responder) -> None:
        self._server.responder = responder


@contextmanager
def serve(responder: Responder) -> Iterator[WireServer]:
    """Run a loopback HTTP server on an ephemeral port for the duration of the block."""
    server = _WireHTTPServer(responder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield WireServer(base_url=f"http://{host}:{port}", requests=server.requests, _server=server)
    finally:
        server.shutdown()
        server.server_close()


def chat_completion(content: str | None, *, model: str = "model_alias", finish_reason: str = "stop", **message_extra: Any) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion body."""
    message: dict[str, Any] = {"role": "assistant", "content": content, **message_extra}
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }
