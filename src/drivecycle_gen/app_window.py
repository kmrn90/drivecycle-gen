"""Ties the local web UI to its browser window (`drivecycle-gen ui --app`).

Every open page holds one WebSocket to the server and sends nothing over it. The browser ends it when the page
goes away (closed, crashed, or the whole browser quit), and once no page is left the server stops. While the page
is open the browser itself may send a ping (Firefox does when the network changes), which has to be answered. A WebSocket is used because a timer in a background tab is
slowed to once a minute, and because other long-lived requests count towards the browser's limit of six
connections per site, which a handful of open tabs would use up.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import threading
import time
from http.client import HTTPException
from typing import Callable
from urllib.request import ProxyHandler, build_opener

_WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_OP_CLOSE, _OP_PING, _OP_PONG = 0x8, 0x9, 0xA

# After the last page has gone: long enough for a reload, which closes the page and opens it again
CLOSED_GRACE_S = 3.0
# After the page is requested: it connects only once its scripts, some from the network, have loaded
LOADING_GRACE_S = 60.0


class AppWindowClosed(Exception):
    """Raised inside the server loop when the last browser window has been closed."""


class AppWindowWatch:
    """Knows how many pages are open and when the server should stop. Never stops before a first page opened."""

    def __init__(
        self,
        *,
        closed_grace_s: float = CLOSED_GRACE_S,
        loading_grace_s: float = LOADING_GRACE_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._closed_grace_s = closed_grace_s
        self._loading_grace_s = loading_grace_s
        self._clock = clock
        self._lock = threading.Lock()
        self._open_pages = 0
        self._stop_at: float | None = None  # None until a page has been open and the last one went away
        self._loading_until = 0.0

    def page_requested(self) -> None:
        with self._lock:
            self._loading_until = self._clock() + self._loading_grace_s

    def page_opened(self) -> None:
        with self._lock:
            self._open_pages += 1
            self._stop_at = None
            self._loading_until = 0.0

    def page_gone(self) -> None:
        with self._lock:
            self._open_pages -= 1
            if self._open_pages == 0:
                self._stop_at = self._clock() + self._closed_grace_s

    def should_stop(self) -> bool:
        with self._lock:
            return self._stop_at is not None and self._clock() >= max(self._stop_at, self._loading_until)


def websocket_accept(key: str) -> str:
    """The `Sec-WebSocket-Accept` value that answers a client's `Sec-WebSocket-Key` (RFC 6455)."""
    return base64.b64encode(hashlib.sha1((key + _WEBSOCKET_GUID).encode("ascii")).digest()).decode("ascii")


def _read_exactly(conn: socket.socket, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            raise ConnectionError("the browser ended the connection")
        data += chunk
    return data


def _wait_for_close(conn: socket.socket) -> None:
    """Read WebSocket frames (RFC 6455) and answer pings until a closing frame or the end of the connection."""
    while True:
        first, second = _read_exactly(conn, 2)
        opcode, length = first & 0x0F, second & 0x7F
        if length == 126:
            length = int.from_bytes(_read_exactly(conn, 2), "big")
        elif length == 127:
            length = int.from_bytes(_read_exactly(conn, 8), "big")
        mask = _read_exactly(conn, 4) if second & 0x80 else bytes(4)
        if opcode == _OP_CLOSE or (opcode in (_OP_PING, _OP_PONG) and length > 125):  # the latter is malformed
            conn.sendall(bytes([0x80 | _OP_CLOSE, 0]))
            return
        if opcode == _OP_PING:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(_read_exactly(conn, length)))
            conn.sendall(bytes([0x80 | _OP_PONG, length]) + payload)
            continue
        while length > 0:  # a message: the page has nothing to say, so it is skipped
            length -= len(_read_exactly(conn, min(length, 65536)))


def hold_page_connection(conn: socket.socket, key: str, watch: AppWindowWatch) -> None:
    """Accept a page's WebSocket and block until the page goes away."""
    conn.sendall(
        (
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {websocket_accept(key)}\r\n\r\n"
        ).encode("ascii")
    )
    watch.page_opened()
    try:
        _wait_for_close(conn)
    except OSError:
        pass  # cut off without a closing frame: the page crashed, or the whole browser quit
    finally:
        watch.page_gone()


def is_same_studio(url: str, instance: str) -> bool:
    """Whether the server answering at `url` is a DriveCycle Studio started from the same installation."""
    try:
        # No proxy: this only ever asks the local machine
        with build_opener(ProxyHandler({})).open(f"{url}/api/health", timeout=2.0) as resp:
            info = json.loads(resp.read(10_000))
        return isinstance(info, dict) and info.get("instance") == instance
    except (OSError, ValueError, HTTPException):
        return False
