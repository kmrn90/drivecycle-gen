"""Starts a launcher for real: installs, opens a page's connection, closes it, and expects the app to stop.

    python tests/launcher_smoke.py "Launch DriveCycle Studio.command"

Not a pytest test: the first start downloads the dependencies. CI runs it on Linux and Windows; on a Mac, run it by hand after a change to a launcher.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def start(launcher: Path, port: int) -> subprocess.Popen:
    # From another directory, as a double-click does
    cmd = [str(launcher), "--no-browser", "--port", str(port)]
    if os.name != "nt":
        cmd.insert(0, "sh")
    return subprocess.Popen(cmd, cwd=Path.home(), stdin=subprocess.DEVNULL)


def wait_until_up(proc: subprocess.Popen, port: int, timeout_s: float) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise SystemExit(f"The launcher exited with {proc.returncode} before the app was up")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as resp:
                assert json.load(resp)["app_window"] is True
                return time.monotonic() - t0
        except OSError:
            time.sleep(0.05)
    raise SystemExit(f"The app was not up after {timeout_s:.0f} s")


def open_page(port: int) -> socket.socket:
    conn = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    conn.sendall(
        f"GET /api/window HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
        f"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n".encode()
    )
    assert conn.recv(4096).startswith(b"HTTP/1.1 101 ")
    return conn


def main() -> None:
    launcher = (ROOT / sys.argv[1]).resolve()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    for label, limit_s in (("First start", 900.0), ("Second start", 60.0)):
        proc = start(launcher, port)
        try:
            took = wait_until_up(proc, port, limit_s)
            print(f"{label}: up after {took:.1f} s", flush=True)
            page = open_page(port)
            # A second double-click finds the running app and leaves it alone
            assert start(launcher, port).wait(timeout=60) == 0
            assert proc.poll() is None
            t0 = time.monotonic()
            page.close()
            assert proc.wait(timeout=30) == 0
            print(f"{label}: stopped {time.monotonic() - t0:.1f} s after its page closed", flush=True)
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    main()
