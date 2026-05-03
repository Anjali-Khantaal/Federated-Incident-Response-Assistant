from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "screenshots"
STREAMLIT_URL = os.getenv("STREAMLIT_URL", "http://localhost:8501")
CHROME_BIN = os.getenv(
    "CHROME_BIN",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
DEBUG_PORT = int(os.getenv("CHROME_DEBUG_PORT", "9222"))
WIDTH = int(os.getenv("SCREENSHOT_WIDTH", "1500"))
HEIGHT = int(os.getenv("SCREENSHOT_HEIGHT", "1650"))


class CDPClient:
    def __init__(self, websocket_url: str) -> None:
        parsed = urlparse(websocket_url)
        self.host = parsed.hostname or "localhost"
        self.port = parsed.port or 80
        self.path = parsed.path
        if parsed.query:
            self.path += "?" + parsed.query
        self.sock = socket.create_connection((self.host, self.port), timeout=10)
        self._handshake()
        self.next_id = 1

    def _handshake(self) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        request = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response:
            response += self.sock.recv(4096)
        if b" 101 " not in response.split(b"\r\n", 1)[0]:
            raise RuntimeError(response.decode("utf-8", errors="replace"))

    def _send_frame(self, payload: bytes) -> None:
        first = 0x81
        length = len(payload)
        if length < 126:
            header = struct.pack("!BB", first, 0x80 | length)
        elif length < 65536:
            header = struct.pack("!BBH", first, 0x80 | 126, length)
        else:
            header = struct.pack("!BBQ", first, 0x80 | 127, length)
        mask = os.urandom(4)
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        self.sock.sendall(header + mask + masked)

    def _recv_exact(self, size: int) -> bytes:
        chunks = []
        remaining = size
        while remaining:
            chunk = self.sock.recv(remaining)
            if not chunk:
                raise RuntimeError("WebSocket closed")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _recv_frame(self) -> str:
        first, second = self._recv_exact(2)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length)
        if masked:
            payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        if opcode == 0x8:
            raise RuntimeError("WebSocket close frame received")
        if opcode == 0x9:
            return self._recv_frame()
        return payload.decode("utf-8")

    def command(self, method: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        command_id = self.next_id
        self.next_id += 1
        payload = {"id": command_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._send_frame(json.dumps(payload).encode("utf-8"))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            message = json.loads(self._recv_frame())
            if message.get("id") == command_id:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message
        raise TimeoutError(f"Timed out waiting for {method}")

    def evaluate(self, expression: str, timeout: float = 30.0) -> object:
        result = self.command(
            "Runtime.evaluate",
            {
                "expression": expression,
                "awaitPromise": True,
                "returnByValue": True,
            },
            timeout=timeout,
        )
        remote = result["result"]["result"]
        return remote.get("value")


def wait_for_http(url: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status < 500:
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {url}")


def wait_for(cdp: CDPClient, expression: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = cdp.evaluate(expression)
        if value:
            return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for expression: {expression[:120]}")


def click_text(cdp: CDPClient, text: str, exact: bool = False) -> None:
    expression = f"""
    (() => {{
      const wanted = {json.dumps(text)};
      const exact = {json.dumps(exact)};
      const nodes = [...document.querySelectorAll('[role="tab"], button, summary, label, div, span, p')];
      const visible = nodes.filter((el) => {{
        const rect = el.getBoundingClientRect();
        return rect.width > 0 && rect.height > 0;
      }});
      const found = visible.find((el) => {{
        const t = (el.innerText || el.textContent || '').trim();
        return exact ? t === wanted : t.includes(wanted);
      }});
      if (!found) return false;
      found.scrollIntoView({{block: 'center', inline: 'center'}});
      const rect = found.getBoundingClientRect();
      return {{x: rect.left + rect.width / 2, y: rect.top + rect.height / 2}};
    }})()
    """
    point = cdp.evaluate(expression)
    if not point:
        raise RuntimeError(f"Could not click visible text: {text}")
    x = float(point["x"])
    y = float(point["y"])
    cdp.command("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    cdp.command(
        "Input.dispatchMouseEvent",
        {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1},
    )
    cdp.command(
        "Input.dispatchMouseEvent",
        {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1},
    )


def open_details_containing(cdp: CDPClient, text: str) -> None:
    expression = f"""
    (() => {{
      const wanted = {json.dumps(text)};
      const detail = [...document.querySelectorAll('details')].find((el) =>
        (el.innerText || el.textContent || '').includes(wanted)
      );
      if (!detail) return false;
      if (!detail.open) detail.querySelector('summary')?.click();
      detail.scrollIntoView({{block: 'center'}});
      return true;
    }})()
    """
    if not cdp.evaluate(expression):
        raise RuntimeError(f"Could not open details containing: {text}")


def capture(cdp: CDPClient, filename: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    time.sleep(1)
    result = cdp.command(
        "Page.captureScreenshot",
        {"format": "png", "fromSurface": True},
        timeout=30,
    )
    (OUT_DIR / filename).write_bytes(base64.b64decode(result["result"]["data"]))


def main() -> int:
    if not Path(CHROME_BIN).exists():
        raise SystemExit(f"Chrome not found: {CHROME_BIN}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wait_for_http(STREAMLIT_URL)

    user_data_dir = Path("/tmp/fedrunbook-readme-chrome")
    if user_data_dir.exists():
        shutil.rmtree(user_data_dir)

    chrome = subprocess.Popen(
        [
            CHROME_BIN,
            "--headless=new",
            f"--remote-debugging-port={DEBUG_PORT}",
            f"--user-data-dir={user_data_dir}",
            "--no-first-run",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            f"--window-size={WIDTH},{HEIGHT}",
            STREAMLIT_URL,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_http(f"http://localhost:{DEBUG_PORT}/json/version")
        with urllib.request.urlopen(f"http://localhost:{DEBUG_PORT}/json/list", timeout=5) as response:
            targets = json.loads(response.read().decode("utf-8"))
        target = next(item for item in targets if item.get("type") == "page")
        cdp = CDPClient(target["webSocketDebuggerUrl"])
        cdp.command("Page.enable")
        cdp.command("Runtime.enable")
        cdp.command(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": WIDTH,
                "height": HEIGHT,
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )

        wait_for(cdp, "document.body.innerText.includes('Federated Incident Response Assistant')", timeout=60)
        wait_for(cdp, "document.body.innerText.includes('What this demo shows')", timeout=60)
        capture(cdp, "01_overview.png")

        click_text(cdp, "Training Dashboard", exact=True)
        wait_for(cdp, "document.body.innerText.includes('Run a local 3-client Flower simulation')")
        open_details_containing(cdp, "Last captured Flower log")
        capture(cdp, "02_training_dashboard.png")

        click_text(cdp, "Client Explorer", exact=True)
        wait_for(cdp, "document.body.innerText.includes('Local runbooks')")
        open_details_containing(cdp, "DetNet VPN Recovery")
        capture(cdp, "03_client_explorer.png")

        click_text(cdp, "Chat Demo", exact=True)
        wait_for(cdp, "document.body.innerText.includes('Generate answer')")
        click_text(cdp, "Generate answer", exact=True)
        wait_for(
            cdp,
            "document.body.innerText.includes('Backend used: dspy_ollama') || document.body.innerText.includes('Backend fallback')",
            timeout=120,
        )
        capture(cdp, "04_chat_demo_dspy_ollama.png")

        click_text(cdp, "README Assets", exact=True)
        wait_for(cdp, "document.body.innerText.includes('Reusable project visuals')")
        capture(cdp, "05_readme_assets.png")

    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=5)
        except subprocess.TimeoutExpired:
            chrome.kill()

    print(f"Saved screenshots to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
