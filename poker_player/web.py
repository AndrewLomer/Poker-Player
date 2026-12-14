"""Browser view for practice / session (CLI `practice --web`, `session --web`).

    python -m poker_player.cli practice --players 6 --seat 4 --web       # then open http://127.0.0.1:8765

A small local server (standard library only, bound to 127.0.0.1) runs the same Practice engine as the terminal
mode in a background thread. The engine still reads commands ('c', 'b 12', 'hint', ...) and writes text; a Bridge
hands it the browser's clicks and keeps its text as the log. The page polls /state (the table as data from
Practice.snapshot, plus new log lines and what the engine is waiting for) and posts commands to /action.

The engine holds `Bridge.lock` while it plays and releases it only while it waits for you or pauses between
opponents' actions (--delay, so the table plays at a watchable pace), so /state never reads a hand mid-update.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).parent / "practice_web.html"
REVIEW_PAGE = Path(__file__).parent / "review_web.html"


class Bridge:
    """Connects the engine's blocking input()/print() to the browser."""

    def __init__(self, delay: float = 0.6):
        self.lock = threading.Lock()
        self.cond = threading.Condition()
        self.lines: list[str] = []
        self.prompt: str | None = None
        self.answer: str | None = None
        self.done = False
        self.delay = delay

    def out(self, text) -> None:
        for line in str(text).split("\n"):
            self.lines.append(line)
        t = str(text)
        if self.delay and (t.startswith("  Seat ") or t.startswith(("  Flop:", "  Turn:", "  River:"))):
            self.lock.release()                         # let the page draw this step before the next one
            try:
                time.sleep(self.delay)
            finally:
                self.lock.acquire()

    def inp(self, prompt: str) -> str:
        with self.cond:
            self.prompt, self.answer = prompt, None
        self.lock.release()
        try:
            with self.cond:
                while self.answer is None:
                    self.cond.wait()
                answer = self.answer
        finally:
            self.lock.acquire()
        return answer

    def send(self, cmd: str) -> bool:
        with self.cond:
            if self.prompt is None or self.done:
                return False
            self.answer, self.prompt = cmd, None       # one answer per prompt; the page sees 'busy' at once
            self.cond.notify_all()
            return True

    def phase(self) -> str:
        if self.done:
            return "over"
        p = self.prompt
        if p is None:
            return "busy"
        return "between" if p.startswith("Enter") else "action"


def start_engine(practice, bridge: Bridge) -> threading.Thread:
    def run():
        bridge.lock.acquire()
        try:
            practice.run()
        finally:
            bridge.done = True
            bridge.lock.release()
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def make_server(practice, bridge: Bridge | None, port: int = 8765, files: list[str] | None = None
                ) -> ThreadingHTTPServer:
    """practice / bridge None: the review pages only (stats and replays of saved files). files: glob patterns or
    paths of saved .phhs (default sessions/*.phhs), re-read on every request so new hands show up."""
    if not files:                                       # a running session: the folder it saves to
        save = getattr(practice, "save", None)
        files = [f"{Path(save).parent}/*.phhs" if save is not None else "sessions/*.phhs"]
    import glob
    from urllib.parse import parse_qs, urlparse

    from poker_player.sessions import hands_table, replay_steps, stats_data

    def saved() -> dict[str, Path]:                     # by name: only files from this list are ever opened
        return {Path(f).name: Path(f) for pat in files for f in sorted(glob.glob(pat)) if f.endswith(".phhs")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):                   # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                if practice is None:
                    self.send_response(302)
                    self.send_header("Location", "/review")
                    self.end_headers()
                    return
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/review":
                return self._send(200, REVIEW_PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path in ("/api/stats", "/api/hands", "/api/replay"):
                # the running session appends to its file between hands: read while the engine is not writing
                if bridge is not None and not bridge.lock.acquire(timeout=30):
                    return self._json({"error": "busy"}, 503)
                try:
                    if url.path == "/api/stats":
                        return self._json(stats_data(list(saved().values())))
                    if url.path == "/api/hands":
                        return self._json(hands_table(list(saved().values())))
                    path = saved().get(q.get("file", ""))
                    if path is None:
                        return self._json({"error": "unknown file"}, 404)
                    try:
                        return self._json(replay_steps(path, int(q.get("hand", "0"))))
                    except (KeyError, ValueError):
                        return self._json({"error": "unknown hand"}, 404)
                finally:
                    if bridge is not None:
                        bridge.lock.release()
            if url.path == "/state" and practice is not None:
                since = 0
                if "since=" in self.path:
                    try:
                        since = int(self.path.split("since=")[1].split("&")[0])
                    except ValueError:
                        since = 0
                if not bridge.lock.acquire(timeout=10):
                    return self._send(503, b'{"error": "busy"}', "application/json")
                try:
                    snap = practice.snapshot()
                    phase = bridge.phase()
                    lines = bridge.lines[since:]
                    n = len(bridge.lines)
                finally:
                    bridge.lock.release()
                if phase != "action":
                    snap["pending"] = None
                body = json.dumps({"phase": phase, "log": lines, "next": n, "table": snap}).encode()
                return self._send(200, body, "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/action" or bridge is None:
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                cmd = str(json.loads(self.rfile.read(n) or b"{}").get("cmd", ""))
            except (ValueError, json.JSONDecodeError):
                return self._send(400, b'{"ok": false}', "application/json")
            ok = bridge.send(cmd[:40])
            self._send(200 if ok else 409, json.dumps({"ok": ok}).encode(), "application/json")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def _open(url: str) -> None:
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:                                   # noqa: BLE001 - no browser is fine, the URL is printed
        pass


def serve_review(files: list[str] | None = None, port: int = 8765, open_browser: bool = True) -> int:
    """The review pages alone (CLI `stats --web`): stats and replays of saved files, no game."""
    server = make_server(None, None, port, files)
    url = f"http://127.0.0.1:{server.server_address[1]}/review"
    print(f"Review at {url}  (Ctrl-C here to stop)", flush=True)
    if open_browser:
        _open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def serve(practice, bridge: Bridge, port: int = 8765, open_browser: bool = True) -> int:
    server = make_server(practice, bridge, port)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    import signal

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop)          # also when started in the background (where SIGINT is ignored)
    signal.signal(signal.SIGTERM, stop)
    engine = start_engine(practice, bridge)
    print(f"Practice table at {url}  (Ctrl-C here to stop)", flush=True)
    if open_browser:
        _open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if not bridge.done:
            bridge.send("quit")
            engine.join(timeout=10)
    if "Session over:" in bridge.lines:
        print("\n".join(bridge.lines[bridge.lines.index("Session over:"):]))
    return 0
