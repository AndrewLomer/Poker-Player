"""Browser view for practice / session (CLI `practice --web`, `session --web`).

    python -m poker_player.cli practice --players 6 --seat 4 --web       # then open http://127.0.0.1:8765

A small local server (standard library only, bound to 127.0.0.1) runs the same Practice engine as the terminal
mode in a background thread. The engine still reads commands ('c', 'b 12', 'hint', ...) and writes text; a Bridge
hands it the browser's clicks and keeps its text as the log. The page polls /state (the table as data from
Practice.snapshot, plus new log lines and what the engine is waiting for) and posts commands to /action.

The engine holds `Bridge.lock` while it plays and releases it only while it waits for you or pauses between
opponents' actions (--delay, so the table plays at a watchable pace), so /state never reads a hand mid-update.

Settings from the page (/settings): seat styles, stacks and the delay change between hands on the same table
(Practice.queue_changes); players, your seat, site, stakes or mode start a new table (Game.new_table: the current
session ends with its summary, a new one starts with its own save file). The last settings are kept in a small
JSON file so the next launch starts from them.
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
        self.stopping = False                           # a new table was asked for: every input answers 'quit'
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
            if self.stopping:
                return "quit"
            self.prompt, self.answer = prompt, None
        self.lock.release()
        try:
            with self.cond:
                while self.answer is None and not self.stopping:
                    self.cond.wait()
                answer = "quit" if self.stopping else self.answer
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

    def stop(self) -> None:
        with self.cond:
            self.stopping = True
            self.prompt = None
            self.cond.notify_all()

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


class Game:
    """The table the page shows: the current Practice, its Bridge and engine thread, and how to start a new one.
    factory(settings, inp, out) -> Practice builds a table from settings (None: no new tables from the page)."""

    def __init__(self, practice, bridge: Bridge, factory=None, settings_path: str | Path | None = None):
        self.practice, self.bridge, self.factory = practice, bridge, factory
        self.settings_path = Path(settings_path) if settings_path else None
        self.engine: threading.Thread | None = None
        self.gen, self.restarting = 0, False
        self.switch = threading.Lock()

    def start(self) -> None:
        self.engine = start_engine(self.practice, self.bridge)
        self.remember()

    def phase(self) -> str:
        return "busy" if self.restarting else self.bridge.phase()

    def settings(self) -> dict:
        return dict(self.practice.settings(), delay=self.bridge.delay)

    def remember(self) -> None:
        if self.settings_path is not None:
            try:
                self.settings_path.parent.mkdir(parents=True, exist_ok=True)
                self.settings_path.write_text(json.dumps(self.settings(), indent=1))
            except OSError:
                pass

    def apply(self, styles=None, stacks=None, delay=None) -> list[str]:
        """Same table, from the next hand: styles / stacks (Practice.queue_changes) and the delay (at once)."""
        if delay is not None:
            delay = float(delay)
            if not 0 <= delay <= 5:
                raise ValueError("delay must be 0 to 5 seconds")
        with self.switch:
            if not self.bridge.lock.acquire(timeout=30):
                raise ValueError("the table is busy, try again")
            try:
                words = self.practice.queue_changes(styles, stacks)
            finally:
                self.bridge.lock.release()
            if delay is not None and abs(delay - self.bridge.delay) > 1e-9:
                self.bridge.delay = delay
                words.append(f"delay {delay:g} s")
        self.remember()
        return words

    def new_table(self, settings: dict) -> None:
        """End the current session (a hand in progress is abandoned) and start a table from `settings`."""
        if self.factory is None:
            raise ValueError("new tables are not available here")
        with self.switch:
            old = self.bridge
            nb = Bridge(float(settings.get("delay", old.delay)))
            pr = self.factory(settings, nb.inp, nb.out)        # ValueError on bad settings: the old table goes on
            self.restarting = True
            try:
                old.stop()
                if self.engine is not None:
                    self.engine.join(timeout=60)
                nb.lines = old.lines + ["", "=== New table ==="]
                self.practice, self.bridge = pr, nb
                self.gen += 1
                self.engine = start_engine(pr, nb)
            finally:
                self.restarting = False
        self.remember()


def make_server(practice, bridge: Bridge | None, port: int = 8765, files: list[str] | None = None
                ) -> ThreadingHTTPServer:
    """practice: a Practice (with its bridge) or a Game; None = the review pages only (stats and replays of saved
    files). files: glob patterns or paths of saved .phhs (default: the session's save folder, else sessions/*.phhs),
    re-read on every request so new hands show up."""
    game = practice if isinstance(practice, Game) else Game(practice, bridge) if practice is not None else None
    if not files:                                       # a running session: the folder it saves to
        save = getattr(game.practice, "save", None) if game is not None else None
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
                if game is None:
                    self.send_response(302)
                    self.send_header("Location", "/review")
                    self.end_headers()
                    return
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/review":
                return self._send(200, REVIEW_PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path in ("/api/stats", "/api/hands", "/api/replay"):
                # the running session appends to its file between hands: read while the engine is not writing
                lock = game.bridge.lock if game is not None else None
                if lock is not None and not lock.acquire(timeout=30):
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
                    if lock is not None:
                        lock.release()
            if url.path == "/settings" and game is not None:
                from poker_player.features import SITES, STAKES
                from poker_player.practice import STYLE_NAMES
                return self._json({"settings": game.settings(), "new_tables": game.factory is not None,
                                   "options": {"styles": STYLE_NAMES, "sites": list(SITES), "stakes": list(STAKES)}})
            if url.path == "/state" and game is not None:
                since = 0
                if "since=" in self.path:
                    try:
                        since = int(self.path.split("since=")[1].split("&")[0])
                    except ValueError:
                        since = 0
                br, pr, gen = game.bridge, game.practice, game.gen
                if not br.lock.acquire(timeout=10):
                    return self._send(503, b'{"error": "busy"}', "application/json")
                try:
                    snap = pr.snapshot()
                    phase = "busy" if game.restarting else br.phase()
                    lines = br.lines[since:]
                    n = len(br.lines)
                finally:
                    br.lock.release()
                if phase != "action":
                    snap["pending"] = None
                body = json.dumps({"phase": phase, "log": lines, "next": n, "table": snap, "gen": gen}).encode()
                return self._send(200, body, "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path not in ("/action", "/settings") or game is None:
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, json.JSONDecodeError):
                return self._send(400, b'{"ok": false}', "application/json")
            if self.path == "/settings":
                try:
                    if body.get("action") == "new":
                        game.new_table(dict(body.get("settings") or {}))
                        return self._json({"ok": True, "changes": ["new table"]})
                    words = game.apply(body.get("styles"), body.get("stacks"), body.get("delay"))
                    return self._json({"ok": True, "changes": words})
                except (ValueError, TypeError, KeyError) as e:
                    return self._json({"ok": False, "error": str(e)}, 400)
            cmd = str(body.get("cmd", ""))
            ok = game.bridge.send(cmd[:40])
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


def serve(practice, bridge: Bridge, port: int = 8765, open_browser: bool = True, factory=None,
          settings_path: str | Path | None = None) -> int:
    game = Game(practice, bridge, factory, settings_path)
    server = make_server(game, None, port)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    import signal

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop)          # also when started in the background (where SIGINT is ignored)
    signal.signal(signal.SIGTERM, stop)
    game.start()
    print(f"Practice table at {url}  (Ctrl-C here to stop)", flush=True)
    if open_browser:
        _open(url)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if not game.bridge.done:
            game.bridge.stop()
            game.engine.join(timeout=10)
    lines = game.bridge.lines
    if "Session over:" in lines:                        # the last table's summary
        print("\n".join(lines[len(lines) - lines[::-1].index("Session over:") - 1:]))
    return 0
