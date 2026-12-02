"""The dashboard's small local web server. It listens on this computer only."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from bot.ui.state import build_state
from bot.updates import chat, recent

PAGE = Path(__file__).with_name("index.html")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
MAX_BODY = 4000
MAX_MESSAGE = 500


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, status: int = 200) -> None:
            self._send(status, json.dumps(payload, allow_nan=False).encode(), "application/json; charset=utf-8")

        def _is_local(self) -> bool:
            """Refuse requests that reach this server under another site's name, or that another
            site's page tries to send from the owner's browser."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            origin_host = urlparse(origin).hostname if origin else None
            return host in LOCAL_HOSTS and (origin is None or origin_host in {"127.0.0.1", "localhost", "::1"})

        def _number(self, query: dict, key: str) -> int | None:
            try:
                return int(query[key][0])
            except (KeyError, ValueError):
                return None

        def do_GET(self) -> None:
            if not self._is_local():
                return self._json({"error": "local access only"}, 403)
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(build_state(root, self._number(query, "run")))
            elif url.path == "/api/updates":
                self._json({"updates": recent(root, self._number(query, "after") or 0)})
            else:
                self._json({"error": "not found"}, 404)

        def _body(self) -> bytes | None:
            """Read the message that came with a POST, or None if it has no valid size or is too big.
            It is read even when the request is about to be refused: on Windows, closing a connection
            with unread data cuts it off before the sender has seen the answer."""
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                self.close_connection = True      # the rest is not read, so this connection cannot be reused
                return None
            return self.rfile.read(length)

        def do_POST(self) -> None:
            body = self._body()
            if not self._is_local() or urlparse(self.path).path != "/api/chat":
                return self._json({"error": "not allowed"}, 403)
            if not body or "application/json" not in self.headers.get("Content-Type", ""):
                return self._json({"error": "bad request"}, 400)
            try:
                text = str(json.loads(body)["text"]).strip()[:MAX_MESSAGE]
            except (ValueError, KeyError, TypeError):
                return self._json({"error": "bad request"}, 400)
            if not text:
                return self._json({"error": "empty message"}, 400)
            self._json({"updates": chat(text, root)})

    return Handler


def make_server(root: Path, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(root))


def serve(root: Path, port: int, open_browser: bool = True) -> None:
    server = make_server(root, port)
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Dashboard: {address}   (press Ctrl+C to stop)")
    if open_browser:
        import webbrowser

        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
