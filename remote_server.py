"""Small loopback HTTP adapter. The Qt thread owns all training and snapshots."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from html import escape
import json
from pathlib import Path
import queue
import secrets
import threading

from product_info import APP_DISPLAY_NAME


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(4)
        super().setup()

    def log_message(self, *args):
        pass

    def reply(self, status, value, mime="application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        service = self.server.service
        if (self.headers.get("Host") != service.host
                or self.headers.get("Origin", service.url) != service.url):
            self.reply(403, {})
            return False
        if self.path.startswith("/api/"):
            auth = self.headers.get("Authorization", "").encode()
            if not secrets.compare_digest(auth, ("Bearer " + service.token).encode()):
                self.reply(401, {})
                return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        service = self.server.service
        if self.path in service.assets:
            self.reply(200, *service.assets[self.path])
        elif self.path == "/api/state":
            self.reply(200, service.state)
        else:
            self.reply(404, {})

    def do_POST(self):
        if not self.allowed():
            return
        if self.path not in ("/api/start", "/api/stop"):
            self.reply(404, {})
            return
        service = self.server.service
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 256 or self.headers.get_content_type() != "application/json":
                raise ValueError
            command = json.loads(self.rfile.read(size))
            start = self.path == "/api/start"
            if not isinstance(command, dict) or set(command) != ({"nonce", "epochs"} if start else {"nonce"}):
                raise ValueError
            if start and (type(command["epochs"]) is not int or not 1 <= command["epochs"] <= 1000):
                raise ValueError
        except (ValueError, RecursionError):
            self.reply(400, {})
            return
        state = service.state
        if not state.get("canStart" if start else "canStop") or command["nonce"] != state.get("nonce"):
            self.reply(409, {})
            return
        try:
            service.commands.put_nowait(command)
        except queue.Full:
            self.reply(409, {})
            return
        self.reply(202, {"queued": True})


class Service:
    def __init__(self, port):
        self.state = {}
        self.commands = queue.Queue(maxsize=1)
        self.token = secrets.token_urlsafe(32)
        self.assets = {}
        for file, mime in [("index.html", "text/html"), ("app.js", "text/javascript"), ("app.css", "text/css"),
                           ("logo.svg", "image/svg+xml"), ("themes.json", "application/json")]:
            path = Path(__file__).with_name("web_console") / file
            content = path.read_bytes()
            if file == "index.html":
                content = content.replace(b"{{APP_DISPLAY_NAME}}", escape(APP_DISPLAY_NAME).encode())
            self.assets["/" if file == "index.html" else "/" + file] = (content, mime)
        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.host = "127.0.0.1:" + str(self.http.server_port)
        self.url = "http://" + self.host
        self.http.service = self
        self.thread = threading.Thread(target=self.http.serve_forever, args=(.05,), daemon=True)
        self.thread.start()

    def close(self):
        self.state = {}
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
