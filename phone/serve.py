"""The phone page on the home server: serves this folder's index.html and passes photos on to the PC with the GPU. Stores nothing.
serve.py PORT http://PC:PORT"""
import sys, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
PAGE, PC = Path(__file__).with_name("index.html"), sys.argv[2].rstrip("/")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def send(self, code, kind, b): self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def ask(self, path, data=None, wait=15):
        h = {k: v for k, v in self.headers.items() if k.lower().startswith("x-") and not k.lower().startswith("x-forwarded")}
        try:
            with urllib.request.urlopen(urllib.request.Request(PC + path, data, h), timeout=wait) as r: self.send(r.status, "application/json", r.read())
        except urllib.error.HTTPError as e: self.send(e.code, "application/json", e.read())
        except OSError: self.send(502, "application/json", b'{"error":"The PC with the GPU is not answering"}')

    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/")
        self.ask("/health", wait=4) if p.endswith("/health") else self.send(200, "text/html; charset=utf-8", PAGE.read_bytes()) if p in ("", "/vps") else self.send(404, "text/plain", b"not found")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not self.path.endswith("/locate") or not 0 < n < 8_000_000: self.close_connection = True; return self.send(400, "application/json", b'{"error":"bad request"}')
        self.ask("/locate", self.rfile.read(n))


ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), Handler).serve_forever()
