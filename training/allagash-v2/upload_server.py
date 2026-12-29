"""Tiny upload receiver for moving local data and adapters to the pod over its proxy.

Not part of the model; bound to 0.0.0.0:8000 only on the temporary training pod.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
import os

ROOT = Path("/workspace/uploads")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_PUT(self):
        path = Path(unquote(urlsplit(self.path).path).lstrip("/"))
        target = (ROOT / path).resolve()
        if ROOT.resolve() not in target.parents:
            self.send_error(400)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        length = int(self.headers.get("Content-Length") or "0")
        remaining = length
        with open(target, "wb") as handle:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                remaining -= len(chunk)
        self.send_response(201)
        self.end_headers()
        self.wfile.write(b"ok\n")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    server.serve_forever()
