"""Loopback OpenArm viewer. All simulation and GL calls share the HTTP server thread."""

import argparse
import json
import shutil
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .sim_session import SimSession

STATIC = Path(__file__).with_name("static")
FILES = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
}


class ViewerHandler(BaseHTTPRequestHandler):
    timeout = 5

    def log_request(self, *args):
        pass  # The frame stream would otherwise log 30 requests per second.

    def reply(self, kind, data, code=200):
        s = self.server.session
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header(
            "Content-Length", str(data.stat().st_size if isinstance(data, Path) else len(data))
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Tick", str(s.physics.tick))
        self.send_header("X-Backend", s.physics.backend)
        self.send_header("X-Recording", str(int(s.writer is not None)))
        self.end_headers()
        if isinstance(data, Path):
            with data.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)
        else:
            self.wfile.write(data)

    def do_GET(self):
        p = urlsplit(self.path).path
        s = self.server.session
        if p in FILES:
            name, kind = FILES[p]
            self.reply(kind, (STATIC / name).read_bytes())
        elif p == "/frame":
            self.reply("image/jpeg", s.encode(".jpg"))
        elif p == "/status":
            self.reply(
                "application/json",
                json.dumps(
                    {
                        "renderer": s.rig.ctx.info["GL_RENDERER"],
                        "backend": s.physics.backend,
                        "tick": s.physics.tick,
                    }
                ).encode(),
            )
        elif p.startswith("/png/") and (p[5:] in s.images or p[5:] == "all"):
            self.reply("image/png", s.encode(".png", p[5:]))
        else:
            self.send_error(404)

    def do_POST(self):
        # Require JSON so another origin cannot submit controls through a simple form.
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        s = self.server.session
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 1024:
                return self.send_error(413)
            body = json.loads(self.rfile.read(n))
            if self.path == "/step":
                s.step(float(body["arm"]), float(body["jaw"]))
            elif self.path == "/backend":
                s.switch(body["backend"])
            elif self.path == "/bottle":
                s.place_bottle(float(body["x_mm"]), float(body["y_mm"]))
            elif self.path == "/record":
                s.start_recording()
            elif self.path == "/stop":
                return self.reply("video/mp4", s.stop_recording())
            else:
                return self.send_error(404)
        except (ValueError, KeyError, TypeError, ImportError, OSError, RuntimeError) as exc:
            return self.reply("text/plain", str(exc).encode(), 400)
        self.reply("image/jpeg", s.encode(".jpg"))


class ViewerServer(HTTPServer):
    session = None

    def server_close(self):
        super().server_close()
        if self.session is not None:
            self.session.close()
            self.session = None


def create_app(port=8785, backend="pose"):
    """Return a loopback server. Create, serve and close on the GL owner thread."""
    server = ViewerServer(("127.0.0.1", port), ViewerHandler)
    try:
        server.session = SimSession(backend)
    except Exception:
        server.server_close()
        raise
    return server


def serve(port=8785, backend="pose"):
    with create_app(port, backend) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--backend", choices=["pose", "stock", "fast"], default="pose")
    args = parser.parse_args()
    serve(args.port, args.backend)
