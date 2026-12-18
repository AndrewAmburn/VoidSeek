"""Local VoidSeek explorer. Uploaded structures stay in memory on this machine."""

import argparse
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

if __name__ == "__main__":
    for var in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[var] = "1"

from voidseek import Predictor

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/app.css": ("web/app.css", "text/css"),
    "/app.js": ("web/app.js", "text/javascript"),
}
LIMIT = 5 * 1024 * 1024


def analyze(net, raw, experimental):
    """Make the CA positions and residue indexes match the inference filter."""
    seq, s, c, q = net.predict(raw, experimental=experimental)
    ca = [
        [float(line[j : j + 8]) for j in (30, 38, 46)]
        for line in raw.splitlines()
        if line.startswith("ATOM  ")
        and line[12:16].strip() == "CA"
        and line[16] in " A1"
        and line[76:78].strip() not in ("D", "H")
        and float(line[54:60]) >= 0.5
    ]
    if len(ca) != len(seq):
        raise ValueError("Could not map all alpha carbons to protein positions")
    return dict(
        sequence=seq, xyz=ca, logits=s.tolist(), tokens=q.tolist(), centers=c.tolist()
    )


class Viewer(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, *args):
        pass

    def send(self, status, payload, kind="application/json"):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(payload)

    def trusted(self):
        host = "127.0.0.1:" + str(self.server.server_port)
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def do_GET(self):
        if not self.trusted():
            return self.send(
                403, {"error": "Use the local address shown in your terminal."}
            )
        path = urlsplit(self.path).path
        if path not in ASSETS:
            return self.send(404, {"error": "Not found"})
        name, kind = ASSETS[path]
        self.send(200, (ROOT / name).read_bytes(), kind)

    def do_POST(self):
        if not self.trusted() or self.headers.get("X-VoidSeek") != "local":
            return self.send(403, {"error": "Only local requests are allowed."})
        if self.path not in ("/predict", "/demo"):
            return self.send(404, {"error": "Unknown analysis"})
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= length <= LIMIT:
                return self.send(413, {"error": "Choose a PDB file under 5 MB."})
            if self.headers.get_content_type() != "text/plain":
                return self.send(415, {"error": "Expected a text PDB file."})
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete upload")
            demo = self.path == "/demo"
            raw = (
                (ROOT / "examples" / "Q7WY78.pdb").read_text()
                if demo
                else body.decode("utf-8")
            )
            with self.server.lock:
                result = analyze(
                    self.server.predictor,
                    raw,
                    not demo and self.headers.get("X-Source") == "experimental",
                )
        except (
            ValueError,
            RuntimeError,
            IndexError,
            OverflowError,
            ArithmeticError,
        ) as exc:
            msg = (
                str(exc).splitlines()[0][:165]
                if isinstance(exc, ValueError) and str(exc)
                else "Could not build a graph. Check the protein coordinates."
            )
            return self.send(422, {"error": msg})
        self.send(200, result)


def create_server(port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Viewer)
    server.lock = threading.Lock()
    server.predictor = Predictor()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8710)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with create_server(args.port) as srv:
        url = "http://127.0.0.1:" + str(srv.server_port) + "/"
        print("VoidSeek is running at", url, "  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
