"""Local Voidseek explorer. Uploaded structures stay in memory on this machine."""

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

from prepare import chains, prepare
from voidseek import Predictor, featurize

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/app.css": ("web/app.css", "text/css"),
    "/app.js": ("web/app.js", "text/javascript"),
}
LIMIT = 5 * 1024 * 1024


def analyze(net, control, raw, experimental):
    """Compute two trained readouts on the same geometry, showing true graph indices."""
    graph, seq = featurize(raw, experimental=experimental, inspect_wall=True)
    logits, centers = net.predict_graph(graph)
    baseline, _ = control.predict_graph(graph)
    return dict(
        sequence=seq,
        xyz=graph.x.tolist(),
        logits=logits.tolist(),
        static=baseline.tolist(),
        tokens=graph.q.tolist(),
        centers=centers.tolist(),
        incoming=graph.I.tolist(),
        outgoing=graph.j.tolist(),
        wall=graph.wall_indices.tolist(),
        atoms=dict(
            xyz=graph.atom_xyz.tolist(),
            residue=graph.atom_residue.tolist(),
            name=graph.atom_names,
            element=graph.elements,
        ),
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
            return self.send(403, {"error": "Use the local address shown in your terminal."})
        path = urlsplit(self.path).path
        if path not in ASSETS:
            return self.send(404, {"error": "Not found"})
        name, kind = ASSETS[path]
        self.send(200, (ROOT / name).read_bytes(), kind)

    def do_POST(self):
        if not self.trusted() or self.headers.get("X-Voidseek") != "local":
            return self.send(403, {"error": "Only local requests are allowed."})
        if self.path not in ("/predict", "/demo", "/import"):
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
                (ROOT / "examples" / "Q7WY78.pdb").read_text() if demo else body.decode("utf-8")
            )
            if self.path == "/import":
                choices = chains(raw)
                requested = self.headers.get("X-Chain")
                if requested is None and len(choices) > 1:
                    return self.send(200, {"choices": choices})
                chain = prepare(raw, " " if requested == "_" else requested)
                raw = chain.pdb
            with self.server.lock:
                result = analyze(
                    self.server.predictor,
                    self.server.control,
                    raw,
                    not demo and self.headers.get("X-Source") == "experimental",
                )
            if self.path == "/import":
                result.update(chain=chain.name, numbers=chain.numbers)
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
    server.control = Predictor("static")
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8710)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    with create_server(args.port) as srv:
        url = "http://127.0.0.1:" + str(srv.server_port) + "/"
        print("Voidseek is running at", url, "  (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
