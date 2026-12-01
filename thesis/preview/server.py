"""Live preview of the thesis: recompiles main.tex on every save and serves the PDF, with SyncTeX click-to-source.

Usage: python3 server.py [port]   (default 8765). The HTTP endpoints keep their Italian names (/stato, /salva, ...).
"""
import http.server, os, pathlib, subprocess, sys, threading, time, json

ROOT = pathlib.Path(__file__).resolve().parent.parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
EXT = {".tex", ".bib", ".cls", ".pdf", ".png", ".jpg"}
state = {"version": 0, "status": "starting", "log": ""}


def snapshot():
    out = {}
    for p in ROOT.rglob("*"):
        if p.suffix in EXT and p.name != "main.pdf" and "preview" not in p.parts:
            try:
                out[str(p)] = p.stat().st_mtime
            except FileNotFoundError:
                pass
    return out


def build():
    state["status"] = "compiling"
    r = subprocess.run(["tectonic", "-X", "compile", "--synctex", "main.tex"], cwd=ROOT,
                       capture_output=True, text=True)
    errs = [l for l in (r.stdout + r.stderr).splitlines() if "error" in l.lower()]
    state["log"] = "\n".join(errs[-15:])
    state["status"] = "ok" if r.returncode == 0 else "error"
    if r.returncode == 0:
        state["version"] = int((ROOT / "main.pdf").stat().st_mtime * 1000)
    print(time.strftime("%H:%M:%S"), state["status"], flush=True)


_sync = {"mtime": None, "pagine": {}, "input": {}}


def carica_sync():
    import gzip, re
    f = ROOT / "main.synctex.gz"
    if not f.exists():
        return
    m = f.stat().st_mtime
    if _sync["mtime"] == m:
        return
    inp, pagine, cur = {}, {}, None
    rec = re.compile(r"^[hvxkg$(\[](\d+),(\d+):(-?\d+),(-?\d+)")
    with gzip.open(f, "rt", errors="replace") as fh:
        for l in fh:
            if l.startswith("Input:"):
                _, tag, path = l.rstrip("\n").split(":", 2)
                inp[tag] = path
            elif l.startswith("{"):
                cur = int(l[1:]); pagine[cur] = []
            elif l.startswith("}"):
                cur = None
            elif cur is not None:
                r = rec.match(l)
                if r:
                    pagine[cur].append((r.group(1), int(r.group(2)), int(r.group(3)), int(r.group(4))))
    _sync.update(mtime=m, pagine=pagine, input=inp)


def sincro(pagina, x, y):
    carica_sync()
    k = 65536 * 72.27 / 72
    hx, vy = x * k, y * k
    best = None
    for tag, line, h, v in _sync["pagine"].get(pagina, []):
        p = _sync["input"].get(tag, "")
        if not p.endswith(".tex") or line <= 0 or "/figure/" in p:
            continue
        dv = v - vy  # baseline below the clicked point: 0 .. 12 pt
        d = abs(h - hx) / 20 + (abs(dv) if 0 <= dv <= 12 * 65536 else 10 * abs(dv) + 10 ** 7)
        if best is None or d < best[0]:
            best = (d, p, line)
    if not best:
        return None
    try:
        rel = str(pathlib.Path(best[1]).resolve().relative_to(ROOT))
    except ValueError:
        return None
    return {"p": rel, "riga": best[2]}


def watcher():
    last = None
    while True:
        snap = snapshot()
        if snap != last:
            last = snap
            build()
        time.sleep(1)


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def allowed(self):
        """Only this page may talk to the server: reject foreign hosts (DNS rebinding) and cross-site requests (CSRF)."""
        hosts = (f"localhost:{PORT}", f"127.0.0.1:{PORT}")
        origin = self.headers.get("Origin")
        if (self.headers.get("Host") in hosts and (origin is None or origin in tuple("http://" + h for h in hosts))
                and self.headers.get("Sec-Fetch-Site", "none") in ("none", "same-origin")):
            return True
        self.send_error(403); return False

    def do_GET(self):
        if not self.allowed(): return
        if self.path.startswith("/stato"):
            b = json.dumps(state).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)
            return
        if self.path.startswith("/elenco"):
            fl = sorted([p for p in ROOT.rglob("*") if p.suffix in (".tex", ".bib", ".cls", ".py")
                         and "preview" not in p.parts and not any(x.startswith(".") for x in p.parts)],
                        key=lambda p: str(p))
            b = json.dumps([{"p": str(p.relative_to(ROOT)), "t": p.stat().st_mtime} for p in fl]).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b); return
        if self.path.startswith("/sincro?"):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            r = sincro(int(q["pagina"][0]), float(q["x"][0]), float(q["y"][0]))
            b = json.dumps(r).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b); return
        if self.path.startswith("/sorgente?p="):
            from urllib.parse import unquote
            p = (ROOT / unquote(self.path.split("=", 1)[1])).resolve()
            if ROOT not in p.parents or not p.is_file():
                self.send_error(404); return
            b = p.read_bytes()
            self.send_response(200); self.send_header("Content-Type", "text/plain; charset=utf-8"); self.end_headers()
            self.wfile.write(b); return
        if self.path in ("/", "/index.html"):
            self.path = "/preview/preview.html"
        return super().do_GET()


    def do_HEAD(self):
        if self.allowed(): super().do_HEAD()

    def do_POST(self):
        if not self.allowed(): return
        from urllib.parse import unquote
        n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n)
        if self.path.startswith("/salva?p="):
            p = (ROOT / unquote(self.path.split("=", 1)[1])).resolve()
            if ROOT not in p.parents or p.suffix not in (".tex", ".bib") or not p.is_file():
                self.send_error(403); return
            p.write_bytes(body)
            b = json.dumps({"t": p.stat().st_mtime}).encode()
        elif self.path.startswith("/compila"):
            threading.Thread(target=build, daemon=True).start(); b = b"{}"
        else:
            self.send_error(404); return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=watcher, daemon=True).start()
    print(f"Preview at http://localhost:{PORT}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
