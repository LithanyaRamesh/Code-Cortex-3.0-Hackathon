"""
MailShield AI — Environment-Configurable Static Frontend Server.

Serves `frontend/index.html` and dynamically injects `window.MAILSHIELD_API_BASE`
at `/config.js` from environment variables:
- MAILSHIELD_API_BASE (e.g. http://127.0.0.1:8001)
- MAILSHIELD_BACKEND_HOST (default: 127.0.0.1)
- MAILSHIELD_BACKEND_PORT (default: 8001)
- MAILSHIELD_FRONTEND_PORT (default: 3000)
"""
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os


def resolve_api_base() -> str:
    explicit = os.environ.get("MAILSHIELD_API_BASE", "").strip()
    if explicit:
        return explicit.rstrip("/")
    host = os.environ.get("MAILSHIELD_BACKEND_HOST", "127.0.0.1").strip()
    port = os.environ.get("MAILSHIELD_BACKEND_PORT", "8001").strip()
    return f"http://{host}:{port}"


class MailShieldFrontendHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]
        if path_only == "/config.js":
            api_base = resolve_api_base()
            payload = f"window.MAILSHIELD_API_BASE = {json.dumps(api_base)};\n".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path_only == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()


def main():
    frontend_dir = os.path.dirname(os.path.abspath(__file__))
    port = int(os.environ.get("MAILSHIELD_FRONTEND_PORT", "3000"))
    host = os.environ.get("MAILSHIELD_FRONTEND_HOST", "127.0.0.1")
    handler = functools.partial(MailShieldFrontendHandler, directory=frontend_dir)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"MailShield AI Frontend serving on http://{host}:{port} -> API_BASE={resolve_api_base()}")
    server.serve_forever()


if __name__ == "__main__":
    main()
