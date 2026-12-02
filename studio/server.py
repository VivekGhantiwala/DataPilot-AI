"""Local-only Studio server. Uploaded data lives only for the duration of a request."""

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from studio.analysis import compare_models, load_data, model_bytes, predict_row, prepare_data, profile
from studio.ask import ask as ask_question, run_existing
from studio.export_code import export as export_code
from studio.llm import LLMError, LLMUnavailable, status as llm_status

STATIC = Path(__file__).parent / "static"
MAX_BODY = 12 * 1024 * 1024
MODEL_LOCK = threading.Lock()
PREPROCESS_LOCK = threading.Lock()
ASK_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json; charset=utf-8", filename=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self.reply(200, {"status": "ok"})
        if path == "/api/llm":
            # Configuration health only: the key itself never leaves the server.
            return self.reply(200, llm_status())
        if path == "/api/demo":
            try:
                return self.reply(200, profile(load_data({})))
            except Exception:
                logging.exception("Studio demo request failed")
                return self.reply(500, {"error": "The sample dataset could not be prepared."})
        assets = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/select.js": ("select.js", "text/javascript; charset=utf-8"),
                  "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                  "/favicon.svg": ("favicon.svg", "image/svg+xml")}
        if path not in assets:
            return self.reply(404, {"error": "Page not found."})
        # A listed-but-absent asset must 404 rather than drop the connection.
        try:
            body = (STATIC / assets[path][0]).read_bytes()
        except OSError:
            return self.reply(404, {"error": "Page not found."})
        self.reply(200, body, assets[path][1])

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/analyze", "/api/models", "/api/preprocess", "/api/export",
                        "/api/predict", "/api/model", "/api/ask", "/api/ask/run"):
            return self.reply(404, {"error": "Endpoint not found."})
        # No cross-origin API access to a user's local analysis process.
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.reply(403, {"error": "Cross-origin requests are not allowed."})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Send application/json."})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"error": "Choose a CSV under 8 MB."})
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            # Scoring and download use the model already cached in memory; no CSV.
            if path == "/api/predict":
                return self.reply(200, predict_row(payload.get("modelId"), payload.get("row")))
            if path == "/api/model":
                body = model_bytes(payload.get("modelId"))
                return self.reply(200, body, "application/octet-stream", "datapilot-model.joblib")
            df = load_data(payload)
            if path == "/api/ask":
                if not ASK_LOCK.acquire(blocking=False):
                    return self.reply(429, {"error": "An answer is already being written. Give it a moment."})
                try:
                    result = ask_question(df, payload.get("question"), payload.get("history"))
                except LLMUnavailable as exc:
                    return self.reply(503, {"error": str(exc)})
                except LLMError as exc:
                    return self.reply(502, {"error": str(exc)})
                finally:
                    ASK_LOCK.release()
            elif path == "/api/ask/run":
                if not ASK_LOCK.acquire(blocking=False):
                    return self.reply(429, {"error": "An answer is already being written. Give it a moment."})
                try:
                    result = run_existing(df, payload.get("code"))
                finally:
                    ASK_LOCK.release()
            elif path == "/api/models":
                if not MODEL_LOCK.acquire(blocking=False):
                    return self.reply(429, {"error": "A model comparison is already running. Try again shortly."})
                try:
                    result = compare_models(df, payload.get("target"), payload.get("task", "auto"))
                finally:
                    MODEL_LOCK.release()
            elif path == "/api/preprocess":
                if not PREPROCESS_LOCK.acquire(blocking=False):
                    return self.reply(429, {"error": "A preprocessing pass is already running. Try again shortly."})
                try:
                    result = prepare_data(df, payload)
                finally:
                    PREPROCESS_LOCK.release()
            elif path == "/api/export":
                # Read-only: it re-runs the configured pass to measure it, and
                # changes nothing on the server, so it needs no lock.
                result = export_code(payload, df)
            else:
                result = profile(df, payload)
            self.reply(200, result)
        except (ValueError, TypeError, KeyError) as exc:
            self.reply(400, {"error": str(exc)})
        except Exception:
            logging.exception("Studio request failed")
            self.reply(500, {"error": "Analysis could not finish. Check your dataset and try again."})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Launch DataPilot Studio locally")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"DataPilot Studio is ready at http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
