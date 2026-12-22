#!/usr/bin/env python3
"""Zero-dependency local web server for testing flag_model.keras in a browser."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Support running as either `python app/server.py` or `python -m app.server`.
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.predictor import DEFAULT_LABELS_PATH, DEFAULT_MODEL_PATH, FlagPredictor  # noqa: E402

INDEX_HTML_PATH = APP_DIR / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def make_handler(predictor: FlagPredictor, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    predict_lock = threading.Lock()

    class FlagHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "img_size": predictor.img_size,
                        "labels": predictor.labels,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return

            if content_length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty upload body."})
                return
            if content_length > MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": "Image exceeds the 10 MB upload limit."},
                )
                return

            body = self.rfile.read(content_length)
            start = time.perf_counter()
            try:
                with predict_lock:
                    predictions = predictor.predict_bytes(body, top_k=5)
            except Exception:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Could not decode image. Please upload a valid PNG, JPG, or WebP file."},
                )
                return

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._send_json(
                HTTPStatus.OK,
                {
                    "predictions": predictions,
                    "elapsed_ms": round(elapsed_ms, 1),
                },
            )

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            print(f"[{self.address_string()}] {format % args}")

    return FlagHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Flag Recognizer local web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to Keras model file (default: flag_model.keras).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="Path to labels JSON file (default: labels.json).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not INDEX_HTML_PATH.exists():
        print(f"Error: Missing UI file '{INDEX_HTML_PATH}'.", file=sys.stderr)
        return 1

    print(f"Loading model '{args.model}'...")
    predictor = FlagPredictor(model_path=args.model, labels_path=args.labels)
    html_bytes = INDEX_HTML_PATH.read_bytes()

    handler = make_handler(predictor, html_bytes)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Flag Recognizer ready at {url} ({len(predictor.labels)} classes). Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
