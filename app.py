"""Flask web application for Speech Emotion Recognition (RAVDESS educational demo)."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

# Keep CPU and temp footprint safe for 512 MB Render free web service
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from ser.features import AudioValidationError
from ser.inference import (
    DEFAULT_MODEL,
    EMOTION_META,
    MODEL_NAMES,
    ModelManager,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
REPO_URL = "https://github.com/furydarkknight/CodeAlpha_Emotion_Recognition"


class InMemoryRateLimiter:
    """Simple thread-safe sliding-window rate limiter per client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0


def create_app(warmup: bool = True) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # Hard cap above 10 MB so 10-16 MB yields 400
    app.config["RATE_LIMIT_ENABLED"] = True
    app.config["JSON_SORT_KEYS"] = False

    manager = ModelManager(models_dir=MODELS_DIR, reports_dir=REPORTS_DIR)
    manager.load_default(warmup=warmup)
    app.extensions["ser_manager"] = manager
    limiter = InMemoryRateLimiter(max_requests=60, window_seconds=60)

    @app.context_processor
    def inject_globals() -> dict:
        return {
            "repo_url": REPO_URL,
            "emotion_meta": EMOTION_META,
            "default_model": DEFAULT_MODEL,
        }

    @app.before_request
    def apply_rate_limit():
        if not app.config.get("RATE_LIMIT_ENABLED", True):
            return None
        if request.path.startswith("/api/"):
            forwarded = request.headers.get("X-Forwarded-For", "")
            client_ip = forwarded.split(",")[0].strip() if forwarded else (request.remote_addr or "local")
            allowed, retry_after = limiter.allow(client_ip)
            if not allowed:
                return (
                    jsonify(
                        {
                            "error": "Too many requests. Please wait a moment before analysing another clip.",
                            "retry_after": retry_after,
                        }
                    ),
                    429,
                    {"Retry-After": str(retry_after)},
                )
        return None

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "microphone=(self)")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self';",
        )
        return response

    def _read_uploaded_audio() -> bytes:
        if "audio" not in request.files:
            raise AudioValidationError("Missing 'audio' file field in multipart form data.")
        file_storage = request.files["audio"]
        if not file_storage or not file_storage.filename:
            raise AudioValidationError("No audio file selected.")
        return file_storage.read()

    # -------------------- Page Routes --------------------

    @app.get("/")
    def index():
        return render_template("index.html", active_page="home")

    @app.get("/challenge")
    def challenge():
        return render_template("challenge.html", active_page="challenge")

    @app.get("/model-info")
    def model_info_page():
        info = manager.get_model_info()
        return render_template("model_info.html", active_page="model_info", info=info)

    @app.get("/about")
    def about():
        return render_template("about.html", active_page="about")

    # -------------------- API Routes --------------------

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "models_available": list(MODEL_NAMES),
                "default_model": DEFAULT_MODEL,
                "loaded": manager.loaded_models(),
            }
        )

    @app.get("/api/model-info")
    def api_model_info():
        return jsonify(manager.get_model_info())

    @app.post("/api/predict")
    def api_predict():
        raw_bytes = _read_uploaded_audio()
        model_name = (request.form.get("model") or DEFAULT_MODEL).strip().lower()
        result = manager.predict(raw_bytes, model_name=model_name)
        return jsonify(result)

    @app.post("/api/predict/compare")
    def api_predict_compare():
        raw_bytes = _read_uploaded_audio()
        result = manager.compare(raw_bytes)
        return jsonify(result)

    @app.post("/api/visualize")
    def api_visualize():
        raw_bytes = _read_uploaded_audio()
        result = manager.visualize(raw_bytes)
        return jsonify(result)

    # -------------------- Error Handlers --------------------

    @app.errorhandler(AudioValidationError)
    def handle_audio_validation_error(err: AudioValidationError):
        return jsonify({"error": str(err)}), 400

    @app.errorhandler(ValueError)
    def handle_value_error(err: ValueError):
        return jsonify({"error": str(err)}), 400

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        return jsonify({"error": "Audio file exceeds the 10 MB upload limit."}), 400

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        return render_template("404.html", active_page=""), 404

    @app.errorhandler(Exception)
    def handle_unexpected_error(err: Exception):
        if isinstance(err, HTTPException):
            if request.path.startswith("/api/"):
                return jsonify({"error": err.description}), err.code
            return err
        app.logger.exception("Unhandled server error on %s", request.path)
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error while processing request."}), 500
        return render_template("404.html", active_page="", error_title="Server Error"), 500

    return app


app = create_app(warmup=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
