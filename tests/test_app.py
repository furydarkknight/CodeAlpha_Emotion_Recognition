"""Flask routes, API contract, error handling, and latency tests."""

import io
import time

import numpy as np
import pytest
import soundfile as sf

from app import create_app


def _synthetic_wav(duration: float = 3.0, sr: int = 22050) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    y = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    app = create_app(warmup=True)
    app.config["TESTING"] = True
    app.config["RATE_LIMIT_ENABLED"] = False
    with app.test_client() as test_client:
        yield test_client


def test_pages_and_404(client):
    for path in ("/", "/challenge", "/model-info", "/about"):
        resp = client.get(path)
        assert resp.status_code == 200, f"Expected 200 for {path}, got {resp.status_code}"

    resp_404 = client.get("/does-not-exist-xyz")
    assert resp_404.status_code == 404

    resp_api_404 = client.get("/api/does-not-exist")
    assert resp_api_404.status_code == 404
    assert resp_api_404.is_json


def test_health_and_model_info(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["default_model"] == "cnn_lstm"
    assert set(data["models_available"]) == {"cnn", "lstm", "cnn_lstm"}
    assert "cnn_lstm" in data["loaded"]

    info_resp = client.get("/api/model-info")
    assert info_resp.status_code == 200
    info = info_resp.get_json()
    assert len(info["labels"]) == 8
    assert set(info["models"].keys()) == {"cnn", "lstm", "cnn_lstm"}
    assert "best.pt" not in str(info)
    assert "C:\\" not in str(info)


def test_predict_single_models_ensemble_and_latency(client):
    wav = _synthetic_wav(duration=3.0)

    for model_name in ("cnn_lstm", "cnn", "lstm", "ensemble"):
        t0 = time.perf_counter()
        resp = client.post(
            "/api/predict",
            data={"audio": (io.BytesIO(wav), "sample.wav"), "model": model_name},
            content_type="multipart/form-data",
        )
        elapsed = time.perf_counter() - t0
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["model"] == model_name
        assert len(payload["probabilities"]) == 8
        total_p = sum(payload["probabilities"].values())
        assert abs(total_p - 1.0) < 0.01
        assert len(payload["top3"]) == 3
        assert isinstance(payload["unsure"], bool)
        assert len(payload["timeline"]) >= 1
        assert "disclaimer" in payload
        assert elapsed < 3.0, f"{model_name} took {elapsed:.2f}s (>3s)"


def test_predict_timeline_for_longer_audio(client):
    wav = _synthetic_wav(duration=5.0)
    resp = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(wav), "long.wav"), "model": "cnn_lstm"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["window_count"] >= 3
    assert len(payload["timeline"]) == payload["window_count"]


def test_compare_and_visualize(client):
    wav = _synthetic_wav(duration=2.5)
    cmp_resp = client.post(
        "/api/predict/compare",
        data={"audio": (io.BytesIO(wav), "sample.wav")},
        content_type="multipart/form-data",
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.get_json()
    assert set(cmp_data["models"].keys()) == {"cnn", "lstm", "cnn_lstm"}
    assert "ensemble" in cmp_data
    assert 1 <= cmp_data["agreement"]["count"] <= 3

    viz_resp = client.post(
        "/api/visualize",
        data={"audio": (io.BytesIO(wav), "sample.wav")},
        content_type="multipart/form-data",
    )
    assert viz_resp.status_code == 200
    viz = viz_resp.get_json()
    assert len(viz["waveform"]["min"]) > 10
    assert len(viz["mel_spectrogram"]["data"]) > 10
    assert len(viz["mfcc"]["data"]) == 40
    assert len(viz["delta"]["data"]) == 40


def test_invalid_inputs_return_400(client):
    # Missing file
    r1 = client.post("/api/predict", data={"model": "cnn_lstm"}, content_type="multipart/form-data")
    assert r1.status_code == 400

    # Text file renamed .wav
    r2 = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(b"hello world text"), "fake.wav")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400

    # Empty file
    r3 = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(b""), "empty.wav")},
        content_type="multipart/form-data",
    )
    assert r3.status_code == 400

    # > 10 MB file
    oversized = b"RIFF" + b"\x00" * (10 * 1024 * 1024 + 512)
    r4 = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(oversized), "huge.wav")},
        content_type="multipart/form-data",
    )
    assert r4.status_code == 400

    # > 30 s WAV
    long_wav = _synthetic_wav(duration=31.0)
    r5 = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(long_wav), "toolong.wav")},
        content_type="multipart/form-data",
    )
    assert r5.status_code == 400

    # Silence WAV
    silence = np.zeros(22050 * 2, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, silence, 22050, format="WAV", subtype="PCM_16")
    r6 = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(buf.getvalue()), "silence.wav")},
        content_type="multipart/form-data",
    )
    assert r6.status_code == 400

    # Invalid model param
    valid_wav = _synthetic_wav(duration=1.5)
    r7 = client.post(
        "/api/predict",
        data={"audio": (io.BytesIO(valid_wav), "ok.wav"), "model": "transformer"},
        content_type="multipart/form-data",
    )
    assert r7.status_code == 400
