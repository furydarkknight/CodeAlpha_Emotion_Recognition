# VoxSense SER — Emotion Recognition from Speech

[![Python 3.12](https://img.shields.io/badge/Python-3.12.7-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.6.0%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1.3-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Render](https://img.shields.io/badge/Deploy-Render%20Free-46E3B7?logo=render&logoColor=black)](render.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **CodeAlpha Machine Learning Internship — Task 2: Emotion Recognition from Speech**  
> An honest, educational, browser-first Speech Emotion Recognition (SER) web app powered by **PyTorch** (CNN, BiLSTM, CNN-BiLSTM) and **Librosa** MFCC signal processing, trained on the **RAVDESS** acted emotional speech dataset.

---

## Important Educational & Ethical Disclaimer

- **Acted speech only:** The models were trained on **RAVDESS** (24 North-American English actors reading scripted neutral sentences in 8 acted emotions).
- **Realistic accuracy:** Speaker-independent test accuracy is **50.8%–57.9%** (random chance across 8 classes = **12.5%**).
- **Not a truth detector:** Outputs represent *model acoustic pattern confidence*, **not** a person's real feelings or mental state. **Never** use this application for hiring, surveillance, mental-health screening, legal, or safety decisions.
- **Zero-storage privacy:** All audio is decoded and resampled in your browser, processed strictly in server RAM, and immediately discarded. Nothing is written to disk, logged, or sent to third parties.

---

## Screenshots

| Speech Analyser (Light Mode) | 3-Model Comparison (Dark Mode) | Honest Model Info & Metrics |
|---|---|---|
| ![Analyser Desktop](docs/screenshots/analyser_desktop.png) | ![Compare Models Dark](docs/screenshots/compare_dark.png) | ![Model Info](docs/screenshots/model_info.png) |

---

## Features

### Core Audio & Inference
- **Live Microphone Recording:** Real-time `<canvas>` waveform + input level meter, 30-second cap, record/stop/re-record, and friendly error handling for denied permissions, missing microphones, or non-HTTPS contexts.
- **Drag-and-Drop / File Upload:** Supports `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, and `.webm` with instant audio playback before analysis.
- **Client-Side Browser Resampling (No FFmpeg Required):** Uses the Web Audio API (`decodeAudioData` + `OfflineAudioContext`) to downmix to mono, resample to **22,050 Hz**, and encode **16-bit PCM WAV** directly in the browser before upload.
- **Strict Server Validation:** Rejects empty, corrupted, non-audio, silent, `< 0.5 s`, `> 30 s`, or `> 10 MB` payloads with clear HTTP `400` JSON errors.

### Unique Capabilities
1. **Model Selector & Side-by-Side Comparison:** Switch between **CNN-BiLSTM** (default), **2D CNN**, **BiLSTM + Attention**, and **Ensemble (average of all 3)** — or run **Compare All 3 Models** with an Agreement Meter (`"3/3 models agree"`).
2. **Sliding-Window Emotion Timeline:** Clips longer than 3.0 s are segmented into overlapping 3.0 s windows (1.0 s hop) to visualize how predicted emotions shift over time alongside the averaged overall confidence.
3. **"See What the Model Sees":** Interactive Canvas visualizations of the trimmed **Waveform**, **128-band Mel-Spectrogram (dB)**, and **40 MFCCs + Δ MFCCs** with educational captions.
4. **Emotion Acting Challenge (`/challenge`):** Prompts you with a random target emotion and neutral sentence (e.g., *"Kids are talking by the door."*) and tracks your streak in `localStorage`.
5. **Export & Local History:** Download a generated **PNG Result Card**, **Print / Save PDF**, **Copy Summary**, and review or diff your last 10 browser-only analyses (`localStorage`).
6. **Accessible Dark / Light UI:** Respects `prefers-color-scheme` and `prefers-reduced-motion`, keyboard navigable, responsive from `360px` mobile to desktop.

---

## Tech Stack

- **ML & Audio:** PyTorch (`2.6.0+cpu`), Librosa (`1.0.1`), SoundFile (`0.14.0`), NumPy (`2.5.5`)
- **Backend:** Python `3.12.7`, Flask (`3.1.3`), Gunicorn (`27.0.1`)
- **Frontend:** Jinja2 templates, Vanilla JS, Custom CSS, Web Audio API, HTML5 Canvas (zero build step, zero external CDN dependencies)

---

## Signal Processing & Model Pipeline

```mermaid
flowchart LR
    A["Browser Mic / Audio File"] --> B["Web Audio API: Mono 22,050 Hz 16-bit WAV"]
    B --> C["Server Validation: Size ≤10MB, 0.5–30s, Non-Silent"]
    C --> D["Librosa Trim (-30 dB) & 3.0s Windowing (1s hop)"]
    D --> E["40 MFCCs + Δ + ΔΔ → (3, 40, 130) Tensor"]
    E --> F["Per-Channel/Coeff Normalization (Saved Mean/Std)"]
    F --> G["CNN / BiLSTM+Attn / CNN-BiLSTM"]
    G --> H["Softmax Probabilities (8 Emotions) + Unsure Check"]
```

### Calibrated "Unsure" Thresholds
Because 8-class random chance is **12.5%**, the app flags a prediction as **`Unsure`** whenever either condition holds:
- **Low top confidence:** `top1_probability < 0.35` (`35%`)
- **Ambiguous top-2 margin:** `(top1_probability - top2_probability) < 0.10` (`10%`)

---

## Dataset & Honest Model Summary

Evaluated on a **speaker-independent RAVDESS split** across 24 speakers (**240 test clips**, 8 classes, chance = **12.5%**):

| Model | Test Accuracy | Macro-F1 | Final Train Acc | Best Val Acc | Key Finding |
|---|---:|---:|---:|---:|---|
| **CNN-BiLSTM (Default)** | **52.50%** | **0.5328** | 92.7% | 62.9% | Best macro-F1; balanced predictions across all 8 emotions |
| **2D CNN** | **57.92%** | 0.5324 | 64.9% | 62.5% | **0.000 precision/recall/F1 on `happy`** (collapsed class) |
| **BiLSTM + Attention** | 50.83% | 0.4951 | 99.7% | 56.7% | Severe overfitting (memorizes training speakers) |

### Known Limitations
- **Acted studio speech:** Trained only on scripted RAVDESS recordings; real conversational speech differs significantly.
- **Single dataset:** TESS and EMO-DB were not included during training.
- **Demographic & hardware bias:** North-American English actors in controlled studio acoustics; accents, languages, and laptop/phone mics degrade accuracy.
- **Label nuance:** `calm` vs `neutral` is a RAVDESS-specific distinction.
- **Noise sensitivity:** Background noise or overlapping voices strongly distort MFCCs.

---

## API Documentation

### `GET /health`
Returns service readiness and currently cached models (only `cnn_lstm` is loaded at startup to stay under 512 MB RAM; `cnn` and `lstm` lazy-load on first use).
```bash
curl http://127.0.0.1:5000/health
```

### `GET /api/model-info`
Returns feature config, labels, uncertainty thresholds, and parsed `report.txt` + `history.json` metrics.
```bash
curl http://127.0.0.1:5000/api/model-info
```

### `POST /api/predict`
Run single-model (`cnn_lstm`, `cnn`, `lstm`) or 3-model `ensemble` inference on a WAV/FLAC/OGG upload.
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "audio=@sample.wav" \
  -F "model=cnn_lstm"
```

### `POST /api/predict/compare`
Run all 3 models + ensemble and return the agreement meter.
```bash
curl -X POST http://127.0.0.1:5000/api/predict/compare \
  -F "audio=@sample.wav"
```

### `POST /api/visualize`
Return downsampled waveform envelope, 128-band Mel-spectrogram (dB), and 40 MFCC + Δ arrays.
```bash
curl -X POST http://127.0.0.1:5000/api/visualize \
  -F "audio=@sample.wav"
```

---

## Local Setup & Tests

```bash
git clone https://github.com/furydarkknight/CodeAlpha_Emotion_Recognition.git
cd CodeAlpha_Emotion_Recognition

python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

pip install -r requirements-dev.txt
python app.py
```

Run the unit and integration test suite:
```bash
pytest -v
```

### Measured Resource Footprint (Python 3.12.7 CPU)
- **Startup RSS** (`cnn_lstm` + Librosa/Numba warmup): **~283 MB**
- **Peak RSS** (all 3 models loaded + `/api/predict/compare` + `/api/visualize`): **~309 MB** (fits comfortably within Render free tier's **512 MB** limit)
- **Inference Latency** (3-s clip on CPU): **~70 ms** steady-state (`~484 ms` on very first request; `< 110 ms` for 3-model compare)

---

## Deploy on Render

### Option A: Render Blueprint (`render.yaml`)
1. Push this repo to GitHub (`main` branch).
2. In the [Render Dashboard](https://dashboard.render.com/), click **New +** → **Blueprint**.
3. Connect `furydarkknight/CodeAlpha_Emotion_Recognition` and approve `render.yaml`.

### Option B: Manual Web Service Setup
If not using the blueprint, click **New +** → **Web Service** and enter:
- **Runtime:** `Python 3`
- **Branch:** `main`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app --workers 1 --threads 2 --timeout 120`
- **Plan:** `Free`
- **Health Check Path:** `/health`
- **Environment Variables:**
  - `PYTHON_VERSION` = `3.12.7`
  - `OMP_NUM_THREADS` = `1`
  - `NUMBA_CACHE_DIR` = `/tmp/numba`

### Deployment Notes
- **Cold Starts:** Render Free services spin down after 15 minutes of inactivity; the first request after sleep takes **30–60 seconds** while the service boots and warms Librosa/Numba.
- **HTTPS & Microphone Access:** Browsers block `getUserMedia` on insecure HTTP origins; Render automatically provisions HTTPS so live mic recording works out of the box.
- **RAM Budget:** Startup uses ~283 MB and all 3 models cached use ~309 MB RSS. If heavy concurrent traffic causes memory pressure on the 512 MB free plan, upgrading to Render's **Starter ($7/mo, 512 MB dedicated / always-on)** or **Standard** eliminates cold starts and swap risk.

---

## Project Structure

```
CodeAlpha_Emotion_Recognition/
├── app.py                     # Flask app factory, API routes, rate limiter, security headers
├── ser/
│   ├── __init__.py
│   ├── models.py              # Reconstructed CNN, BiLSTM, CNN-BiLSTM PyTorch modules
│   ├── features.py            # Audio validation, silence trim, windowing, MFCC+Δ+ΔΔ, viz
│   └── inference.py           # Thread-safe lazy ModelManager, ensemble, compare, report parser
├── models/                    # Trained PyTorch checkpoints (cnn.pt, lstm.pt, cnn_lstm.pt)
├── reports/                   # report.txt, history.json, args.json, PNG plots per model
├── templates/                 # base.html, index.html, challenge.html, model_info.html, about.html, 404.html
├── static/
│   ├── css/style.css          # Responsive light/dark theme + print stylesheet
│   ├── js/                    # wav-encoder.js, recorder.js, charts.js, analyser.js, challenge.js, common.js
│   ├── img/reports/           # Confusion matrices & training curves served on /model-info
│   └── favicon.svg
├── tests/                     # test_models.py, test_features.py, test_app.py
├── docs/screenshots/          # Verified desktop & mobile UI screenshots
├── requirements.txt           # Pinned production dependencies with CPU PyTorch wheel index
├── requirements-dev.txt       # Includes pytest & psutil for local testing
├── render.yaml                # Render Blueprint configuration
├── LICENSE                    # MIT License (+ RAVDESS dataset notice)
└── README.md
```

---

## Dataset Credit & Author

- **Dataset:** Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.* PLoS ONE 13(5): e0196391. Licensed under **CC BY-NC-SA 4.0** (non-commercial / educational use). No RAVDESS audio files are included in this repository.
- **Author:** **Yash Singhla** (B.Tech CST, MAIT) — CodeAlpha ML Internship Task 2.
