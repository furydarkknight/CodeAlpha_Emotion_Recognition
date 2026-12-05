/* Reusable microphone recorder with live waveform, level meter, 30s cap, and friendly error handling. */
(function () {
  "use strict";

  const MAX_RECORD_SEC = 30;

  class AudioRecorder {
    constructor(opts) {
      this.canvas = opts.canvas;
      this.levelBar = opts.levelBar;
      this.timerEl = opts.timerEl;
      this.recordBtn = opts.recordBtn;
      this.recordLabel = opts.recordLabel;
      this.rerecordBtn = opts.rerecordBtn || null;
      this.statusEl = opts.statusEl || null;
      this.onAudioReady = opts.onAudioReady;
      this.onError = opts.onError || ((msg) => window.VoxSenseCommon.showToast(msg, "error"));

      this.mediaRecorder = null;
      this.stream = null;
      this.audioCtx = null;
      this.analyser = null;
      this.rafId = null;
      this.timerId = null;
      this.chunks = [];
      this.startedAt = 0;
      this.isRecording = false;

      this._drawIdle();
      this._bind();
    }

    _bind() {
      this.recordBtn.addEventListener("click", () => {
        if (this.isRecording) {
          this.stop();
        } else {
          this.start();
        }
      });
      if (this.rerecordBtn) {
        this.rerecordBtn.addEventListener("click", () => {
          this.start();
        });
      }
    }

    _setStatus(msg) {
      if (this.statusEl) this.statusEl.textContent = msg;
    }

    _drawIdle() {
      if (!this.canvas) return;
      const ctx = this.canvas.getContext("2d");
      const w = this.canvas.width;
      const h = this.canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();
    }

    async start() {
      if (!window.isSecureContext && location.hostname !== "localhost" && location.hostname !== "127.0.0.1") {
        const msg = "Microphone recording requires HTTPS (or localhost). You can still upload an audio file.";
        this._setStatus(msg);
        this.onError(msg);
        return;
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        const msg = "Microphone capture is not supported in this browser. Please upload an audio file instead.";
        this._setStatus(msg);
        this.onError(msg);
        return;
      }

      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
          },
        });
      } catch (err) {
        let msg = "Could not access microphone.";
        if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
          msg = "Microphone permission was denied. Enable mic access in your browser settings or upload a file.";
        } else if (err && (err.name === "NotFoundError" || err.name === "DevicesNotFoundError")) {
          msg = "No microphone detected on this device. You can upload an audio file instead.";
        }
        this._setStatus(msg);
        this.onError(msg);
        return;
      }

      this.chunks = [];
      const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
      const mimeType = candidates.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
      try {
        this.mediaRecorder = mimeType
          ? new MediaRecorder(this.stream, { mimeType })
          : new MediaRecorder(this.stream);
      } catch (_err) {
        this.mediaRecorder = new MediaRecorder(this.stream);
      }

      this.mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) this.chunks.push(e.data);
      };
      this.mediaRecorder.onstop = () => this._handleStop();

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.audioCtx = new AudioCtx();
      const source = this.audioCtx.createMediaStreamSource(this.stream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 1024;
      source.connect(this.analyser);

      this.isRecording = true;
      this.startedAt = Date.now();
      this.recordBtn.classList.add("recording");
      this.recordLabel.textContent = "Stop Recording";
      if (this.rerecordBtn) this.rerecordBtn.classList.add("hidden");
      this._setStatus("Recording... click Stop when finished (30 s max).");

      this.mediaRecorder.start(100);
      this._animate();
      this.timerId = setInterval(() => {
        const elapsed = (Date.now() - this.startedAt) / 1000;
        if (this.timerEl) {
          this.timerEl.textContent = `${window.VoxSenseCommon.formatDuration(elapsed)} / 00:30`;
        }
        if (elapsed >= MAX_RECORD_SEC) {
          this.stop();
        }
      }, 200);
    }

    stop() {
      if (!this.isRecording) return;
      this.isRecording = false;
      clearInterval(this.timerId);
      cancelAnimationFrame(this.rafId);

      this.recordBtn.classList.remove("recording");
      this.recordLabel.textContent = "Start Recording";
      if (this.levelBar) this.levelBar.style.width = "0%";

      if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") {
        this.mediaRecorder.stop();
      }
      this._cleanupStream();
    }

    _cleanupStream() {
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (this.audioCtx) {
        this.audioCtx.close().catch(() => {});
        this.audioCtx = null;
      }
    }

    _animate() {
      if (!this.isRecording || !this.analyser) return;
      const buf = new Float32Array(this.analyser.fftSize);
      this.analyser.getFloatTimeDomainData(buf);

      let sumSq = 0;
      for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
      const rms = Math.sqrt(sumSq / buf.length);
      const pct = Math.min(100, Math.round(rms * 380));
      if (this.levelBar) this.levelBar.style.width = `${pct}%`;

      if (this.canvas) {
        const ctx = this.canvas.getContext("2d");
        const w = this.canvas.width;
        const h = this.canvas.height;
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = "#4f46e5";
        ctx.lineWidth = 2;
        ctx.beginPath();
        const step = Math.max(1, Math.floor(buf.length / w));
        for (let x = 0; x < w; x++) {
          const v = buf[Math.min(buf.length - 1, x * step)];
          const y = (0.5 - v * 0.45) * h;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      this.rafId = requestAnimationFrame(() => this._animate());
    }

    async _handleStop() {
      if (this.chunks.length === 0) {
        this.onError("No audio data was captured.");
        return;
      }
      const rawBlob = new Blob(this.chunks, { type: this.chunks[0].type || "audio/webm" });
      this._setStatus("Converting recording to 22.05 kHz mono WAV...");
      try {
        const encoded = await window.VoxSenseWav.decodeAndEncodeWav(rawBlob);
        if (this.rerecordBtn) this.rerecordBtn.classList.remove("hidden");
        this._setStatus(`Recorded ${encoded.duration.toFixed(2)}s WAV ready for analysis.`);
        if (this.onAudioReady) {
          this.onAudioReady(encoded.wavBlob, encoded.duration, "mic-recording.wav");
        }
      } catch (err) {
        this._setStatus(err.message || "Failed to encode recording.");
        this.onError(err.message || "Failed to encode recording.");
      }
    }
  }

  window.VoxSenseRecorder = { AudioRecorder };
})();
