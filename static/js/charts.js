/* Canvas visualization renderers for waveform, mel-spectrogram, MFCC+delta, timeline, and PNG export. */
(function () {
  "use strict";

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function themeColors() {
    return isDark()
      ? { bg: "#111827", grid: "#283548", text: "#e2e8f0", muted: "#94a3b8", wave: "#818cf8" }
      : { bg: "#ffffff", grid: "#e2e8f0", text: "#0f172a", muted: "#475569", wave: "#4f46e5" };
  }

  function magmaColor(t) {
    const x = Math.max(0, Math.min(1, t));
    const r = Math.round(255 * Math.min(1, x * 1.65));
    const g = Math.round(255 * Math.pow(Math.max(0, x - 0.18) / 0.82, 1.35));
    const b = Math.round(255 * (0.28 + 0.55 * Math.sin(Math.PI * x)));
    return [r, g, b];
  }

  function divergingColor(t) {
    const x = Math.max(0, Math.min(1, t));
    if (x < 0.5) {
      const k = x * 2;
      return [Math.round(30 + 180 * k), Math.round(64 + 160 * k), Math.round(175 + 65 * k)];
    }
    const k = (x - 0.5) * 2;
    return [Math.round(210 + 40 * k), Math.round(224 - 110 * k), Math.round(240 - 200 * k)];
  }

  function renderWaveformCanvas(canvas, wf) {
    if (!canvas || !wf || !wf.min || !wf.min.length) return;
    const ctx = canvas.getContext("2d");
    const c = themeColors();
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const n = wf.min.length;
    const barW = w / n;
    ctx.fillStyle = c.wave;
    for (let i = 0; i < n; i++) {
      const yTop = (0.5 - wf.max[i] * 0.45) * h;
      const yBot = (0.5 - wf.min[i] * 0.45) * h;
      const height = Math.max(2, yBot - yTop);
      ctx.fillRect(i * barW, yTop, Math.max(1, barW - 1), height);
    }
  }

  function _paintGrid(ctx, grid, minVal, maxVal, palette, x0, y0, width, height) {
    const rows = grid.length;
    const cols = rows ? grid[0].length : 0;
    if (!rows || !cols) return;
    const span = Math.max(1e-6, maxVal - minVal);
    const cellW = width / cols;
    const cellH = height / rows;

    for (let r = 0; r < rows; r++) {
      const drawRow = rows - 1 - r; // low frequencies at bottom
      for (let col = 0; col < cols; col++) {
        const norm = (grid[r][col] - minVal) / span;
        const [cr, cg, cb] = palette === "magma" ? magmaColor(norm) : divergingColor(norm);
        ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
        ctx.fillRect(x0 + col * cellW, y0 + drawRow * cellH, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }

  function renderMelCanvas(canvas, mel) {
    if (!canvas || !mel || !mel.data) return;
    const ctx = canvas.getContext("2d");
    const c = themeColors();
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);
    _paintGrid(ctx, mel.data, mel.min_db, mel.max_db, "magma", 0, 0, w, h - 22);
    ctx.fillStyle = c.muted;
    ctx.font = "12px sans-serif";
    ctx.fillText(`Mel-Spectrogram (${mel.min_db} dB to ${mel.max_db} dB) — Time →`, 10, h - 6);
  }

  function renderMfccDeltaCanvas(canvas, mfcc, delta) {
    if (!canvas || !mfcc || !delta) return;
    const ctx = canvas.getContext("2d");
    const c = themeColors();
    const w = canvas.width;
    const h = canvas.height;
    const halfH = Math.floor((h - 28) / 2);
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    _paintGrid(ctx, mfcc.data, mfcc.min, mfcc.max, "diverging", 0, 0, w, halfH);
    _paintGrid(ctx, delta.data, delta.min, delta.max, "diverging", 0, halfH + 4, w, halfH);

    ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
    ctx.fillRect(8, 6, 118, 20);
    ctx.fillRect(8, halfH + 10, 148, 20);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 11px sans-serif";
    ctx.fillText("40 MFCCs (static)", 14, 20);
    ctx.fillText("40 Δ MFCCs (velocity)", 14, halfH + 24);

    ctx.fillStyle = c.muted;
    ctx.font = "12px sans-serif";
    ctx.fillText("Low coeff (bottom) → High coeff (top) | Time →", 10, h - 6);
  }

  function renderTimelineCanvas(canvas, timeline) {
    if (!canvas || !timeline || !timeline.length) return;
    const ctx = canvas.getContext("2d");
    const c = themeColors();
    const w = canvas.width;
    const h = canvas.height;
    const padL = 44;
    const padR = 16;
    const padT = 22;
    const padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = c.muted;
    ctx.font = "11px sans-serif";
    for (const pct of [0, 0.25, 0.5, 0.75, 1.0]) {
      const y = padT + plotH * (1 - pct);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${Math.round(pct * 100)}%`, 6, y + 4);
    }

    const n = timeline.length;
    const slotW = plotW / n;
    const barW = Math.min(72, slotW * 0.62);

    timeline.forEach((win, i) => {
      const cx = padL + slotW * (i + 0.5);
      const barH = Math.max(4, win.confidence * plotH);
      const x = cx - barW / 2;
      const y = padT + plotH - barH;

      ctx.fillStyle = win.color || "#4f46e5";
      ctx.fillRect(x, y, barW, barH);

      ctx.fillStyle = c.text;
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${win.emoji} ${win.emotion}`, cx, Math.max(13, y - 5));

      ctx.fillStyle = c.muted;
      ctx.font = "11px sans-serif";
      ctx.fillText(`${win.start}–${win.end}s`, cx, h - 10);
    });
    ctx.textAlign = "left";
  }

  function renderResultCardPNG(result) {
    const canvas = document.createElement("canvas");
    canvas.width = 920;
    canvas.height = 580;
    const ctx = canvas.getContext("2d");
    const EMOTION_META = window.VoxSenseCommon.EMOTION_META;

    const grad = ctx.createLinearGradient(0, 0, 920, 580);
    grad.addColorStop(0, "#0f172a");
    grad.addColorStop(1, "#1e1b4b");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 920, 580);

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 26px sans-serif";
    ctx.fillText("VoxSense SER — Model Confidence Card", 36, 48);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "15px sans-serif";
    ctx.fillText(
      `Model: ${result.model_display} | Duration: ${result.duration}s (trimmed ${result.trimmed_duration}s)`,
      36,
      74
    );

    const meta = EMOTION_META[result.predicted_emotion] || { emoji: "", color: "#818cf8" };
    ctx.fillStyle = "rgba(255,255,255,0.08)";
    ctx.fillRect(36, 98, 848, 86);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 34px sans-serif";
    const statusTxt = result.unsure
      ? `${meta.emoji} ${result.predicted_emotion.toUpperCase()} (UNSURE — ${(result.confidence * 100).toFixed(1)}%)`
      : `${meta.emoji} ${result.predicted_emotion.toUpperCase()} — ${(result.confidence * 100).toFixed(1)}%`;
    ctx.fillText(statusTxt, 56, 152);

    const entries = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);
    entries.forEach(([emo, prob], idx) => {
      const y = 212 + idx * 36;
      const em = EMOTION_META[emo] || { emoji: "", color: "#64748b" };
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "bold 15px sans-serif";
      ctx.fillText(`${em.emoji} ${emo}`, 36, y + 18);

      ctx.fillStyle = "rgba(255,255,255,0.1)";
      ctx.fillRect(175, y + 4, 610, 18);
      ctx.fillStyle = em.color;
      ctx.fillRect(175, y + 4, Math.max(4, prob * 610), 18);

      ctx.fillStyle = "#ffffff";
      ctx.fillText(`${(prob * 100).toFixed(1)}%`, 802, y + 18);
    });

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "12px sans-serif";
    ctx.fillText(
      "Educational ML demo trained on RAVDESS acted speech (51-58% test acc). Not for real-world clinical, hiring, or legal use.",
      36,
      548
    );

    const link = document.createElement("a");
    link.download = `voxsense-${result.predicted_emotion}-${Date.now()}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  window.VoxSenseCharts = {
    renderWaveformCanvas,
    renderMelCanvas,
    renderMfccDeltaCanvas,
    renderTimelineCanvas,
    renderResultCardPNG,
  };
})();
