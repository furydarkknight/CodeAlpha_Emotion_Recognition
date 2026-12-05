/* Home Speech Emotion Analyser controller. */
(function () {
  "use strict";

  const HISTORY_KEY = "ser_analysis_history_v1";
  const MAX_HISTORY = 10;

  let currentWavBlob = null;
  let currentFileName = null;
  let currentDuration = 0;
  let currentObjectUrl = null;
  let lastSingleResult = null;
  let lastVizData = null;
  let activeVizTab = "waveform";

  const $ = (id) => document.getElementById(id);

  function setInputTabs() {
    const tabRecord = $("tab-record");
    const tabUpload = $("tab-upload");
    const paneRecord = $("pane-record");
    const paneUpload = $("pane-upload");

    function activate(mode) {
      const rec = mode === "record";
      tabRecord.classList.toggle("active", rec);
      tabUpload.classList.toggle("active", !rec);
      tabRecord.setAttribute("aria-selected", rec ? "true" : "false");
      tabUpload.setAttribute("aria-selected", !rec ? "true" : "false");
      paneRecord.classList.toggle("hidden", !rec);
      paneUpload.classList.toggle("hidden", rec);
    }

    tabRecord.addEventListener("click", () => activate("record"));
    tabUpload.addEventListener("click", () => activate("upload"));
  }

  function setAudioReady(wavBlob, duration, filename) {
    currentWavBlob = wavBlob;
    currentDuration = duration;
    currentFileName = filename || "speech.wav";

    if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = URL.createObjectURL(wavBlob);

    const player = $("audio-player");
    player.src = currentObjectUrl;
    $("preview-info-text").textContent = `${currentFileName} • ${duration.toFixed(2)}s • 22.05 kHz WAV`;
    $("audio-preview-box").classList.remove("hidden");

    $("btn-analyse").disabled = false;
    $("btn-compare").disabled = false;
  }

  function initUploader() {
    const dropzone = $("dropzone");
    const fileInput = $("audio-file-input");

    async function handleFile(file) {
      if (!file) return;
      $("upload-file-meta").textContent = `Decoding "${file.name}" in browser...`;
      try {
        const encoded = await window.VoxSenseWav.decodeAndEncodeWav(file);
        $("upload-file-meta").textContent = `Ready: ${file.name} (${encoded.duration.toFixed(2)}s converted to 22.05 kHz mono WAV).`;
        setAudioReady(encoded.wavBlob, encoded.duration, file.name);
        window.VoxSenseCommon.showToast("Audio ready for analysis.", "success");
      } catch (err) {
        $("upload-file-meta").textContent = err.message;
        window.VoxSenseCommon.showToast(err.message, "error");
      }
    }

    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
      }
    });
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
  }

  function showLoading(stageText) {
    $("results-empty").classList.add("hidden");
    $("results-content").classList.add("hidden");
    $("compare-content").classList.add("hidden");
    $("result-actions").classList.add("hidden");
    $("loading-stage-text").textContent = stageText;
    $("results-loading").classList.remove("hidden");
  }

  function renderSingleResult(res) {
    lastSingleResult = res;
    const META = window.VoxSenseCommon.EMOTION_META;
    const topMeta = META[res.predicted_emotion] || { emoji: "🎭", color: "#4f46e5", label: res.predicted_emotion };

    $("results-loading").classList.add("hidden");
    $("compare-content").classList.add("hidden");
    $("results-content").classList.remove("hidden");
    $("result-actions").classList.remove("hidden");

    const unsureBanner = $("unsure-banner");
    if (res.unsure) {
      unsureBanner.classList.remove("hidden");
      $("unsure-reason-text").textContent = res.unsure_reason || "Model confidence is low or split.";
    } else {
      unsureBanner.classList.add("hidden");
    }

    $("top-emoji").textContent = topMeta.emoji;
    $("top-model-badge").textContent = res.model_display;
    $("top-duration-badge").textContent = `${res.duration}s (trimmed ${res.trimmed_duration}s)`;
    $("top-emotion-title").textContent = res.unsure
      ? `${topMeta.label} (Unsure)`
      : topMeta.label;
    $("top-confidence-pct").textContent = `${(res.confidence * 100).toFixed(1)}%`;

    const top3El = $("top3-grid");
    top3El.innerHTML = "";
    res.top3.forEach((item, idx) => {
      const chip = document.createElement("div");
      chip.className = "top3-chip";
      chip.innerHTML = `
        <div class="top3-chip-head">
          <span>#${idx + 1} ${item.emoji} ${item.emotion}</span>
          <strong>${(item.confidence * 100).toFixed(1)}%</strong>
        </div>
        <small>${idx === 0 ? "Primary candidate" : "Runner-up"}</small>
      `;
      top3El.appendChild(chip);
    });

    const barsEl = $("prob-bars");
    barsEl.innerHTML = "";
    const sorted = Object.entries(res.probabilities).sort((a, b) => b[1] - a[1]);
    sorted.forEach(([emo, p]) => {
      const em = META[emo] || { emoji: "", color: "#64748b", label: emo };
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <div class="prob-label"><span>${em.emoji}</span><span>${em.label}</span></div>
        <div class="prob-track"><div class="prob-fill" style="background:${em.color}; width:0%"></div></div>
        <div class="prob-pct">${(p * 100).toFixed(1)}%</div>
      `;
      barsEl.appendChild(row);
      requestAnimationFrame(() => {
        row.querySelector(".prob-fill").style.width = `${Math.max(1, p * 100).toFixed(1)}%`;
      });
    });

    renderTimeline(res);
    saveToHistory(res);
  }

  function renderCompareResult(data) {
    lastSingleResult = data.ensemble;
    const META = window.VoxSenseCommon.EMOTION_META;

    $("results-loading").classList.add("hidden");
    $("results-content").classList.add("hidden");
    $("compare-content").classList.remove("hidden");
    $("result-actions").classList.remove("hidden");

    $("agreement-badge").textContent = `${data.agreement.count}/${data.agreement.total} Agree`;
    $("agreement-text").textContent = data.agreement.text;

    const grid = $("compare-grid");
    grid.innerHTML = "";
    const order = ["cnn_lstm", "cnn", "lstm", "ensemble"];
    order.forEach((key) => {
      const m = key === "ensemble" ? data.ensemble : data.models[key];
      const em = META[m.predicted_emotion] || { emoji: "🎭", color: "#4f46e5" };
      const card = document.createElement("div");
      card.className = "compare-card";
      const top3Line = m.top3
        .map((t) => `${t.emoji} ${t.emotion} ${(t.confidence * 100).toFixed(0)}%`)
        .join(" · ");
      card.innerHTML = `
        <div class="compare-card-head">
          <strong>${m.model_display}</strong>
          ${m.unsure ? '<span class="badge badge-warn">Unsure</span>' : '<span class="badge badge-info">Confident</span>'}
        </div>
        <div class="compare-top">
          <span>${em.emoji}</span>
          <span>${m.predicted_emotion}</span>
          <span class="caption-muted">(${(m.confidence * 100).toFixed(1)}%)</span>
        </div>
        <p class="caption-muted">${top3Line}</p>
      `;
      grid.appendChild(card);
    });

    renderTimeline(data.ensemble);
    saveToHistory(data.ensemble);
  }

  function renderTimeline(res) {
    $("insights-section").classList.remove("hidden");
    const sub = $("timeline-subtitle");
    if (res.window_count <= 1) {
      sub.textContent = "Clip ≤ 3.0 s (zero-padded to 3.0 s, single window)";
    } else {
      sub.textContent = `Clip > 3.0 s (${res.window_count} overlapping 3-s windows, 1-s hop; overall = mean)`;
    }
    window.VoxSenseCharts.renderTimelineCanvas($("timeline-canvas"), res.timeline);

    const pills = $("timeline-pills");
    pills.innerHTML = "";
    res.timeline.forEach((w) => {
      const span = document.createElement("span");
      span.className = "timeline-pill";
      span.textContent = `${w.start}–${w.end}s: ${w.emoji} ${w.emotion} (${(w.confidence * 100).toFixed(0)}%)`;
      pills.appendChild(span);
    });
  }

  function drawActiveViz() {
    if (!lastVizData) return;
    const canvas = $("viz-canvas");
    const caption = $("viz-caption");
    if (activeVizTab === "waveform") {
      window.VoxSenseCharts.renderWaveformCanvas(canvas, lastVizData.waveform);
      caption.textContent = `Time-domain speech amplitude envelope after −30 dB silence trimming (${lastVizData.trimmed_duration}s).`;
    } else if (activeVizTab === "mel") {
      window.VoxSenseCharts.renderMelCanvas(canvas, lastVizData.mel_spectrogram);
      caption.textContent = "128-band Mel-spectrogram (dB) highlighting pitch harmonics, formants, and vocal energy over time.";
    } else {
      window.VoxSenseCharts.renderMfccDeltaCanvas(canvas, lastVizData.mfcc, lastVizData.delta);
      caption.textContent = "Top: 40 static MFCCs (spectral envelope). Bottom: 40 Δ MFCCs (how timbre shifts frame-to-frame). Models receive MFCC + Δ + ΔΔ.";
    }
  }

  function initVizTabs() {
    document.querySelectorAll(".viz-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".viz-tab").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        activeVizTab = btn.dataset.viz;
        drawActiveViz();
      });
    });
    window.addEventListener("ser:themechange", () => {
      drawActiveViz();
      if (lastSingleResult) {
        window.VoxSenseCharts.renderTimelineCanvas($("timeline-canvas"), lastSingleResult.timeline);
      }
    });
  }

  async function postAudio(endpoint, extraFields = {}) {
    const fd = new FormData();
    fd.append("audio", currentWavBlob, currentFileName || "speech.wav");
    Object.entries(extraFields).forEach(([k, v]) => fd.append(k, v));
    const resp = await fetch(endpoint, { method: "POST", body: fd });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  async function runAnalysis(compareAll = false) {
    if (!currentWavBlob) return;
    const model = $("model-select").value;
    $("btn-analyse").disabled = true;
    $("btn-compare").disabled = true;
    showLoading(compareAll ? "Running CNN, BiLSTM & CNN-BiLSTM..." : "Extracting MFCCs & running model...");

    try {
      const [predRes, vizRes] = await Promise.all([
        compareAll ? postAudio("/api/predict/compare") : postAudio("/api/predict", { model }),
        postAudio("/api/visualize"),
      ]);
      lastVizData = vizRes;
      if (compareAll) {
        renderCompareResult(predRes);
      } else {
        renderSingleResult(predRes);
      }
      drawActiveViz();
    } catch (err) {
      $("results-loading").classList.add("hidden");
      $("results-empty").classList.remove("hidden");
      window.VoxSenseCommon.showToast(err.message, "error");
    } finally {
      $("btn-analyse").disabled = false;
      $("btn-compare").disabled = false;
    }
  }

  // -------------------- LocalStorage History --------------------

  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    } catch (_e) {
      return [];
    }
  }

  function saveToHistory(res) {
    const items = loadHistory();
    items.unshift({
      ts: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      model: res.model_display,
      emotion: res.predicted_emotion,
      confidence: res.confidence,
      unsure: res.unsure,
      probabilities: res.probabilities,
    });
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY)));
    renderHistory();
  }

  function renderHistory() {
    const items = loadHistory();
    const list = $("history-list");
    const clearBtn = $("btn-clear-history");
    const cmpBtn = $("btn-compare-prev");
    $("history-diff-box").classList.add("hidden");

    clearBtn.disabled = items.length === 0;
    cmpBtn.disabled = items.length < 2;

    if (items.length === 0) {
      list.innerHTML = '<p class="caption-muted">No analyses yet in this browser.</p>';
      return;
    }

    const META = window.VoxSenseCommon.EMOTION_META;
    list.innerHTML = "";
    items.forEach((item, idx) => {
      const em = META[item.emotion] || { emoji: "🎭" };
      const div = document.createElement("div");
      div.className = "history-item";
      div.innerHTML = `
        <div>
          <strong>${idx === 0 ? "Latest • " : ""}${em.emoji} ${item.emotion}</strong>
          <span class="caption-muted">(${(item.confidence * 100).toFixed(1)}%${item.unsure ? ", Unsure" : ""})</span>
        </div>
        <div class="caption-muted">${item.model} • ${item.ts}</div>
      `;
      list.appendChild(div);
    });
  }

  function initHistoryActions() {
    $("btn-clear-history").addEventListener("click", () => {
      localStorage.removeItem(HISTORY_KEY);
      renderHistory();
      window.VoxSenseCommon.showToast("Browser history cleared.", "info");
    });

    $("btn-compare-prev").addEventListener("click", () => {
      const items = loadHistory();
      if (items.length < 2) return;
      const curr = items[0];
      const prev = items[1];
      const META = window.VoxSenseCommon.EMOTION_META;
      const box = $("history-diff-box");
      const deltas = Object.keys(curr.probabilities || {})
        .map((emo) => {
          const diff = ((curr.probabilities[emo] || 0) - (prev.probabilities?.[emo] || 0)) * 100;
          const sign = diff >= 0 ? "+" : "";
          return `${META[emo]?.emoji || ""} ${emo}: ${sign}${diff.toFixed(1)}%`;
        })
        .join(" | ");
      box.innerHTML = `
        <strong>Latest (${curr.emotion} ${(curr.confidence * 100).toFixed(1)}%) vs Previous (${prev.emotion} ${(prev.confidence * 100).toFixed(1)}%):</strong><br>
        <span>${deltas}</span>
      `;
      box.classList.remove("hidden");
    });
  }

  function initResultActions() {
    $("btn-copy-summary").addEventListener("click", async () => {
      if (!lastSingleResult) return;
      const top3 = lastSingleResult.top3
        .map((t) => `${t.emotion} ${(t.confidence * 100).toFixed(1)}%`)
        .join(", ");
      const txt = `VoxSense SER (${lastSingleResult.model_display}): ${lastSingleResult.predicted_emotion.toUpperCase()} (${(lastSingleResult.confidence * 100).toFixed(1)}%${lastSingleResult.unsure ? ", Unsure" : ""}) | Top 3: ${top3}`;
      try {
        await navigator.clipboard.writeText(txt);
        window.VoxSenseCommon.showToast("Summary copied to clipboard.", "success");
      } catch (_e) {
        window.VoxSenseCommon.showToast(txt, "info");
      }
    });

    $("btn-download-png").addEventListener("click", () => {
      if (lastSingleResult) window.VoxSenseCharts.renderResultCardPNG(lastSingleResult);
    });

    $("btn-print-pdf").addEventListener("click", () => {
      window.print();
    });
  }

  function init() {
    setInputTabs();
    initUploader();
    initVizTabs();
    initHistoryActions();
    initResultActions();
    renderHistory();

    new window.VoxSenseRecorder.AudioRecorder({
      canvas: $("live-waveform"),
      levelBar: $("mic-level-bar"),
      timerEl: $("record-timer"),
      recordBtn: $("btn-record"),
      recordLabel: $("btn-record-label"),
      rerecordBtn: $("btn-rerecord"),
      statusEl: $("mic-status-msg"),
      onAudioReady: (wavBlob, duration, name) => setAudioReady(wavBlob, duration, name),
    });

    $("btn-analyse").addEventListener("click", () => runAnalysis(false));
    $("btn-compare").addEventListener("click", () => runAnalysis(true));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
