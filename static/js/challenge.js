/* Emotion Acting Challenge game controller. */
(function () {
  "use strict";

  const STREAK_BEST_KEY = "ser_challenge_best_streak";
  const SENTENCES = [
    "Kids are talking by the door.",
    "Dogs are sitting by the door.",
    "The rainbow is a division of white light.",
    "Two blue fish swam in the tank.",
    "Please call Stella to ask her about the book.",
  ];

  const $ = (id) => document.getElementById(id);

  let targetEmotion = "angry";
  let currentSentence = SENTENCES[0];
  let streak = 0;
  let attempts = 0;
  let bestStreak = Number(localStorage.getItem(STREAK_BEST_KEY) || "0");

  function pickPrompt() {
    const META = window.VoxSenseCommon.EMOTION_META;
    const keys = Object.keys(META);
    let next = keys[Math.floor(Math.random() * keys.length)];
    if (keys.length > 1 && next === targetEmotion) {
      next = keys[(keys.indexOf(next) + 1) % keys.length];
    }
    targetEmotion = next;
    currentSentence = SENTENCES[Math.floor(Math.random() * SENTENCES.length)];

    $("target-emoji").textContent = META[targetEmotion].emoji;
    $("target-emotion-name").textContent = targetEmotion.toUpperCase();
    $("target-sentence").textContent = `"${currentSentence}"`;
  }

  function updateStatsUI() {
    $("challenge-streak").textContent = String(streak);
    $("challenge-best").textContent = String(bestStreak);
    $("challenge-attempts").textContent = String(attempts);
  }

  async function scoreAttempt(wavBlob, filename) {
    $("challenge-empty").classList.add("hidden");
    $("challenge-result").classList.add("hidden");
    $("challenge-loading").classList.remove("hidden");

    try {
      const fd = new FormData();
      fd.append("audio", wavBlob, filename || "challenge.wav");
      fd.append("model", $("challenge-model-select").value);

      const resp = await fetch("/api/predict", { method: "POST", body: fd });
      const res = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(res.error || "Prediction failed");

      attempts += 1;
      const matched = res.predicted_emotion === targetEmotion;
      if (matched) {
        streak += 1;
        if (streak > bestStreak) {
          bestStreak = streak;
          localStorage.setItem(STREAK_BEST_KEY, String(bestStreak));
        }
      } else {
        streak = 0;
      }
      updateStatsUI();

      const META = window.VoxSenseCommon.EMOTION_META;
      const verdict = $("challenge-verdict");
      verdict.className = `verdict-banner ${matched ? "verdict-hit" : "verdict-miss"}`;
      verdict.textContent = matched
        ? `🎉 Match! The model predicted ${META[res.predicted_emotion].emoji} ${res.predicted_emotion.toUpperCase()} (${(res.confidence * 100).toFixed(1)}%).`
        : `Not quite — model predicted ${META[res.predicted_emotion].emoji} ${res.predicted_emotion.toUpperCase()} (${(res.confidence * 100).toFixed(1)}%) instead of ${targetEmotion.toUpperCase()}.`;

      const top3El = $("challenge-top3");
      top3El.innerHTML = "";
      res.top3.forEach((item, idx) => {
        const chip = document.createElement("div");
        chip.className = "top3-chip";
        chip.innerHTML = `
          <div class="top3-chip-head">
            <span>#${idx + 1} ${item.emoji} ${item.emotion}</span>
            <strong>${(item.confidence * 100).toFixed(1)}%</strong>
          </div>
        `;
        top3El.appendChild(chip);
      });

      const ranked = Object.entries(res.probabilities).sort((a, b) => b[1] - a[1]);
      const rankIdx = ranked.findIndex(([emo]) => emo === targetEmotion);
      const targetProb = res.probabilities[targetEmotion] || 0;
      $("challenge-target-rank").textContent = `Your target (${targetEmotion}) ranked #${rankIdx + 1} of 8 with ${(targetProb * 100).toFixed(1)}% model confidence.`;

      $("challenge-loading").classList.add("hidden");
      $("challenge-result").classList.remove("hidden");
    } catch (err) {
      $("challenge-loading").classList.add("hidden");
      $("challenge-empty").classList.remove("hidden");
      window.VoxSenseCommon.showToast(err.message, "error");
    }
  }

  function init() {
    updateStatsUI();
    pickPrompt();

    new window.VoxSenseRecorder.AudioRecorder({
      canvas: $("challenge-waveform"),
      levelBar: $("challenge-level-bar"),
      timerEl: $("challenge-timer"),
      recordBtn: $("btn-challenge-record"),
      recordLabel: $("btn-challenge-record-label"),
      statusEl: $("challenge-mic-status"),
      onAudioReady: (wavBlob, _dur, name) => scoreAttempt(wavBlob, name),
    });

    $("challenge-file-input").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      try {
        const encoded = await window.VoxSenseWav.decodeAndEncodeWav(file);
        await scoreAttempt(encoded.wavBlob, file.name);
      } catch (err) {
        window.VoxSenseCommon.showToast(err.message, "error");
      }
    });

    $("btn-new-prompt").addEventListener("click", pickPrompt);
    $("btn-next-round").addEventListener("click", () => {
      pickPrompt();
      $("challenge-result").classList.add("hidden");
      $("challenge-empty").classList.remove("hidden");
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
