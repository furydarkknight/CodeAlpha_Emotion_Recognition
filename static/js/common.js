/* Shared theme, modal, navigation, toast, and emotion metadata helpers. */
(function () {
  "use strict";

  const EMOTION_META = {
    angry: { emoji: "😠", color: "#ef4444", label: "Angry" },
    calm: { emoji: "😌", color: "#14b8a6", label: "Calm" },
    disgust: { emoji: "🤢", color: "#84cc16", label: "Disgust" },
    fear: { emoji: "😨", color: "#a855f7", label: "Fear" },
    happy: { emoji: "😄", color: "#f59e0b", label: "Happy" },
    neutral: { emoji: "😐", color: "#64748b", label: "Neutral" },
    sad: { emoji: "😢", color: "#3b82f6", label: "Sad" },
    surprise: { emoji: "😲", color: "#ec4899", label: "Surprise" },
  };

  function getInitialTheme() {
    const saved = localStorage.getItem("ser_theme");
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
    }
  }

  function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 4500);
  }

  function formatDuration(sec) {
    const total = Math.max(0, Math.floor(sec));
    const m = String(Math.floor(total / 60)).padStart(2, "0");
    const s = String(total % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  function initCommon() {
    applyTheme(getInitialTheme());

    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "light";
        const next = current === "dark" ? "light" : "dark";
        localStorage.setItem("ser_theme", next);
        applyTheme(next);
        window.dispatchEvent(new CustomEvent("ser:themechange", { detail: { theme: next } }));
      });
    }

    const navToggle = document.getElementById("nav-toggle");
    const primaryNav = document.getElementById("primary-nav");
    if (navToggle && primaryNav) {
      navToggle.addEventListener("click", () => {
        const isOpen = primaryNav.classList.toggle("open");
        navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
      });
    }

    const modal = document.getElementById("disclaimer-modal");
    const dismissBtn = document.getElementById("dismiss-modal-btn");
    const openBtns = [
      document.getElementById("open-disclaimer-btn"),
      document.getElementById("footer-disclaimer-btn"),
    ].filter(Boolean);

    function openModal() {
      if (!modal) return;
      modal.classList.remove("hidden");
      if (dismissBtn) dismissBtn.focus();
    }

    function closeModal() {
      if (!modal) return;
      modal.classList.add("hidden");
      localStorage.setItem("ser_disclaimer_ack", "1");
    }

    if (modal && localStorage.getItem("ser_disclaimer_ack") !== "1") {
      openModal();
    }

    if (dismissBtn) {
      dismissBtn.addEventListener("click", closeModal);
    }
    if (modal) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeModal();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !modal.classList.contains("hidden")) {
          closeModal();
        }
      });
    }
    openBtns.forEach((btn) => btn.addEventListener("click", openModal));
  }

  window.VoxSenseCommon = {
    EMOTION_META,
    showToast,
    formatDuration,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initCommon);
  } else {
    initCommon();
  }
})();
