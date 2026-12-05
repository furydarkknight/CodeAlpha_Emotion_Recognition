/* Decode browser mic/upload audio via Web Audio API, resample to 22050 Hz mono, and encode 16-bit PCM WAV. */
(function () {
  "use strict";

  const TARGET_SAMPLE_RATE = 22050;
  const MIN_DURATION_SEC = 0.5;
  const MAX_DURATION_SEC = 30.0;
  const MAX_FILE_BYTES = 10 * 1024 * 1024;

  function encodeFloat32ToWav(samples, sampleRate) {
    const numSamples = samples.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    function writeString(offset, str) {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    }

    writeString(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true); // PCM chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // bits per sample
    writeString(36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++) {
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  async function decodeAndEncodeWav(blobOrFile) {
    if (!blobOrFile || blobOrFile.size === 0) {
      throw new Error("Empty audio file.");
    }
    if (blobOrFile.size > MAX_FILE_BYTES) {
      throw new Error("File exceeds the 10 MB limit.");
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("Web Audio API is not supported in this browser.");
    }

    const arrayBuffer = await blobOrFile.arrayBuffer();
    const audioCtx = new AudioCtx();
    let audioBuffer;
    try {
      audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
    } catch (_err) {
      throw new Error("Could not decode audio file. Please use WAV, MP3, M4A, OGG, or FLAC.");
    } finally {
      await audioCtx.close().catch(() => {});
    }

    const duration = audioBuffer.duration;
    if (!Number.isFinite(duration) || duration < MIN_DURATION_SEC) {
      throw new Error(`Audio is too short (${duration.toFixed(2)}s). Minimum is ${MIN_DURATION_SEC}s.`);
    }
    if (duration > MAX_DURATION_SEC) {
      throw new Error(`Audio is too long (${duration.toFixed(2)}s). Maximum is ${MAX_DURATION_SEC}s.`);
    }

    const targetLength = Math.max(1, Math.round(duration * TARGET_SAMPLE_RATE));
    const offline = new OfflineAudioContext(1, targetLength, TARGET_SAMPLE_RATE);
    const source = offline.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(offline.destination);
    source.start(0);

    const rendered = await offline.startRendering();
    const monoSamples = rendered.getChannelData(0);

    let sumSq = 0;
    for (let i = 0; i < monoSamples.length; i++) {
      sumSq += monoSamples[i] * monoSamples[i];
    }
    const rms = Math.sqrt(sumSq / monoSamples.length);
    if (rms < 1e-4) {
      throw new Error("Audio appears silent. Please speak closer to the microphone or choose an audible clip.");
    }

    const wavBlob = encodeFloat32ToWav(monoSamples, TARGET_SAMPLE_RATE);
    if (wavBlob.size > MAX_FILE_BYTES) {
      throw new Error("Converted WAV exceeds the 10 MB limit.");
    }

    return {
      wavBlob,
      duration,
      sampleRate: TARGET_SAMPLE_RATE,
    };
  }

  window.VoxSenseWav = {
    decodeAndEncodeWav,
    TARGET_SAMPLE_RATE,
  };
})();
