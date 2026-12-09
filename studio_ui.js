/* ACE Music Studio transport and waveform enhancement.
 * Enhances the existing Gradio audio component without replacing its native controls.
 */
(() => {
  const state = {
    audio: null,
    context: null,
    analyser: null,
    sources: new WeakMap(),
    bound: new WeakSet(),
    animation: 0,
    observerStarted: false,
  };
  const $ = id => document.getElementById(id);

  function formatTimecode(value) {
    const seconds = Number.isFinite(value) ? Math.max(0, value) : 0;
    const whole = Math.floor(seconds);
    const h = String(Math.floor(whole / 3600)).padStart(2, "0");
    const m = String(Math.floor((whole % 3600) / 60)).padStart(2, "0");
    const s = String(whole % 60).padStart(2, "0");
    const f = String(Math.floor((seconds - whole) * 25)).padStart(2, "0");
    return `${h}:${m}:${s}:${f}`;
  }

  function setText(id, value) {
    const element = $(id);
    if (element && element.textContent !== value) element.textContent = value;
  }

  function updateVolume() {
    const audio = state.audio;
    const slider = $("ace-volume");
    const volume = audio ? audio.volume : Number(slider?.value || 0.9);
    const muted = Boolean(audio && (audio.muted || volume === 0));
    setText("ace-mute", muted ? "MUTED" : "VOL");
    const button = $("ace-mute");
    if (button) {
      button.classList.toggle("muted", muted);
      button.title = muted ? "Unmute monitoring" : "Mute monitoring";
      button.setAttribute("aria-label", button.title);
    }
    if (slider) slider.style.setProperty("--volume-level", `${Math.round(volume * 100)}%`);
  }

  function updateTransport() {
    const audio = state.audio;
    const playing = Boolean(audio && !audio.paused && !audio.ended);
    setText("ace-timecode", formatTimecode(audio?.currentTime || 0));
    setText("ace-transport-toggle", playing ? "Ⅱ" : "▶");
    updateVolume();
    const button = $("ace-transport-toggle");
    if (button) {
      button.classList.toggle("playing", playing);
      button.title = playing ? "Pause generated audio" : "Play generated audio";
      button.setAttribute("aria-label", button.title);
    }
  }

  async function activateAnalyser(audio) {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    try {
      if (!state.context) state.context = new AudioContext();
      await state.context.resume();
      let chain = state.sources.get(audio);
      if (!chain) {
        const source = state.context.createMediaElementSource(audio);
        const analyser = state.context.createAnalyser();
        analyser.fftSize = 2048;
        analyser.smoothingTimeConstant = 0.72;
        source.connect(analyser);
        analyser.connect(state.context.destination);
        chain = { source, analyser };
        state.sources.set(audio, chain);
      }
      state.analyser = chain.analyser;
    } catch (_) {
      // Native audio remains available when a browser or MediaSource blocks Web Audio.
    }
  }

  function bindAudio(audio) {
    if (!audio || state.bound.has(audio)) return;
    if (state.audio !== audio) state.analyser = null;
    state.bound.add(audio);
    state.audio = audio;
    const volume = $("ace-volume");
    if (volume) audio.volume = Number(volume.value);
    audio.addEventListener("play", () => {
      state.audio = audio;
      updateTransport();
      activateAnalyser(audio);
    });
    for (const event of ["pause", "ended", "loadedmetadata", "durationchange", "timeupdate"]) {
      audio.addEventListener(event, updateTransport);
    }
    updateTransport();
  }

  function updateEngineState() {
    const text = $("ace-status")?.textContent?.trim() || "";
    let label = "ENGINE READY";
    let busy = false;
    if (text) {
      if (/^Done:/i.test(text)) label = "MASTER READY";
      else { label = "RENDERING"; busy = true; }
    }
    setText("ace-engine-label", label);
    const indicator = $("ace-engine-state");
    if (indicator) indicator.classList.toggle("busy", busy);
  }

  function mount() {
    bindAudio(document.querySelector("#ace-player audio"));
    updateEngineState();
  }

  function updateTimeline(audio) {
    const selected = Number(document.querySelector("#ace-duration input")?.value);
    const total = Number.isFinite(audio?.duration) && audio.duration > 0
      ? audio.duration : (selected || 240);
    const markers = document.querySelectorAll(".timeline-ruler span");
    markers.forEach((marker, index) => {
      const value = Math.round(total * index / Math.max(1, markers.length - 1));
      const text = `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
      if (marker.textContent !== text) marker.textContent = text;
    });
  }

  function drawWaveform() {
    state.animation = requestAnimationFrame(drawWaveform);
    const canvas = $("ace-waveform");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(rect.width * dpr);
    const height = Math.round(rect.height * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const context = canvas.getContext("2d");
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = rect.width, h = rect.height;
    context.clearRect(0, 0, w, h);

    context.lineWidth = 1;
    context.strokeStyle = "rgba(137,155,185,.075)";
    for (let x = 0; x <= w; x += w / 24) {
      context.beginPath(); context.moveTo(x, 0); context.lineTo(x, h); context.stroke();
    }
    for (let y = 0; y <= h; y += h / 4) {
      context.beginPath(); context.moveTo(0, y); context.lineTo(w, y); context.stroke();
    }

    const audio = state.audio;
    const duration = audio?.duration;
    updateTimeline(audio);
    const hasDuration = Number.isFinite(duration) && duration > 0;
    if (audio && hasDuration) {
      const progress = Math.min(1, Math.max(0, audio.currentTime / duration));
      context.fillStyle = "rgba(69,107,211,.075)";
      context.fillRect(0, 0, progress * w, h);
    }

    if (state.analyser && audio && (!audio.paused || audio.currentTime > 0)) {
      const values = new Uint8Array(state.analyser.fftSize);
      state.analyser.getByteTimeDomainData(values);
      const gradient = context.createLinearGradient(0, 0, w, 0);
      gradient.addColorStop(0, "#5b79d8");
      gradient.addColorStop(.55, "#8eafff");
      gradient.addColorStop(1, "#62c9c2");
      context.strokeStyle = gradient;
      context.lineWidth = 1.35;
      context.shadowColor = "rgba(104,145,255,.35)";
      context.shadowBlur = 7;
      context.beginPath();
      for (let i = 0; i < values.length; i++) {
        const x = i / (values.length - 1) * w;
        const y = (values[i] / 255) * (h - 18) + 9;
        if (i === 0) context.moveTo(x, y); else context.lineTo(x, y);
      }
      context.stroke();
      context.shadowBlur = 0;
    } else {
      context.strokeStyle = "rgba(115,137,177,.32)";
      context.lineWidth = 1;
      context.beginPath(); context.moveTo(0, h / 2); context.lineTo(w, h / 2); context.stroke();
    }

    if (audio && hasDuration) {
      const x = Math.min(w - 1, Math.max(0, audio.currentTime / duration * w));
      context.strokeStyle = "rgba(225,235,255,.85)";
      context.lineWidth = 1;
      context.beginPath(); context.moveTo(x, 0); context.lineTo(x, h); context.stroke();
      context.fillStyle = "rgba(225,235,255,.9)";
      context.fillRect(x - 2, 0, 4, 5);
    }
    updateTransport();
  }

  document.addEventListener("input", event => {
    if (event.target.id !== "ace-volume") return;
    const audio = state.audio;
    if (audio) {
      audio.volume = Number(event.target.value);
      audio.muted = false;
    }
    updateVolume();
  });

  document.addEventListener("click", event => {
    const mute = event.target.closest("#ace-mute");
    if (mute) {
      const audio = state.audio;
      if (audio) audio.muted = !audio.muted;
      updateVolume();
      return;
    }
    const button = event.target.closest("#ace-transport-toggle");
    if (!button) return;
    const audio = state.audio || document.querySelector("#ace-player audio");
    if (!audio) return;
    state.audio = audio;
    if (audio.paused) audio.play().catch(() => {}); else audio.pause();
  });

  document.addEventListener("pointerdown", event => {
    const canvas = event.target.closest("#ace-waveform");
    const audio = state.audio;
    if (!canvas || !audio || !Number.isFinite(audio.duration) || audio.duration <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    audio.currentTime = fraction * audio.duration;
    updateTransport();
  });

  function start() {
    mount();
    if (!state.animation) drawWaveform();
    if (!state.observerStarted && document.body) {
      state.observerStarted = true;
      let scheduled = false;
      const observer = new MutationObserver(() => {
        if (scheduled) return;
        scheduled = true;
        requestAnimationFrame(() => { scheduled = false; mount(); });
      });
      observer.observe(document.body, { childList: true, subtree: true, characterData: true });
    }
  }

  window.aceStudioMount = mount;
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
