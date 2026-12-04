(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // Studio State
  let currentFileBlob = null;
  let currentFileName = "track.mp3";
  let currentMediaUrl = null;
  let audioCtx = null;
  let nodes = null;
  let analyser = null;
  let recordDest = null;
  let recorder = null;
  let recordChunks = [];

  // Mic State
  let micStream = null;
  let micNodes = null;

  // Beat Machine State
  let beatTimer = null;
  let beatStep = 0;
  let beatActive = false;

  // Synced Lyrics State
  let syncLines = []; // [{ time: number|null, text: string }]
  let tapCursor = 0;
  let lastActiveLyricIdx = -2;

  const PRESETS = {
    clean:     { bass: 0, mid: 0, treble: 0, tempo: 1.0,  pitch: 0,  vocalCut: 0,  reverb: 5,  echo: 0,  spatial: 0,  preservePitch: true },
    dj:        { bass: 7, mid: -1, treble: 5, tempo: 1.08, pitch: 0,  vocalCut: 0,  reverb: 22, echo: 12, spatial: 20, preservePitch: true },
    slowed:    { bass: 4, mid: 0, treble: -2, tempo: 0.84, pitch: 0, vocalCut: 0,  reverb: 58, echo: 18, spatial: 25, preservePitch: false },
    nightcore: { bass: 2, mid: 1, treble: 4, tempo: 1.24, pitch: 0,  vocalCut: 0,  reverb: 12, echo: 0,  spatial: 10, preservePitch: false },
    lofi:      { bass: 5, mid: 2, treble: -6, tempo: 0.92, pitch: 0, vocalCut: 0,  reverb: 38, echo: 16, spatial: 15, preservePitch: true },
    bass:      { bass: 10, mid: -2, treble: 2, tempo: 1.0, pitch: 0, vocalCut: 0,  reverb: 8,  echo: 0,  spatial: 0,  preservePitch: true },
    warm:      { bass: 3, mid: 3, treble: -2, tempo: 1.0,  pitch: 0,  vocalCut: 0,  reverb: 18, echo: 8,  spatial: 0,  preservePitch: true },
    karaoke:   { bass: 2, mid: 0, treble: 2, tempo: 1.0,  pitch: 0,  vocalCut: 95, reverb: 15, echo: 0,  spatial: 0,  preservePitch: true },
    eightd:    { bass: 3, mid: 0, treble: 3, tempo: 1.0,  pitch: 0,  vocalCut: 0,  reverb: 45, echo: 10, spatial: 95, preservePitch: true },
  };

  function setStatus(id, msg, isErr = false) {
    const el = $(id);
    if (!el) return;
    el.textContent = msg;
    el.classList.toggle("err", Boolean(isErr));
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function fmtLrcTime(sec) {
    const s = Math.max(0, sec || 0);
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
  }

  function fmtSrtTime(sec) {
    const s = Math.max(0, sec || 0);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const whole = Math.floor(s % 60);
    const ms = Math.round((s - Math.floor(s)) * 1000);
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(whole).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
  }

  // ---------- Tabs ----------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // ---------- Safe Response & Gemini Header Helpers ----------
  async function parseJsonSafe(res) {
    const text = await res.text();
    if (!text) {
      throw new Error(`Server returned an empty response (HTTP ${res.status}). On free cloud hosting, please retry in a few seconds or use a shorter clip.`);
    }
    try {
      return JSON.parse(text);
    } catch {
      throw new Error(`Unexpected server response (HTTP ${res.status}): ${text.slice(0, 140)}`);
    }
  }

  function aiHeaders(extra = {}) {
    const headers = { ...extra };
    const savedKey = (localStorage.getItem("aimusic_gemini_key") || "").trim();
    const savedModel = (localStorage.getItem("aimusic_gemini_model") || "").trim();
    if (savedKey) headers["X-Gemini-Api-Key"] = savedKey;
    if (savedModel) headers["X-Gemini-Model"] = savedModel;
    return headers;
  }

  // ---------- Health & Settings ----------
  async function refreshHealth() {
    try {
      const res = await fetch("/health");
      const data = await parseJsonSafe(res);
      $("pillServer").textContent = "Studio Online";
      $("pillServer").className = "pill ok";
      $("pillFfmpeg").textContent = `FFmpeg: ${data.ffmpeg}`;
      $("pillFfmpeg").className = "pill ok";

      const localKey = (localStorage.getItem("aimusic_gemini_key") || "").trim();
      if (data.gemini_configured || localKey) {
        $("pillGemini").textContent = data.gemini_configured ? "Gemini AI: Ready" : "Gemini AI: Saved (Browser)";
        $("pillGemini").className = "pill ok";
      } else {
        $("pillGemini").textContent = "Gemini AI: Add Key in Settings";
        $("pillGemini").className = "pill warn";
      }

      if (data.mdx_neural === "ready") {
        $("mdxOpt").disabled = false;
        $("mdxOpt").textContent = "UVR Neural AI (MDX-Net · Full Vocal Kill)";
      }

      if (data.demucs === "installed") {
        $("demucsOpt").disabled = false;
        $("demucsOpt").textContent = "Demucs Neural AI (Installed)";
      }

      $("diagBox").textContent = [
        `Status: ${data.status}`,
        `FFmpeg Engine: ${data.ffmpeg}`,
        `Neural AI (MDX-Net): ${data.mdx_neural || "unavailable"}`,
        `Spectral Karaoke: ${data.spectral_separation}`,
        `Demucs Neural AI: ${data.demucs}`,
        `Gemini Model: ${data.gemini_model}`,
        `Access URLs:\n  - ${(data.urls || []).join("\n  - ")}`,
      ].join("\n");
    } catch {
      $("pillServer").textContent = "Server Offline";
      $("pillServer").className = "pill warn";
    }
  }

  async function refreshSettings() {
    try {
      const res = await fetch("/api/settings");
      const data = await parseJsonSafe(res);
      const localModel = localStorage.getItem("aimusic_gemini_model");
      const localKey = (localStorage.getItem("aimusic_gemini_key") || "").trim();
      $("geminiModelSelect").value = localModel || data.gemini_model || "gemini-3.8-flash";
      if (data.gemini_configured) {
        setStatus("settingsStatus", `Gemini API key configured on server (${data.gemini_key_masked}).`);
      } else if (localKey) {
        setStatus("settingsStatus", `Gemini API key saved in this browser (${localKey.slice(0, 6)}...${localKey.slice(-4)}). For all devices, also add GEMINI_API_KEY in Render Environment.`);
      } else {
        setStatus("settingsStatus", "No Gemini API key saved yet. Paste your free key from Google AI Studio above.");
      }
    } catch (e) {
      setStatus("settingsStatus", `Could not read settings: ${e.message}`, true);
    }
  }

  $("saveSettingsBtn").addEventListener("click", async () => {
    const key = $("geminiKeyInput").value.trim();
    const model = $("geminiModelSelect").value;
    const payload = { gemini_model: model };
    if (key) {
      payload.gemini_api_key = key;
      localStorage.setItem("aimusic_gemini_key", key);
    }
    localStorage.setItem("aimusic_gemini_model", model);

    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await parseJsonSafe(res);
      $("geminiKeyInput").value = "";
      setStatus(
        "settingsStatus",
        data.gemini_configured
          ? `Saved! Gemini configured (${data.gemini_key_masked}) using ${data.gemini_model}.`
          : `Model saved (${data.gemini_model}), but no API key is set yet.`
      );
      refreshHealth();
    } catch (e) {
      setStatus("settingsStatus", `Failed to save settings: ${e.message}`, true);
    }
  });

  $("pillGemini").addEventListener("click", () => {
    const settingsTabBtn = document.querySelector('.tab-btn[data-tab="settings"]');
    if (settingsTabBtn) settingsTabBtn.click();
    $("geminiKeyInput").focus();
  });

  $("testGeminiBtn").addEventListener("click", async () => {
    $("testGeminiBtn").disabled = true;
    setStatus("settingsStatus", "Testing Gemini API connection...");
    try {
      const res = await fetch("/api/test-gemini", { method: "POST", headers: aiHeaders() });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Test failed");
      setStatus("settingsStatus", `Connected! Model ${data.model} replied: "${data.reply}".`);
      refreshHealth();
    } catch (e) {
      setStatus("settingsStatus", e.message, true);
    } finally {
      $("testGeminiBtn").disabled = false;
    }
  });

  // ---------- Web Audio Graph ----------
  function createImpulseResponse(ctx, seconds = 2.0, decay = 2.6) {
    const length = Math.floor(ctx.sampleRate * seconds);
    const buffer = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / length, decay);
      }
    }
    return buffer;
  }

  async function ensureAudioGraph() {
    if (!audioCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
    }
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }
    if (nodes) return;

    const player = $("player");
    const source = audioCtx.createMediaElementSource(player);

    // Live Bass-Preserving Karaoke Node
    const lowKeep = audioCtx.createBiquadFilter();
    lowKeep.type = "lowpass";
    lowKeep.frequency.value = 120;

    const highBand = audioCtx.createBiquadFilter();
    highBand.type = "highpass";
    highBand.frequency.value = 120;

    const dryStereoGain = audioCtx.createGain();
    const bassKeepGain = audioCtx.createGain();
    const sideKaraokeGain = audioCtx.createGain();

    const splitter = audioCtx.createChannelSplitter(2);
    const invR = audioCtx.createGain();
    invR.gain.value = -1;
    const sideSum = audioCtx.createGain();
    sideSum.gain.value = 0.75;

    source.connect(lowKeep);
    lowKeep.connect(bassKeepGain);

    source.connect(highBand);
    highBand.connect(dryStereoGain);
    highBand.connect(splitter);
    splitter.connect(sideSum, 0);
    splitter.connect(invR, 1);
    invR.connect(sideSum);
    sideSum.connect(sideKaraokeGain);

    // Sum into 3-Band EQ
    const preEqSum = audioCtx.createGain();
    dryStereoGain.connect(preEqSum);
    bassKeepGain.connect(preEqSum);
    sideKaraokeGain.connect(preEqSum);

    const eqBass = audioCtx.createBiquadFilter();
    eqBass.type = "lowshelf";
    eqBass.frequency.value = 150;

    const eqMid = audioCtx.createBiquadFilter();
    eqMid.type = "peaking";
    eqMid.frequency.value = 1000;
    eqMid.Q.value = 1.0;

    const eqTreble = audioCtx.createBiquadFilter();
    eqTreble.type = "highshelf";
    eqTreble.frequency.value = 4000;

    // 8D Stereo Auto-Panner
    const panner = audioCtx.createStereoPanner();
    const lfo = audioCtx.createOscillator();
    lfo.frequency.value = 0.16;
    const lfoGain = audioCtx.createGain();
    lfoGain.gain.value = 0;
    lfo.connect(lfoGain);
    lfoGain.connect(panner.pan);
    lfo.start();

    // Reverb & Echo
    const convolver = audioCtx.createConvolver();
    convolver.buffer = createImpulseResponse(audioCtx, 2.2, 2.5);
    const dryMix = audioCtx.createGain();
    const reverbWet = audioCtx.createGain();

    const delayNode = audioCtx.createDelay(1.0);
    delayNode.delayTime.value = 0.28;
    const delayFeedback = audioCtx.createGain();
    delayFeedback.gain.value = 0.36;
    const echoWet = audioCtx.createGain();
    delayNode.connect(delayFeedback);
    delayFeedback.connect(delayNode);

    const masterBus = audioCtx.createGain();
    const beatGain = audioCtx.createGain();
    beatGain.gain.value = 0.45;
    beatGain.connect(masterBus);

    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 128;
    recordDest = audioCtx.createMediaStreamDestination();

    preEqSum.connect(eqBass);
    eqBass.connect(eqMid);
    eqMid.connect(eqTreble);
    eqTreble.connect(panner);

    panner.connect(dryMix);
    panner.connect(convolver);
    convolver.connect(reverbWet);
    panner.connect(delayNode);
    delayNode.connect(echoWet);

    dryMix.connect(masterBus);
    reverbWet.connect(masterBus);
    echoWet.connect(masterBus);

    masterBus.connect(analyser);
    analyser.connect(audioCtx.destination);
    masterBus.connect(recordDest);

    nodes = {
      dryStereoGain,
      bassKeepGain,
      sideKaraokeGain,
      eqBass,
      eqMid,
      eqTreble,
      lfoGain,
      convolver,
      dryMix,
      reverbWet,
      echoWet,
      beatGain,
      masterBus,
    };

    applyRemixControls();
    startVisualizer();
  }

  function getRemixParams() {
    return {
      bass_db: parseFloat($("bassSlider").value),
      mid_db: parseFloat($("midSlider").value),
      treble_db: parseFloat($("trebleSlider").value),
      tempo: parseFloat($("tempoSlider").value),
      pitch_semitones: parseFloat($("pitchSlider").value),
      preserve_pitch: $("preservePitchToggle").checked,
      vocal_cut: parseFloat($("vocalCutSlider").value),
      reverb: parseFloat($("reverbSlider").value),
      echo: parseFloat($("echoSlider").value),
      stereo_width: parseFloat($("spatialSlider").value),
      normalize: true,
    };
  }

  function applyRemixControls() {
    const p = getRemixParams();
    $("bassVal").textContent = `${p.bass_db > 0 ? "+" : ""}${p.bass_db} dB`;
    $("midVal").textContent = `${p.mid_db > 0 ? "+" : ""}${p.mid_db} dB`;
    $("trebleVal").textContent = `${p.treble_db > 0 ? "+" : ""}${p.treble_db} dB`;
    $("tempoVal").textContent = `${p.tempo.toFixed(2)}×`;
    $("pitchVal").textContent = `${p.pitch_semitones > 0 ? "+" : ""}${p.pitch_semitones} st`;
    $("vocalCutVal").textContent = `${p.vocal_cut}%`;
    $("reverbVal").textContent = `${p.reverb}%`;
    $("echoVal").textContent = `${p.echo}%`;
    $("spatialVal").textContent = `${p.stereo_width}%`;

    const player = $("player");
    player.playbackRate = p.tempo;
    if ("preservesPitch" in player) {
      player.preservesPitch = p.preserve_pitch;
    }

    if (!nodes) return;
    const cut = p.vocal_cut / 100;
    nodes.dryStereoGain.gain.value = 1.0 - cut;
    nodes.bassKeepGain.gain.value = cut;
    nodes.sideKaraokeGain.gain.value = cut * 1.15;

    nodes.eqBass.gain.value = p.bass_db;
    nodes.eqMid.gain.value = p.mid_db;
    nodes.eqTreble.gain.value = p.treble_db;

    const rev = p.reverb / 100;
    nodes.dryMix.gain.value = 1.0 - rev * 0.35;
    nodes.reverbWet.gain.value = rev * 1.15;
    nodes.echoWet.gain.value = (p.echo / 100) * 0.75;
    nodes.lfoGain.gain.value = (p.stereo_width / 100) * 0.85;
  }

  [
    "bassSlider",
    "midSlider",
    "trebleSlider",
    "tempoSlider",
    "pitchSlider",
    "vocalCutSlider",
    "reverbSlider",
    "echoSlider",
    "spatialSlider",
    "preservePitchToggle",
  ].forEach((id) => $(id).addEventListener("input", applyRemixControls));

  $("presetRow").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip[data-preset]");
    if (!chip) return;
    document.querySelectorAll("#presetRow .chip").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    const cfg = PRESETS[chip.dataset.preset];
    if (!cfg) return;
    $("bassSlider").value = cfg.bass;
    $("midSlider").value = cfg.mid;
    $("trebleSlider").value = cfg.treble;
    $("tempoSlider").value = cfg.tempo;
    $("pitchSlider").value = cfg.pitch;
    $("vocalCutSlider").value = cfg.vocalCut;
    $("reverbSlider").value = cfg.reverb;
    $("echoSlider").value = cfg.echo;
    $("spatialSlider").value = cfg.spatial;
    $("preservePitchToggle").checked = cfg.preservePitch;
    applyRemixControls();
  });

  $("resetRemixBtn").addEventListener("click", () => {
    const cleanChip = document.querySelector('#presetRow .chip[data-preset="clean"]');
    if (cleanChip) cleanChip.click();
  });

  $("aiRemixBtn").addEventListener("click", async () => {
    const prompt = $("aiRemixPrompt").value.trim();
    if (!prompt) {
      $("aiRemixStatus").classList.remove("hidden");
      setStatus("aiRemixStatus", "Describe your remix vibe first (e.g. 'Bollywood lofi slowed + reverb').", true);
      return;
    }
    $("aiRemixBtn").disabled = true;
    $("aiRemixStatus").classList.remove("hidden");
    setStatus("aiRemixStatus", "Gemini AI is designing your remix settings...");

    try {
      const res = await fetch("/api/ai-remix", {
        method: "POST",
        headers: aiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ prompt }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "AI remix failed");

      const s = data.settings;
      $("bassSlider").value = s.bass_db;
      $("midSlider").value = s.mid_db;
      $("trebleSlider").value = s.treble_db;
      $("tempoSlider").value = s.tempo;
      $("pitchSlider").value = s.pitch_semitones;
      $("preservePitchToggle").checked = Boolean(s.preserve_pitch);
      $("vocalCutSlider").value = s.vocal_cut;
      $("reverbSlider").value = s.reverb;
      $("echoSlider").value = s.echo;
      $("spatialSlider").value = s.stereo_width;
      applyRemixControls();

      document.querySelectorAll("#presetRow .chip").forEach((c) => c.classList.remove("active"));

      if (s.beat_style && s.beat_style !== "off") {
        $("beatStyle").value = s.beat_style;
        $("beatBpm").value = s.beat_bpm;
        $("beatBpmVal").textContent = String(s.beat_bpm);
        await ensureAudioGraph();
        beatActive = true;
        $("beatToggleBtn").textContent = "■ Stop Beat Layer";
        restartBeatLoop();
      } else {
        $("beatStyle").value = "off";
        beatActive = false;
        $("beatToggleBtn").textContent = "▶ Start Beat Layer";
        restartBeatLoop();
      }

      setStatus("aiRemixStatus", `Applied AI Remix: ${data.explanation}`);
    } catch (e) {
      setStatus("aiRemixStatus", e.message, true);
    } finally {
      $("aiRemixBtn").disabled = false;
    }
  });

  // ---------- Spectrum Visualizer ----------
  function startVisualizer() {
    const canvas = $("spectrum");
    const ctx2d = canvas.getContext("2d");
    const data = new Uint8Array(analyser.frequencyBinCount);

    function draw() {
      requestAnimationFrame(draw);
      analyser.getByteFrequencyData(data);
      const w = canvas.width;
      const h = canvas.height;
      ctx2d.clearRect(0, 0, w, h);

      const barCount = data.length;
      const gap = 3;
      const barW = Math.max(2, (w - gap * barCount) / barCount);

      for (let i = 0; i < barCount; i++) {
        const val = data[i] / 255;
        const barH = Math.max(3, val * (h - 8));
        const x = i * (barW + gap);
        const y = h - barH;
        const grad = ctx2d.createLinearGradient(0, y, 0, h);
        grad.addColorStop(0, "#25c9b8");
        grad.addColorStop(1, "#8c5cf6");
        ctx2d.fillStyle = grad;
        ctx2d.fillRect(x, y, barW, barH);
      }
    }
    draw();
  }

  // ---------- Track Loading & Transport ----------
  function loadAudioBlob(blob, filename, subtitle = "") {
    currentFileBlob = blob;
    currentFileName = filename || "track.mp3";
    if (currentMediaUrl) URL.revokeObjectURL(currentMediaUrl);
    currentMediaUrl = URL.createObjectURL(blob);

    const player = $("player");
    player.src = currentMediaUrl;
    $("trackName").textContent = currentFileName;
    $("trackSub").textContent = subtitle || `${(blob.size / 1048576).toFixed(2)} MB · Ready in studio`;
    $("playBtn").disabled = false;
    $("seekBar").disabled = false;
    $("playBtn").textContent = "▶ Play";
    setStatus("remixStatus", `Loaded "${currentFileName}". Adjust sliders and press Play.`);
    setStatus("sepStatus", `Ready to separate vocals from "${currentFileName}".`);
  }

  $("fileInput").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) loadAudioBlob(f, f.name);
  });

  const dz = $("dropzone");
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const f = e.dataTransfer.files[0];
    if (f) loadAudioBlob(f, f.name);
  });

  $("demoBtn").addEventListener("click", async () => {
    $("demoBtn").disabled = true;
    $("demoBtn").textContent = "Loading...";
    try {
      const res = await fetch("/api/demo-track");
      if (!res.ok) throw new Error("Failed to generate demo track");
      const blob = await res.blob();
      loadAudioBlob(blob, "AI_Studio_Demo_110BPM.mp3", "Built-in 110 BPM stereo demo track (with center lead for karaoke testing)");
    } catch (e) {
      setStatus("remixStatus", e.message, true);
    } finally {
      $("demoBtn").disabled = false;
      $("demoBtn").textContent = "Load Demo Beat";
    }
  });

  async function togglePlay() {
    const player = $("player");
    if (!player.src) return;
    await ensureAudioGraph();
    if (player.paused) {
      await player.play();
    } else {
      player.pause();
    }
  }

  $("playBtn").addEventListener("click", togglePlay);
  $("stagePlayBtn").addEventListener("click", togglePlay);

  $("player").addEventListener("play", () => {
    ensureAudioGraph().catch(() => {});
    $("playBtn").textContent = "⏸ Pause";
    $("stagePlayBtn").textContent = "⏸ Pause";
  });

  $("player").addEventListener("pause", () => {
    $("playBtn").textContent = "▶ Play";
    $("stagePlayBtn").textContent = "▶ Play";
  });

  $("player").addEventListener("timeupdate", () => {
    const player = $("player");
    const dur = player.duration || 0;
    const cur = player.currentTime || 0;
    if (dur > 0) {
      $("seekBar").value = ((cur / dur) * 100).toFixed(2);
    }
    const label = `${fmtTime(cur)} / ${fmtTime(dur)}`;
    $("timeDisplay").textContent = label;
    $("stageTime").textContent = label;
    updateKaraokeDisplay(cur);
  });

  $("seekBar").addEventListener("input", () => {
    const player = $("player");
    if (!player.duration) return;
    player.currentTime = (parseFloat($("seekBar").value) / 100) * player.duration;
  });

  // ---------- Built-In Drum Beat Machine ----------
  function triggerDrum(type, when) {
    if (!audioCtx || !nodes) return;
    if (type === "kick") {
      const osc = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      osc.frequency.setValueAtTime(140, when);
      osc.frequency.exponentialRampToValueAtTime(46, when + 0.12);
      g.gain.setValueAtTime(0.9, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + 0.22);
      osc.connect(g);
      g.connect(nodes.beatGain);
      osc.start(when);
      osc.stop(when + 0.24);
    } else if (type === "snare") {
      const len = Math.floor(audioCtx.sampleRate * 0.14);
      const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      const bp = audioCtx.createBiquadFilter();
      bp.type = "highpass";
      bp.frequency.value = 950;
      const g = audioCtx.createGain();
      g.gain.setValueAtTime(0.45, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + 0.14);
      src.connect(bp);
      bp.connect(g);
      g.connect(nodes.beatGain);
      src.start(when);
    } else if (type === "hat") {
      const len = Math.floor(audioCtx.sampleRate * 0.05);
      const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      const hp = audioCtx.createBiquadFilter();
      hp.type = "highpass";
      hp.frequency.value = 6500;
      const g = audioCtx.createGain();
      g.gain.setValueAtTime(0.22, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + 0.05);
      src.connect(hp);
      hp.connect(g);
      g.connect(nodes.beatGain);
      src.start(when);
    } else if (type === "perc") {
      const osc = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(240, when);
      osc.frequency.exponentialRampToValueAtTime(115, when + 0.09);
      g.gain.setValueAtTime(0.45, when);
      g.gain.exponentialRampToValueAtTime(0.001, when + 0.11);
      osc.connect(g);
      g.connect(nodes.beatGain);
      osc.start(when);
      osc.stop(when + 0.12);
    }
  }

  const BEAT_PATTERNS = {
    club: { k: [1,0,0,0, 1,0,0,0], s: [0,0,1,0, 0,0,1,0], h: [1,1,1,1, 1,1,1,1], p: [0,0,0,0, 0,0,0,0] },
    lofi: { k: [1,0,0,1, 0,0,1,0], s: [0,0,1,0, 0,0,1,0], h: [1,0,1,0, 1,0,1,1], p: [0,0,0,0, 0,1,0,0] },
    trap: { k: [1,0,0,1, 0,1,0,0], s: [0,0,0,0, 1,0,0,0], h: [1,1,1,1, 1,1,1,1], p: [0,0,1,0, 0,0,0,1] },
    desi: { k: [1,0,0,1, 0,0,1,0], s: [0,0,1,0, 0,1,0,1], h: [1,0,1,1, 1,0,1,1], p: [1,0,1,0, 1,1,0,1] },
  };

  function restartBeatLoop() {
    if (beatTimer) {
      clearInterval(beatTimer);
      beatTimer = null;
    }
    const style = $("beatStyle").value;
    if (!beatActive || style === "off") return;
    const bpm = parseInt($("beatBpm").value, 10) || 110;
    const stepMs = (60000 / bpm) / 2; // 8th-note steps
    const pat = BEAT_PATTERNS[style];

    beatTimer = setInterval(() => {
      if (!audioCtx || !pat) return;
      const idx = beatStep % 8;
      const t = audioCtx.currentTime + 0.02;
      if (pat.k[idx]) triggerDrum("kick", t);
      if (pat.s[idx]) triggerDrum("snare", t);
      if (pat.h[idx]) triggerDrum("hat", t);
      if (pat.p[idx]) triggerDrum("perc", t);
      beatStep++;
    }, stepMs);
  }

  $("beatToggleBtn").addEventListener("click", async () => {
    await ensureAudioGraph();
    if ($("beatStyle").value === "off") {
      $("beatStyle").value = "club";
    }
    beatActive = !beatActive;
    $("beatToggleBtn").textContent = beatActive ? "■ Stop Beat Layer" : "▶ Start Beat Layer";
    restartBeatLoop();
  });

  $("beatStyle").addEventListener("change", () => {
    if ($("beatStyle").value === "off") {
      beatActive = false;
      $("beatToggleBtn").textContent = "▶ Start Beat Layer";
    }
    restartBeatLoop();
  });

  $("beatBpm").addEventListener("input", () => {
    $("beatBpmVal").textContent = $("beatBpm").value;
    restartBeatLoop();
  });

  $("beatVol").addEventListener("input", () => {
    $("beatVolVal").textContent = `${$("beatVol").value}%`;
    if (nodes) nodes.beatGain.gain.value = parseFloat($("beatVol").value) / 100;
  });

  // ---------- Studio FFmpeg Remix Export & Browser Recording ----------
  async function downloadViaBlob(url, filename) {
    const res = await fetch(url);
    if (!res.ok) throw new Error("Download failed");
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = objUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(objUrl), 20000);
  }

  function bindBlobDownload(linkEl, url, filename, statusId) {
    linkEl.href = url;
    linkEl.download = filename;
    linkEl.onclick = async (e) => {
      e.preventDefault();
      try {
        await downloadViaBlob(url, filename);
      } catch (err) {
        if (statusId) setStatus(statusId, `Download error: ${err.message}`, true);
      }
    };
  }

  async function exportStudioRemix(format) {
    if (!currentFileBlob) {
      setStatus("remixStatus", "Please load a song or demo beat first.", true);
      return;
    }
    $("exportMp3Btn").disabled = true;
    $("exportWavBtn").disabled = true;
    setStatus("remixStatus", `Rendering ${format.toUpperCase()} remix on local FFmpeg engine...`);

    try {
      const fd = new FormData();
      fd.append("file", currentFileBlob, currentFileName);
      const params = { ...getRemixParams(), format };
      fd.append("params", JSON.stringify(params));
      fd.append("async", "1");

      const res = await fetch("/api/remix", { method: "POST", body: fd });
      const init = await parseJsonSafe(res);
      if (!res.ok) throw new Error(init.detail || "Remix render failed");
      const data = init.status === "processing" ? await pollJobStatus(init.job_id, "remixStatus") : init;

      await downloadViaBlob(data.download_url, data.filename);
      setStatus("remixStatus", `Done! Downloaded ${data.filename}.`);
    } catch (e) {
      setStatus("remixStatus", `Export error: ${e.message}`, true);
    } finally {
      $("exportMp3Btn").disabled = false;
      $("exportWavBtn").disabled = false;
    }
  }

  $("exportMp3Btn").addEventListener("click", () => exportStudioRemix("mp3"));
  $("exportWavBtn").addEventListener("click", () => exportStudioRemix("wav"));

  $("recordBtn").addEventListener("click", async () => {
    try {
      await ensureAudioGraph();
      const player = $("player");
      if (player.src && player.paused) {
        await player.play();
      }
      recordChunks = [];
      recorder = new MediaRecorder(recordDest.stream);
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) recordChunks.push(e.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(recordChunks, { type: recorder.mimeType || "audio/webm" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "AI_Music_Studio_Live_Mix.webm";
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 20000);
        setStatus("remixStatus", "Live recording downloaded (.webm).");
      };
      recorder.start();
      $("recordBtn").disabled = true;
      $("stopRecordBtn").disabled = false;
      setStatus("remixStatus", "Recording live mix (including beat layer & mic if active)...");
    } catch (e) {
      setStatus("remixStatus", `Recording error: ${e.message}`, true);
    }
  });

  $("stopRecordBtn").addEventListener("click", () => {
    if (recorder && recorder.state !== "inactive") recorder.stop();
    $("recordBtn").disabled = false;
    $("stopRecordBtn").disabled = true;
  });

  // ---------- Vocal Separation / Karaoke Builder ----------
  $("sepStrength").addEventListener("input", () => {
    $("sepStrengthVal").textContent = `${$("sepStrength").value}%`;
  });

  function applyStemsResult(data) {
    $("instAudio").src = data.instrumental_url;
    $("vocAudio").src = data.vocals_url;
    bindBlobDownload($("dlInstLink"), data.instrumental_url, `instrumental.${data.format}`, "sepStatus");
    bindBlobDownload($("dlVocLink"), data.vocals_url, `vocals.${data.format}`, "sepStatus");
    bindBlobDownload($("dlZipLink"), data.zip_url, "AI_Music_Stems.zip", "sepStatus");
    $("stemsResult").classList.remove("hidden");
  }

  async function pollJobStatus(jobId, statusId) {
    for (let attempt = 0; attempt < 240; attempt++) {
      await new Promise((r) => setTimeout(r, 1500));
      const res = await fetch(`/api/job-status/${jobId}`);
      const st = await parseJsonSafe(res);
      if (st.status === "done") return st.result;
      if (st.status === "error") throw new Error(st.detail || "Job failed");
      if (st.message) setStatus(statusId, st.message);
    }
    throw new Error("Processing timed out. Please try a shorter track.");
  }

  $("separateBtn").addEventListener("click", async () => {
    if (!currentFileBlob) {
      setStatus("sepStatus", "Load a song at the top first.", true);
      return;
    }
    $("separateBtn").disabled = true;
    $("autoKaraokeBtn").disabled = true;
    setStatus("sepStatus", "Removing vocals and isolating instrumental... Please wait.");

    try {
      const fd = new FormData();
      fd.append("file", currentFileBlob, currentFileName);
      fd.append("mode", $("sepMode").value);
      fd.append("format", $("sepFormat").value);
      fd.append("strength", (parseFloat($("sepStrength").value) / 100).toFixed(2));
      fd.append("preserve_bass", $("preserveBassCheck").checked ? "true" : "false");
      fd.append("async", "1");

      const res = await fetch("/api/separate", { method: "POST", body: fd });
      const init = await parseJsonSafe(res);
      if (!res.ok) throw new Error(init.detail || "Separation failed");
      const data = init.status === "processing" ? await pollJobStatus(init.job_id, "sepStatus") : init;

      applyStemsResult(data);
      setStatus("sepStatus", `Stems ready (${data.mode})! Preview below or load Instrumental into Studio Deck.`);
    } catch (e) {
      setStatus("sepStatus", `Separation error: ${e.message}`, true);
    } finally {
      $("separateBtn").disabled = false;
      $("autoKaraokeBtn").disabled = false;
    }
  });

  async function runAutoKaraoke() {
    if (!currentFileBlob) {
      const karaokeTabBtn = document.querySelector('.tab-btn[data-tab="karaoke"]');
      if (karaokeTabBtn) karaokeTabBtn.click();
      setStatus("sepStatus", "Choose a song at the top first, then click 1-Click Auto Karaoke.", true);
      return;
    }

    const karaokeTabBtn = document.querySelector('.tab-btn[data-tab="karaoke"]');
    if (karaokeTabBtn) karaokeTabBtn.click();

    $("autoKaraokeBtn").disabled = true;
    $("autoKaraokeTopBtn").disabled = true;
    $("separateBtn").disabled = true;
    setStatus("sepStatus", "Removing vocals & auto-detecting lyrics in the song's language...");

    try {
      const fd = new FormData();
      fd.append("file", currentFileBlob, currentFileName);
      fd.append("mode", $("sepMode").value);
      fd.append("format", $("sepFormat").value);
      fd.append("strength", (parseFloat($("sepStrength").value) / 100).toFixed(2));
      fd.append("preserve_bass", $("preserveBassCheck").checked ? "true" : "false");
      fd.append("async", "1");

      const res = await fetch("/api/auto-karaoke", { method: "POST", headers: aiHeaders(), body: fd });
      const init = await parseJsonSafe(res);
      if (!res.ok) throw new Error(init.detail || "Auto Karaoke failed");
      const data = init.status === "processing" ? await pollJobStatus(init.job_id, "sepStatus") : init;

      applyStemsResult(data);
      await loadStemUrlIntoDeck(data.instrumental_url, `Karaoke_${currentFileName.replace(/\.[^.]+$/, "")}.${data.format}`);

      if (data.language) $("lyricsLang").value = data.language;
      if (data.title) $("karaokeTitle").value = data.title;

      if (data.lrc_text && Array.isArray(data.lines) && data.lines.length > 0) {
        $("lyricsEditor").value = data.lrc_text;
        parseLyricsIntoSync(data.lrc_text);
        setStatus("lyricsStatus", `Auto-transcribed ${data.lines.length} synced lines in ${data.language || "song language"}!`);
        setStatus("sepStatus", `Karaoke Ready (${data.mode})! Vocals removed & ${data.lines.length} ${data.language || ""} scrolling lyrics synced.`);
      } else {
        setStatus("sepStatus", data.lyrics_note || "Vocals removed and Karaoke Instrumental loaded! Press ▶ Play to sing.");
      }

      // Start playback automatically with the vocal-removed track and scrolling lyrics
      try {
        await ensureAudioGraph();
        await $("player").play();
      } catch {
        // Ignore browser autoplay restrictions; user can tap Play
      }
    } catch (e) {
      setStatus("sepStatus", `Auto Karaoke error: ${e.message}`, true);
    } finally {
      $("autoKaraokeBtn").disabled = false;
      $("autoKaraokeTopBtn").disabled = false;
      $("separateBtn").disabled = false;
    }
  }

  $("autoKaraokeBtn").addEventListener("click", runAutoKaraoke);
  $("autoKaraokeTopBtn").addEventListener("click", runAutoKaraoke);

  async function loadStemUrlIntoDeck(url, label) {
    const res = await fetch(url);
    const blob = await res.blob();
    loadAudioBlob(blob, label, "Loaded from Karaoke Stem Separator");
    $("vocalCutSlider").value = 0;
    applyRemixControls();
  }

  $("loadInstBtn").addEventListener("click", () => {
    if ($("instAudio").src) {
      loadStemUrlIntoDeck($("instAudio").src, `Karaoke_Instrumental.${$("sepFormat").value}`);
    }
  });

  $("loadVocBtn").addEventListener("click", () => {
    if ($("vocAudio").src) {
      loadStemUrlIntoDeck($("vocAudio").src, `Isolated_Vocals.${$("sepFormat").value}`);
    }
  });

  // ---------- Live Sing-Along Microphone ----------
  $("micGain").addEventListener("input", () => {
    $("micGainVal").textContent = `${$("micGain").value}%`;
    if (micNodes) micNodes.gain.gain.value = parseFloat($("micGain").value) / 100;
  });

  $("micReverb").addEventListener("input", () => {
    $("micReverbVal").textContent = `${$("micReverb").value}%`;
    if (micNodes) micNodes.revSend.gain.value = (parseFloat($("micReverb").value) / 100) * 0.9;
  });

  $("micToggleBtn").addEventListener("click", async () => {
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
      if (micNodes) {
        micNodes.source.disconnect();
        micNodes = null;
      }
      $("micToggleBtn").textContent = "🎙️ Enable Live Mic";
      setStatus("micStatus", "Microphone turned off.");
      return;
    }

    try {
      await ensureAudioGraph();
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
      });
      const source = audioCtx.createMediaStreamSource(micStream);
      const gain = audioCtx.createGain();
      gain.gain.value = parseFloat($("micGain").value) / 100;
      const revSend = audioCtx.createGain();
      revSend.gain.value = (parseFloat($("micReverb").value) / 100) * 0.9;

      source.connect(gain);
      gain.connect(audioCtx.destination);
      gain.connect(recordDest);
      gain.connect(revSend);
      revSend.connect(nodes.convolver);

      micNodes = { source, gain, revSend };
      $("micToggleBtn").textContent = "🔇 Disable Live Mic";
      setStatus("micStatus", "Live Mic active! Sing along now (or hit Record Live Mix in Remix Deck).");
    } catch (e) {
      setStatus("micStatus", `Mic permission error: ${e.message}`, true);
    }
  });

  // ---------- Any-Language AI Lyrics & Translation ----------
  $("langChips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip[data-lang]");
    if (!chip) return;
    document.querySelectorAll("#langChips .chip").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    $("lyricsLang").value = chip.dataset.lang;
  });

  $("genLyricsBtn").addEventListener("click", async () => {
    const theme = $("lyricsTheme").value.trim();
    const language = $("lyricsLang").value.trim() || "Hindi";
    const mood = $("lyricsMood").value.trim() || "Melodic";
    if (!theme) {
      setStatus("lyricsStatus", "Enter a song theme or prompt first.", true);
      return;
    }
    $("genLyricsBtn").disabled = true;
    setStatus("lyricsStatus", `Generating ${language} lyrics with Gemini AI...`);

    try {
      const res = await fetch("/api/lyrics", {
        method: "POST",
        headers: aiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          theme,
          language,
          mood,
          include_romanized: $("romanizedCheck").checked,
        }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Lyrics generation failed");
      $("lyricsEditor").value = data.lyrics || "";
      parseLyricsIntoSync(data.lyrics || "");
      setStatus("lyricsStatus", `Generated ${language} lyrics and loaded lines for karaoke sync!`);
    } catch (e) {
      setStatus("lyricsStatus", e.message, true);
    } finally {
      $("genLyricsBtn").disabled = false;
    }
  });

  async function runTransform(mode) {
    const lyrics = $("lyricsEditor").value.trim();
    const target = $("translateTarget").value.trim();
    if (!lyrics || !target) {
      setStatus("lyricsStatus", "Enter lyrics above and a target language first.", true);
      return;
    }
    setStatus("lyricsStatus", `${mode === "transliterate" ? "Converting script" : "Translating"} to ${target}...`);
    try {
      const res = await fetch("/api/translate-lyrics", {
        method: "POST",
        headers: aiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ lyrics, target_language: target, mode }),
      });
      const data = await parseJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Transform failed");
      $("lyricsEditor").value = data.lyrics || "";
      parseLyricsIntoSync(data.lyrics || "");
      setStatus("lyricsStatus", `Lyrics updated for ${target}!`);
    } catch (e) {
      setStatus("lyricsStatus", e.message, true);
    }
  }

  $("translateBtn").addEventListener("click", () => runTransform("translate"));
  $("translitBtn").addEventListener("click", () => runTransform("transliterate"));

  $("templateLyricsBtn").addEventListener("click", () => {
    const sample = [
      "[00:00.50] Dil ki dhadkan mein naya sur bajaa",
      "[00:03.20] Raat ke taaron ne geet gungunaaya",
      "[00:06.00] Every beat lifts us higher into the night",
      "[00:09.20] Singing together under neon moonlight",
      "[00:12.40] Chalo gaayein hum saath mein aaj",
    ].join("\n");
    $("lyricsEditor").value = sample;
    parseLyricsIntoSync(sample);
    setStatus("lyricsStatus", "Sample bilingual karaoke lyrics loaded & pre-synced for the Demo Beat!");
  });

  // ---------- Karaoke Sync Engine ----------
  function parseLyricsIntoSync(rawText) {
    const lrcRegex = /^\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]\s*(.*)$/;
    const lines = rawText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && !/^Title:/i.test(l) && !/^Suggested BPM:/i.test(l) && !/^\[(?:Verse|Chorus|Bridge|Outro|Intro).*\]$/i.test(l));

    syncLines = lines.map((line) => {
      const match = line.match(lrcRegex);
      if (match) {
        const t = parseInt(match[1], 10) * 60 + parseFloat(match[2]);
        return { time: t, text: match[3].trim() };
      }
      return { time: null, text: line };
    }).filter((item) => item.text);

    // Auto-distribute timestamps if plain lyrics were pasted so scrolling always works
    if (syncLines.length > 0 && syncLines.every((l) => l.time === null)) {
      const dur = $("player").duration || Math.max(20, syncLines.length * 3.5);
      const step = Math.max(1.2, (dur - 1.5) / syncLines.length);
      syncLines.forEach((item, idx) => {
        item.time = Number((0.8 + idx * step).toFixed(2));
      });
    }

    tapCursor = 0;
    lastActiveLyricIdx = -2;
    renderSyncList();
    renderScrollingKaraoke();
    updateKaraokeDisplay($("player").currentTime || 0);
  }

  function renderScrollingKaraoke() {
    const inlineBox = $("karaokeScrollBox");
    const stageBox = $("stageScrollBox");
    const strip = $("deckLyricStrip");

    if (!syncLines.length) {
      inlineBox.innerHTML = '<div class="k-scroll-line active">Your scrolling karaoke lyrics will appear here</div><div class="k-scroll-line">Click "✨ 1-Click Auto Karaoke" or generate/paste lyrics to start</div>';
      stageBox.innerHTML = '<div class="stage-scroll-line active">Load &amp; sync lyrics to start singing</div>';
      strip.classList.add("hidden");
      return;
    }

    strip.classList.remove("hidden");
    inlineBox.innerHTML = syncLines
      .map((item, idx) => `<div class="k-scroll-line" data-idx="${idx}">${escapeHtml(item.text)}</div>`)
      .join("");
    stageBox.innerHTML = syncLines
      .map((item, idx) => `<div class="stage-scroll-line" data-idx="${idx}">${escapeHtml(item.text)}</div>`)
      .join("");
  }

  function seekToLyricIndex(idx) {
    const item = syncLines[idx];
    if (item && item.time !== null && $("player").src) {
      $("player").currentTime = item.time;
    }
  }

  $("karaokeScrollBox").addEventListener("click", (e) => {
    const row = e.target.closest(".k-scroll-line[data-idx]");
    if (row) seekToLyricIndex(parseInt(row.dataset.idx, 10));
  });

  $("stageScrollBox").addEventListener("click", (e) => {
    const row = e.target.closest(".stage-scroll-line[data-idx]");
    if (row) seekToLyricIndex(parseInt(row.dataset.idx, 10));
  });

  $("deckLyricStrip").addEventListener("click", () => {
    $("openStageTopBtn").click();
  });

  function renderSyncList(activeIdx = -1) {
    const box = $("syncList");
    if (!syncLines.length) {
      box.innerHTML = '<div class="muted" style="padding:12px">No lines loaded yet.</div>';
      return;
    }
    box.innerHTML = syncLines
      .map((item, idx) => {
        const tLabel = item.time === null ? "--:--" : `[${fmtLrcTime(item.time)}]`;
        const cls = ["sync-item", idx === activeIdx ? "active" : "", idx === tapCursor ? "cursor" : ""].join(" ");
        return `<div class="${cls}" data-idx="${idx}"><span class="sync-time">${tLabel}</span><span>${escapeHtml(item.text)}</span></div>`;
      })
      .join("");
  }

  function escapeHtml(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function updateKaraokeDisplay(currentSec) {
    if (!syncLines.length) return;

    let activeIdx = -1;
    for (let i = 0; i < syncLines.length; i++) {
      if (syncLines[i].time !== null && syncLines[i].time <= currentSec + 0.12) {
        activeIdx = i;
      }
    }

    const activeText = activeIdx >= 0 ? syncLines[activeIdx].text : "♪ Instrumental Intro ♪";
    $("deckLyricStrip").textContent = `♪ ${activeText}`;

    if (activeIdx === lastActiveLyricIdx) return;
    lastActiveLyricIdx = activeIdx;

    document.querySelectorAll("#syncList .sync-item").forEach((el, idx) => {
      el.classList.toggle("active", idx === activeIdx);
    });

    const inlineNodes = document.querySelectorAll("#karaokeScrollBox .k-scroll-line");
    inlineNodes.forEach((el, idx) => {
      el.classList.toggle("active", idx === activeIdx);
      el.classList.toggle("past", activeIdx >= 0 && idx < activeIdx);
    });
    if (activeIdx >= 0 && inlineNodes[activeIdx]) {
      inlineNodes[activeIdx].scrollIntoView({ behavior: "smooth", block: "center" });
    }

    const stageNodes = document.querySelectorAll("#stageScrollBox .stage-scroll-line");
    stageNodes.forEach((el, idx) => {
      el.classList.toggle("active", idx === activeIdx);
      el.classList.toggle("past", activeIdx >= 0 && idx < activeIdx);
    });
    if (activeIdx >= 0 && stageNodes[activeIdx]) {
      stageNodes[activeIdx].scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  $("loadSyncBtn").addEventListener("click", () => {
    parseLyricsIntoSync($("lyricsEditor").value);
  });

  function stampCurrentLine() {
    if (!syncLines.length) {
      parseLyricsIntoSync($("lyricsEditor").value);
    }
    if (!syncLines.length || tapCursor >= syncLines.length) return;
    syncLines[tapCursor].time = Number(($("player").currentTime || 0).toFixed(2));
    tapCursor = Math.min(syncLines.length, tapCursor + 1);
    renderSyncList(tapCursor - 1);
    updateKaraokeDisplay($("player").currentTime || 0);
  }

  $("tapSyncBtn").addEventListener("click", stampCurrentLine);

  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !$("player").paused) {
      const tag = document.activeElement?.tagName;
      if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
        e.preventDefault();
        stampCurrentLine();
      }
    }
  });

  $("autoSyncBtn").addEventListener("click", () => {
    if (!syncLines.length) parseLyricsIntoSync($("lyricsEditor").value);
    if (!syncLines.length) return;
    const dur = $("player").duration || Math.max(16, syncLines.length * 3.5);
    const usable = Math.max(4, dur - 1.5);
    const step = usable / syncLines.length;
    syncLines.forEach((item, idx) => {
      item.time = Number((0.8 + idx * step).toFixed(2));
    });
    tapCursor = syncLines.length;
    renderSyncList();
    updateKaraokeDisplay($("player").currentTime || 0);
  });

  $("syncList").addEventListener("click", (e) => {
    const row = e.target.closest(".sync-item[data-idx]");
    if (!row) return;
    const idx = parseInt(row.dataset.idx, 10);
    tapCursor = idx;
    const item = syncLines[idx];
    if (item && item.time !== null && $("player").src) {
      $("player").currentTime = item.time;
    }
    renderSyncList();
  });

  function downloadText(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  $("exportLrcBtn").addEventListener("click", () => {
    if (!syncLines.length) return;
    const lrc = syncLines.map((l) => `[${fmtLrcTime(l.time || 0)}] ${l.text}`).join("\n");
    downloadText("karaoke_lyrics.lrc", lrc);
  });

  $("exportSrtBtn").addEventListener("click", () => {
    if (!syncLines.length) return;
    const dur = $("player").duration || 180;
    const srt = syncLines
      .map((l, i) => {
        const start = l.time ?? i * 3;
        const end = i + 1 < syncLines.length ? (syncLines[i + 1].time ?? start + 3) : Math.max(start + 3, dur);
        return `${i + 1}\n${fmtSrtTime(start)} --> ${fmtSrtTime(end)}\n${l.text}\n`;
      })
      .join("\n");
    downloadText("karaoke_lyrics.srt", srt);
  });

  $("renderVideoBtn").addEventListener("click", async () => {
    if (!currentFileBlob) {
      setStatus("videoStatus", "Load a song (or karaoke instrumental) at the top first.", true);
      return;
    }
    if (!syncLines.length) parseLyricsIntoSync($("lyricsEditor").value);
    if (!syncLines.length) {
      setStatus("videoStatus", "Add and sync lyrics first (click Insert Sample Lyrics or write your own).", true);
      return;
    }
    // Auto-fill any missing timestamps cleanly
    if (syncLines.some((l) => l.time === null)) {
      $("autoSyncBtn").click();
    }

    $("renderVideoBtn").disabled = true;
    setStatus("videoStatus", "Rendering MP4 Karaoke Video with FFmpeg...");

    try {
      const fd = new FormData();
      fd.append("file", currentFileBlob, currentFileName);
      fd.append("title", $("karaokeTitle").value.trim() || "AI Music Studio Karaoke");
      fd.append("lines", JSON.stringify(syncLines));
      fd.append("async", "1");

      const res = await fetch("/api/karaoke-video", { method: "POST", body: fd });
      const init = await parseJsonSafe(res);
      if (!res.ok) throw new Error(init.detail || "Video render failed");
      const data = init.status === "processing" ? await pollJobStatus(init.job_id, "videoStatus") : init;

      $("videoPreview").src = data.download_url;
      bindBlobDownload($("dlVideoLink"), data.download_url, data.filename || "AI_Karaoke_Video.mp4", "videoStatus");
      $("videoResult").classList.remove("hidden");
      setStatus("videoStatus", "Karaoke MP4 video ready! Preview or download below.");
    } catch (e) {
      setStatus("videoStatus", `Video error: ${e.message}`, true);
    } finally {
      $("renderVideoBtn").disabled = false;
    }
  });

  // ---------- Full-Screen Karaoke Stage ----------
  function openStage() {
    $("stageOverlay").classList.add("open");
    lastActiveLyricIdx = -2;
    updateKaraokeDisplay($("player").currentTime || 0);
  }
  function closeStage() {
    $("stageOverlay").classList.remove("open");
  }
  $("openStageBtn").addEventListener("click", openStage);
  $("openStageTopBtn").addEventListener("click", openStage);
  $("closeStageBtn").addEventListener("click", closeStage);

  // ---------- PWA Service Worker & Install Prompt ----------
  let deferredInstallPrompt = null;
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    $("installPwaBtn").classList.remove("hidden");
  });
  $("installPwaBtn").addEventListener("click", async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null;
    $("installPwaBtn").classList.add("hidden");
  });

  // Boot
  refreshHealth();
  refreshSettings();
})();
