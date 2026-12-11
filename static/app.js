"use strict";
// ---------------------------------------------------------------- helpers
const $ = (s, el = document) => el.querySelector(s);

// Build DOM safely (no innerHTML: file names come from users).
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(kid));
  return el;
}
const fmtBytes = n => n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" : n >= 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1e3)) + " KB";
const fmtDur = s => {
  s = Math.max(0, Math.round(s));
  const hh = Math.floor(s / 3600), mm = Math.floor(s % 3600 / 60), ss = s % 60;
  if (hh >= 48) return `${Math.floor(hh / 24)}d ${hh % 24}h`;
  return hh ? `${hh}h ${String(mm).padStart(2, "0")}m` : mm ? `${mm}m ${String(ss).padStart(2, "0")}s` : `${ss}s`;
};
let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 3500);
}
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

async function api(path, opts = {}) {
  const r = await fetch("/api" + path, { credentials: "same-origin", ...opts });
  if (r.status === 401 && path !== "/login") { showLogin(); throw new Error("Login required"); }
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch { /* not json */ }
    throw new Error(m);
  }
  return r.json();
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

// ---------------------------------------------------------------- state
const TOOLS = {
  upscale: { label: "Upscale", needs: "video", desc: "Increase resolution. Real-ESRGAN is the fast, dependable choice; SeedVR2 is a heavy AI model that rebuilds fine detail and needs a lot of GPU memory." },
  interpolate: { label: "Frame rate", needs: "video", desc: "Create smooth in-between frames with RIFE (e.g. 24 → 48 fps)." },
  deinterlace: { label: "De-interlace", needs: "video", desc: "Remove combing from interlaced footage (broadcast, DVD, camcorder) and save it as a progressive video. Fast; no AI model." },
  combine: { label: "Combine", needs: "video", desc: "Put an audio track onto a video: replace its sound, or add it as a second track. The picture is copied untouched, so it's fast and lossless." },
  audio: { label: "Audio", needs: "any", desc: "Denoise and/or restore high frequencies. Bandwidth extension is slow (about 2–8× real time)." },
  subtitles: { label: "Subtitles", needs: "any", desc: "Generate .srt/.vtt subtitles with Whisper, optionally embedded into a copy of the video." },
};
const state = { tool: store.get("tool") in TOOLS ? store.get("tool") : "upscale", engine: ["seedvr2", "relayvsr", "shaders"].includes(store.get("engine")) ? store.get("engine") : "esrgan", file: null, audioFile: null, opts: null, uploading: false };

// ---------------------------------------------------------------- login
function showLogin() { $("#login").hidden = false; setTimeout(() => $("#pw").focus(), 50); }
$("#loginForm").addEventListener("submit", async e => {
  e.preventDefault();
  $("#loginErr").textContent = "";
  try {
    await post("/login", { password: $("#pw").value });
    $("#pw").value = ""; $("#login").hidden = true;
    start();
  } catch (err) { $("#loginErr").textContent = err.message; }
});
$("#logout").addEventListener("click", async () => { await post("/logout"); location.reload(); });

// ---------------------------------------------------------------- tabs & form
function renderTabs() {
  const tabs = $("#tabs"); tabs.replaceChildren();
  for (const [id, t] of Object.entries(TOOLS)) {
    tabs.append(h("button", {
      class: "tab", type: "button", role: "tab", "aria-selected": String(id === state.tool),
      onclick: () => { state.tool = id; store.set("tool", id); renderTabs(); renderFile(); renderForm(); },
    }, t.label));
  }
  $("#toolDesc").textContent = TOOLS[state.tool].desc;
}

function select(name, choices, value) {
  const el = h("select", { name });
  for (const c of choices) el.append(h("option", { value: c.value, selected: String(c.value) === String(value), disabled: c.disabled }, c.label));
  return el;
}
function radios(name, choices, value) {
  return h("div", { class: "radios" }, choices.map(c =>
    h("label", {}, h("input", { type: "radio", name, value: c.value, checked: String(c.value) === String(value) }), c.label)));
}
function field(label, control, help) {
  return h("div", { class: "field" }, h(control.classList.contains("radios") ? "div" : "label", { class: control.classList.contains("radios") ? "label" : "" }, label), control, help && h("div", { class: "help" }, help));
}
const note = ready => ready ? "" : " (will download)";
const q = [{ value: "fast", label: "Fast" }, { value: "high", label: "High" }, { value: "max", label: "Max (slow CPU encode)" }];

function renderForm() {
  const form = $("#optForm"); form.replaceChildren();
  const O = state.opts; if (!O) return;
  const f = state.file, isVideo = f && f.kind === "video";
  const tool = state.tool;
  const rv = O.relayvsr && O.relayvsr.supported;
  if (tool === "upscale" && state.engine === "relayvsr" && !rv) state.engine = "esrgan";
  if (tool === "upscale" && state.engine === "shaders" && !O.shaders) state.engine = "esrgan";
  if (tool === "upscale") {
    const engines = [
      { value: "esrgan", label: "Real-ESRGAN (fast, dependable)" },
      { value: "seedvr2", label: "SeedVR2 (AI restoration, slow, needs lots of GPU memory)" }];
    if (rv) engines.push({ value: "relayvsr", label: "RelayVSR (4× only, NVIDIA GPU, ~10 GB model)" });
    if (O.shaders) engines.push({ value: "shaders", label: "GLSL shaders (Anime4K, FSRCNNX; very fast)" + (O.shaders.supported ? "" : " – needs setup") });
    form.append(field("Engine", select("engine", engines, state.engine)));
    form.elements.engine.addEventListener("change", e => {
      state.engine = e.target.value; store.set("engine", state.engine); renderForm();
    });
  }
  if (tool === "upscale" && state.engine === "esrgan") {
    const o = O.upscale;
    form.append(
      field("Model", select("model", o.models.map(m => ({ value: m.id, label: m.id + note(m.ready) })), o.models[0].id), "General = best quality, slowest. General compact = real footage, much faster. Anime video = fastest."),
      field("Output scale", radios("outscale", o.outscales.map(v => ({ value: v, label: v + "×" })), 4), "Most models upscale 4× natively; 2× and 3× are resized down afterwards. The 2× model is native 2×."),
      field("Tile size", select("tile", o.tiles.map(v => ({ value: v, label: v ? String(v) : "Whole frame" })), o.default_tile ?? 256), "Smaller tiles use less memory."),
      field("De-interlace", select("deinterlace", [{ value: "auto", label: "Auto-detect" }, { value: "always", label: "Always" }, { value: "never", label: "Never" }], "auto"), "For broadcast/DVD footage with combing on motion. Auto checks a sample of frames."),
      field("Output quality", select("quality", q, "high")),
      h("div", { class: "notice", id: "sizeNote", hidden: true }));
    form.elements.model.addEventListener("change", e => {      // pick the matching scale for the 2× model
      const native = /x2/i.test(e.target.value) ? "2" : "4";
      if (form.elements.outscale) form.elements.outscale.value = native;
      updateSizeNote();
    });
    form.addEventListener("change", updateSizeNote); updateSizeNote();
  } else if (tool === "upscale" && state.engine === "shaders") {
    const o = O.shaders;
    if (!o.supported) form.append(h("div", { class: "notice" }, o.reason + " ",
      h("button", { type: "button", class: "primary", onclick: async () => {
        try { await post("/models/ffmpeg-placebo/download"); toast("Installing… watch progress in Models."); $("#modelsBtn").click(); } catch (e) { toast(e.message); }
      } }, "Install it now")));
    form.append(
      field("Shader", select("preset", o.presets.map(p => ({ value: p.id, label: p.id })), o.presets[0].id), "Anime4K is for anime and cartoons; FSRCNNX is for real footage. The shaders download on first use (a few MB)."),
      field("Output scale", radios("outscale", o.outscales.map(v => ({ value: v, label: v + "×" })), 2), "The shaders double the size; other scales are finished by the scaler below."),
      field("Final scaler", select("scaler", o.scalers.map(v => ({ value: v, label: v })), "ewa_lanczos"), "Used for any scaling the shader doesn't do itself."),
      field("De-interlace", select("deinterlace", [{ value: "auto", label: "Auto-detect" }, { value: "always", label: "Always" }, { value: "never", label: "Never" }], "auto"), "For broadcast/DVD footage with combing on motion."),
      field("Output quality", select("quality", q, "high")),
      h("div", { class: "notice", id: "sizeNote", hidden: true }));
    form.addEventListener("change", updateSizeNote); updateSizeNote();
  } else if (tool === "upscale" && state.engine === "relayvsr") {
    const o = O.relayvsr;
    form.append(h("div", { class: "notice" },
      (o.ready ? "" : "First run installs RelayVSR's own environment (about 3 GB, a few minutes). ") +
      (o.models_ready ? "" : "It then downloads its models (about 10 GB). ") +
      "RelayVSR always upscales exactly 4×, so it suits small sources (about 480p or below); a 1080p source would become 8K."));
    form.append(
      field("Output size (short side)", select("target", o.targets.map(v => ({ value: v, label: v ? v + "p (scaled down from 4×)" : "Native 4× (no scaling)" })), 1080), "Scaling down from the 4× result keeps the file a sensible size."),
      field("Reference spacing", select("window", o.windows.map(v => ({ value: v, label: String(v) })), 16), "Frames between the large model's keyframes. Larger lets the small model do more of the work."),
      field("De-interlace", select("deinterlace", [{ value: "auto", label: "Auto-detect" }, { value: "always", label: "Always" }, { value: "never", label: "Never" }], "auto"), "Interlaced footage should be de-interlaced first."),
      field("Output quality", select("quality", q, "high")),
      h("div", { class: "notice", id: "relayNote", hidden: true }));
    form.addEventListener("change", updateRelayNote); updateRelayNote();
  } else if (tool === "upscale") {          // engine = SeedVR2
    const o = O.seedvr2;
    const gb = m => m.size + " GB";
    form.append(h("div", { class: "notice" },
      (o.ready ? "" : "First run installs SeedVR2 (a few minutes). ") +
      "The chosen model downloads on first use (sizes are shown in the list). " +
      `This machine has about ${o.memory_gb} GB of GPU/unified memory: use the 3B models unless you have 24 GB or more.`));
    form.append(
      field("Model", select("model", o.models.map(m => ({ value: m.id, label: `${m.id} · ${gb(m)}` + note(m.ready) })), o.default_model)),
      field("Target size (short side)", select("resolution", o.resolutions.map(v => ({ value: v, label: v + "p" })), 1080), "Output height for landscape video. 1080p is the usual choice for old SD footage."),
      field("Frames per batch", select("batch", o.batches.map(v => ({ value: v, label: String(v) })), o.default_batch), "More frames = steadier detail between frames but more memory. If it runs out of memory, lower this."),
      field("De-interlace", select("deinterlace", [{ value: "auto", label: "Auto-detect" }, { value: "always", label: "Always" }, { value: "never", label: "Never" }], "auto"), "Interlaced footage should be de-interlaced first, or the model will treat combing as detail."),
      field("Colour correction", select("color", o.colors.map(v => ({ value: v, label: v })), "lab"), "lab keeps the original colours most faithfully."),
      h("div", { class: "field" }, h("label", { class: "check" }, h("input", { type: "checkbox", name: "tiled" }), "Reduce memory with VAE tiling (slower; use if you run out of memory)")),
      h("div", { class: "field" }, h("label", { class: "check" }, h("input", { type: "checkbox", name: "tenbit" }), "10-bit HEVC output (reduces banding in dark gradients)")));
  } else if (tool === "interpolate") {
    const o = O.interpolate;
    if (!o.ready) form.append(h("div", { class: "notice" }, "First run sets up Practical-RIFE (a small download)."));
    form.append(
      field("Frame rate multiplier", radios("mult", o.mults.map(v => ({ value: v, label: v + "×" })), 2)),
      field("Processing scale", select("scale", o.scales.map(v => ({ value: v, label: String(v) })), 1.0), "Use 0.5 for 4K: faster, less memory."),
      field("De-interlace", select("deinterlace", [{ value: "auto", label: "Auto-detect" }, { value: "always", label: "Always" }, { value: "never", label: "Never" }], "auto"), "For broadcast/DVD footage with combing on motion. Auto checks a sample of frames."),
      field("Output quality", select("quality", q, "high")),
      h("div", { class: "field" }, h("label", { class: "check" }, h("input", { type: "checkbox", name: "scene", checked: true }), "Hold frames across scene cuts (avoids ghosting)")));
  } else if (tool === "deinterlace") {
    form.append(
      field("When", select("mode", [{ value: "auto", label: "Only if interlaced (auto-detect)" }, { value: "always", label: "Force" }], "auto"), "Auto stops with a message if the video looks progressive."),
      field("Output frame rate", select("rate", [{ value: "frame", label: "Same as source (one frame per frame)" }, { value: "field", label: "Double (one frame per field, smoother motion)" }], "frame"), "Double gives e.g. 59.94 fps from 29.97i."),
      field("Output quality", select("quality", q, "high")));
  } else if (tool === "combine") {
    form.append(
      field("Audio to add", audioPicker(), "A separate audio file, or the sound from another video."),
      field("What to do", select("mode", [{ value: "replace", label: "Replace the video's audio" }, { value: "add", label: "Add as an extra audio track (keep the original)" }], "replace")),
      field("Length", select("length", [{ value: "video", label: "Match the video (pad with silence / cut the end)" }, { value: "shortest", label: "End at whichever is shorter" }], "video")),
      field("Audio offset (seconds)", h("input", { type: "number", name: "offset", value: "0", step: "0.1", min: "-60", max: "60" }), "Positive delays the audio, negative makes it earlier. Use it to fix lip-sync."));
  } else if (tool === "audio") {
    const o = O.audio;
    if (!o.audiosr_env) form.append(h("div", { class: "notice" }, "Bandwidth extension isn't installed on the server. Run ./setup_audio.sh there first."));
    const outs = [{ value: "video", label: "Video with new audio (picture untouched)", disabled: !isVideo },
      { value: "flac", label: "FLAC (audio only)" }, { value: "wav", label: "WAV (audio only)" },
      { value: "m4a", label: "M4A (audio only)" }, { value: "mp3", label: "MP3 (audio only)" }];
    form.append(
      field("Mode", select("mode", o.modes.map(m => ({ value: m.id, label: m.label })), "extend")),
      field("Denoise strength", select("denoise", o.denoise.map(v => ({ value: v, label: v })), o.denoise[0]), "Denoising is built for speech; stronger settings also suppress applause and music."),
      field("Extension model", select("model", o.models.map(m => ({ value: m.id, label: m.label + (m.ready ? "" : " (6 GB download)") })), "basic")),
      field("Extension quality", select("steps", [{ value: 25, label: "Fast (25 steps)" }, { value: 50, label: "Balanced (50 steps)" }, { value: 100, label: "Best (100 steps)" }], 50), "More steps are slower; 50 vs 100 is usually a small difference."),
      field("Output", select("output", outs, isVideo ? "video" : "flac")));
    const sync = () => {
      const m = form.elements.mode.value;
      const dn = m !== "extend", ex = m !== "denoise";
      for (const n of ["denoise"]) form.elements[n].closest(".field").hidden = !dn;
      for (const n of ["model", "steps"]) form.elements[n].closest(".field").hidden = !ex;
    };
    form.elements.mode.addEventListener("change", sync); sync();
  } else if (tool === "subtitles") {
    const o = O.subtitles;
    form.append(
      field("Model", select("model", o.models.map(m => ({ value: m.id, label: `${m.id} · ${m.size}` + note(m.ready) })), o.models[0].id)),
      field("Spoken language", select("language", o.languages.map(l => ({ value: l.id ?? "", label: l.label })), "")),
      field("Task", select("task", [{ value: "transcribe", label: "Transcribe" }, { value: "translate", label: "Translate to English" }], "transcribe")),
      field("Names / terms hint (optional)", h("input", { type: "text", name: "hint", maxlength: "300", placeholder: "Host, guests, show name…" }), "Helps with spelling of names."),
      field("Format", radios("format", [{ value: "srt", label: ".srt" }, { value: "vtt", label: ".vtt" }], "srt")),
      h("div", { class: "field" }, h("label", { class: "check" }, h("input", { type: "checkbox", name: "embed", disabled: !isVideo }), "Also make a copy of the video with subtitles embedded (no re-encode)")));
  }
  const gl = O.gpus || [];
  if (gl.length > 1 && ["upscale", "interpolate", "audio", "subtitles"].includes(tool)) {
    const opts = [{ value: "auto", label: "Automatic (first free GPU)" },
      ...gl.map(g => ({ value: String(g.index), label: `GPU ${g.index}: ${g.name}` }))];
    if (tool === "upscale" && state.engine === "seedvr2") opts.push({ value: "all", label: "All GPUs (split the video between them)" });
    form.append(field("GPU", select("gpu", opts, "auto"), "Jobs on different GPUs run at the same time."));
  }
  updateAdd();
}

// RelayVSR: show what the native 4x result is, and what it is scaled to.
function updateRelayNote() {
  const note = $("#relayNote"), v = state.file && state.file.video, el = $("#optForm").elements.target;
  if (!note || !v || !el) { if (note) note.hidden = true; return; }
  const nw = v.width * 4, nh = v.height * 4, t = Number(el.value);
  let text = `Native 4× result: ${nw}×${nh}.`;
  if (t && t < Math.min(nw, nh)) {
    const s = t / Math.min(nw, nh); text += ` It will be scaled to ${Math.round(nw * s / 2) * 2}×${Math.round(nh * s / 2) * 2}.`;
  }
  if (Math.min(v.width, v.height) > 720) text += " This source is large for a 4× model: expect a very slow job. Real-ESRGAN or SeedVR2 fit better.";
  note.hidden = false; note.textContent = text;
}

// Show the resulting size, and warn when it is huge (e.g. 1080p x4 = 8K).
function updateSizeNote() {
  const note = $("#sizeNote"), v = state.file && state.file.video, el = $("#optForm").elements.outscale;
  if (!note || !v || !el) { if (note) note.hidden = true; return; }
  const s = Number(el.value), w = Math.floor(v.width * s / 2) * 2, hh = Math.floor(v.height * s / 2) * 2;
  const huge = w * hh > 3840 * 2160;
  note.hidden = !huge;
  if (huge) note.textContent = `Output will be ${w}×${hh} (above 4K). That works, but each frame is about ` +
    `${Math.round(w * hh * 3 / 1e6)} MB uncompressed, so it is slow and the file is saved as HEVC. ` +
    `Consider a smaller output scale.`;
}

function readForm() {
  const o = {};
  if (state.tool === "combine" && state.audioFile) o.audio_path = state.audioFile.path;
  for (const el of $("#optForm").elements) {
    if (!el.name) continue;
    if (el.type === "radio") { if (el.checked) o[el.name] = el.value; }
    else if (el.type === "checkbox") o[el.name] = el.checked;
    else o[el.name] = el.value;
  }
  if ("offset" in o) o.offset = Number(o.offset) || 0;
  for (const k of ["outscale", "tile", "mult", "steps", "resolution", "batch", "target", "window"]) if (k in o) o[k] = Number(o[k]);
  if ("scale" in o) o.scale = Number(o.scale);
  if ("language" in o && o.language === "") o.language = null;
  return o;
}

function updateAdd() {
  const f = state.file, need = TOOLS[state.tool].needs;
  const ok = f && !state.uploading && (need === "any" || f.kind === "video") &&
    (state.tool !== "combine" || (state.audioFile && state.audioFile.audio)) &&
    !(state.tool === "upscale" && state.engine === "shaders" && state.opts && state.opts.shaders && !state.opts.shaders.supported);
  $("#addBtn").disabled = !ok;
  $("#addBtn").title = f && !ok && !state.uploading ? "This tool needs a video file" : "";
}

// ---------------------------------------------------------------- file selection
function renderFile() {
  const box = $("#fileInfo"); box.replaceChildren();
  const f = state.file; if (!f) return;
  const bits = [];
  if (f.video) bits.push(`${f.video.width}×${f.video.height}`, `${f.video.fps.toFixed(2)} fps`);
  if (f.audio) bits.push(`${Math.round(f.audio.rate / 100) / 10} kHz ${f.audio.channels} ch ${f.audio.codec}`);
  const dur = f.audio?.duration || (f.video && f.video.frames / f.video.fps) || 0;
  if (dur) bits.push(fmtDur(dur));
  if (f.video && f.video.frames > 0) bits.push(`${f.video.frames.toLocaleString()} frames`);
  bits.push(fmtBytes(f.size));
  box.append(h("div", { class: "name" }, f.name), h("div", { class: "muted" }, bits.join("  ·  ")));
  if (TOOLS[state.tool].needs === "video" && f.kind !== "video")
    box.append(h("div", { class: "error" }, "This tool needs a video file."));
}

async function selectPath(path, target = "main") {
  try {
    const info = await api("/probe?path=" + encodeURIComponent(path));
    if (target === "audio") {
      if (!info.audio) { toast("That file has no audio."); return; }
      state.audioFile = { ...info, path };
      renderForm();
      return;
    }
    state.file = { ...info, path };
    renderFile(); renderForm();
  } catch (e) { toast(e.message); }
}

// The second file for the Combine tool.
function audioPicker() {
  const a = state.audioFile;
  const input = h("input", { type: "file", hidden: true, accept: "audio/*,video/*,.mkv,.ts,.flac" });
  input.addEventListener("change", () => { const f = input.files[0]; input.value = ""; if (f) handleFile(f, "audio"); });
  const info = h("div", { id: "audioInfo", class: "muted" },
    a ? `${a.name}  ·  ${Math.round(a.audio.rate / 100) / 10} kHz ${a.audio.channels} ch ${a.audio.codec}  ·  ${fmtDur(a.audio.duration || 0)}  ·  ${fmtBytes(a.size)}` : "No audio chosen yet.");
  return h("div", {}, h("div", { class: "row" },
    h("button", { type: "button", onclick: () => input.click() }, "Upload from this device"),
    h("button", { type: "button", onclick: () => { pickTarget = "audio"; picker.showModal(); browse(""); } }, "Browse files on the server"),
    input), info);
}

function upload(file, box = $("#fileInfo")) {
  return new Promise((resolve, reject) => {
    state.uploading = true; updateAdd();
    const bar = h("i"), label = h("div", { class: "muted" }, "Uploading…");
    box.replaceChildren(h("div", { class: "name" }, file.name), h("div", { class: "bar" }, bar), label);
    const x = new XMLHttpRequest();
    x.open("PUT", "/api/upload?name=" + encodeURIComponent(file.name));
    const t0 = Date.now();
    x.upload.onprogress = e => {
      if (!e.lengthComputable) return;
      bar.style.width = (100 * e.loaded / e.total) + "%";
      const rate = e.loaded / ((Date.now() - t0) / 1000 || 1);
      label.textContent = `${fmtBytes(e.loaded)} of ${fmtBytes(e.total)} · ${fmtBytes(rate)}/s`;
    };
    const done = () => { state.uploading = false; updateAdd(); };
    x.onload = () => {
      done();
      if (x.status === 401) { showLogin(); return reject(new Error("Login required")); }
      let body = {}; try { body = JSON.parse(x.responseText); } catch { /* ignore */ }
      x.status < 300 ? resolve(body) : reject(new Error(body.detail || x.statusText));
    };
    x.onerror = () => { done(); reject(new Error("Network error during upload")); };
    x.send(file);   // streamed from disk by the browser
  });
}
async function handleFile(file, target = "main") {
  if (!file) return;
  const box = target === "audio" ? $("#audioInfo") : $("#fileInfo");
  try { const r = await upload(file, box); await selectPath(r.path, target); toast("Uploaded"); }
  catch (e) { if (box) box.replaceChildren(h("div", { class: "error" }, e.message)); }
}
$("#uploadBtn").addEventListener("click", () => $("#fileInput").click());
$("#fileInput").addEventListener("change", e => { handleFile(e.target.files[0]); e.target.value = ""; });
const drop = $("#drop");
for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); });
for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", e => handleFile(e.dataTransfer.files[0]));

// server-side file browser
const picker = $("#picker"); let pickParent = null; let pickTarget = "main";
async function browse(path = "") {
  try {
    const d = await api("/files?path=" + encodeURIComponent(path));
    pickParent = d.parent;
    $("#pickPath").textContent = d.path || "Locations";
    $("#pickUp").disabled = d.parent === null;
    const ul = $("#pickList"); ul.replaceChildren();
    if (!d.entries.length) ul.append(h("li", { class: "muted" }, "No media files here."));
    for (const e of d.entries) {
      ul.append(h("li", { onclick: () => e.dir ? browse(e.path) : (picker.close(), selectPath(e.path, pickTarget)) },
        h("span", { class: "nm" }, (e.dir ? "📁 " : "🎞 ") + e.name), h("span", { class: "sz" }, e.dir ? "" : fmtBytes(e.size))));
    }
  } catch (e) { toast(e.message); }
}
$("#browseBtn").addEventListener("click", () => { pickTarget = "main"; picker.showModal(); browse(""); });
$("#pickUp").addEventListener("click", () => pickParent !== null && browse(pickParent));
$("#pickClose").addEventListener("click", () => picker.close());
picker.addEventListener("click", e => { if (e.target === picker) picker.close(); });

// ---------------------------------------------------------------- submit
$("#addBtn").addEventListener("click", async () => {
  const btn = $("#addBtn"); btn.disabled = true;
  try {
    await post("/jobs", { type: state.tool === "upscale" && state.engine !== "esrgan" ? state.engine : state.tool, path: state.file.path, options: readForm() });
    toast("Added to queue");
    await refreshJobs();
  } catch (e) { toast(e.message); }
  updateAdd();
});

// ---------------------------------------------------------------- queue
const cards = new Map(); const openLogs = new Set();
const LABEL = { upscale: "Upscale", seedvr2: "SeedVR2", relayvsr: "RelayVSR", shaders: "Shaders", interpolate: "Frame rate", deinterlace: "De-interlace", combine: "Combine", audio: "Audio", subtitles: "Subtitles" };
const STATUS = { queued: "Queued", running: "Running", done: "Done", error: "Failed", cancelled: "Cancelled" };

function makeCard(j) {
  const r = {
    el: h("div", { class: "job" }), title: h("div", { class: "job-title" }), badge: h("span", { class: "badge" }),
    bar: h("i"), st: h("span", { class: "st" }), eta: h("span"), err: h("div", { class: "err-text" }),
    actions: h("div", { class: "actions" }), log: h("pre", { class: "log", hidden: true }), key: "",
  };
  r.el.append(h("div", { class: "job-head" }, r.title, r.badge), h("div", { class: "bar" }, r.bar),
    h("div", { class: "job-line" }, r.st, r.eta), r.err, r.actions, r.log);
  return r;
}

// Fallback ETA from progress seen by this page (used only if the server doesn't send one).
function observedEta(c, j) {
  const t = performance.now() / 1000;
  if (!c.obs || j.progress < c.obs.p0) c.obs = { p0: j.progress, t0: t };
  const dt = t - c.obs.t0, dp = j.progress - c.obs.p0;
  return dt >= 5 && dp > 0 ? (1 - j.progress) * dt / dp : null;
}

function updateCard(c, j) {
  c.el.className = "job st-" + j.status;
  c.title.textContent = j.title;
  const many = (state.opts && state.opts.gpus || []).length > 1;
  c.badge.textContent = (LABEL[j.type] || j.type) + (many && j.gpus && j.status !== "queued" ? " · GPU " + j.gpus.join("+") : "");
  c.bar.style.width = (j.status === "done" ? 100 : j.progress * 100) + "%";
  let text = STATUS[j.status];
  if (j.status === "running" && j.status_text) text += " · " + j.status_text;
  if (j.status === "queued") text = "Queued";
  c.st.textContent = text;
  let eta = "";
  if (j.status === "running") {
    // The server measures speed (excluding model load) and its own clock; fall back to
    // what this page has observed if talking to an older server.
    const left = "eta" in j ? j.eta : observedEta(c, j);
    const elapsed = "elapsed" in j ? j.elapsed : Date.now() / 1000 - j.started;
    eta = `${fmtDur(elapsed)} elapsed · ` + (left == null ? "estimating time left…" : `~${fmtDur(left)} left`);
  } else if (j.elapsed != null && j.status === "done") eta = `took ${fmtDur(j.elapsed)}`;
  else if (j.finished && j.started) eta = `took ${fmtDur(j.finished - j.started)}`;
  c.eta.textContent = eta;
  c.err.textContent = j.status === "error" ? j.error || "" : "";

  const key = j.status + "|" + j.outputs.map(o => o.name).join(",") + "|" + openLogs.has(j.id);
  if (key !== c.key) {
    c.key = key; c.actions.replaceChildren();
    if (j.status === "queued" || j.status === "running")
      c.actions.append(h("button", { type: "button", class: "danger", onclick: () => act(() => post(`/jobs/${j.id}/cancel`)) }, "Cancel"));
    for (const o of j.outputs) {
      const ext = (o.name.split(".").pop() || "").toLowerCase();
      const isVid = ["mp4", "mov", "mkv", "avi", "webm", "m4v", "ts"].includes(ext);
      const isAud = ["wav", "flac", "m4a", "mp3", "aac", "ogg", "opus"].includes(ext);
      if (j.status === "done" && (isVid || isAud)) {
        const sel = h("select", { class: "sendto", title: "Use this result as the input for the next step, no re-upload" },
          h("option", { value: "" }, "Send to…"),
          ...Object.entries(TOOLS).filter(([id, t]) => isVid || (t.needs === "any" && id !== "combine"))
            .map(([id, t]) => h("option", { value: id }, t.label)));
        sel.addEventListener("change", () => sendTo(sel.value, `${j.outdir}/${o.name}`, sel));
        c.actions.append(sel);
      }
    }
    for (const o of j.outputs)
      c.actions.append(h("a", { class: "dl", href: `/api/jobs/${j.id}/files/${encodeURIComponent(o.name)}`, download: o.name }, `⬇ ${o.name} (${fmtBytes(o.size)})`));
    if (j.status === "error" || j.status === "cancelled")
      c.actions.append(h("button", { type: "button", onclick: () => act(() => post(`/jobs/${j.id}/retry`), "Re-queued") }, "Retry"));
    c.actions.append(h("button", { type: "button", onclick: () => { openLogs.has(j.id) ? openLogs.delete(j.id) : openLogs.add(j.id); c.key = ""; refreshJobs(); } }, openLogs.has(j.id) ? "Hide log" : "Log"));
    if (!["queued", "running"].includes(j.status))
      c.actions.append(h("button", { type: "button", class: "danger", onclick: () => { if (confirm("Delete this job and its output files?")) act(() => api(`/jobs/${j.id}`, { method: "DELETE" })); } }, "Delete"));
  }
  c.log.hidden = !openLogs.has(j.id);
}

async function sendTo(tool, path, sel) {
  if (!tool) return;
  sel.value = "";
  state.tool = tool; store.set("tool", tool);
  renderTabs(); renderForm();
  await selectPath(path);
  window.scrollTo({ top: 0, behavior: "smooth" });
  toast(`Ready in ${TOOLS[tool].label}. Choose your options and add it to the queue.`);
}

async function act(fn, msg) {
  try { await fn(); if (msg) toast(msg); } catch (e) { toast(e.message); }
  refreshJobs();
}

async function refreshJobs() {
  let jobs;
  try { jobs = await api("/jobs"); } catch { return; }
  $("#emptyQueue").hidden = jobs.length > 0;
  const seen = new Set(), list = $("#jobs");
  jobs.forEach((j, i) => {
    seen.add(j.id);
    let c = cards.get(j.id);
    if (!c) { c = makeCard(j); cards.set(j.id, c); }
    updateCard(c, j);
    if (list.children[i] !== c.el) list.insertBefore(c.el, list.children[i] || null);
  });
  for (const [id, c] of cards) if (!seen.has(id)) { c.el.remove(); cards.delete(id); openLogs.delete(id); }
  for (const id of openLogs) {
    const c = cards.get(id); if (!c) continue;
    try {
      const d = await api("/jobs/" + id);
      const atEnd = c.log.scrollTop + c.log.clientHeight >= c.log.scrollHeight - 8;
      c.log.textContent = d.log.join("\n") || "(no log yet)";
      if (atEnd) c.log.scrollTop = c.log.scrollHeight;
    } catch { /* job vanished */ }
  }
  const active = jobs.filter(j => j.status === "running").length, queued = jobs.filter(j => j.status === "queued").length;
  document.title = active ? `▶ ${Math.round(100 * jobs.find(j => j.status === "running").progress)}% · Video Enhancer` : "Video Enhancer";
  $("#chip").textContent = active || queued ? `${active} running · ${queued} queued` : "Idle";
}

async function refreshStatus() {
  try {
    const s = await api("/status");
    $("#chip").title = `${s.host} · ${s.gpu || s.device.toUpperCase()} · ${fmtBytes(s.disk_free)} free · outputs ${fmtBytes(s.outputs_size)}`;
  } catch { /* ignore */ }
}

// ---------------------------------------------------------------- system usage
const sysEls = {};
function sysStat(key, label) {
  if (sysEls[key]) return sysEls[key];
  const e = { box: h("div", { class: "stat" }), val: h("span", { class: "val" }), bar: h("i") };
  e.box.append(h("b", {}, label), e.val, h("div", { class: "bar" }, e.bar));
  $("#sys").append(e.box); sysEls[key] = e; return e;
}
function setStat(key, label, pct, text, temp, tip) {
  const e = sysStat(key, label);
  e.bar.style.width = Math.max(0, Math.min(100, pct ?? 0)) + "%";
  e.val.replaceChildren(text);
  if (temp != null) {
    const cls = temp >= 90 ? "hot" : temp >= 80 ? "warm" : "";
    e.val.append(" · ", h("span", { class: "temp " + cls }, Math.round(temp) + "°C"));
    e.box.className = "stat " + cls;
  } else e.box.className = "stat";
  e.box.title = tip || "";
}
async function refreshSys() {
  let s; try { s = await api("/stats"); } catch { return; }
  if (!s.cpu) return;
  $("#sys").hidden = false;
  const tip = (s.notes || []).join("\n");
  setStat("cpu", "CPU", s.cpu.pct, `${Math.round(s.cpu.pct)}%`, s.cpu.temp, tip);
  setStat("ram", "RAM", s.ram.pct, `${(s.ram.used / 2 ** 30).toFixed(1)} / ${(s.ram.total / 2 ** 30).toFixed(0)} GB`, null, "");
  const gl = (s.gpus && s.gpus.length) ? s.gpus : (s.gpu ? [s.gpu] : []);
  gl.forEach((g, i) => {
    const mem = g.mem_total ? ` · ${(g.mem_used / 2 ** 30).toFixed(1)}/${(g.mem_total / 2 ** 30).toFixed(0)} GB` : "";
    setStat("gpu" + i, gl.length > 1 ? "GPU " + i : "GPU", g.pct, (g.pct == null ? "–" : Math.round(g.pct) + "%") + mem, g.temp, g.name + (tip ? "\n" + tip : ""));
  });
}

// ---------------------------------------------------------------- model manager
const modelsDlg = $("#modelsDlg"); let modelsTimer = null;
async function loadModels() {
  let d;
  try { d = await api("/models"); } catch (e) { toast(e.message); return; }
  $("#modelsSummary").textContent = `${fmtBytes(d.total_bytes)} used · ${fmtBytes(d.free_bytes)} free on disk`;
  const list = $("#modelsList"), keep = list.scrollTop; list.replaceChildren();
  let group = null;
  for (const m of d.models) {
    if (m.group !== group) { group = m.group; list.append(h("h3", {}, group)); }
    const sub = m.error ? h("div", { class: "sub err" }, "Failed: " + m.error)
      : h("div", { class: "sub" }, m.downloading ? (m.bytes ? "Downloading… " + fmtBytes(m.bytes) + " so far" : "Working… this can take several minutes") : m.note);
    let btn = null;
    if (m.downloading) btn = h("button", { type: "button", disabled: true }, "Downloading…");
    else if (m.installed && m.can_delete) btn = h("button", { type: "button", onclick: () => deleteModel(m) }, "Delete");
    else if (m.can_download) btn = h("button", { type: "button", class: "primary", onclick: () => downloadModel(m) }, "Download");
    list.append(h("div", { class: "mrow" + (m.installed ? "" : " off") },
      h("div", { class: "info" }, h("div", { class: "nm" }, m.label), sub),
      h("span", { class: "sz" }, m.installed || m.bytes ? (m.bytes ? fmtBytes(m.bytes) : "Installed") : "Not installed"),
      btn || h("span", { class: "sz" }, "")));
  }
  try {
    const u = await api("/uploads");
    list.append(h("h3", {}, "Uploaded files"),
      u.uploads.length ? h("div", { class: "mrow" }, h("div", { class: "info" }, h("div", { class: "sub" },
          `${u.uploads.length} file${u.uploads.length === 1 ? "" : "s"}, ${fmtBytes(u.total_bytes)}. Finished jobs keep their own results; files that queued or running jobs use are kept.`)),
        h("button", { type: "button", onclick: () => deleteUploads(null, `all ${u.uploads.length} uploaded files`, u.total_bytes) }, "Delete all"))
        : h("div", { class: "mrow off" }, h("div", { class: "info" }, h("div", { class: "sub" }, "No uploaded files."))));
    for (const f of u.uploads)
      list.append(h("div", { class: "mrow" },
        h("div", { class: "info" }, h("div", { class: "nm" }, f.name), h("div", { class: "sub" }, new Date(f.modified * 1000).toLocaleString())),
        h("span", { class: "sz" }, fmtBytes(f.bytes)),
        h("button", { type: "button", onclick: () => deleteUploads([f.name], f.name, f.bytes) }, "Delete")));
  } catch { /* the models list still works */ }
  list.scrollTop = keep;
  clearTimeout(modelsTimer);
  if (modelsDlg.open) modelsTimer = setTimeout(loadModels, d.models.some(m => m.downloading) ? 1500 : 10000);
}
async function downloadModel(m) {
  try { await post("/models/" + m.id + "/download"); toast("Download started."); } catch (e) { toast(e.message); }
  loadModels();
}
async function deleteModel(m) {
  if (!confirm(`Delete ${m.label}?\n\nThis frees ${fmtBytes(m.bytes)}. ` +
      (m.can_download ? "You can download it again later." : "It will be downloaded again automatically the next time a job needs it."))) return;
  try { const r = await post("/models/" + m.id + "/delete"); toast(`Deleted. Freed ${fmtBytes(r.freed)}.`); } catch (e) { toast(e.message); }
  loadModels();
}
async function deleteUploads(names, what, bytes) {
  if (!confirm(`Delete ${what}?\n\nThis frees ${fmtBytes(bytes)} and can't be undone.`)) return;
  try {
    const r = await post("/uploads/delete", names ? { names } : { all: true });
    toast(`Deleted. Freed ${fmtBytes(r.freed)}.` + (r.kept.length ? ` Kept ${r.kept.length} in use by jobs.` : ""));
    if (state.file && (!names || names.includes(state.file.name))) { state.file = null; renderFile(); updateAdd(); }
  } catch (e) { toast(e.message); }
  loadModels();
}
$("#modelsBtn").addEventListener("click", () => { modelsDlg.showModal(); loadModels(); });
$("#modelsClose").addEventListener("click", () => modelsDlg.close());
modelsDlg.addEventListener("click", e => { if (e.target === modelsDlg) modelsDlg.close(); });

// ---------------------------------------------------------------- update
let updateInfo = null;
function paintUpdateBtn() {
  const b = $("#updateBtn"), u = updateInfo;
  b.hidden = false; b.disabled = false;
  const avail = !!(u && u.available);
  b.className = avail ? "primary" : "ghost";
  b.textContent = avail ? `Update available (${u.behind})` : "Check for updates";
  b.title = u && u.current ? `Version ${u.current}` : "Check GitHub for a newer version";
}
async function checkUpdate(manual = false) {
  const b = $("#updateBtn");
  if (manual) { b.disabled = true; b.textContent = "Checking…"; }
  try {
    updateInfo = await api("/update");
  } catch (e) { if (manual) toast(e.message); paintUpdateBtn(); return; }
  paintUpdateBtn();
  if (manual) toast(updateInfo.available ? "Update available." :
    (updateInfo.reason || `You're up to date (version ${updateInfo.current}).`));
}
async function applyUpdate() {
  const u = updateInfo;
  if (!u || !u.available) return;
  if (!u.can_update) { toast(u.reason); return; }
  const msg = "Update to " + u.latest + "?\n\n" + u.commits.map(c => "• " + c).join("\n") +
    "\n\nThe server will restart (a few seconds).";
  if (!confirm(msg)) return;
  const b = $("#updateBtn");
  b.disabled = true; b.textContent = "Updating…";
  try {
    const r = await post("/update");
    toast("Updated to " + r.to + ". Restarting…" + (r.notes.length ? " " + r.notes.join(" ") : ""));
  } catch (e) { toast(e.message); b.disabled = false; b.textContent = `Update available (${u.behind})`; return; }
  b.textContent = "Restarting…";
  for (let i = 0; i < 60; i++) {
    await new Promise(r => setTimeout(r, 2000));
    try { const r = await fetch("/api/me", { credentials: "same-origin" }); if (r.status === 200 || r.status === 401) { location.reload(); return; } } catch { /* still down */ }
  }
  toast("Server didn't come back within 2 minutes. Check logs/server.log.");
}
$("#updateBtn").addEventListener("click", () => (updateInfo && updateInfo.available) ? applyUpdate() : checkUpdate(true));

// ---------------------------------------------------------------- start
let timers = [];
async function start() {
  timers.forEach(clearInterval); timers = [];
  try { await api("/me"); } catch { return; }
  state.opts = await api("/options");
  renderTabs(); renderForm(); refreshJobs(); refreshStatus(); checkUpdate(); refreshSys();
  timers.push(setInterval(() => { if (!document.hidden) refreshJobs(); }, 1500));
  timers.push(setInterval(refreshStatus, 30000));
  timers.push(setInterval(() => { if (!document.hidden) refreshSys(); }, 2000));
  timers.push(setInterval(() => { if (!document.hidden) checkUpdate(); }, 6 * 3600 * 1000));
  timers.push(setInterval(async () => { if (!document.hidden) try { state.opts = await api("/options"); } catch { /* ignore */ } }, 20000));
}
start();
