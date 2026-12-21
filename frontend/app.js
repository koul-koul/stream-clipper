"use strict";
/* Stream Clipper frontend — vanilla JS, no external assets.
   Talks to the backend contract:
     GET  /api/health
     GET  /api/platform?url=
     POST /api/jobs                        {type, url?, settings}
     GET  /api/jobs/<id>                   (polled ~1.5s)
     POST /api/jobs/<id>/publish-dry-run   {clip_id}   (dry-run only, ever)
*/

const $ = (id) => document.getElementById(id);

const els = {
  health: $("health"),
  form: $("job-form"),
  url: $("url-input"),
  badge: $("platform-badge"),
  platformNote: $("platform-note"),
  urlError: $("url-error"),
  settingsPanel: $("settings-panel"),
  settingsSummary: $("settings-summary"),
  findBtn: $("find-btn"),
  demoBtn: $("demo-btn"),
  progressCard: $("progress-card"),
  progressHeading: $("progress-heading"),
  progressDemoTag: $("progress-demo-tag"),
  steps: $("steps"),
  stageMessage: $("stage-message"),
  jobError: $("job-error"),
  jobErrorDetail: $("job-error-detail"),
  retryBtn: $("retry-btn"),
  results: $("results"),
  resultsHeading: $("results-heading"),
  resultsDemoTag: $("results-demo-tag"),
  sourceBanner: $("source-banner"),
  emptyState: $("empty-state"),
  emptySettingsBtn: $("empty-settings-btn"),
  chartCard: $("chart-card"),
  chart: $("chart"),
  chartLegend: $("chart-legend"),
  chartTableBody: $("chart-table-body"),
  chartTableCountHead: $("chart-table-count-head"),
  clipGrid: $("clip-grid"),
};

const DEFAULT_PLATFORM_NOTE =
  "YouTube and Twitch links get chat-spike detection when chat replay is available. " +
  "Other platforms fall back to audio peaks, clearly labelled as audio.";

const state = {
  platformTimer: null,
  platformAbort: null,
  detectedPlatform: null,
  currentJobId: null,
  lastRequest: null, // {type, url} for retry
  pollTimer: null,
  pollFailures: 0,
  running: false,
};

/* ---------- helpers ---------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function fmtTime(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = h > 0 ? String(m).padStart(2, "0") : String(m);
  const ss = String(sec).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function fmtMultiplier(value) {
  const n = Number(value);
  return Number.isFinite(n) ? `${n.toFixed(1)}×` : "—";
}

async function fetchJSON(url, options) {
  const res = await fetch(url, options);
  let data = null;
  try { data = await res.json(); } catch (_) { /* non-JSON body */ }
  if (!res.ok) {
    const message = (data && (data.error || data.message)) || `Request failed (${res.status}).`;
    const err = new Error(message);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

/* ---------- health ---------- */

async function loadHealth() {
  try {
    const data = await fetchJSON("/api/health");
    els.health.querySelectorAll("li[data-tool]").forEach((li) => {
      const ok = Boolean(data && data[li.dataset.tool]);
      li.dataset.state = ok ? "ok" : "missing";
      li.title = ok ? "Available" : "Not found on the server";
      const label = li.textContent.trim();
      li.setAttribute("aria-label", `${label}: ${ok ? "available" : "not found"}`);
    });
  } catch (_) {
    els.health.querySelectorAll("li[data-tool]").forEach((li) => {
      li.dataset.state = "missing";
      li.title = "Backend unreachable";
    });
  }
}

/* ---------- platform detection ---------- */

function platformNoteFor(data) {
  const platform = String((data && data.platform) || "").toLowerCase();
  const support = String((data && data.chat_support) || "").toLowerCase();
  if (platform.includes("youtube") || platform === "yt") {
    return "YouTube: chat replay if available — spikes come from chat messages. " +
      "If this video has no chat replay, audio peaks are used and labelled as audio.";
  }
  if (platform.includes("twitch")) {
    return "Twitch: chat needs chat-downloader, otherwise audio peaks are used " +
      "and labelled as audio.";
  }
  if (support.includes("chat")) {
    return "Chat replay may be available for this platform; if not, audio peaks " +
      "are used and labelled as audio.";
  }
  return "No chat replay for this platform — audio-peak fallback, labelled as audio. " +
    "Clips are still cut around the loudest moments.";
}

function setBadge(text, tone) {
  if (!text) {
    els.badge.hidden = true;
    els.badge.textContent = "";
    return;
  }
  els.badge.hidden = false;
  els.badge.textContent = text;
  if (tone) els.badge.dataset.tone = tone;
  else delete els.badge.dataset.tone;
}

async function detectPlatform(rawUrl) {
  if (state.platformAbort) state.platformAbort.abort();
  const controller = new AbortController();
  state.platformAbort = controller;
  setBadge("Detecting…", "muted");
  try {
    const data = await fetchJSON(`/api/platform?url=${encodeURIComponent(rawUrl)}`, {
      signal: controller.signal,
    });
    state.detectedPlatform = data;
    setBadge(data.display_name || data.platform || "Stream link");
    els.platformNote.textContent = platformNoteFor(data);
    hideUrlError();
  } catch (err) {
    if (err.name === "AbortError") return;
    state.detectedPlatform = null;
    setBadge("Unrecognised link", "muted");
    els.platformNote.textContent =
      (err.data && err.data.error) || err.message ||
      "That link could not be recognised. Check it and try again.";
  }
}

function onUrlInput() {
  const value = els.url.value.trim();
  clearTimeout(state.platformTimer);
  hideUrlError();
  if (!value) {
    if (state.platformAbort) state.platformAbort.abort();
    state.detectedPlatform = null;
    setBadge(null);
    els.platformNote.textContent = DEFAULT_PLATFORM_NOTE;
    return;
  }
  state.platformTimer = setTimeout(() => detectPlatform(value), 400);
}

function showUrlError(message) {
  els.urlError.textContent = message;
  els.urlError.hidden = false;
  els.url.setAttribute("aria-invalid", "true");
}
function hideUrlError() {
  els.urlError.hidden = true;
  els.urlError.textContent = "";
  els.url.removeAttribute("aria-invalid");
}

/* ---------- settings ---------- */

function readSettings() {
  const num = (id, fallback, min, max) => {
    const n = Number($(id).value);
    if (!Number.isFinite(n)) return fallback;
    return Math.min(max, Math.max(min, n));
  };
  const modeInput = document.querySelector('input[name="mode"]:checked');
  return {
    before: num("set-before", 10, 0, 120),
    after: num("set-after", 10, 0, 120),
    multiplier: num("set-multiplier", 2.8, 1, 10),
    min_msgs: Math.round(num("set-min-msgs", 5, 1, 1000)),
    mode: modeInput && modeInput.value === "crop" ? "crop" : "blur",
    top: Math.round(num("set-top", 5, 1, 20)),
    max_height: Math.round(num("set-max-height", 720, 144, 4320)),
    captions: $("set-captions").value,
    caption_style: $("set-caption-style").value,
    motion: $("set-motion").value,
    volume_sensitivity: num("set-volume-sensitivity", 1.5, 1, 10),
    require_both_signals: $("set-require-both").value === "true",
  };
}

function updateSettingsSummary() {
  const s = readSettings();
  els.settingsSummary.textContent =
    `${s.before}s before · ${s.after}s after · ${s.multiplier}× spike · ` +
    `${s.mode === "blur" ? "blur fill" : "centre crop"} · up to ${s.top} clips · ${s.max_height}p · ` +
    `subtitles ${s.captions} · motion ${s.motion}`;
}

/* ---------- job lifecycle ---------- */

const STEP_ORDER = ["download", "detect", "cut", "done"];

function stageToStep(job) {
  if (job.status === "done") return "done";
  const text = `${job.stage || ""} ${job.message || ""}`.toLowerCase();
  if (/cut|render|encod|clip|reel|export/.test(text)) return "cut";
  if (/detect|spike|chat|audio|peak|analy|scan/.test(text)) return "detect";
  if (/download|fetch|queue|start|prepar/.test(text)) return "download";
  return job.status === "queued" ? "download" : "detect";
}

function renderProgress(job) {
  const isDemo = Boolean(job.is_demo || job.type === "demo");
  els.progressDemoTag.hidden = !isDemo;
  els.progressHeading.textContent =
    job.status === "done" ? "Done" :
    job.status === "error" ? "That job hit a problem" :
    isDemo ? "Running the synthetic demo" : "Working on it";

  const activeStep = stageToStep(job);
  const activeIdx = STEP_ORDER.indexOf(activeStep);
  els.steps.querySelectorAll("li[data-step]").forEach((li) => {
    const idx = STEP_ORDER.indexOf(li.dataset.step);
    if (job.status === "error" && idx === activeIdx) li.dataset.state = "error";
    else if (job.status === "done" || idx < activeIdx) li.dataset.state = "done";
    else if (idx === activeIdx) li.dataset.state = "active";
    else delete li.dataset.state;
    if (li.dataset.state === "active") li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  });

  els.progressCard.classList.toggle(
    "is-running", job.status === "queued" || job.status === "running");

  const platformName = job.platform && job.platform.display_name;
  const bits = [];
  if (platformName) bits.push(platformName);
  if (job.message) bits.push(job.message);
  else if (job.stage) bits.push(job.stage);
  else if (job.status === "queued") bits.push("Queued — waiting to start.");
  els.stageMessage.textContent = bits.join(" · ");
}

function setRunning(running) {
  state.running = running;
  els.findBtn.disabled = running;
  els.demoBtn.disabled = running;
  els.findBtn.lastChild.textContent = running ? " Finding clips…" : " Find clips";
}

function showJobError(message) {
  els.jobErrorDetail.textContent = message;
  els.jobError.hidden = false;
  els.progressCard.hidden = false;
  els.progressCard.classList.remove("is-running");
}

function stopPolling() {
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
}

async function pollJob() {
  if (!state.currentJobId) return;
  try {
    const job = await fetchJSON(`/api/jobs/${encodeURIComponent(state.currentJobId)}`);
    state.pollFailures = 0;
    els.jobError.hidden = true;
    renderProgress(job);

    if (job.status === "done") {
      stopPolling();
      setRunning(false);
      renderResults(job);
      return;
    }
    if (job.status === "error") {
      stopPolling();
      setRunning(false);
      showJobError(job.error || job.message ||
        "The job failed without a specific reason. Check the link and try again.");
      return;
    }
    state.pollTimer = setTimeout(pollJob, 1500);
  } catch (err) {
    state.pollFailures += 1;
    if (state.pollFailures >= 5) {
      stopPolling();
      setRunning(false);
      showJobError(
        "Lost contact with the backend while checking progress " +
        `(${err.message}). The job may still be running — try again to re-check.`);
      return;
    }
    els.stageMessage.textContent =
      `Connection hiccup — retrying (${state.pollFailures}/5)…`;
    state.pollTimer = setTimeout(pollJob, 1500);
  }
}

async function startJob(request) {
  stopPolling();
  state.lastRequest = request;
  state.currentJobId = null;
  state.pollFailures = 0;

  els.results.hidden = true;
  els.jobError.hidden = true;
  els.progressCard.hidden = false;
  setRunning(true);
  renderProgress({
    status: "queued", stage: "", message: "Starting…",
    is_demo: request.type === "demo", type: request.type, platform: null,
  });
  els.progressCard.scrollIntoView({ behavior: "smooth", block: "nearest" });

  try {
    const body = { type: request.type, settings: readSettings() };
    if (request.type === "url") body.url = request.url;
    const data = await fetchJSON("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!data || !data.id) throw new Error("The backend did not return a job id.");
    state.currentJobId = data.id;
    pollJob();
  } catch (err) {
    setRunning(false);
    renderProgress({ status: "error", stage: "download", message: "",
                     is_demo: request.type === "demo", type: request.type, platform: null });
    showJobError(err.message || "Could not start the job. Is the backend running?");
  }
}

/* ---------- results ---------- */

function sourceBannerText(job) {
  const isDemo = Boolean(job.is_demo || job.type === "demo");
  const platformName = job.platform && job.platform.display_name;
  const prefix = isDemo ? "Synthetic demo data. " : "";
  if (job.source === "audio") {
    return {
      strong: "Audio-based clips.",
      rest: ` ${prefix}No chat replay was used${platformName ? ` for this ${platformName} stream` : ""} — ` +
        "these peaks come from audio loudness, not chat messages.",
    };
  }
  if (job.source === "chat") {
    return {
      strong: "Chat-based clips.",
      rest: ` ${prefix}These peaks come from chat message spikes` +
        `${platformName ? ` on ${platformName}` : ""}.`,
    };
  }
  return {
    strong: isDemo ? "Synthetic demo." : "Results.",
    rest: " The detection source was not reported for this job.",
  };
}

function renderResults(job) {
  const isDemo = Boolean(job.is_demo || job.type === "demo");
  const spikes = Array.isArray(job.spikes) ? job.spikes : [];
  const clips = Array.isArray(job.clips) ? job.clips : [];
  const timeline = Array.isArray(job.timeline) ? job.timeline : [];

  els.results.hidden = false;
  els.resultsDemoTag.hidden = !isDemo;

  const banner = sourceBannerText(job);
  els.sourceBanner.dataset.source = job.source || "";
  els.sourceBanner.replaceChildren(
    el("strong", null, banner.strong),
    document.createTextNode(banner.rest));

  const nothingFound = spikes.length === 0 && clips.length === 0;
  els.emptyState.hidden = !nothingFound;

  if (timeline.length > 1) {
    els.chartCard.hidden = false;
    renderChart(timeline, spikes, job.source, Array.isArray(job.audio_timeline) ? job.audio_timeline : []);
  } else {
    els.chartCard.hidden = true;
  }

  els.clipGrid.replaceChildren(
    ...clips.map((clip, i) => renderClipCard(clip, i, job, spikes)));

  els.resultsHeading.focus({ preventScroll: false });
}

/* EvilCharts-style gradient area chart, hand-built as inline SVG. */
function renderChart(timeline, spikes, source, audioTimeline) {
  const NS = "http://www.w3.org/2000/svg";
  const width = 960, height = 260;
  const pad = { top: 26, right: 16, bottom: 34, left: 44 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const points = timeline
    .map((p) => ({ t: Number(p.t) || 0, count: Number(p.count) || 0 }))
    .sort((a, b) => a.t - b.t);
  const tMin = points[0].t;
  const tMax = Math.max(points[points.length - 1].t, tMin + 1);
  const cMax = Math.max(...points.map((p) => p.count), 1);

  const x = (t) => pad.left + ((t - tMin) / (tMax - tMin)) * innerW;
  const y = (c) => pad.top + innerH - (c / cMax) * innerH;

  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");

  const defs = document.createElementNS(NS, "defs");
  const grad = document.createElementNS(NS, "linearGradient");
  grad.setAttribute("id", "spike-gradient");
  grad.setAttribute("x1", "0"); grad.setAttribute("y1", "0");
  grad.setAttribute("x2", "0"); grad.setAttribute("y2", "1");
  [["0%", "rgba(167,139,250,0.45)"], ["100%", "rgba(167,139,250,0.02)"]].forEach(([off, col]) => {
    const stop = document.createElementNS(NS, "stop");
    stop.setAttribute("offset", off);
    stop.setAttribute("stop-color", col);
    grad.appendChild(stop);
  });
  defs.appendChild(grad);
  svg.appendChild(defs);

  const svgEl = (tag, attrs, text) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    if (text != null) node.textContent = text;
    svg.appendChild(node);
    return node;
  };

  // Horizontal gridlines + y labels (0, half, max)
  [0, 0.5, 1].forEach((frac) => {
    const value = cMax * frac;
    svgEl("line", { x1: pad.left, x2: width - pad.right, y1: y(value), y2: y(value),
                    class: "chart-grid-line" });
    svgEl("text", { x: pad.left - 8, y: y(value) + 4, "text-anchor": "end",
                    class: "chart-axis-label" }, String(Math.round(value)));
  });

  // Area + line
  const linePath = points.map((p, i) =>
    `${i === 0 ? "M" : "L"}${x(p.t).toFixed(1)},${y(p.count).toFixed(1)}`).join(" ");
  svgEl("path", { d: `${linePath} L${x(tMax).toFixed(1)},${y(0)} L${x(tMin).toFixed(1)},${y(0)} Z`,
                  class: "chart-area" });
  svgEl("path", { d: linePath, class: "chart-line" });

  // Volume series (amber), normalised to its own dB range, same time axis.
  const audioPoints = (audioTimeline || [])
    .map((p) => ({ t: Number(p.t) || 0, db: Number(p.db) }))
    .filter((p) => Number.isFinite(p.db) && p.t >= tMin && p.t <= tMax)
    .sort((a, b) => a.t - b.t);
  if (audioPoints.length > 1 && source !== "audio") {
    const dbMin = Math.min(...audioPoints.map((p) => p.db));
    const dbMax = Math.max(...audioPoints.map((p) => p.db), dbMin + 1);
    const yDb = (db) => pad.top + innerH - ((db - dbMin) / (dbMax - dbMin)) * innerH;
    const audioPath = audioPoints.map((p, i) =>
      `${i === 0 ? "M" : "L"}${x(p.t).toFixed(1)},${yDb(p.db).toFixed(1)}`).join(" ");
    svgEl("path", { d: audioPath, class: "chart-line-audio", fill: "none" });
  }

  // Peak markers
  const peakTimes = [];
  spikes.forEach((spike) => {
    const t = Number(spike.peak_time);
    if (!Number.isFinite(t) || t < tMin || t > tMax) return;
    peakTimes.push(t);
    // Nearest timeline value for marker height
    let nearest = points[0];
    points.forEach((p) => {
      if (Math.abs(p.t - t) < Math.abs(nearest.t - t)) nearest = p;
    });
    svgEl("line", { x1: x(t), x2: x(t), y1: pad.top - 6, y2: y(0), class: "chart-peak-line" });
    svgEl("circle", { cx: x(t), cy: y(nearest.count), r: 5, class: "chart-peak-dot" });
    svgEl("text", { x: x(t), y: pad.top - 12, "text-anchor": "middle",
                    class: "chart-peak-label" }, fmtTime(t));
  });

  // X axis time labels (5 ticks)
  for (let i = 0; i <= 4; i += 1) {
    const t = tMin + ((tMax - tMin) * i) / 4;
    svgEl("text", { x: x(t), y: height - 10,
                    "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle",
                    class: "chart-axis-label" }, fmtTime(t));
  }

  els.chart.replaceChildren(svg);

  const unit = source === "audio" ? "audio level" : "messages";
  els.chartLegend.textContent = source === "audio"
    ? `${unit} over time · ${spikes.length} peak${spikes.length === 1 ? "" : "s"} marked`
    : `Chat messages (violet) and volume (amber) over time · ${spikes.length} peak${spikes.length === 1 ? "" : "s"} marked, ranked chat+volume, then chat, then volume`;
  els.chart.setAttribute("aria-label",
    `Timeline of ${unit} from ${fmtTime(tMin)} to ${fmtTime(tMax)}, ` +
    `peaking at ${Math.round(cMax)}. ` +
    (peakTimes.length
      ? `Detected peaks at ${peakTimes.map(fmtTime).join(", ")}.`
      : "No peaks detected.") +
    " Full data is in the table below the chart.");
  els.chartTableCountHead.textContent = source === "audio" ? "Audio level" : "Messages";

  // Accessible table alternative (sampled if very long, peaks always kept)
  const peakSet = new Set(peakTimes.map((t) => Math.round(t)));
  const stride = Math.max(1, Math.ceil(points.length / 120));
  const rows = points.filter((p, i) =>
    i % stride === 0 || peakSet.has(Math.round(p.t)));
  els.chartTableBody.replaceChildren(...rows.map((p) => {
    const isPeak = peakSet.has(Math.round(p.t));
    const tr = el("tr");
    if (isPeak) tr.dataset.peak = "true";
    tr.append(
      el("td", null, fmtTime(p.t)),
      el("td", null, String(Math.round(p.count))),
      el("td", null, isPeak ? "Peak" : ""));
    return tr;
  }));
}

function statusTone(status) {
  const s = String(status || "").toLowerCase();
  if (/done|ready|complete|ok|success/.test(s)) return "ok";
  if (/error|fail/.test(s)) return "danger";
  if (/run|queue|process|pending|cut/.test(s)) return "warn";
  return "";
}

function sampleMessagesFor(clip, spikes) {
  if (Array.isArray(clip.sample_messages) && clip.sample_messages.length) {
    return clip.sample_messages;
  }
  const match = spikes.find((s) =>
    String(s.id) === String(clip.id) ||
    Math.abs((Number(s.peak_time) || 0) - (Number(clip.peak_time) || 0)) < 0.01);
  return match && Array.isArray(match.sample_messages) ? match.sample_messages : [];
}

function renderClipCard(clip, index, job, spikes) {
  const isAudio = (clip.source || job.source) === "audio";
  const card = el("article", "clip-card");

  const media = el("div", "clip-media");
  if (clip.video_url) {
    const video = document.createElement("video");
    video.controls = true;
    video.preload = "metadata";
    video.playsInline = true;
    video.src = clip.video_url;
    video.setAttribute("aria-label",
      `Clip ${index + 1} preview, peak at ${fmtTime(clip.peak_time)}`);
    media.appendChild(video);
  } else {
    media.appendChild(el("div", "clip-media-empty", "No video file for this clip yet."));
  }
  card.appendChild(media);

  const body = el("div", "clip-body");
  const title = el("h3", "clip-title", `Clip ${index + 1} · peak ${fmtTime(clip.peak_time)}`);
  if (clip.status) {
    const pill = el("span", "status-pill", clip.status);
    const tone = statusTone(clip.status);
    if (tone) pill.dataset.tone = tone;
    title.appendChild(pill);
  }
  body.appendChild(title);

  const meta = el("dl", "clip-meta");
  const addMeta = (term, value) => {
    const wrap = el("div");
    wrap.append(el("dt", null, term), el("dd", null, value));
    meta.appendChild(wrap);
  };
  addMeta("Clip window", `${fmtTime(clip.clip_start)} – ${fmtTime(clip.clip_end)}`);
  if (clip.tier) addMeta("Priority", `Tier ${clip.tier} · ${clip.priority_label || ""}`);
  if (Array.isArray(clip.signals)) addMeta("Signals", clip.signals.join(" + "));
  if (clip.combined_score != null) addMeta("Combined score", Number(clip.combined_score).toFixed(2));
  addMeta("Spike", fmtMultiplier(clip.multiplier));
  addMeta("Subtitles", clip.captions_status === "platform" ? "Platform captions burned in"
    : clip.captions_status === "whisper" ? "Whisper transcription burned in"
    : "No captions available");
  if (isAudio) {
    addMeta("Source", "Audio peak");
  } else {
    addMeta("Messages at peak",
      clip.message_count != null ? String(clip.message_count) : "—");
  }
  if (clip.filename) addMeta("File", clip.filename);
  body.appendChild(meta);

  const samples = sampleMessagesFor(clip, spikes).slice(0, 4);
  if (samples.length && !isAudio) {
    const box = el("div", "sample-messages");
    box.appendChild(el("h4", null, "Chat at the peak"));
    const list = el("ul");
    samples.forEach((msg) => {
      const text = typeof msg === "string" ? msg
        : (msg && (msg.text || msg.message)) || JSON.stringify(msg);
      list.appendChild(el("li", null, text));
    });
    box.appendChild(list);
    body.appendChild(box);
  }

  if (clip.caption) body.appendChild(el("p", "clip-caption", clip.caption));

  const actions = el("div", "clip-actions");
  const dryRunBtn = el("button", "btn btn-secondary btn-small", "Publish dry-run");
  dryRunBtn.type = "button";
  actions.appendChild(dryRunBtn);

  if (clip.video_url) {
    const download = el("a", "btn btn-secondary btn-small", "Download");
    download.href = clip.video_url;
    if (clip.filename) download.setAttribute("download", clip.filename);
    else download.setAttribute("download", "");
    actions.appendChild(download);
  }
  [["srt_url", "Subtitles .srt"], ["vtt_url", "Subtitles .vtt"]].forEach(([key, label]) => {
    if (clip[key]) {
      const a = el("a", "btn btn-secondary btn-small", label);
      a.href = clip[key]; a.setAttribute("download", "");
      actions.appendChild(a);
    }
  });
  body.appendChild(actions);

  const result = el("div", "dry-run-result");
  result.hidden = true;
  result.setAttribute("aria-live", "polite");
  body.appendChild(result);

  dryRunBtn.addEventListener("click", async () => {
    dryRunBtn.disabled = true;
    dryRunBtn.textContent = "Running dry-run…";
    result.hidden = false;
    delete result.dataset.tone;
    result.replaceChildren(el("p", null, "Checking what a publish would do — nothing will be posted."));
    try {
      const data = await fetchJSON(
        `/api/jobs/${encodeURIComponent(job.id)}/publish-dry-run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ clip_id: clip.id }),
        });
      const summary = (data && (data.message || data.summary || data.status)) ||
        "Dry-run complete. Nothing was published.";
      result.replaceChildren(
        el("p", null, `Dry-run: ${summary}`),
        el("pre", null, JSON.stringify(data, null, 2)));
    } catch (err) {
      result.dataset.tone = "error";
      result.replaceChildren(el("p", null, `Dry-run failed: ${err.message}`));
    } finally {
      dryRunBtn.disabled = false;
      dryRunBtn.textContent = "Publish dry-run";
    }
  });

  card.appendChild(body);
  return card;
}

/* ---------- wiring ---------- */

els.url.addEventListener("input", onUrlInput);
els.url.addEventListener("paste", () => setTimeout(onUrlInput, 0));

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.running) return;
  const url = els.url.value.trim();
  if (!url) {
    showUrlError("Paste a stream link first — or run the synthetic demo.");
    els.url.focus();
    return;
  }
  let parsed = null;
  try { parsed = new URL(url); } catch (_) { /* handled below */ }
  if (!parsed || !/^https?:$/.test(parsed.protocol)) {
    showUrlError("That does not look like a valid http(s) link. Paste the full stream URL.");
    els.url.focus();
    return;
  }
  hideUrlError();
  startJob({ type: "url", url });
});

els.demoBtn.addEventListener("click", () => {
  if (state.running) return;
  hideUrlError();
  startJob({ type: "demo" });
});

els.retryBtn.addEventListener("click", () => {
  if (state.running) return;
  // If we lost contact mid-job, re-check that job; otherwise re-run the request.
  if (state.currentJobId && state.pollFailures >= 5) {
    state.pollFailures = 0;
    els.jobError.hidden = true;
    setRunning(true);
    pollJob();
  } else if (state.lastRequest) {
    startJob(state.lastRequest);
  }
});

els.emptySettingsBtn.addEventListener("click", () => {
  els.settingsPanel.open = true;
  els.settingsPanel.scrollIntoView({ behavior: "smooth", block: "center" });
  $("set-multiplier").focus({ preventScroll: true });
});

["set-before", "set-after", "set-multiplier", "set-min-msgs", "set-top", "set-max-height"]
  .forEach((id) => $(id).addEventListener("input", updateSettingsSummary));
document.querySelectorAll('input[name="mode"]')
  .forEach((input) => input.addEventListener("change", updateSettingsSummary));

updateSettingsSummary();
loadHealth();
