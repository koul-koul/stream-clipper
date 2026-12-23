"use strict";
/* Stream Clipper frontend — vanilla JS, no external assets.
   Talks to the backend contract:
     GET  /api/health
     GET  /api/platform?url=
     POST /api/jobs                        {type, url?, settings}
     GET  /api/jobs/<id>                   (polled ~1.5s)
     POST /api/jobs/<id>/publish-dry-run   {clip_id}   (dry-run only, ever)
   Redesign notes: phone-frame clip feed with tap/hover play + mute + seek,
   Atropos-style pointer tilt (hand-rolled, desktop pointer only),
   muted EvilCharts-style dual chart. API/settings contract unchanged.
*/

const $ = (id) => document.getElementById(id);
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)");
const scrollBehavior = () => (reducedMotion.matches ? "auto" : "smooth");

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
  progressFill: $("progress-fill"),
  steps: $("steps"),
  stageMessage: $("stage-message"),
  jobError: $("job-error"),
  jobErrorDetail: $("job-error-detail"),
  retryBtn: $("retry-btn"),
  results: $("results"),
  resultsHeading: $("results-heading"),
  resultsCount: $("results-count"),
  resultsDemoTag: $("results-demo-tag"),
  sourceBanner: $("source-banner"),
  qualityNote: $("quality-note"),
  emptyState: $("empty-state"),
  emptyHeading: $("empty-heading"),
  emptyText: $("empty-text"),
  emptyGuidance: $("empty-guidance"),
  emptySettingsBtn: $("empty-settings-btn"),
  chartCard: $("chart-card"),
  chart: $("chart"),
  chartLegend: $("chart-legend"),
  chartTableBody: $("chart-table-body"),
  chartTableCountHead: $("chart-table-count-head"),
  clipGrid: $("clip-grid"),
  rejectedCard: $("rejected-card"),
  rejectedHeading: $("rejected-heading"),
  rejectedNote: $("rejected-note"),
  rejectedCount: $("rejected-count"),
  rejectedList: $("rejected-list"),
};

const DEFAULT_PLATFORM_NOTE =
  "YouTube and Twitch links get chat-spike detection when chat replay is available. " +
  "Other platforms fall back to audio peaks, clearly labelled as audio.";

const state = {
  platformTimer: null,
  platformAbort: null,
  detectedPlatform: null,
  currentJobId: null,
  lastRequest: null,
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
    return "Twitch: chat replay is fetched automatically for VODs. If it cannot " +
      "be retrieved, audio peaks are used and labelled as audio.";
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

/* "#RRGGBB" uppercase, falling back to the default karaoke yellow. */
function normalizeColour(value) {
  const match = /^#([0-9a-f]{6})$/i.exec(String(value || "").trim());
  return match ? `#${match[1].toUpperCase()}` : "#FFD700";
}

function syncHighlightColour() {
  const input = $("set-caption-highlight-colour");
  const colour = normalizeColour(input.value);
  const label = $("caption-highlight-colour-value");
  if (label) label.textContent = colour;
  document.querySelectorAll(".colour-swatch").forEach((swatch) => {
    const selected = normalizeColour(swatch.dataset.colour) === colour;
    swatch.classList.toggle("is-selected", selected);
    swatch.setAttribute("aria-pressed", String(selected));
  });
  const off = $("set-caption-highlight").value === "false" ||
    $("set-captions").value === "off";
  input.disabled = off;
  document.querySelectorAll(".colour-swatch").forEach((swatch) => {
    swatch.disabled = off;
  });
}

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
    mode: modeInput ? modeInput.value : "split",
    top: Math.round(num("set-top", 5, 1, 20)),
    max_height: Math.round(num("set-max-height", 720, 144, 4320)),
    captions: $("set-captions").value,
    caption_style: $("set-caption-style").value,
    /* Karaoke captions: canonical payload names (backend aligns to these).
       caption_highlight defaults on; colour defaults to yellow #FFD700. */
    caption_highlight: $("set-caption-highlight").value !== "false",
    caption_highlight_colour: normalizeColour(
      $("set-caption-highlight-colour").value),
    motion: $("set-motion").value,
    volume_sensitivity: num("set-volume-sensitivity", 1.5, 1, 10),
    require_both_signals: $("set-require-both").value === "true",
    retention_threshold: num("set-retention-threshold", 45, 0, 100),
  };
}

function updateSettingsSummary() {
  const s = readSettings();
  const chips = [
    `${s.before}s before · ${s.after}s after`,
    `${s.multiplier}× spike`,
    s.mode === "split" ? "Split (game / face)" : s.mode === "blur" ? "Blur fill" : "Centre crop",
    `Up to ${s.top} clips`,
    `${s.max_height}p`,
    `Subtitles ${s.captions}${s.captions === "off" ? "" : ` (${s.caption_style})`}`,
    s.captions === "off" ? "Karaoke highlight n/a"
      : s.caption_highlight
        ? `Karaoke highlight ${s.caption_highlight_colour}`
        : "Karaoke highlight off",
    `Motion ${s.motion}`,
    s.require_both_signals ? "Volume must match chat" : "Volume fills slots",
    s.captions === "off"
      ? "Retention unverified (subtitles off)"
      : `Retention bar ${s.retention_threshold}/100`,
  ];
  els.settingsSummary.replaceChildren(
    ...chips.map((text) => el("span", "sum-chip", text)));
}

/* ---------- job lifecycle ---------- */

const STEP_ORDER = ["download", "detect", "cut", "done"];
const STEP_PROGRESS = { download: 18, detect: 48, cut: 78, done: 100 };

function stageToStep(job) {
  if (job.status === "done") return "done";
  const text = `${job.stage || ""} ${job.message || ""}`.toLowerCase();
  if (/cut|render|encod|clip|reel|export|caption/.test(text)) return "cut";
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

  if (els.progressFill) {
    els.progressFill.style.width = `${STEP_PROGRESS[activeStep] || 8}%`;
  }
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
  els.progressCard.scrollIntoView({ behavior: scrollBehavior(), block: "nearest" });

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

/* ---------- retention explainability (v2, all fields optional) ---------- */

const RETENTION_PARTS = [
  ["chat", "Chat"],
  ["volume", "Volume"],
  ["speech", "Speech"],
  ["semantic", "Hook / semantic"],
  ["story", "Story"],
];

/* Topic/context fields are additive and their names are not final yet, so
   read several plausible spellings (string, or an object with label/reason). */
const TOPIC_LABEL_KEYS = ["topic_label", "topic", "topic_name", "context_topic",
  "context_label", "category"];
const CONTEXT_REASON_KEYS = ["context_reason", "context", "context_summary",
  "topic_context", "context_explanation", "topic_reason"];
const CONTEXT_SCORE_KEYS = ["context_completeness", "context_completeness_score",
  "completeness", "completeness_score", "context_score", "context",
  "topic_context", "coherence"];

const UNVERIFIED_NOTE =
  "Retention unverified: speech and hook quality were not verified because " +
  "no transcript was available, so the retention bar did not reject any " +
  "moment. Clips are ranked by chat/volume signals only; enable platform " +
  "captions or Whisper captions for retention scoring.";

function isUnverified(item) {
  return Boolean(item) && (item.retention_unverified === true ||
    item.retention_verified === false || item.unverified === true);
}

/* The backend repeats the unverified explanation in quality_note and in
   every clip's retention_reasons; it is shown once, in the banner only. */
function isUnverifiedNote(text) {
  return /retention[- ]unverified|not verified because no transcript|speech and hook quality were not verified|ranked by chat\/volume signals only/i
    .test(String(text || ""));
}

function dedupeReasons(reasons, exclude) {
  const seen = new Set();
  return reasons.filter((reason) => {
    const key = reason.toLowerCase();
    if (seen.has(key) || isUnverifiedNote(reason)) return false;
    if (exclude && key === exclude.toLowerCase()) return false;
    seen.add(key);
    return true;
  });
}

function firstString(source, keys) {
  if (!source || typeof source !== "object") return "";
  for (const key of keys) {
    const value = source[key];
    if (typeof value === "string" && value.trim()) return value.trim();
    if (value && typeof value === "object") {
      const nested = firstString(value,
        ["label", "name", "title", "reason", "summary", "text"]);
      if (nested) return nested;
    }
  }
  return "";
}

function topicInfo(item) {
  if (!item || typeof item !== "object") return { label: "", reason: "" };
  const nested = [item.topic_context, item.context_info, item.retention]
    .filter((v) => v && typeof v === "object");
  let label = firstString(item, TOPIC_LABEL_KEYS.filter((k) => k !== "topic"));
  if (!label && typeof item.topic === "string") label = item.topic.trim();
  let reason = firstString(item,
    CONTEXT_REASON_KEYS.filter((k) => k !== "context" && k !== "topic_context"));
  if (!reason && typeof item.context === "string") reason = item.context.trim();
  if (!reason && typeof item.topic_context === "string") reason = item.topic_context.trim();
  [item.topic, item.context].forEach((obj) => {
    if (!obj || typeof obj !== "object") return;
    if (!label) label = firstString(obj, ["label", "name", "title"]);
    const objReason = firstString(obj, ["reason", "summary", "explanation"]);
    if (objReason) reason = objReason;
  });
  nested.forEach((obj) => {
    if (!label) label = firstString(obj, TOPIC_LABEL_KEYS.concat(["label", "name"]));
    if (!reason) reason = firstString(obj, CONTEXT_REASON_KEYS.concat(["reason", "summary"]));
  });
  if (reason && reason.toLowerCase() === label.toLowerCase()) reason = "";
  return { label, reason };
}

/* Passed the bar but not cut (ranked below the clip limit) is a near-miss,
   not a bar failure — however the backend chooses to flag it. */
function isOverflow(item) {
  if (!item || typeof item !== "object") return false;
  if (item.overflow === true || item.is_overflow === true ||
      item.near_miss === true || item.passed_but_overflow === true) return true;
  const status = String(item.selection_status || item.selection || item.status || "")
    .toLowerCase();
  if (/overflow|near[-_ ]?miss|ranked below|below the top/.test(status)) return true;
  if (item.retention_passed === true) return true;
  return stringList(item.rejection_reasons)
    .some((r) => /passed the retention bar but ranked below/i.test(r));
}

/* A 0–100 score, or null when the backend did not send a usable number. */
function retentionScore(value) {
  if (value == null || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? Math.min(100, Math.max(0, Math.round(n))) : null;
}

function stringList(value, limit) {
  if (!Array.isArray(value)) return [];
  return value
    .filter((item) => typeof item === "string" && item.trim())
    .map((item) => item.trim())
    .slice(0, limit || value.length);
}

/* Context completeness may arrive as 0–1 or 0–100; normalise to 0–100. */
function contextScore(value) {
  if (value == null || value === "" || typeof value === "object") return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  return retentionScore(n > 0 && n <= 1 ? n * 100 : n);
}

function breakdownRows(item) {
  const breakdown = item && typeof item === "object" &&
      item.retention_breakdown && typeof item.retention_breakdown === "object"
    ? item.retention_breakdown
    : (item && typeof item === "object" ? item : null);
  if (!breakdown) return null;
  const rows = RETENTION_PARTS
    .map(([key, label]) => ({ label, score: retentionScore(breakdown[key]) }))
    .filter((row) => row.score != null);
  let context = null;
  for (const key of CONTEXT_SCORE_KEYS) {
    context = contextScore(breakdown[key]);
    if (context != null) break;
  }
  if (context == null && breakdown !== item) {
    for (const key of CONTEXT_SCORE_KEYS) {
      context = contextScore(item[key]);
      if (context != null) break;
    }
  }
  if (context != null) rows.push({ label: "Context completeness", score: context });
  if (!rows.length) return null;
  const list = el("ul", "retention-bars");
  rows.forEach(({ label, score }) => {
    const row = el("li", "retention-bar-row");
    row.setAttribute("aria-label", `${label}: ${score} out of 100`);
    const track = el("span", "retention-track");
    track.setAttribute("aria-hidden", "true");
    const fill = el("span", "retention-fill");
    fill.style.width = `${score}%`;
    track.appendChild(fill);
    row.append(
      el("span", "retention-bar-label", label),
      el("span", "retention-bar-value", String(score)),
      track);
    list.appendChild(row);
  });
  return list;
}

/* Collapsible breakdown + transcript, shared by clips and rejected moments. */
function retentionDetails(item) {
  const bars = breakdownRows(item);
  const excerpt = typeof item.transcript_excerpt === "string"
    ? item.transcript_excerpt.trim() : "";
  if (!bars && !excerpt) return null;
  const details = el("details", "retention-details");
  details.appendChild(el("summary", null, "Score breakdown"));
  if (bars) details.appendChild(bars);
  if (excerpt) {
    const quote = el("p", "transcript-excerpt");
    quote.append(
      el("span", "transcript-label", "Transcript"),
      document.createTextNode(excerpt));
    details.appendChild(quote);
  }
  return details;
}

function reasonList(reasons, className) {
  if (!reasons.length) return null;
  const list = el("ul", className);
  reasons.forEach((reason) => list.appendChild(el("li", null, reason)));
  return list;
}

/* Topic label + one-line context reason, kept quiet: a small label and a
   single muted line. Renders nothing when the backend sent neither. */
function topicContextEl(item) {
  const { label, reason } = topicInfo(item);
  if (!label && !reason) return null;
  const box = el("div", "topic-context");
  if (label) {
    const line = el("p", "topic-line");
    line.append(el("span", "topic-label", "Topic"),
      el("span", "topic-name", label));
    box.appendChild(line);
  }
  if (reason) box.appendChild(el("p", "topic-reason", reason));
  return box;
}

/* Compact retention block for a clip card. Renders nothing when the
   backend sent no retention fields (older jobs / demo without scoring).
   The unverified note is banner-only, so it never repeats per card. */
function renderRetention(item) {
  const score = retentionScore(item.retention_score);
  const topic = topicContextEl(item);
  const reasons = dedupeReasons(stringList(item.retention_reasons),
    topicInfo(item).reason).slice(0, 3);
  const hook = typeof item.hook_text === "string" ? item.hook_text.trim() : "";
  const details = retentionDetails(item);
  if (score == null && !reasons.length && !hook && !details && !topic) return null;

  const box = el("section", "retention");
  box.setAttribute("aria-label", score != null
    ? `Retention score ${score} out of 100` : "Why this clip was picked");

  if (score != null || typeof item.retention_passed === "boolean") {
    const head = el("div", "retention-head");
    head.appendChild(el("span", "retention-label", "Retention"));
    if (score != null) {
      head.appendChild(el("span", "retention-score", `${score}/100`));
    }
    if (typeof item.retention_passed === "boolean" && !isUnverified(item)) {
      const pill = el("span", "status-pill",
        item.retention_passed ? "Passed the bar" : "Below the bar");
      pill.dataset.tone = item.retention_passed ? "ok" : "warn";
      head.appendChild(pill);
    }
    box.appendChild(head);
  }

  if (topic) box.appendChild(topic);

  if (hook) {
    const hookEl = el("p", "retention-hook");
    hookEl.append(
      el("span", "retention-hook-label", "Hook"),
      document.createTextNode(hook));
    box.appendChild(hookEl);
  }

  const picked = reasonList(reasons, "retention-reasons");
  if (picked) box.appendChild(picked);
  if (details) box.appendChild(details);
  return box;
}

/* Empty state must say which thing actually happened: no spikes at all,
   spikes rejected by the bar, passed-but-overflow, or unverified (no
   transcript, so the bar never ran). A quality_note alone proves none of
   these — in particular the unverified note also arrives with no spikes. */
function renderEmptyState(info) {
  const { qualityNote, rejected, spikeCount, unverified, outcome } = info;
  const overflow = rejected.filter(isOverflow);
  const failed = rejected.filter((item) => !isOverflow(item) && !isUnverified(item));
  const barRejected = failed.length > 0 ||
    /no moment.*passed the retention bar|rejected by the retention bar/i.test(qualityNote);
  let heading, text, guidance, focusId = "set-multiplier";

  if (outcome === "strict_no_chat") {
    heading = "No clips — volume must match chat";
    text = qualityNote ||
      "Strict mode is on and there was no chat spike for a volume peak " +
      "to match, so volume-only moments were not cut.";
    guidance = "Turn strict mode off in clip settings to cut volume-only " +
      "clips, or use a VOD with chat replay.";
    focusId = "set-require-both";
  } else if (rejected.length && overflow.length === rejected.length) {
    heading = "Passed moments were not cut";
    text = "Every candidate below passed the retention bar but ranked below " +
      "the clip limit, so none was cut. They are near-misses, not failures.";
    guidance = "Raise Maximum clips in clip settings to cut them.";
    focusId = "set-top";
  } else if (barRejected) {
    heading = "No clips passed the retention bar";
    text = "Moments were found, but none looked strong enough to hold a " +
      "viewer's attention, so nothing was cut rather than showing weak clips.";
    guidance = "Try a VOD with chat replay, or a stretch where the streamer " +
      "is talking on mic — quiet or music-only sections rarely retain viewers." +
      (rejected.length
        ? " The moments below show why each candidate fell short" +
          (overflow.length ? ", and which ones passed but overflowed." : ".")
        : "") +
      " You can lower the retention bar in clip settings if you want the " +
      "best available anyway.";
    focusId = "set-retention-threshold";
  } else if (unverified && (spikeCount > 0 || rejected.length > 0)) {
    heading = "No clips cut — retention unverified";
    text = "Moments were detected, but with no transcript the retention bar " +
      "could not be applied, so nothing here was rejected by it.";
    guidance = "Enable platform captions or Whisper captions for retention " +
      "scoring, then run it again.";
    focusId = "set-captions";
  } else if (spikeCount > 0) {
    heading = "No clips to show";
    text = "Moments were detected, but no clips came back for this job. " +
      "Try running it again.";
    guidance = "";
  } else {
    heading = unverified ? "No spikes found — retention unverified" : "No spikes found";
    text = "Nothing crossed the current spike threshold, so there was " +
      "nothing to score or cut." +
      (unverified
        ? " The retention bar also could not run without a transcript."
        : "");
    guidance = "Try lowering the spike multiplier or the minimum messages " +
      "in clip settings, then run it again.";
  }

  els.emptyHeading.textContent = heading;
  els.emptyText.textContent = text;
  els.emptyGuidance.hidden = !guidance;
  els.emptyGuidance.textContent = guidance;
  els.emptySettingsBtn.dataset.focusTarget = focusId;
}

function renderRejected(rejected) {
  if (!els.rejectedCard) return;
  els.rejectedCard.hidden = !rejected.length;
  if (!rejected.length) {
    els.rejectedList.replaceChildren();
    return;
  }
  const overflowCount = rejected.filter(isOverflow).length;
  const failedCount = rejected.filter(
    (item) => !isOverflow(item) && !isUnverified(item)).length;
  const unverifiedCount = rejected.filter(
    (item) => !isOverflow(item) && isUnverified(item)).length;

  if (els.rejectedHeading) {
    els.rejectedHeading.textContent =
      overflowCount === rejected.length ? "Near misses — passed, not cut"
      : failedCount === rejected.length ? "Rejected moments"
      : "Moments not cut";
  }
  if (els.rejectedNote) {
    els.rejectedNote.textContent =
      overflowCount === rejected.length
        ? "These passed the retention bar but ranked below the clip limit, " +
          "so they were not cut. They are near-misses, not bar failures."
      : overflowCount
        ? "Some of these did not clear the retention bar; the ones labelled " +
          "\u201cPassed — overflow\u201d cleared it but ranked below the clip limit. " +
          "There is no video for any of them."
        : unverifiedCount === rejected.length
          ? "Retention was unverified for these (no transcript), so the bar " +
            "did not reject them. There is no video for them."
          : "These candidates were found but not cut — they did not clear " +
            "the retention bar, so there is no video for them.";
  }
  const countBits = [`${rejected.length} moment${rejected.length === 1 ? "" : "s"} not cut`];
  if (overflowCount) countBits.push(`${overflowCount} passed (overflow)`);
  if (failedCount) countBits.push(`${failedCount} below the bar`);
  if (unverifiedCount) countBits.push(`${unverifiedCount} unverified`);
  els.rejectedCount.textContent = countBits.join(" \u00b7 ");

  els.rejectedList.replaceChildren(...rejected.map((item) => {
    const li = el("li", "rejected-item");
    const overflow = isOverflow(item);
    if (overflow) li.dataset.overflow = "true";
    li.dataset.status = overflow ? "passed_overflow"
      : isUnverified(item) ? "unverified" : "below_bar";

    const head = el("div", "rejected-item-head");
    const when = item.peak_time != null
      ? `Peak ${fmtTime(item.peak_time)}` : "Candidate moment";
    const window = item.clip_start != null && item.clip_end != null
      ? ` \u00b7 ${fmtTime(item.clip_start)}\u2013${fmtTime(item.clip_end)}` : "";
    head.appendChild(el("span", "rejected-time", when + window));

    const tier = Number(item.tier) || null;
    if (tier || item.priority_label) {
      const label = tier
        ? `Tier ${tier} \u00b7 ${item.priority_label || TIER_DEFAULTS[tier] || ""}`.trim()
        : String(item.priority_label);
      head.appendChild(el("span",
        `tier-chip${tier ? ` tier-${tier}` : ""}`, label));
    }
    const pill = el("span", "status-pill",
      overflow ? "Passed \u2014 overflow"
      : isUnverified(item) ? "Unverified"
      : "Below the bar");
    pill.dataset.tone = overflow ? "ok" : "warn";
    head.appendChild(pill);
    const score = retentionScore(item.retention_score);
    head.appendChild(el("span", "rejected-score",
      score != null ? `Retention ${score}/100` : "Not scored"));
    li.appendChild(head);

    const topic = topicContextEl(item);
    if (topic) li.appendChild(topic);

    const hook = typeof item.hook_text === "string" ? item.hook_text.trim() : "";
    if (hook) {
      const hookEl = el("p", "retention-hook");
      hookEl.append(
        el("span", "retention-hook-label", "Hook"),
        document.createTextNode(hook));
      li.appendChild(hookEl);
    }

    let reasons = dedupeReasons(
      stringList(item.rejection_reasons).length
        ? stringList(item.rejection_reasons)
        : stringList(item.retention_reasons),
      topicInfo(item).reason);
    if (overflow && !reasons.length) {
      reasons = ["Passed the retention bar but ranked below the clip limit."];
    }
    const why = reasonList(reasons, "rejection-reasons");
    if (why) li.appendChild(why);

    const excerpt = typeof item.transcript_excerpt === "string"
      ? item.transcript_excerpt.trim() : "";
    if (excerpt) {
      const quote = el("p", "transcript-excerpt");
      quote.append(
        el("span", "transcript-label", "Transcript"),
        document.createTextNode(excerpt));
      li.appendChild(quote);
    }

    const bars = breakdownRows(item);
    if (bars) {
      const details = el("details", "retention-details");
      details.append(el("summary", null, "Score breakdown"), bars);
      li.appendChild(details);
    }
    return li;
  }));
}

function renderResults(job) {
  const isDemo = Boolean(job.is_demo || job.type === "demo");
  const spikes = Array.isArray(job.spikes) ? job.spikes : [];
  const clips = Array.isArray(job.clips) ? job.clips : [];
  const timeline = Array.isArray(job.timeline) ? job.timeline : [];
  const rejected = Array.isArray(job.rejected_candidates)
    ? job.rejected_candidates.filter((c) => c && typeof c === "object") : [];
  const qualityNote = typeof job.quality_note === "string"
    ? job.quality_note.trim() : "";

  /* Unverified may be flagged at job level and/or per clip/rejected item.
     However it arrives, the explanation is shown once, in the banner. */
  const unverifiedClips = clips.filter(isUnverified).length;
  const unverified = isUnverified(job) || unverifiedClips > 0 ||
    rejected.some(isUnverified) || spikes.some(isUnverified) ||
    isUnverifiedNote(qualityNote);
  const overflowCount = rejected.filter(isOverflow).length;
  const failedCount = rejected.filter(
    (item) => !isOverflow(item) && !isUnverified(item)).length;
  const outcome = typeof job.retention_outcome === "string"
    ? job.retention_outcome : "";

  els.results.hidden = false;
  els.resultsDemoTag.hidden = !isDemo;
  if (els.resultsCount) {
    const bits = [];
    if (overflowCount) bits.push(`${overflowCount} passed but overflowed`);
    if (failedCount) bits.push(`${failedCount} rejected by the bar`);
    if (!overflowCount && !failedCount && rejected.length) {
      bits.push(`${rejected.length} moment${rejected.length === 1 ? "" : "s"} not cut`);
    }
    const rejectedBit = bits.length ? ` \u00b7 ${bits.join(" \u00b7 ")}` : "";
    els.resultsCount.textContent = clips.length
      ? `${clips.length} clip${clips.length === 1 ? "" : "s"} \u00b7 ranked chat + volume first, then chat, then volume${rejectedBit}`
      : failedCount
        ? `0 clips passed the retention bar${rejectedBit}`
        : rejected.length
          ? `0 clips cut${rejectedBit}`
          : outcome === "strict_no_chat"
            ? "0 clips \u00b7 strict mode: volume must match chat"
            : unverified && outcome !== "no_candidates"
              ? "0 clips \u00b7 retention unverified"
              : "";
  }

  const banner = sourceBannerText(job);
  els.sourceBanner.dataset.source = job.source || "";
  els.sourceBanner.replaceChildren(
    el("strong", null, banner.strong),
    document.createTextNode(banner.rest));

  /* One banner for the unverified explanation and/or the quality note.
     Per-clip copies are filtered out in renderRetention/renderRejected,
     and the empty state summarises instead of repeating this text. */
  if (els.qualityNote) {
    const parts = [];
    /* With no clips, the empty state carries the explanation; repeating
       it in a banner above would be the duplication this replaces. */
    if (unverified && clips.length) {
      let note = isUnverifiedNote(qualityNote) ? qualityNote : UNVERIFIED_NOTE;
      if (clips.length && unverifiedClips > 0 && unverifiedClips < clips.length) {
        note = `Some clips are retention-unverified. ${note}`;
      }
      parts.push(note);
    }
    if (clips.length && qualityNote && !isUnverifiedNote(qualityNote) &&
        !parts.some((part) => part.includes(qualityNote))) {
      parts.push(qualityNote);
    }
    els.qualityNote.hidden = !parts.length;
    els.qualityNote.textContent = parts.join(" ");
    els.qualityNote.dataset.unverified = unverified ? "true" : "false";
  }

  els.emptyState.hidden = clips.length > 0;
  if (!clips.length) {
    renderEmptyState({
      qualityNote, rejected, spikeCount: spikes.length, unverified, outcome,
    });
  }

  renderRejected(rejected);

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

/* Muted dual-series chart, hand-built SVG (EvilCharts technique, restrained). */
function smoothPath(pts) {
  if (pts.length < 3) {
    return pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  }
  let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i += 1) {
    const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    const c1x = p1[0] + (p2[0] - p0[0]) / 6, c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6, c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${c1x.toFixed(1)},${c1y.toFixed(1)} ${c2x.toFixed(1)},${c2y.toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
  }
  return d;
}

function renderChart(timeline, spikes, source, audioTimeline) {
  const NS = "http://www.w3.org/2000/svg";
  const width = 960, height = 270;
  const pad = { top: 30, right: 16, bottom: 34, left: 44 };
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
  const makeGradient = (id, stops) => {
    const grad = document.createElementNS(NS, "linearGradient");
    grad.setAttribute("id", id);
    grad.setAttribute("x1", "0"); grad.setAttribute("y1", "0");
    grad.setAttribute("x2", "0"); grad.setAttribute("y2", "1");
    stops.forEach(([off, col]) => {
      const stop = document.createElementNS(NS, "stop");
      stop.setAttribute("offset", off);
      stop.setAttribute("stop-color", col);
      grad.appendChild(stop);
    });
    defs.appendChild(grad);
  };
  makeGradient("spike-gradient", [["0%", "rgba(139,124,246,0.28)"], ["100%", "rgba(139,124,246,0.01)"]]);
  makeGradient("volume-gradient", [["0%", "rgba(201,154,74,0.18)"], ["100%", "rgba(201,154,74,0.01)"]]);
  svg.appendChild(defs);

  const svgEl = (tag, attrs, text) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    if (text != null) node.textContent = text;
    svg.appendChild(node);
    return node;
  };

  [0, 0.5, 1].forEach((frac) => {
    const value = cMax * frac;
    svgEl("line", { x1: pad.left, x2: width - pad.right, y1: y(value), y2: y(value),
                    class: "chart-grid-line" });
    svgEl("text", { x: pad.left - 8, y: y(value) + 4, "text-anchor": "end",
                    class: "chart-axis-label" }, String(Math.round(value)));
  });

  const chatPts = points.map((p) => [x(p.t), y(p.count)]);
  const chatPath = smoothPath(chatPts);
  svgEl("path", { d: `${chatPath} L${x(tMax).toFixed(1)},${y(0)} L${x(tMin).toFixed(1)},${y(0)} Z`,
                  class: "chart-area" });
  svgEl("path", { d: chatPath, class: "chart-line" });

  const audioPoints = (audioTimeline || [])
    .map((p) => ({ t: Number(p.t) || 0, db: Number(p.db) }))
    .filter((p) => Number.isFinite(p.db) && p.t >= tMin && p.t <= tMax)
    .sort((a, b) => a.t - b.t);
  const hasAudio = audioPoints.length > 1 && source !== "audio";
  if (hasAudio) {
    const dbMin = Math.min(...audioPoints.map((p) => p.db));
    const dbMax = Math.max(...audioPoints.map((p) => p.db), dbMin + 1);
    const yDb = (db) => pad.top + innerH - ((db - dbMin) / (dbMax - dbMin)) * innerH;
    const audioPath = smoothPath(audioPoints.map((p) => [x(p.t), yDb(p.db)]));
    svgEl("path", { d: `${audioPath} L${x(audioPoints[audioPoints.length - 1].t).toFixed(1)},${y(0)} L${x(audioPoints[0].t).toFixed(1)},${y(0)} Z`,
                    class: "chart-area-audio" });
    svgEl("path", { d: audioPath, class: "chart-line-audio", fill: "none" });
  }

  const peakTimes = [];
  spikes.forEach((spike) => {
    const t = Number(spike.peak_time);
    if (!Number.isFinite(t) || t < tMin || t > tMax) return;
    peakTimes.push(t);
    let nearest = points[0];
    points.forEach((p) => {
      if (Math.abs(p.t - t) < Math.abs(nearest.t - t)) nearest = p;
    });
    svgEl("line", { x1: x(t), x2: x(t), y1: pad.top - 6, y2: y(0), class: "chart-peak-line" });
    const dot = svgEl("circle", { cx: x(t), cy: y(nearest.count), r: 5, class: "chart-peak-dot" });
    if (spike.tier) dot.dataset.tier = String(spike.tier);
    svgEl("text", { x: x(t), y: pad.top - 13, "text-anchor": "middle",
                    class: "chart-peak-label" }, fmtTime(t));
  });

  for (let i = 0; i <= 4; i += 1) {
    const t = tMin + ((tMax - tMin) * i) / 4;
    svgEl("text", { x: x(t), y: height - 10,
                    "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle",
                    class: "chart-axis-label" }, fmtTime(t));
  }

  els.chart.replaceChildren(svg);

  const unit = source === "audio" ? "audio level" : "messages";
  const peakText = `${spikes.length} peak${spikes.length === 1 ? "" : "s"} marked`;
  const legendItem = (swatchClass, label) => {
    const item = el("span", "legend-item");
    item.append(el("span", `legend-swatch ${swatchClass}`), document.createTextNode(label));
    return item;
  };
  if (source === "audio") {
    els.chartLegend.replaceChildren(
      legendItem("legend-volume", "Audio level"), el("span", null, peakText));
  } else {
    const items = [legendItem("legend-chat", "Chat messages")];
    if (hasAudio) items.push(legendItem("legend-volume", "Volume"));
    items.push(legendItem("legend-peak", peakText));
    els.chartLegend.replaceChildren(...items);
  }
  els.chart.setAttribute("aria-label",
    `Timeline of ${unit} from ${fmtTime(tMin)} to ${fmtTime(tMax)}, ` +
    `peaking at ${Math.round(cMax)}. ` +
    (peakTimes.length
      ? `Detected peaks at ${peakTimes.map(fmtTime).join(", ")}.`
      : "No peaks detected.") +
    " Full data is in the table below the chart.");
  els.chartTableCountHead.textContent = source === "audio" ? "Audio level" : "Messages";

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

function captionsLabel(clip) {
  const base = clip.captions_status === "platform" ? "Platform captions burned in"
    : clip.captions_status === "whisper" ? "Whisper transcription burned in"
    : "No captions available";
  // Estimated karaoke timings drift out of sync: never hide that.
  return clip.caption_timing_warning
    ? `${base} — WARNING: word timings estimated, highlight may be out of sync`
    : base;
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

const TIER_DEFAULTS = { 1: "Chat + volume", 2: "Chat only", 3: "Volume only" };

function svgIcon(paths, size) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size || 20));
  svg.setAttribute("height", String(size || 20));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  paths.forEach((d) => {
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", d);
    svg.appendChild(path);
  });
  return svg;
}

function renderClipCard(clip, index, job, spikes) {
  const isAudio = (clip.source || job.source) === "audio";
  const card = el("article", "clip-card");
  card.style.setProperty("--i", String(index));

  /* Phone-frame media */
  const media = el("div", "clip-media");
  const badges = el("div", "clip-badges");
  const tier = Number(clip.tier) || null;
  const tierBadge = tier
    ? el("span", `tier-chip tier-${tier}`,
        `Tier ${tier} · ${clip.priority_label || TIER_DEFAULTS[tier] || ""}`.trim())
    : el("span", `tier-chip ${isAudio ? "tier-audio" : "tier-2"}`,
        isAudio ? "Audio peak" : "Chat spike");
  badges.appendChild(tierBadge);
  const scoreText = clip.combined_score != null
    ? `Score ${Number(clip.combined_score).toFixed(2)}`
    : `${fmtMultiplier(clip.multiplier)} spike`;
  badges.appendChild(el("span", "score-chip", scoreText));

  if (clip.video_url) {
    const video = document.createElement("video");
    video.preload = "metadata";
    video.playsInline = true;
    video.muted = true;
    video.src = clip.video_url;
    video.setAttribute("aria-label",
      `Clip ${index + 1} preview, peak at ${fmtTime(clip.peak_time)}`);
    media.appendChild(video);
    media.append(el("span", "clip-shade-top"), el("span", "clip-shade"), badges);

    const overlay = el("div", "clip-overlay-meta");
    overlay.append(
      el("span", "ov-title", `Clip ${index + 1}`),
      el("span", "ov-sub",
        `Peak ${fmtTime(clip.peak_time)} · ${fmtTime(clip.clip_start)}–${fmtTime(clip.clip_end)}`));
    media.appendChild(overlay);

    const playBtn = el("button", "play-btn");
    playBtn.type = "button";
    playBtn.setAttribute("aria-label", `Play clip ${index + 1}`);
    const playIcon = svgIcon(["M7 4.5v15l13-7.5z"], 22);
    playIcon.setAttribute("fill", "currentColor");
    playIcon.setAttribute("stroke", "none");
    playBtn.appendChild(playIcon);
    media.appendChild(playBtn);

    const muteBtn = el("button", "mute-btn");
    muteBtn.type = "button";
    muteBtn.setAttribute("aria-label", `Unmute clip ${index + 1}`);
    muteBtn.setAttribute("aria-pressed", "true");
    const mutedIcon = svgIcon(
      ["M11 5 6 9H3v6h3l5 4z", "m16 9 5 6", "m21 9-5 6"], 17);
    const soundIcon = svgIcon(
      ["M11 5 6 9H3v6h3l5 4z", "M15.5 8.5a5 5 0 0 1 0 7", "M18.5 5.5a9.4 9.4 0 0 1 0 13"], 17);
    muteBtn.appendChild(mutedIcon);
    media.appendChild(muteBtn);

    const seek = el("input", "clip-seek");
    seek.type = "range";
    seek.min = "0"; seek.max = "1000"; seek.value = "0"; seek.step = "1";
    seek.setAttribute("aria-label", `Seek clip ${index + 1}`);
    media.appendChild(seek);

    let userMuted = true;
    let hoverPlaying = false;

    const syncMute = () => {
      muteBtn.replaceChildren(video.muted ? mutedIcon : soundIcon);
      muteBtn.setAttribute("aria-label",
        `${video.muted ? "Unmute" : "Mute"} clip ${index + 1}`);
      muteBtn.setAttribute("aria-pressed", String(video.muted));
    };
    const pauseOthers = () => {
      document.querySelectorAll(".clip-media video").forEach((other) => {
        if (other !== video && !other.paused) other.pause();
      });
    };
    const play = () => {
      pauseOthers();
      const promise = video.play();
      if (promise) promise.catch(() => { /* autoplay refusal: stay paused */ });
    };

    playBtn.addEventListener("click", () => {
      if (video.paused) {
        video.muted = userMuted;
        syncMute();
        play();
      } else {
        video.pause();
      }
    });
    video.addEventListener("click", () => {
      if (video.paused) { video.muted = userMuted; syncMute(); play(); }
      else video.pause();
    });
    muteBtn.addEventListener("click", () => {
      userMuted = !video.muted;
      video.muted = userMuted;
      syncMute();
    });
    video.addEventListener("play", () => {
      media.classList.add("is-playing");
      playBtn.setAttribute("aria-label", `Pause clip ${index + 1}`);
    });
    const onPause = () => {
      media.classList.remove("is-playing");
      playBtn.setAttribute("aria-label", `Play clip ${index + 1}`);
    };
    video.addEventListener("pause", onPause);
    video.addEventListener("ended", onPause);
    video.addEventListener("timeupdate", () => {
      if (video.duration > 0 && document.activeElement !== seek) {
        seek.value = String(Math.round((video.currentTime / video.duration) * 1000));
      }
    });
    seek.addEventListener("input", () => {
      if (video.duration > 0) {
        video.currentTime = (Number(seek.value) / 1000) * video.duration;
      }
    });

    /* Hover preview: muted, desktop pointer only, never fights a manual play */
    media.addEventListener("mouseenter", () => {
      if (!finePointer.matches || reducedMotion.matches || !video.paused) return;
      hoverPlaying = true;
      video.muted = true;
      syncMute();
      play();
    });
    media.addEventListener("mouseleave", () => {
      if (!hoverPlaying) return;
      hoverPlaying = false;
      video.pause();
      video.muted = userMuted;
      syncMute();
    });
    playBtn.addEventListener("click", () => { hoverPlaying = false; });
  } else {
    media.appendChild(el("div", "clip-media-empty", "No video file for this clip yet."));
    media.appendChild(badges);
  }
  card.appendChild(media);

  /* Body: clean metadata */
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
  const addMeta = (term, value, className) => {
    const wrap = el("div", className || null);
    wrap.append(el("dt", null, term), el("dd", null, value));
    meta.appendChild(wrap);
  };
  addMeta("Window", `${fmtTime(clip.clip_start)} – ${fmtTime(clip.clip_end)}`);
  if (clip.tier) addMeta("Priority", `Tier ${clip.tier} · ${clip.priority_label || TIER_DEFAULTS[tier] || ""}`.trim());
  if (Array.isArray(clip.signals) && clip.signals.length) addMeta("Signals", clip.signals.join(" + "));
  if (clip.combined_score != null) addMeta("Score", Number(clip.combined_score).toFixed(2));
  addMeta("Spike", fmtMultiplier(clip.multiplier));
  addMeta("Subtitles", captionsLabel(clip));
  if (isAudio) {
    addMeta("Source", "Audio peak");
  } else {
    addMeta("Messages", clip.message_count != null ? String(clip.message_count) : "—");
  }
  if (clip.filename) addMeta("File", clip.filename, "meta-file");
  body.appendChild(meta);

  const retention = renderRetention(clip);
  if (retention) body.appendChild(retention);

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

  /* Instagram post caption: ranked hooks + editable ready-to-post text.
     Generated locally by the backend; copy is the only action here —
     nothing is posted from the UI (publish stays dry-run). */
  if (clip.caption) {
    const post = el("div", "post-caption");
    const head = el("div", "post-caption-head");
    head.appendChild(el("h4", null, "Instagram caption"));
    const copyBtn = el("button", "btn btn-ghost btn-small copy-caption", "Copy");
    copyBtn.type = "button";
    head.appendChild(copyBtn);
    post.appendChild(head);

    const area = document.createElement("textarea");
    area.className = "caption-text";
    area.value = clip.caption;
    area.rows = 5;
    area.setAttribute("aria-label", `Instagram caption for clip ${index + 1}, editable`);
    post.appendChild(area);

    const hooks = Array.isArray(clip.hooks) ? clip.hooks : [];
    if (hooks.length > 1) {
      const hookBox = el("div", "hook-options");
      hookBox.appendChild(el("span", "hook-label", "Other hooks — tap to use"));
      hooks.slice(1).forEach((hook) => {
        if (!hook || !hook.text) return;
        const chip = el("button", "hook-chip",
          hook.score != null ? `${hook.text} · ${hook.score}` : hook.text);
        chip.type = "button";
        chip.title = hook.formula ? `Hook style: ${hook.formula}` : "Use this hook";
        chip.addEventListener("click", () => {
          const lines = area.value.split("\n");
          lines[0] = hook.text;
          area.value = lines.join("\n");
          area.focus();
        });
        hookBox.appendChild(chip);
      });
      post.appendChild(hookBox);
    }

    const copyState = el("span", "copy-state");
    copyState.setAttribute("aria-live", "polite");
    post.appendChild(copyState);
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(area.value);
        copyState.textContent = "Copied — paste it into Instagram.";
      } catch (err) {
        area.select();
        copyState.textContent = "Select the text and copy it manually.";
      }
    });
    body.appendChild(post);
  }

  const actions = el("div", "clip-actions");
  const dryRunBtn = el("button", "btn btn-dry btn-small", "Publish dry-run");
  dryRunBtn.type = "button";
  actions.appendChild(dryRunBtn);

  if (clip.video_url) {
    const download = el("a", "btn btn-ghost btn-small", "Download");
    download.href = clip.video_url;
    if (clip.filename) download.setAttribute("download", clip.filename);
    else download.setAttribute("download", "");
    actions.appendChild(download);
  }
  [["srt_url", "Subtitles .srt"], ["vtt_url", "Subtitles .vtt"]].forEach(([key, label]) => {
    if (clip[key]) {
      const a = el("a", "btn btn-ghost btn-small", label);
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

  /* Atropos-style pointer tilt: max 4deg, fine pointer only,
     disabled while the clip is playing so it never fights the controls. */
  card.addEventListener("pointermove", (event) => {
    if (!finePointer.matches || reducedMotion.matches) return;
    if (media.classList.contains("is-playing")) return;
    const rect = card.getBoundingClientRect();
    const px = (event.clientX - rect.left) / rect.width - 0.5;
    const py = (event.clientY - rect.top) / rect.height - 0.5;
    card.style.transform =
      `perspective(900px) rotateX(${(-py * 4).toFixed(2)}deg) rotateY(${(px * 4).toFixed(2)}deg)`;
  });
  card.addEventListener("pointerleave", () => { card.style.transform = ""; });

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
  els.settingsPanel.scrollIntoView({ behavior: scrollBehavior(), block: "center" });
  const target = $(els.emptySettingsBtn.dataset.focusTarget || "set-multiplier");
  if (target) target.focus({ preventScroll: true });
});

document.querySelectorAll(".colour-swatch").forEach((swatch) => {
  swatch.addEventListener("click", () => {
    $("set-caption-highlight-colour").value =
      normalizeColour(swatch.dataset.colour).toLowerCase();
    syncHighlightColour();
    updateSettingsSummary();
  });
});

["set-before", "set-after", "set-multiplier", "set-min-msgs", "set-top", "set-max-height",
 "set-captions", "set-caption-style", "set-caption-highlight",
 "set-caption-highlight-colour", "set-motion", "set-volume-sensitivity",
 "set-require-both", "set-retention-threshold"]
  .forEach((id) => {
    $(id).addEventListener("input", () => {
      syncHighlightColour();
      updateSettingsSummary();
    });
    $(id).addEventListener("change", () => {
      syncHighlightColour();
      updateSettingsSummary();
    });
  });
document.querySelectorAll('input[name="mode"]')
  .forEach((input) => input.addEventListener("change", updateSettingsSummary));

syncHighlightColour();
updateSettingsSummary();
loadHealth();
