"use strict";
// Studio control panel. All text from the studio (which includes model output)
// is inserted with textContent via el(), never as HTML.

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const api = {
  async get(path) {
    const response = await fetch(path, { cache: "no-store" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    return data;
  },
  async post(path, body = {}) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Studio-UI": "1" },
      body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    return data;
  },
};

function banner(message, isError = false) {
  const box = $("banner");
  if (!message) { box.classList.add("hidden"); return; }
  box.textContent = message;
  box.classList.toggle("error", isError);
  box.classList.remove("hidden");
  clearTimeout(banner.timer);
  banner.timer = setTimeout(() => box.classList.add("hidden"), 8000);
}

async function guarded(fn) {
  try { await fn(); } catch (error) { banner(error.message, true); }
}

const statusClass = (status) =>
  ({ ok: "ok", published: "ok", done: "ok", error: "bad", discarded: "bad",
     pending: "warn", skipped: "warn", dry_run: "info", draft: "info", running: "info" }[status] || "");

const pill = (text, cls = statusClass(text)) => el("span", { class: `pill ${cls}`, text });

function when(ts) {
  if (!ts) return "";
  const date = new Date(ts);
  return isNaN(date) ? ts : date.toLocaleString();
}

function pre(value) {
  return el("pre", { text: typeof value === "string" ? value : JSON.stringify(value, null, 2) });
}

function showImage(url) {
  const box = $("lightbox");
  box.querySelector("img").src = url;
  box.classList.remove("hidden");
}
$("lightbox").addEventListener("click", () => $("lightbox").classList.add("hidden"));

// ---------- state ----------
let status = null;
let lastFinishedJobId = null;
let activeTab = "studio";
const busy = () => Boolean(status && (status.job || status.loop.running));

// ---------- tabs ----------
const loaders = {
  studio: loadActions,
  artworks: loadArtworks,
  progress: loadProgress,
  activity: loadEvents,
  diary: loadDiary,
  memory: async () => {},
  sources: loadSources,
  requests: loadRequests,
  health: loadDoctor,
};

function showTab(name) {
  if (!(name in loaders)) name = "studio";
  activeTab = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  guarded(loaders[name]);
}

$("tabs").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-tab]");
  if (button) showTab(button.dataset.tab);
});

// ---------- status polling ----------
async function poll() {
  try {
    status = await api.get("/api/status");
    renderTopStatus();
    renderState();
    renderLoop();
    const jobs = await api.get("/api/job");
    renderJob(jobs);
    const newest = jobs.history[0];
    if (newest && newest.id !== lastFinishedJobId) {
      const firstLoad = lastFinishedJobId === null;
      lastFinishedJobId = newest.id;
      if (!firstLoad) guarded(loaders[activeTab]);
      if (!firstLoad && activeTab !== "studio") loadActions().catch(() => {});
    }
    setActionButtonsEnabled(!busy());
  } catch (error) {
    $("topStatus").replaceChildren(pill("panel can't reach the studio — is `python -m studio ui` still running?", "bad"));
  }
}

function renderTopStatus() {
  const b = status.backends;
  const items = [
    pill(`LLM: ${b.llm}`), pill(`vision: ${b.vision}`), pill(`drawing: ${b.image}`),
  ];
  if (status.loop.running) items.push(pill("loop running", "ok"));
  if (status.job) items.push(pill("working…", "info"));
  if (status.stop_file) items.push(pill("STOP file present", "bad"));
  $("topStatus").replaceChildren(...items);
}

function boredomPills(boredom) {
  if (!boredom.enabled) return "off";
  const entries = Object.entries(boredom.levels).filter(([name]) => name !== "rest");
  if (!entries.length) return "none: everything feels fresh";
  return entries.map(([name, level]) =>
    pill(`${name} ${Math.round(level * 100)}%`,
      level >= boredom.limit ? "bad" : level >= boredom.limit * 0.6 ? "warn" : ""));
}

function renderState() {
  const s = status;
  $("requestCount").textContent = String(s.open_requests);
  $("requestCount").classList.toggle("hidden", !s.open_requests);
  const low = s.energy < s.low_energy_threshold;
  const counts = Object.entries(s.artwork_counts);
  $("stateBox").replaceChildren(
    el("dl", { class: "kv" },
      el("dt", { text: "Energy" }),
      el("dd", {},
        `${s.energy.toFixed(0)} / 100${low ? " — too tired for heavy work" : ""}`,
        el("div", { class: `meter ${low ? "low" : ""}` }, el("span", { style: `width:${s.energy}%` }))),
      el("dt", { text: "Mood" }), el("dd", { text: s.mood }),
      el("dt", { text: "Boredom" }),
      el("dd", {}, boredomPills(s.boredom)),
      el("dt", { text: "Curious about" }),
      el("dd", { text: s.research_queue.length ? s.research_queue.join(" · ") : "nothing queued" }),
      el("dt", { text: "Series" }),
      el("dd", {
        text: s.series.length
          ? s.series.map((x) => `${x.theme} (${x.works_made}/${x.planned}${x.complete ? ", complete, ready to end" : ""})`).join(" · ")
          : s.last_series
            ? `none open. Last: ${s.last_series.theme} (${s.last_series.status})`
            : "none yet",
        title: s.series.length ? s.series.map((x) => `${x.theme}: ${x.goal}`).join("\n") : s.last_series ? s.last_series.reflection : "",
      }),
      el("dt", { text: "Reading" }),
      el("dd", {
        text: s.reading
          ? `${s.reading.title} by ${s.reading.author || "unknown"} (${s.reading.kind === "inspiration" ? "for inspiration, " : ""}part ${s.reading.next_section} of ${s.reading.sections})`
          : "no unread book (python -m studio library add-recommended)",
      }),
      el("dt", { text: "Queued next" }),
      el("dd", { text: s.queued_action ? `${s.queued_action.action} ${JSON.stringify(s.queued_action.params)}` : "nothing" }),
      el("dt", { text: "Artworks" }),
      el("dd", {}, counts.length ? counts.map(([k, v]) => pill(`${v} ${k}`)) : "none yet"),
      el("dt", { text: "Used today" }),
      el("dd", { class: "caps" }, s.caps.map((c) =>
        pill(`${c.name} ${c.used}/${c.limit}`, c.used >= c.limit ? "bad" : ""))),
      el("dt", { text: "Approval" }),
      el("dd", { text: s.require_human_approval ? "you approve works before they're published" : "works publish automatically" }),
    ),
  );
}

function renderLoop() {
  const loop = status.loop;
  $("loopState").replaceChildren();
  $("loopState").textContent = loop.running ? "running" : "stopped";
  $("loopState").className = `pill ${loop.running ? "ok" : ""}`;
  if (!$("loopMin").value) {
    $("loopMin").value = status.tick_interval_minutes[0];
    $("loopMax").value = status.tick_interval_minutes[1];
  }
  $("loopStart").disabled = loop.running || Boolean(status.job);
  $("loopStop").disabled = !loop.running;
  const parts = [];
  if (loop.running) {
    parts.push(`${loop.ticks_run} tick(s) so far.`);
    if (status.job) parts.push("Working on a tick now; Stop takes effect after it finishes.");
    else if (loop.next_tick_at) {
      const seconds = Math.max(0, Math.round(loop.next_tick_at - Date.now() / 1000));
      parts.push(`Next tick in ${seconds >= 120 ? Math.round(seconds / 60) + " min" : seconds + " s"}.`);
    }
  } else if (loop.stopped_reason) {
    parts.push(`Stopped: ${loop.stopped_reason}.`);
  }
  if (loop.last_error) parts.push(`Last error: ${loop.last_error}`);
  $("loopInfo").textContent = parts.join(" ");
}

function renderEventDetail(event) {
  return el("div", { class: "detail" },
    event.reasoning && el("div", {}, el("div", { class: "label", text: "Why the artist chose this" }), el("div", { text: event.reasoning })),
    Object.keys(event.params || {}).length > 0 && el("div", {}, el("div", { class: "label", text: "Params" }), pre(event.params)),
    event.params_error && el("div", {}, el("div", { class: "label", text: "Params the model sent were unusable; defaults used" }), pre(event.params_error)),
    event.decision_error && el("div", {}, el("div", { class: "label", text: "Invalid decision (fell back to rest)" }), pre(event.decision_error)),
    Object.keys(event.data || {}).length > 0 && el("details", {}, el("summary", { text: "Result data" }), pre(event.data)),
    event.retrieved_memories && event.retrieved_memories.length > 0 && el("details", {},
      el("summary", { text: `Memories it recalled (${event.retrieved_memories.length})` }),
      el("ul", {}, event.retrieved_memories.map((m) => el("li", { text: m.text })))),
    event.error && el("div", {}, el("div", { class: "label", text: "Error" }), pre(event.error)),
  );
}

function renderJob(jobs) {
  const box = $("jobBox");
  const current = jobs.current;
  if (current) {
    box.replaceChildren(
      el("div", { class: "summary" }, el("span", { class: "spinner" }), current.label),
      el("div", { class: "muted", text: `${current.seconds}s so far. Real models take 15 s – 2 min per action.` }),
    );
    return;
  }
  const last = jobs.history[0];
  if (!last) {
    box.replaceChildren(el("p", { class: "muted", text: "Idle. Run an action below, or start the loop." }));
    return;
  }
  const children = [
    el("div", { class: "row" }, pill(last.state), el("strong", { text: last.label }), el("span", { class: "muted", text: `${last.seconds}s · ${when(last.ended_at)}` })),
  ];
  if (last.error) children.push(pre(last.traceback || last.error));
  const result = last.result || {};
  if (result.summary) children.push(el("p", { class: "summary", text: result.summary }));
  for (const event of result.events || []) {
    children.push(el("div", { class: "row" }, pill(event.status), el("strong", { text: event.action })));
    children.push(el("p", { class: "summary", text: event.summary }));
    children.push(renderEventDetail(event));
  }
  box.replaceChildren(...children);
}

// ---------- actions ----------
function paramInput(action, name, description) {
  const id = `p-${action}-${name}`;
  let input;
  if (name === "provider") {
    input = el("select", { id }, ["", "met", "cma", "local", "artic"].map((v) => el("option", { value: v, text: v || "(default)" })));
  } else if (name.endsWith("_id") || name === "count") {
    input = el("input", { id, type: "number", min: 1, placeholder: "default" });
  } else {
    input = el("input", { id, type: "text", placeholder: "optional" });
  }
  input.dataset.param = name;
  return el("label", { for: id }, `${name} — ${description}`, input);
}

function collectParams(card) {
  const params = {};
  card.querySelectorAll("[data-param]").forEach((input) => {
    const value = input.value.trim();
    if (!value) return;
    params[input.dataset.param] = input.type === "number" ? Number(value) : value;
  });
  return params;
}

async function runAction(action, params, dryRun) {
  await api.post("/api/tick", { action, params, dry_run: dryRun });
  banner(`${dryRun ? "Dry run" : "Running"}: ${action || "artist chooses"}. Watch "What's happening".`);
  if (activeTab !== "studio") showTab("studio");
  poll();
}

async function loadActions() {
  const actions = await api.get("/api/actions");
  $("actionsGrid").replaceChildren(...actions.map((action) => {
    const card = el("div", { class: `action ${action.allowed ? "" : "blocked"}` },
      el("div", { class: "row-between" }, el("span", { class: "name", text: action.name }),
        !action.allowed ? pill("blocked", "")
          : action.nudge ? pill("artist avoids", "warn") : pill("available", "ok")),
      el("div", { class: "muted", text: action.description }),
      !action.allowed && el("div", { class: "why muted", text: `Why not: ${action.reason}` }),
      action.allowed && action.nudge && el("div", { class: "why muted",
        text: `The artist won't pick this right now: ${action.nudge}. You can still run it.` }),
      Object.entries(action.params).map(([name, description]) => paramInput(action.name, name, description)),
    );
    const run = el("button", { class: "primary", "data-run": "1", disabled: !action.allowed,
      onclick: () => guarded(() => runAction(action.name, collectParams(card), false)) }, "Run");
    const dry = el("button", { "data-run": "1", disabled: !action.allowed,
      title: "Record that it was chosen, but don't do it",
      onclick: () => guarded(() => runAction(action.name, collectParams(card), true)) }, "Dry run");
    run.dataset.allowed = dry.dataset.allowed = action.allowed ? "1" : "0";
    card.append(el("div", { class: "buttons" }, run, dry));
    return card;
  }));
  setActionButtonsEnabled(!busy());
}

function setActionButtonsEnabled(enabled) {
  document.querySelectorAll("[data-run]").forEach((b) => { b.disabled = !enabled || b.dataset.allowed === "0"; });
  $("chooseBtn").disabled = !enabled;
  $("chooseDryBtn").disabled = !enabled;
  $("consolidateBtn").disabled = !enabled;
}

$("chooseBtn").addEventListener("click", () => guarded(() => runAction(null, {}, false)));
$("chooseDryBtn").addEventListener("click", () => guarded(() => runAction(null, {}, true)));
$("loopStart").addEventListener("click", () => guarded(async () => {
  await api.post("/api/loop/start", { min_minutes: Number($("loopMin").value), max_minutes: Number($("loopMax").value) });
  banner("Loop started. The artist now acts on its own.");
  poll();
}));
$("loopStop").addEventListener("click", () => guarded(async () => {
  await api.post("/api/loop/stop");
  banner("Stopping. If a tick is in progress it finishes first.");
  poll();
}));

// ---------- artworks ----------
function scoreRows(critique) {
  if (!critique || !critique.scores) return null;
  const rows = Object.entries(critique.scores).flatMap(([k, v]) =>
    [el("span", { text: k.replace("_", " ") }), el("span", { text: `${v}/10` })]);
  rows.push(el("strong", { text: "overall" }), el("strong", { text: `${critique.overall}` }));
  if (critique.novelty !== undefined) rows.push(el("span", { text: "novelty" }), el("span", { text: Number(critique.novelty).toFixed(2) }));
  return el("div", { class: "scores" }, rows);
}

function artCard(art) {
  const card = el("div", { class: "art", id: `art-${art.id}` },
    art.image_url && el("img", { class: "main", src: art.image_url, alt: art.title, loading: "lazy", onclick: () => showImage(art.image_url) }),
  );
  const body = el("div", { class: "body" },
    el("div", { class: "title", text: art.title }),
    el("div", { class: "row" }, el("span", { class: "muted", text: `#${art.id}` }), pill(art.stage, ""), pill(art.status)),
    art.artist_note && el("div", { class: "muted small", text: art.artist_note }),
    art.sketch_url && el("div", { class: "lineage" }, "Artist's sketch:",
      el("img", { src: art.sketch_url, title: "The artist's own sketch, before painting", alt: "sketch", onclick: () => showImage(art.sketch_url) })),
    scoreRows(art.critique),
    art.critique && art.critique.summary && el("div", { class: "small", text: art.critique.summary }),
    art.decision && el("div", { class: "small" }, el("strong", { text: `Decided: ${art.decision.choice}. ` }), art.decision.reasoning),
    art.lineage.length > 0 && el("div", { class: "lineage" }, "From:",
      art.lineage.map((p) => el("img", { src: p.image_url, title: `#${p.id} ${p.stage}`, alt: `#${p.id}`, onclick: () => showImage(p.image_url) }))),
    (art.prompt || art.composition) && el("details", {}, el("summary", { text: "Prompt and plan" }),
      art.prompt && el("div", { class: "small", text: `Prompt: ${art.prompt}` }),
      art.composition && el("div", { class: "small", text: `Composition: ${art.composition}` })),
  );
  body.append(el("div", { class: "row" },
    el("button", { onclick: () => guarded(() => showProcess(art.id)) }, "How it was made")));
  body.append(ratingRow(art));
  if (art.status === "pending") {
    body.append(el("div", { class: "row" },
      el("button", { class: "primary", onclick: () => guarded(async () => {
        const r = await api.post(`/api/artworks/${art.id}/approve`); banner(r.summary); loadArtworks(); poll();
      }) }, "Approve & publish"),
      el("button", { onclick: () => guarded(async () => {
        const r = await api.post(`/api/artworks/${art.id}/reject`); banner(r.summary); loadArtworks(); poll();
      }) }, "Reject"),
    ));
  }
  card.append(body);
  return card;
}

function ratingRow(art) {
  const comment = el("input", { type: "text", placeholder: "Why? (optional, the artist reads this)", maxlength: "500" });
  comment.value = art.caretaker_comment || "";
  const send = (rating) => guarded(async () => {
    await api.post(`/api/artworks/${art.id}/rate`, { rating, comment: comment.value });
    banner(rating === "clear" ? "Rating cleared." : "Thanks - the artist will see your opinion.");
    loadArtworks();
  });
  const mine = art.caretaker_rating === 1 ? "You liked this." : art.caretaker_rating === -1 ? "You didn't like this." : "";
  return el("div", { class: "rating" },
    el("div", { class: "row" },
      el("button", { class: art.caretaker_rating === 1 ? "primary" : "", title: "I like this", onclick: () => send("up") }, "\u{1F44D}"),
      el("button", { class: art.caretaker_rating === -1 ? "primary" : "", title: "I don't like this", onclick: () => send("down") }, "\u{1F44E}"),
      art.caretaker_rating != null && el("button", { onclick: () => send("clear") }, "Clear"),
      mine && el("span", { class: "muted small", text: mine })),
    comment);
}

async function loadArtworks() {
  const filter = $("artFilter").value;
  const items = await api.get(`/api/artworks?limit=300${filter ? `&status=${filter}` : ""}`);
  $("artCount").textContent = `${items.length} work(s)`;
  $("artGrid").replaceChildren(...(items.length ? items.map(artCard) : [el("p", { class: "muted", text: "No artworks here yet. Run Experiment on the Studio tab." })]));
}
$("artFilter").addEventListener("change", () => guarded(loadArtworks));
$("buildGallery").addEventListener("click", () => guarded(async () => {
  const r = await api.post("/api/gallery/build"); banner("Gallery rebuilt."); window.open(r.url, "_blank", "noopener");
}));

// ---------- activity ----------
async function loadEvents() {
  const events = await api.get("/api/events?limit=200");
  $("eventsList").replaceChildren(...(events.length ? events.map((event) =>
    el("details", { class: "event" },
      el("summary", {},
        el("span", { class: "muted", text: `tick ${event.tick_id}` }),
        el("strong", { text: event.action }),
        pill(event.status),
        el("span", { text: event.summary })),
      renderEventDetail(event),
      el("div", { class: "detail muted small", text: when(event.ts) }),
    )) : [el("p", { class: "muted", text: "Nothing has happened yet." })]));
}

// ---------- diary ----------
async function loadDiary() {
  const data = await api.get("/api/diary?limit=200");
  $("statement").textContent = data.statement || "No artistic statement yet — it appears after the artist reflects.";
  $("diaryList").replaceChildren(...(data.entries.length ? data.entries.map((entry) =>
    el("div", { class: "entry" },
      el("div", { class: "row" }, pill(entry.kind, ""), el("span", { class: "muted small", text: when(entry.ts) })),
      el("div", { class: "text", text: entry.text }))) : [el("p", { class: "muted", text: "The diary is empty." })]));
}

// ---------- requests ----------
const REQUEST_STATUS_CLASS = { open: "warn", approved: "ok", declined: "bad", done: "info" };

function requestCard(request) {
  const reply = el("textarea", { rows: "2", class: "grow", placeholder: "Reply to the artist (optional)" });
  reply.value = request.reply || "";
  const answer = (status) => guarded(async () => {
    await api.post(`/api/requests/${request.id}`, { status, reply: reply.value });
    banner(`Request ${request.id} marked ${status}.`);
    await loadRequests();
  });
  const opinion = request.kind === "opinion";
  // A system request comes from the watchdog (Claude Code), not the artist,
  // and the artist never sees it: it is a fix only you can make.
  const system = request.kind === "system";
  reply.placeholder = system ? "Note for the watchdog (optional)"
    : opinion ? "Your answer to the artist" : "Reply to the artist (optional)";
  const choices = opinion
    ? [["done", "Send answer"], ["declined", "Dismiss"], ["open", "Reopen"]]
    : system
      ? [["done", "Fixed"], ["declined", "Won't fix"], ["open", "Reopen"]]
      : [["approved", "Approve"], ["declined", "Decline"], ["done", "Mark done"], ["open", "Reopen"]];
  const buttons = choices.filter(([status]) => status !== request.status)
    .map(([status, label]) => el("button", { onclick: () => answer(status) }, label));
  const art = request.artwork;
  return el("div", { class: "entry" },
    el("div", { class: "row" },
      pill(system ? "system fix for you" : opinion ? "asks your opinion" : "asks for an ability",
        system ? "bad" : opinion ? "info" : ""),
      pill(request.status, REQUEST_STATUS_CLASS[request.status] || ""),
      pill(`from ${request.source}`, ""),
      request.times_felt > 1 && pill(`felt ${request.times_felt} times`, "warn"),
      el("span", { class: "muted small", text: when(request.updated_at) })),
    el("div", { class: "text" }, el("strong", { text: request.ask })),
    request.why && el("div", { class: "muted small", text: request.why }),
    art && el("div", { class: "row" },
      art.image_url && el("img", { src: art.image_url, alt: art.title, style: "max-width:160px;cursor:zoom-in", onclick: () => showImage(art.image_url) }),
      el("span", { class: "muted small", text: `About artwork #${art.id}: ${art.title}` })),
    el("div", { class: "row" }, reply),
    el("div", { class: "row" }, buttons));
}

async function loadRequests() {
  const data = await api.get("/api/requests");
  const open = data.requests.filter((r) => r.status === "open").length;
  $("requestCount").textContent = String(open);
  $("requestCount").classList.toggle("hidden", open === 0);
  $("requestsList").replaceChildren(...(data.requests.length
    ? data.requests.map(requestCard)
    : [el("p", { class: "muted", text: "No requests yet. They appear when the artist reflects or researches and finds something it cannot do." })]));
}

// ---------- memory ----------
$("memoryForm").addEventListener("submit", (event) => {
  event.preventDefault();
  guarded(async () => {
    const results = await api.get(`/api/memory?k=10&q=${encodeURIComponent($("memoryQuery").value)}`);
    $("memoryList").replaceChildren(...(results.length ? results.map((item) =>
      el("div", { class: "entry" },
        el("div", { class: "row" }, pill(`match ${Number(item.score).toFixed(2)}`, "info"),
          item.metadata && item.metadata.source && pill(item.metadata.source, "")),
        el("div", { class: "text", text: item.text }))) : [el("p", { class: "muted", text: "No memories matched." })]));
  });
});

// ---------- sources ----------
const STUDY_ORDER = ["technique", "storytelling", "emotion", "style", "lessons", "idea_to_try"];

function noteValue(value) {
  if (Array.isArray(value)) return el("ul", {}, value.map((item) => el("li", { text: String(item) })));
  if (value && typeof value === "object") return pre(value);
  return String(value);
}

function studyNotes(notes) {
  const keys = [...STUDY_ORDER.filter((k) => k in notes),
    ...Object.keys(notes).filter((k) => !STUDY_ORDER.includes(k) && k !== "observations")];
  const rows = keys.map((k) => el("div", { class: "small" },
    el("strong", { text: `${k.replaceAll("_", " ")}: ` }), noteValue(notes[k])));
  if (notes.observations) {
    rows.push(el("details", {}, el("summary", { class: "small", text: "What it saw (vision model)" }),
      Object.entries(notes.observations).map(([k, v]) => el("div", { class: "small" },
        el("strong", { text: `${k.replaceAll("_", " ")}: ` }), String(v)))));
  }
  return rows;
}
async function loadSources() {
  const sources = await api.get("/api/sources?limit=200");
  $("sourcesList").replaceChildren(...(sources.length ? sources.map((source) => {
    const card = el("div", { class: "art" },
      source.image_url && el("img", { class: "main", src: source.image_url, alt: source.title, loading: "lazy", onclick: () => showImage(source.image_url) }));
    const meta = source.metadata || {};
    card.append(el("div", { class: "body" },
      el("div", { class: "title", text: source.title }),
      el("div", { class: "row" }, pill(source.provider, ""), source.notes ? pill("studied", "ok") : source.image_url && pill("not studied yet", "warn")),
      source.artist && el("div", { class: "muted small", text: source.artist }),
      (meta.date || meta.medium) && el("div", { class: "muted small", text: [meta.date, meta.medium].filter(Boolean).join(" · ") }),
      meta.why_chosen && el("div", { class: "small" }, el("strong", { text: "Why the artist chose it: " }), meta.why_chosen),
      el("div", { class: "small", text: `Licence: ${source.license || "unknown"}` }),
      source.url && /^https?:\/\//.test(source.url) && el("a", { href: source.url, target: "_blank", rel: "noopener noreferrer", text: "Original source ↗" }),
      source.notes && el("details", { open: true }, el("summary", { text: "What the artist learned" }),
        studyNotes(source.notes)),
    ));
    return card;
  }) : [el("p", { class: "muted", text: "No sources yet. Run Seek inspiration or Research." })]));
}

// ---------- health ----------
async function loadDoctor() {
  $("doctorList").replaceChildren(el("p", { class: "muted" }, el("span", { class: "spinner" }), "Checking…"));
  const checks = await api.get("/api/doctor");
  $("doctorList").replaceChildren(...checks.map((c) =>
    el("div", { class: "check" }, pill(c.passed ? "PASS" : "FAIL", c.passed ? "ok" : "bad"),
      el("strong", { text: c.name }), el("span", { class: "muted", text: c.details }))));
}
$("runDoctor").addEventListener("click", () => guarded(loadDoctor));
$("consolidateBtn").addEventListener("click", () => guarded(async () => {
  await api.post("/api/consolidate"); banner("Consolidating memories…"); poll();
}));

// ---------- start ----------
guarded(async () => {
  await poll();
  await loadActions();
  const processLink = location.hash.match(/^#process-(\d+)$/);
  if (processLink) {
    showTab("artworks");
    await showProcess(Number(processLink[1]));
  } else if (location.hash.length > 1) showTab(location.hash.slice(1));
});
setInterval(poll, 2000);


// ---------- progress ----------
const SVG_NS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null) continue;
    if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  children.flat().forEach((child) => child && node.append(child));
  return node;
}

function statTile(label, value, note) {
  return el("div", { class: "stat" },
    el("div", { class: "stat-label", text: label }),
    el("div", { class: "stat-value", text: value }),
    note && el("div", { class: "stat-note", text: note }));
}

function rollingAverage(values, size) {
  return values.map((_, i) => {
    const window = values.slice(Math.max(0, i - size + 1), i + 1);
    return window.reduce((a, b) => a + b, 0) / window.length;
  });
}

// One measure per chart: dots for each work, a line for the running average,
// and a tooltip on hover. yMin/yMax fix the scale so charts are comparable over time.
function scoreChart(points, { yMin, yMax, yTicks, format, averageLabel }) {
  const width = 760, height = 240, left = 40, right = 96, top = 14, bottom = 28;
  const plotW = width - left - right, plotH = height - top - bottom;
  const x = (i) => left + (points.length < 2 ? plotW / 2 : (i / (points.length - 1)) * plotW);
  const y = (v) => top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
  const chart = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img" });
  for (const tick of yTicks) {
    chart.append(svg("line", { x1: left, x2: left + plotW, y1: y(tick), y2: y(tick), class: "grid" }),
      svg("text", { x: left - 8, y: y(tick) + 4, class: "axis", "text-anchor": "end", text: format(tick) }));
  }
  const average = rollingAverage(points.map((p) => p.value), 5);
  chart.append(svg("polyline", {
    class: "avg-line",
    points: average.map((v, i) => `${x(i)},${y(v)}`).join(" "),
  }));
  const last = points.length - 1;
  chart.append(svg("text", {
    x: x(last) + 10, y: y(average[last]) + 4, class: "line-label", text: `${averageLabel} ${format(average[last])}`,
  }));
  points.forEach((p, i) => chart.append(svg("circle", { cx: x(i), cy: y(p.value), r: 4, class: "dot" })));
  chart.append(svg("text", { x: left, y: height - 6, class: "axis", text: "oldest" }),
    svg("text", { x: left + plotW, y: height - 6, class: "axis", "text-anchor": "end", text: "newest" }));

  const marker = svg("circle", { r: 6, class: "hover-dot", visibility: "hidden" });
  chart.append(marker);
  const tip = el("div", { class: "chart-tip hidden" });
  chart.addEventListener("mousemove", (event) => {
    const box = chart.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * width;
    const i = Math.max(0, Math.min(last, Math.round(((px - left) / plotW) * last)));
    const p = points[i];
    marker.setAttribute("cx", x(i)); marker.setAttribute("cy", y(p.value)); marker.setAttribute("visibility", "visible");
    tip.textContent = `#${p.id} ${p.title}: ${format(p.value)} (average ${format(average[i])})`;
    tip.classList.remove("hidden");
    tip.style.left = `${Math.min(box.width - 220, Math.max(0, (x(i) / width) * box.width - 110))}px`;
  });
  chart.addEventListener("mouseleave", () => { marker.setAttribute("visibility", "hidden"); tip.classList.add("hidden"); });
  return el("div", { class: "chart-wrap" }, chart, tip);
}

function barList(counts) {
  const entries = Object.entries(counts);
  const most = Math.max(1, ...entries.map(([, n]) => n));
  return el("div", { class: "bars" }, entries.map(([name, n]) =>
    el("div", { class: "bar-row", title: `${name}: ${n}` },
      el("span", { class: "bar-name", text: name.replace("_", " ") }),
      el("span", { class: "bar-track" }, el("span", { class: "bar", style: `width:${(n / most) * 100}%` })),
      el("span", { class: "bar-value", text: String(n) }))));
}

function table(headers, rows) {
  return el("table", { class: "data" },
    el("thead", {}, el("tr", {}, headers.map((h) => el("th", { text: h })))),
    el("tbody", {}, rows.map((row) => el("tr", {}, row.map((cell) => el("td", { text: cell ?? "–" }))))));
}

async function loadProgress() {
  const r = await api.get("/api/progress");
  const s = r.summary;
  const view = $("progressView");
  view.replaceChildren();
  const fmt1 = (v) => (v === null || v === undefined ? "–" : Number(v).toFixed(1));
  const change = s.recent_score !== null && s.earlier_score !== null
    ? `${s.recent_score >= s.earlier_score ? "up" : "down"} from ${fmt1(s.earlier_score)} in the ${s.window} before`
    : "not enough critiques yet to compare";
  const intent = s.intent_judged
    ? `${Math.round((s.intent_yes / s.intent_judged) * 100)}% yes`
    : "–";
  view.append(el("div", { class: "stats" },
    statTile(`Critique score, last ${s.window} works`, fmt1(s.recent_score), change),
    statTile("Viewer saw what was meant", intent,
      s.intent_judged ? `${s.intent_partly} partly, ${s.intent_no} no, of the last ${s.intent_judged} judged` : "judged from new critiques on"),
    statTile("Your ratings", `👍 ${s.liked}  👎 ${s.disliked}`, "rate works in the Artworks tab"),
    statTile("Works made", String(s.works_made), `${s.critiqued} critiqued`)));

  const scored = r.works.filter((w) => w.overall !== null).map((w) => ({ ...w, value: w.overall }));
  const novel = r.works.filter((w) => w.novelty !== null).map((w) => ({ ...w, value: w.novelty }));
  view.append(el("div", { class: "card" }, el("h2", { text: "Critique score per work (out of 10)" }),
    scored.length ? scoreChart(scored, { yMin: 0, yMax: 10, yTicks: [0, 2.5, 5, 7.5, 10], format: fmt1, averageLabel: "avg of 5" })
      : el("p", { class: "muted", text: "No critiques yet." })));
  view.append(el("div", { class: "card" }, el("h2", { text: "Novelty per work (0 = a copy of earlier work, 1 = unlike anything before)" }),
    novel.length ? scoreChart(novel, { yMin: 0, yMax: 1, yTicks: [0, 0.25, 0.5, 0.75, 1], format: (v) => Number(v).toFixed(2), averageLabel: "avg of 5" })
      : el("p", { class: "muted", text: "No critiques yet." })));
  view.append(el("div", { class: "card" }, el("h2", { text: `What it chose to do, last ${r.actions.days} days` }),
    Object.keys(r.actions.counts).length ? barList(r.actions.counts) : el("p", { class: "muted", text: "Nothing yet." })));
  view.append(el("div", { class: "card" }, el("h2", { text: "Series" }),
    r.series.length
      ? table(["Theme", "Status", "Works", "First score", "Last score"],
        r.series.map((x) => [x.theme, x.status, `${x.works}/${x.planned}`, fmt1(x.first_score), fmt1(x.last_score)]))
      : el("p", { class: "muted", text: "No series yet." })));
  view.append(el("div", { class: "card" }, el("h2", { text: "Layouts" }),
    r.layouts.length
      ? table(["Layout", "Works", "Average score", "👍", "👎"],
        r.layouts.map((x) => [x.name, String(x.works), fmt1(x.average_score), String(x.liked), String(x.disliked)]))
      : el("p", { class: "muted", text: "No works with a layout yet." })));
}


// ---------- process view ----------
function closeProcess() { $("processView").classList.add("hidden"); }
$("processClose").addEventListener("click", closeProcess);
$("processView").addEventListener("click", (event) => { if (event.target.id === "processView") closeProcess(); });
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeProcess(); });

function labelled(label, text) {
  return text ? el("div", { class: "small step-line" }, el("strong", { text: `${label}: ` }), text) : null;
}

function processStep(step, index) {
  const made = step.made_by || {};
  const critique = step.critique || {};
  const images = el("div", { class: "step-images" },
    step.sketch_url && el("figure", {},
      el("img", { src: step.sketch_url, alt: "sketch", onclick: () => showImage(step.sketch_url) }),
      el("figcaption", { text: "Its sketch" })),
    el("figure", {},
      el("img", { src: step.image_url, alt: step.title, onclick: () => showImage(step.image_url) }),
      el("figcaption", { text: step.sketch_url ? "The painting" : "The picture" })));
  const verb = made.action === "develop" ? "Revised" : "Sketched";
  const rating = step.caretaker_rating === 1 ? "You liked it" : step.caretaker_rating === -1 ? "You didn't like it" : null;
  return el("div", { class: "step" },
    el("div", { class: "step-head" },
      el("span", { class: "step-number", text: String(index + 1) }),
      el("strong", { text: `${verb}: ${step.title}` }),
      el("span", { class: "muted small", text: ` #${step.id} · ${new Date(made.when).toLocaleString()}` })),
    images,
    el("div", { class: "step-text" },
      labelled("Why it chose to", made.why),
      labelled("Challenge", made.challenge),
      labelled("Series", step.series),
      labelled("Layout", made.layout && `${made.layout} (${made.layout_description})`),
      labelled("Canvas colour", made.canvas_colour),
      labelled("Acted on feedback", made.addressed_feedback && made.addressed_feedback.critique_summary),
      labelled("Plan", step.composition),
      labelled("Artist's note", step.artist_note),
      step.critique && labelled("Critique", `${Number(critique.overall).toFixed(1)}/10. ${critique.summary || ""}`),
      step.critique && labelled("A viewer who didn't know the title saw what was meant",
        critique.matches_intent && `${critique.matches_intent}${critique.intent_gap ? `. Missed: ${critique.intent_gap}` : ""}`),
      step.decision && labelled("Decided", `${step.decision.choice}. ${step.decision.reasoning || ""}`),
      labelled("Your opinion", rating && `${rating}${step.caretaker_comment ? `: "${step.caretaker_comment}"` : ""}`)));
}

async function showProcess(artworkId) {
  const r = await api.get(`/api/artworks/${artworkId}/process`);
  $("processSteps").replaceChildren(...r.steps.map(processStep));
  $("processView").classList.remove("hidden");
  $("processClose").focus();
}
