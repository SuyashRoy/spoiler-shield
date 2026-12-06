/* Spoiler Shield frontend: sign-in, My shows, Chat, Behind the scenes.
 * Plain functions over the JSON API in app/main.py; no framework, no build step.
 *
 * GUARDRAIL (whole file): every piece of server text (answers, card text,
 * titles, history, trace, error details) reaches the DOM through
 * el()/textContent. Nothing here hands strings to an HTML parser:
 * answers come from an LLM and Wikipedia, so they are an injection surface.
 * tests/test_frontend.py fails if an HTML sink appears in this file.
 */
"use strict";

const MAX_QUESTION = 500;
// GUARDRAIL: citation links are rendered only for these https hosts.
const LINK_HOSTS = new Set(["www.tvmaze.com", "en.wikipedia.org"]);

const $ = (id) => document.getElementById(id);
const state = {
  userId: localStorage.getItem("ss_user_id"),
  name: localStorage.getItem("ss_name"),
  shows: [],
  show: null,      // current slug
  progress: null,  // current label, e.g. "S2E5"
  busy: false,
  logs: {},        // slug -> chat log <div>, in memory only (cleared on refresh)
};

// ---------- small helpers ----------

/** Create an element. Text goes in with textContent, never parsed as HTML. */
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

/** GUARDRAIL: return the URL only if it is https on an allowlisted host. */
function safeUrl(raw) {
  try {
    const u = new URL(raw);
    return u.protocol === "https:" && LINK_HOSTS.has(u.hostname) ? u.href : null;
  } catch {
    return null;
  }
}

function link(href, text, cls) {
  const a = el("a", cls, text);
  a.href = href;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  return a;
}

/** The server's `detail` as one short line: a string, or FastAPI's 422 list. */
function detailOf(status, data) {
  const d = data && data.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d) && d.length && typeof d[0].msg === "string") {
    return d[0].msg.replace(/^Value error, /, "");
  }
  return `Request failed (${status}).`;
}

function apiError(status, message) {
  return Object.assign(new Error(message), { status });
}

async function api(method, path, body) {
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw apiError(0, "Can't reach the server. Check your connection and try again.");
  }
  let data = null;
  try { data = await res.json(); } catch { /* not JSON: fall through */ }
  if (!res.ok) throw apiError(res.status, detailOf(res.status, data));
  return data;
}

function showError(id, message) {
  const p = $(id);
  p.textContent = message || "";
  p.classList.toggle("hidden", !message);
}

const qs = (params) => new URLSearchParams(params).toString();
const seasonOf = (label) => Number(/^S(\d+)E/.exec(label)[1]);

// ---------- sign-in ----------

function showSignin() {
  $("signin").classList.remove("hidden");
  $("app").classList.add("hidden");
  $("who").classList.add("hidden");
  $("display-name").focus();
}

async function onSignin(event) {
  event.preventDefault();
  const name = $("display-name").value.trim();
  if (!name) return;
  showError("signin-error", "");
  try {
    const { user_id } = await api("POST", "/api/users", { display_name: name });
    localStorage.setItem("ss_user_id", user_id);
    localStorage.setItem("ss_name", name);
    state.userId = user_id;
    state.name = name;
    await startApp();
  } catch (e) {
    showError("signin-error", e.message);
  }
}

function onSwitchUser() {
  localStorage.removeItem("ss_user_id");
  localStorage.removeItem("ss_name");
  location.reload();
}

// ---------- my shows ----------

async function startApp() {
  $("signin").classList.add("hidden");
  $("app").classList.remove("hidden");
  $("who").classList.remove("hidden");
  $("who-name").textContent = state.name || "";
  try {
    const [shows, prefs] = await Promise.all([
      api("GET", "/api/shows"),
      api("GET", "/api/prefs?" + qs({ user_id: state.userId })),
    ]);
    state.shows = shows;
    setTolerance(prefs.spoiler_tolerance);
  } catch (e) {
    if (e.status === 422) return onSwitchUser();  // stored user_id is invalid
    return showError("shows-error", e.message);
  }
  const select = $("show");
  select.replaceChildren(...state.shows.map((s) => {
    const o = el("option", null, s.name);
    o.value = s.slug;
    return o;
  }));
  const saved = localStorage.getItem("ss_show");
  select.value = state.shows.some((s) => s.slug === saved) ? saved : state.shows[0].slug;
  await selectShow(select.value);
}

function currentShow() {
  return state.shows.find((s) => s.slug === state.show);
}

function fillSeasons(selectedLabel) {
  const labels = currentShow().labels;
  const seasons = [...new Set(labels.map(seasonOf))];
  $("season").replaceChildren(...seasons.map((n) => {
    const o = el("option", null, `Season ${n}`);
    o.value = String(n);
    return o;
  }));
  $("season").value = String(seasonOf(selectedLabel || labels[0]));
  fillEpisodes(selectedLabel);
}

function fillEpisodes(selectedLabel) {
  const season = Number($("season").value);
  const labels = currentShow().labels.filter((l) => seasonOf(l) === season);
  $("episode").replaceChildren(...labels.map((l) => {
    const o = el("option", null, `Episode ${l.split("E")[1]}`);
    o.value = l;
    return o;
  }));
  if (selectedLabel && labels.includes(selectedLabel)) $("episode").value = selectedLabel;
}

function setProgressLine(label) {
  state.progress = label;
  $("progress-line").textContent = label
    ? `You're at ${label}.`
    : "No progress yet: pick the last episode you watched and save.";
}

async function selectShow(slug) {
  state.show = slug;
  localStorage.setItem("ss_show", slug);
  showError("shows-error", "");
  showError("chat-error", "");
  if (!state.logs[slug]) state.logs[slug] = el("div", "log");
  $("messages").replaceChildren(state.logs[slug]);
  try {
    const p = await api("GET", "/api/progress?" + qs({ user_id: state.userId, show: slug }));
    if (state.show !== slug) return;  // user switched again meanwhile
    setProgressLine(p.label);
    fillSeasons(p.label);
  } catch (e) {
    showError("shows-error", e.message);
  }
  restorePending(slug);
  refreshHistory();
}

/** GUARDRAIL (G5): progress moves only here, on an explicit click. */
async function saveProgress(label) {
  const p = await api("POST", "/api/progress",
    { user_id: state.userId, show: state.show, label });
  setProgressLine(p.label);
  fillSeasons(p.label);
  refreshHistory();  // the visible history depends on the boundary
  return p.label;
}

async function onSaveProgress() {
  showError("shows-error", "");
  try {
    await saveProgress($("episode").value);
  } catch (e) {
    showError("shows-error", e.message);
  }
}

function setTolerance(value) {
  for (const r of document.querySelectorAll('input[name="tolerance"]')) r.checked = r.value === value;
}

async function onTolerance(event) {
  const value = event.target.value;
  const previous = value === "mild" ? "strict" : "mild";
  showError("shows-error", "");
  try {
    await api("POST", "/api/prefs", { user_id: state.userId, spoiler_tolerance: value });
  } catch (e) {
    setTolerance(previous);
    showError("shows-error", e.message);
  }
}

async function refreshHistory() {
  const slug = state.show;
  let turns;
  try {
    turns = await api("GET", "/api/history?" + qs({ user_id: state.userId, show: slug }));
  } catch {
    return;  // history is a nice-to-have; don't cover the page in errors
  }
  if (state.show !== slug) return;
  const list = $("history");
  if (!turns.length) {
    list.replaceChildren(el("li", "s", "No questions yet for this show."));
    return;
  }
  // GUARDRAIL: question and summary go in as textContent.
  list.replaceChildren(...turns.slice().reverse().map((t) => {
    const li = el("li");
    li.append(el("div", "q", t.question), el("div", "s", t.summary));
    return li;
  }));
}

// ---------- chat ----------

function setBusy(busy) {
  state.busy = busy;
  $("spinner").classList.toggle("hidden", !busy);
  $("question").disabled = busy;
  updateCounter();
}

function updateCounter() {
  const n = $("question").value.length;
  $("counter").textContent = `${n}/${MAX_QUESTION}`;
  $("counter").classList.toggle("over", n > MAX_QUESTION);
  $("send").disabled = state.busy || n === 0 || n > MAX_QUESTION;
}

function addMessage(log, who) {
  const m = el("div", `msg ${who}`);
  log.append(m);
  $("messages").scrollTop = $("messages").scrollHeight;
  return m;
}

/** "I finished S2E5" / "watched season 2 episode 5" / "saw episode 5" -> "S2E5"
 * if that label exists for the show. "episode 5" alone uses the season dropdown. */
function finishedLabel(text) {
  if (!/\b(finish(ed)?|watched|saw|seen|done with|caught up)\b/i.test(text)) return null;
  let m = /\bS(\d{1,2})\s*E(\d{1,3})\b/i.exec(text);
  let label = null;
  if (m) label = `S${+m[1]}E${+m[2]}`;
  else if ((m = /\bseason\s*(\d+)\D{0,12}?\bep(?:isode)?\s*(\d+)/i.exec(text))) label = `S${+m[1]}E${+m[2]}`;
  else if ((m = /\bep(?:isode)?\s*(\d+)/i.exec(text))) label = `S${$("season").value}E${+m[1]}`;
  return label && currentShow().labels.includes(label) && label !== state.progress ? label : null;
}

function addProgressButton(msg, label) {
  const btn = el("button", "secondary update-progress", `Update progress to ${label}?`);
  btn.type = "button";
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      const saved = await saveProgress(label);
      btn.replaceWith(el("div", "update-progress", `Progress updated to ${saved}.`));
    } catch (e) {
      btn.disabled = false;
      showError("chat-error", e.message);
    }
  });
  msg.append(btn);
}

async function onAsk(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || question.length > MAX_QUESTION || state.busy) return;
  const slug = state.show;
  const log = state.logs[slug];
  showError("chat-error", "");

  const mine = addMessage(log, "user");
  mine.append(el("div", null, question));
  // Offer, never apply: progress changes only if the user clicks the button.
  const label = finishedLabel(question);
  if (label) addProgressButton(mine, label);

  $("question").value = "";
  setBusy(true);
  const t0 = performance.now();
  try {
    const data = await api("POST", "/api/chat", { user_id: state.userId, show: slug, question });
    renderResponse(log, slug, data, performance.now() - t0);
    if (state.show === slug) refreshHistory();
  } catch (e) {
    showError("chat-error", e.message);
  } finally {
    setBusy(false);
  }
}

function renderResponse(log, slug, data, ms) {
  renderTrace(data, ms);
  const msg = addMessage(log, "bot");
  if (data.status === "needs_approval") {
    const pending = { thread_id: data.thread_id, card_text: data.card_text, safe_text: data.safe_text };
    savePending(slug, pending);
    renderApproval(msg, slug, pending);
    return;
  }
  renderAnswer(msg, data);
}

function renderAnswer(msg, data) {
  const citations = data.citations || [];
  if (data.answer) msg.append(el("div", null, data.answer));
  renderChips(msg, citations.filter((c) => !c.revealed));
  if (data.revealed_text) {
    // GUARDRAIL: the approved reveal AND its chips (titles alone can spoil) stay
    // blurred and inert (no click, no keyboard focus) until the user clicks.
    const box = el("div", "spoiler");
    const hidden = el("div", "spoiler-text");
    hidden.inert = true;
    hidden.append(el("div", null, data.revealed_text));
    renderChips(hidden, citations.filter((c) => c.revealed));
    box.append(hidden, el("div", "overlay", "Spoiler — click to show"));
    box.addEventListener("click", () => {
      box.classList.add("shown");
      hidden.inert = false;
    }, { once: true });
    msg.append(box);
  }
  if (!data.answer && !data.revealed_text) msg.append(el("div", null, "(no answer)"));
}

function renderChips(msg, citations) {
  if (!citations.length) return;
  const row = el("div", "chips");
  for (const c of citations) {
    const chip = el("span", "chip");
    const text = c.title ? `${c.label} · ${c.title}` : c.label;
    const href = safeUrl(c.url);
    chip.append(href ? link(href, text) : el("span", null, text));
    const plot = c.plot_url && safeUrl(c.plot_url);
    if (plot) chip.append(link(plot, "Plot", "plot"));
    row.append(chip);
  }
  msg.append(row);
}

// ---------- approval card ----------

const pendingKey = (slug) => `ss_pending:${state.userId}:${slug}`;

function savePending(slug, pending) {
  localStorage.setItem(pendingKey(slug), JSON.stringify(pending));
}

function clearPending(slug, threadId) {
  const p = loadPending(slug);
  if (p && p.thread_id === threadId) localStorage.removeItem(pendingKey(slug));
}

function loadPending(slug) {
  try { return JSON.parse(localStorage.getItem(pendingKey(slug))); } catch { return null; }
}

/** After a refresh the chat log is empty: show the waiting card again. */
function restorePending(slug) {
  const p = loadPending(slug);
  const log = state.logs[slug];
  if (!p || !p.thread_id || log.dataset.restored) return;
  log.dataset.restored = "1";
  renderApproval(addMessage(log, "bot"), slug, p);
}

function renderApproval(msg, slug, pending) {
  if (pending.safe_text) msg.append(el("div", "safe-copy", pending.safe_text));
  const card = el("div", "approval");
  card.append(el("div", null, pending.card_text || "This answer goes past your progress."));
  const buttons = el("div", "buttons");
  const reveal = el("button", null, "Reveal");
  const keep = el("button", "secondary", "Keep it safe");
  for (const [btn, choice] of [[reveal, true], [keep, false]]) {
    btn.type = "button";
    btn.addEventListener("click", () => approve(msg, card, slug, pending.thread_id, choice, [reveal, keep]));
  }
  buttons.append(reveal, keep);
  card.append(buttons);
  msg.append(card);
}

/** GUARDRAIL (G6): text past progress only after an explicit Reveal click,
 * through POST /api/approve. The server checks the thread belongs to this user. */
async function approve(msg, card, slug, threadId, reveal, buttons) {
  if (state.busy) return;
  buttons.forEach((b) => { b.disabled = true; });
  showError("chat-error", "");
  setBusy(true);
  const t0 = performance.now();
  try {
    const data = await api("POST", "/api/approve", { user_id: state.userId, thread_id: threadId, reveal });
    clearPending(slug, threadId);
    card.querySelector(".buttons").replaceWith(el("div", null, reveal ? "You chose: Reveal" : "You chose: Keep it safe"));
    // The full answer below repeats the safe part: show it once.
    const copy = msg.querySelector(".safe-copy");
    if (copy) copy.remove();
    renderResponse(state.logs[slug], slug, data, performance.now() - t0);
    if (state.show === slug) refreshHistory();
  } catch (e) {
    if (e.status === 409) {  // already answered (e.g. in another tab)
      clearPending(slug, threadId);
      card.remove();
    } else {
      buttons.forEach((b) => { b.disabled = false; });
    }
    showError("chat-error", e.message);
  } finally {
    setBusy(false);
  }
}

// ---------- behind the scenes ----------

function renderTrace(data, ms) {
  const lines = data.trace || [];
  const approvalLine = lines.find((l) => l.startsWith("approval:"));
  const approval = data.status === "needs_approval" ? "waiting for you"
    : approvalLine ? approvalLine.replace("approval: ", "") : "not needed";
  $("trace-meta").textContent =
    `Status: ${data.status} · ${(ms / 1000).toFixed(1)} s · approval: ${approval}`;
  // GUARDRAIL: the trace is already sanitized server-side (app/trace.py); still textContent.
  $("trace-lines").replaceChildren(...lines.map((l) => el("li", null, l)));
}

function onToggleTrace() {
  const body = $("trace-body");
  const open = body.classList.toggle("hidden") === false;
  $("trace-toggle").setAttribute("aria-expanded", String(open));
  $("trace-toggle").textContent = open ? "Behind the scenes ▾" : "Behind the scenes ▸";
  $("app").classList.toggle("trace-collapsed", !open);
}

// ---------- wiring ----------

document.addEventListener("DOMContentLoaded", () => {
  $("signin-form").addEventListener("submit", onSignin);
  $("switch-user").addEventListener("click", onSwitchUser);
  $("show").addEventListener("change", (e) => selectShow(e.target.value));
  $("season").addEventListener("change", () => fillEpisodes(null));
  $("save-progress").addEventListener("click", onSaveProgress);
  for (const r of document.querySelectorAll('input[name="tolerance"]')) r.addEventListener("change", onTolerance);
  $("question").addEventListener("input", updateCounter);
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask-form").requestSubmit(); }
  });
  $("ask-form").addEventListener("submit", onAsk);
  $("trace-toggle").addEventListener("click", onToggleTrace);
  updateCounter();
  if (state.userId) startApp(); else showSignin();
});
