"use strict";
/* seventy control panel: the shared pieces of every page (requests, formats, controls, help popouts, the header and
   the page router) and the Dashboard, Log, Error reports and Settings pages. start.js and models.js add their pages
   to PAGES. The look comes from system.css, the design system of the panel, and app.css. */

const TOKEN_KEY = "seventy-token";
(() => {
  const q = new URLSearchParams(location.search);
  if (q.get("token")) {
    sessionStorage.setItem(TOKEN_KEY, q.get("token"));
    history.replaceState(null, "", location.pathname + location.hash);
  }
})();

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("aria-") && typeof v === "boolean") { n.setAttribute(k, String(v)); continue; }
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false && c !== "") n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}

function svg(tag, attrs = {}) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}

async function api(path, opts = {}) {
  const r = await fetch(path, {
    method: opts.method || (opts.body ? "POST" : "GET"),
    headers: { "Content-Type": "application/json", "X-Seventy-Token": sessionStorage.getItem(TOKEN_KEY) || "" },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
    signal: opts.signal,
  });
  if (!r.ok) {
    const body = await r.text().catch((e) => `the answer cannot be read (${e.message})`);
    let msg = `${r.status} ${r.statusText}${body ? ": " + body.slice(0, 300) : ""}`;
    try { const j = JSON.parse(body); msg = j.detail || j.error || msg; } catch (_) { /* not JSON: the status and the text stay the message */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  const type = r.headers.get("content-type") || "";
  return type.includes("json") ? r.json() : r.text();
}

/* The names of the KV cache formats (--kv-cache-dtype) on the Start page and in the engine tiles. */
const KV_LABELS = { int8: "INT8", int8g32: "INT8 per 32", fp16: "FP16" };
const fmt = {
  num(v, d = 0) {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(1) + "B";
    if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 1 : 2) + "M";
    if (a >= 1e4) return (v / 1e3).toFixed(1) + "K";
    return v.toLocaleString("en-US", { maximumFractionDigits: d });
  },
  int(v) { return v === null || v === undefined ? "–" : Math.round(v).toLocaleString("en-US"); },
  short(v) {
    if (v === null || v === undefined) return "–";
    if (v >= 1e6) return (v / 1e6).toFixed(v >= 1e7 ? 1 : 2).replace(/\.?0+$/, "") + "M";
    if (v >= 1e3) return Math.round(v / 1e3) + "K";
    return String(Math.round(v));
  },
  gib(b) { return b === null || b === undefined ? "–" : b > 0 && b < 2 ** 30 ? Math.round(b / 2 ** 20) + " MiB" : (b / 2 ** 30).toFixed(b >= 10 * 2 ** 30 ? 0 : 1) + " GiB"; },
  gb(b) { return b === null || b === undefined ? "–" : b >= 100e9 ? Math.round(b / 1e9) + " GB" : b >= 1e8 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? Math.round(b / 1e6) + " MB" : Math.max(1, Math.round(b / 1e3)) + " kB"; },
  pct(v) { return v === null || v === undefined ? "–" : (100 * v).toFixed(v >= 0.995 ? 0 : 1) + "%"; },
  secs(v) {
    if (v === null || v === undefined) return "–";
    if (v < 1) return Math.round(v * 1000) + " ms";
    if (v < 60) return v.toFixed(v < 10 ? 2 : 1) + " s";
    return (v / 60).toFixed(1) + " min";
  },
  span(s) {
    if (s < 60) return Math.max(0, Math.round(s)) + " s";
    if (s < 3600) return Math.floor(s / 60) + " min";
    return s < 172800 ? (s / 3600).toFixed(1) + " h" : (s / 86400).toFixed(1) + " days";
  },
  time(t, long) {
    const d = new Date(t * 1000);
    const hm = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    return long ? d.toLocaleDateString([], { weekday: "short" }) + " " + hm : hm;
  },
  when(t) { return new Date(t * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }); },
};

/* ---------- theme ---------- */
(() => {
  const saved = localStorage.getItem("seventy-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("theme").addEventListener("click", () => {
    const dark = getComputedStyle(document.body).colorScheme.includes("dark");
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("seventy-theme", next);
    redrawCharts();
  });
})();

/* ---------- controls of the design system ---------- */
/* A switch is a button with role "switch"; its checked property and its change event work as those of a checkbox. */
function wireSwitch(b) {
  if (b.wired) return b;
  b.wired = true;
  Object.defineProperty(b, "checked", {
    get() { return b.getAttribute("aria-checked") === "true"; },
    set(v) { b.setAttribute("aria-checked", String(!!v)); b.classList.toggle("on", !!v); },
  });
  b.checked = b.getAttribute("aria-checked") === "true";
  b.addEventListener("click", () => { if (b.disabled) return; b.checked = !b.checked; b.dispatchEvent(new Event("change", { bubbles: true })); });
  return b;
}
function switchEl(attrs, on, onChange) {
  const b = wireSwitch(el("button", { type: "button", class: "switch", role: "switch", "aria-checked": String(!!on), ...attrs }, el("span", { class: "knob" })));
  if (onChange) b.addEventListener("change", () => onChange(b.checked));
  return b;
}
document.querySelectorAll("button.switch").forEach(wireSwitch);

/* Pills: one choice of a few, each a button; blocked choices say why in their title and cannot be chosen. */
function pillsEl(options, value, onPick, label, attrs = {}) {
  const row = el("div", { class: "pills", role: "radiogroup", "aria-label": label, ...attrs });
  for (const [v, text, blocked] of options) {
    row.append(el("button", { type: "button", class: "pill" + (v === value ? " on" : "") + (blocked ? " blocked" : ""), role: "radio",
      "aria-checked": String(v === value), "aria-disabled": blocked ? "true" : null, title: blocked || null, "data-value": String(v), "data-label": typeof text === "string" ? text : null,
      onclick: () => { if (!blocked && v !== value) onPick(v); } }, text));
  }
  return row;
}

function segEl(options, value, onPick, label, small) {
  return el("div", { class: "seg" + (small ? " small" : ""), role: "group", "aria-label": label },
    ...options.map(([k, text]) => el("button", { type: "button", "aria-pressed": String(k === value), "data-label": typeof text === "string" ? text : null, onclick: () => onPick(k) }, text)));
}

/* Sections are the boxes of every page; each one can collapse, and the panel keeps that choice in this browser. */
const COLLAPSED_KEY = "seventy-collapsed";
const collapsed = (() => { try { return JSON.parse(localStorage.getItem(COLLAPSED_KEY)) || {}; } catch (e) { console.warn(`the saved open and closed sections cannot be read (${e.message}); the defaults apply`); return {}; } })();
function isCollapsed(id, byDefault) { return id in collapsed ? collapsed[id] : !!byDefault; }
function setCollapsed(id, on) { collapsed[id] = on; localStorage.setItem(COLLAPSED_KEY, JSON.stringify(collapsed)); }
function sectionEl(id, title, body, opts = {}) {
  const shut = opts.collapsible === false ? false : isCollapsed(id, opts.collapsed);
  const head = el("div", { class: "section-head" });
  const sec = el("section", { class: "section" + (opts.flush ? " flush" : "") + (opts.cls ? " " + opts.cls : ""), id: `sec-${id}`, "data-collapsed": shut ? "" : null });
  const meta = el("span", { class: "section-meta" + (opts.metaOver ? " over" : ""), id: opts.metaId || null }, opts.meta ?? "");
  if (opts.collapsible === false) head.append(el("h2", {}, title), meta);
  else head.append(toggleButton(sec, id, el("span", {}, title), meta, opts.onToggle));
  if (opts.actions) head.append(opts.actions);
  sec.append(head, el("div", { class: "section-body", id: `body-${id}` }, body));
  return sec;
}

/* The collapse control of a section: the whole header (its title and its count) is one button, with "−" (open) or
   "+" (closed) at the right. */
function toggleButton(sec, id, title, meta, onToggle, bodyId) {
  const t = el("button", { type: "button", class: "section-toggle", "aria-expanded": String(!sec.hasAttribute("data-collapsed")), "aria-controls": bodyId || `body-${id}` }, title, meta);
  t.addEventListener("click", () => {
    const now = !sec.hasAttribute("data-collapsed");
    if (now) sec.setAttribute("data-collapsed", ""); else sec.removeAttribute("data-collapsed");
    t.setAttribute("aria-expanded", String(!now));
    setCollapsed(id, now);
    if (onToggle) onToggle(now);
  });
  return t;
}
/* ---------- Title Case of labels ---------- */
/* Every title and label of the panel shows in Title Case: page titles, section heads, field labels, pills, buttons,
   tabs, table heads, badges and legend labels. Sentences (help texts, messages, notes) keep sentence case. The page
   code writes labels in sentence case; LABEL_SELECTOR names the label elements, and the observer converts their own
   text when they enter the page or change. A word that has a capital letter, a digit or a symbol (a unit, a format,
   a model name) stays as written, and so do units of time (s, ms, min, h); small words stay lower case unless they come
   first or last. */
const SMALL_WORDS = new Set(["a", "an", "the", "and", "but", "or", "nor", "for", "of", "in", "on", "at", "to", "by",
  "per", "with", "from", "as", "vs"]);
const UNIT_WORDS = new Set(["s", "ms", "min", "h"]);
function titleCase(text) {
  const parts = text.split(/(\s+)/);
  const words = parts.map((p, i) => (i % 2 ? null : p)).filter((p) => p);
  let seen = 0;
  return parts.map((p, i) => {
    if (i % 2 || !p) return p;
    seen += 1;
    const edge = seen === 1 || seen === words.length;
    const m = p.match(/^([^A-Za-z0-9]*)([a-z][a-z'’-]*)([^A-Za-z0-9]*)$/);
    if (!m || UNIT_WORDS.has(m[2]) || (!edge && SMALL_WORDS.has(m[2]))) return p;
    return m[1] + m[2].split("-").map((w) => (w ? w.charAt(0).toUpperCase() + w.slice(1) : w)).join("-") + m[3];
  }).join("");
}
const LABEL_SELECTOR = ["h1", "h2", "h3", "th", "dt", ".field-label", ".pill", ".seg button", ".tabs-page button",
  ".badge", ".btn", ".tag", ".tag-over", ".gname", ".gsub", ".iname", ".legend-fit", ".cell.span", ".nav a",
  ".nav-util a", ".status-chip", ".memlegend span", ".ladder-row > span:first-child", ".wyg-head", ".wyg-head small",
  ".mem-title", ".tip-pop strong", ".opt .on", ".section-meta", ".section-toggle > span", "h2 > .row", ".check-rows label", ".recalc-label", ".busy-inline", "#find-busy",
  "a.field-note.link"].join(", ");
function titleLabel(n) {
  for (const t of n.childNodes) if (t.nodeType === Node.TEXT_NODE && /[a-z]/.test(t.data)) {
    const v = titleCase(t.data);
    if (v !== t.data) t.data = v;
  }
  if (n.dataset && n.dataset.label) n.dataset.label = titleCase(n.dataset.label);
}
function titleLabels(root) {
  if (!(root instanceof Element)) return;
  if (root.matches(LABEL_SELECTOR)) titleLabel(root);
  root.querySelectorAll(LABEL_SELECTOR).forEach(titleLabel);
}
new MutationObserver((list) => {
  for (const r of list) {
    if (r.type === "characterData") { const p = r.target.parentElement; if (p && p.matches(LABEL_SELECTOR)) titleLabel(p); continue; }
    if (r.target instanceof Element && r.target.matches(LABEL_SELECTOR)) titleLabel(r.target);
    r.addedNodes.forEach(titleLabels);
  }
}).observe(document.documentElement, { childList: true, subtree: true, characterData: true });
titleLabels(document.body);

/* The sign of an action that runs: a spinner and a short status in Title Case ("Reading Headers…"). */
function spinEl() { return el("i", { class: "spin", "aria-hidden": "true" }); }
function busyEl(text) { return el("span", { class: "busy-inline", role: "status" }, spinEl(), text); }
function pageHead(title, sub, actions) {
  return el("div", { class: "page-head" }, el("h1", {}, title), sub ? el("span", { class: "page-sub" }, sub) : "",
    actions ? el("div", { class: "page-actions" }, actions) : "");
}

function tipButton(key, label, note) {
  return el("button", { type: "button", class: "tip", "data-tip": key, "data-note": note || null, "aria-label": `About ${label}`, "aria-expanded": "false" }, "?");
}

/* ---------- help popouts: the "?" buttons of every page ---------- */
/* Each help text is [title, text]: one paragraph of at most two short sentences. A field adds the one sentence of its
   current state (data-note of its button). */
const TIPS = {
};
const TIP_MAKERS = {};
function tipContent(key) { return TIP_MAKERS[key] ? TIP_MAKERS[key]() : TIPS[key]; }

const tipPop = el("div", { class: "tip-pop", id: "tip-pop", role: "tooltip", hidden: true });
document.body.append(tipPop);
let tipFor = null, tipPinned = false, tipTimer = null;
function showTip(btn, pin) {
  clearTimeout(tipTimer);
  const t = tipContent(btn.dataset.tip);
  if (!t) return;
  if (tipFor && tipFor !== btn) tipFor.setAttribute("aria-expanded", "false");
  tipPop.replaceChildren(el("strong", {}, t[0]), el("p", {}, [...t.slice(1), btn.dataset.note].filter(Boolean).join(" ")));
  tipPop.hidden = false;
  tipFor = btn;
  tipPinned = !!pin;
  btn.setAttribute("aria-expanded", "true");
  btn.setAttribute("aria-describedby", "tip-pop");
  placeTip();
}
function placeTip() {
  if (!tipFor || tipPop.hidden) return;
  if (!tipFor.isConnected) { hideTip(true); return; }
  const r = tipFor.getBoundingClientRect(), w = tipPop.offsetWidth, h = tipPop.offsetHeight;
  let top = r.bottom + 8;
  if (top + h > innerHeight - 8) top = r.top - h - 8 > 8 ? r.top - h - 8 : innerHeight - h - 8;
  tipPop.style.top = `${Math.max(8, top)}px`;
  tipPop.style.left = `${Math.min(Math.max(8, r.left - 12), innerWidth - w - 8)}px`;
}
function hideTip(now) {
  clearTimeout(tipTimer);
  const go = () => {
    if (tipFor) { tipFor.setAttribute("aria-expanded", "false"); tipFor.removeAttribute("aria-describedby"); }
    tipPop.hidden = true;
    tipFor = null;
    tipPinned = false;
  };
  if (now) go(); else tipTimer = setTimeout(go, 150);
}
const tipOf = (e) => (e.target instanceof Element ? e.target.closest("button.tip") : null);
document.addEventListener("click", (e) => {
  const btn = tipOf(e);
  if (btn) {
    e.preventDefault();
    e.stopPropagation();
    if (tipFor === btn && tipPinned) hideTip(true); else showTip(btn, true);
    return;
  }
  if (tipFor && !tipPop.contains(e.target)) hideTip(true);
}, true);
document.addEventListener("mouseover", (e) => {
  const btn = tipOf(e);
  if (btn && !tipPinned && btn !== tipFor) { clearTimeout(tipTimer); tipTimer = setTimeout(() => showTip(btn, false), 120); }
});
document.addEventListener("mouseout", (e) => { if (tipOf(e) && !tipPinned) hideTip(false); });
document.addEventListener("focusin", (e) => { const btn = tipOf(e); if (btn && !tipPinned) showTip(btn, false); });
document.addEventListener("focusout", (e) => { if (tipOf(e) && !tipPinned) hideTip(false); });
tipPop.addEventListener("mouseenter", () => clearTimeout(tipTimer));
tipPop.addEventListener("mouseleave", () => { if (!tipPinned) hideTip(false); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && tipFor) { const b = tipFor; hideTip(true); b.focus(); } });
addEventListener("scroll", placeTip, true);
addEventListener("resize", placeTip);

/* ---------- pages and the router: #page/part/part ---------- */
const PAGES = {};
const TITLES = { start: "Start", dashboard: "Dashboard", models: "Models", log: "Log", reports: "Error reports", settings: "Settings" };
let view = null;
function route() { return location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent); }
function go(hash) { if (location.hash === "#" + hash) showPage(); else location.hash = hash; }
function showPage() {
  let [page, ...args] = route();
  if (!PAGES[page]) page = state && ["starting", "ready"].includes(state.status.state) ? "dashboard" : "start";
  const changed = page !== view;
  view = page;
  document.querySelectorAll("[data-page]").forEach((a) => { if (a.dataset.page === page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  for (const name of Object.keys(PAGES)) $("page-" + name).hidden = name !== page;
  document.title = `seventy: ${TITLES[page]}${state && state.instance_name ? ` (${state.instance_name})` : ""}`;
  if (changed) { hideTip(true); scrollTo(0, 0); }
  PAGES[page].show(args, changed);
}
addEventListener("hashchange", showPage);

/* ---------- engine state and the header ---------- */
let state = null;
/* Whether this machine has no model that seventy can serve: the Start tab then has a dot. */
function setNoModel(on) {
  const a = document.querySelector('[data-page="start"]'), dot = a.querySelector(".dot");
  if (on && !dot) a.append(el("span", { class: "dot", title: "Start needs a model first" }));
  if (!on && dot) dot.remove();
}
const STAGES = [
  ["process", "Start the engine process"], ["workers", "Start the tensor-parallel workers"], ["weights", "Load the weights"],
  ["drafter", "Load the drafter"], ["cache", "Allocate the KV cache"], ["graphs", "Capture CUDA graphs"],
  ["server", "Start the API server"], ["ready", "Ready"],
];
const STATE_LABEL = { cold: "Stopped", starting: "Starting", ready: "Serving", stopping: "Stopping", crashed: "Crashed" };

function engineUrl(s) { return s ? `http://${s.host === "0.0.0.0" ? location.hostname : s.host}:${s.port}/v1` : ""; }
/* The name of a drafter from its details (method from its config.json): "DSpark drafter"; never a guessed method. */
function drafterLabel(details) { return details && details.method ? `${details.method} drafter` : "drafter (method not known)"; }
function modelName(path) { const parts = (path || "").split("/"); const i = parts.findIndex((p) => p.startsWith("models--")); return i >= 0 ? parts[i].slice(8).replace(/--/g, "/") : parts.pop() || ""; }

async function refreshState() {
  try { state = await api("/api/state"); } catch (e) { setChip("crashed", "Panel unreachable", e.message); return; }
  const st = state.status, s = st.settings;
  const live = ["starting", "ready"].includes(st.state);
  setChip(st.state, STATE_LABEL[st.state] || st.state, live && s ? `${modelName(s.model)} at ${engineUrl(s)}` : st.detail || "");
  $("instance").textContent = state.instance_name || "";
  $("btn-stop").hidden = !live;
  $("btn-restart").hidden = !["ready", "crashed", "cold"].includes(st.state) || !(s || state.last_good);
  $("endpoint").textContent = s && st.state !== "cold" ? engineUrl(s) : "";
  const banner = $("banner");
  const key = JSON.stringify([st.state, st.detail, st.last_report, !!state.last_good]);
  if (banner.dataset.key !== key) {
    banner.dataset.key = key;
    if (st.state === "crashed") {
      banner.hidden = false;
      banner.className = "msg bad banner";
      banner.replaceChildren(el("span", {}, el("b", {}, "The engine stopped: "), st.detail || "",
        st.last_report ? el("span", {}, " · ", el("a", { href: `#reports/${encodeURIComponent(st.last_report)}` }, "error report")) : ""));
    } else if (st.state === "cold") {
      banner.hidden = false;
      banner.className = "msg info banner";
      banner.replaceChildren(el("span", {}, "No engine is running. ", el("a", { href: "#start" }, "Start one"),
        state.last_good ? el("span", {}, " or ", el("a", { href: "#", onclick: (e) => { e.preventDefault(); restart(); } }, "start the last good settings")) : "", "."));
    } else banner.hidden = true;
  }
  renderProblems(state.problems || []);
  renderStarting(st);
}

/* The panel's own problems (a damaged settings file kept aside, a failed automatic start, a history that is not
   stored), each with a button that removes it from the list. */
function renderProblems(list) {
  const box = $("problems");
  const key = JSON.stringify(list.map((p) => [p.key, p.text]));
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.hidden = !list.length;
  box.replaceChildren(...list.map((p) => el("div", { class: "row", "data-problem": p.key },
    el("span", { class: "grow" }, el("b", {}, "Panel problem: "), p.text),
    el("button", { type: "button", class: "btn small", onclick: async () => {
      try { await api("/api/problems/dismiss", { body: { key: p.key } }); }
      catch (e) { alert(e.message); }
      refreshState();
    } }, "Dismiss"))));
}

function setChip(kind, label, title) {
  const c = $("state");
  c.className = "status-chip " + kind;
  c.title = title || "";
  c.querySelector(".label").textContent = label;
}

async function renderStarting(st) {
  const box = $("starting");
  if (st.state !== "starting") { box.hidden = true; return; }
  box.hidden = false;
  const s = st.settings || {};
  const skip = new Set();
  if (!s.draft_model) skip.add("drafter");
  if ((s.gpus || []).length < 2) skip.add("workers");
  if (s.cuda_graphs === false) skip.add("graphs");
  const order = STAGES.filter(([k]) => !skip.has(k));
  const at = order.findIndex(([k]) => k === st.stage);
  const key = JSON.stringify([order, at, st.detail]);
  if ($("stages").dataset.key !== key) {
    $("stages").dataset.key = key;
    $("stages").replaceChildren(...order.map(([k, label], i) => el("li", { class: i < at ? "done" : i === at ? "now" : "" },
      el("span", { class: "ico", "aria-hidden": "true" }, i < at ? "✓" : i === at ? "◌" : "·"), label,
      i === at && st.detail ? el("span", { class: "muted" }, " — " + st.detail) : "")));
  }
  if (view !== "dashboard") return;
  const text = await api("/api/log?lines=40").catch((e) => `The engine log cannot be read: ${e.message}`);
  const pre = $("start-log");
  if (pre.textContent !== text) { pre.textContent = text; pre.scrollTop = pre.scrollHeight; }
}

$("btn-stop").addEventListener("click", async () => {
  if (!confirm("Stop the engine? Requests in progress end.")) return;
  await api("/api/stop", { method: "POST" }).catch((e) => alert(e.message));
  refreshState();
});
$("btn-cancel").addEventListener("click", async () => { await api("/api/stop", { method: "POST" }).catch((e) => alert(`The start was not cancelled: ${e.message}`)); refreshState(); });
$("btn-restart").addEventListener("click", () => restart());
async function restart() {
  try { await api("/api/restart", { method: "POST" }); go("dashboard"); } catch (e) { alert(e.message); }
  refreshState();
}

/* ---------- Dashboard: charts ---------- */
const COLORS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];
const css = (v) => getComputedStyle(document.body).getPropertyValue(v).trim();

function niceTicks(max, count = 4) {
  if (!(max > 0)) max = 1;
  const raw = max / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag;
  const top = Math.ceil(max / step) * step;
  const out = [];
  for (let v = 0; v <= top + step / 2; v += step) out.push(+v.toFixed(10));
  return out;
}

class LineChart {
  constructor(host, key, cfg) {
    this.cfg = cfg;
    this.legend = el("div", { class: "legend" });
    this.svg = svg("svg", { class: "chart-svg", width: "100%", height: cfg.height || 190, tabindex: 0, role: "img", "aria-label": cfg.title });
    this.table = el("div", { class: "chart-table" });
    const body = el("div", {}, cfg.sub ? el("div", { class: "chart-sub" }, cfg.sub) : "", this.legend, el("div", { class: "chart-plot" }, this.svg), this.table);
    this.card = sectionEl(`chart-${key}`, cfg.title, body, { cls: "chart", onToggle: (shut) => { if (!shut) this.draw(); } });
    host.append(this.card);
    this.hover = null;
    this.svg.addEventListener("pointermove", (e) => this.onMove(e));
    this.svg.addEventListener("pointerleave", () => { this.hover = null; this.drawHover(); });
    this.svg.addEventListener("focus", () => { if (this.hover === null && this.times.length) { this.hover = this.times.length - 1; this.drawHover(); } });
    this.svg.addEventListener("blur", () => { this.hover = null; this.drawHover(); });
    this.svg.addEventListener("keydown", (e) => {
      if (!this.times.length) return;
      if (e.key === "ArrowLeft") this.hover = Math.max(0, (this.hover ?? this.times.length) - 1);
      else if (e.key === "ArrowRight") this.hover = Math.min(this.times.length - 1, (this.hover ?? -1) + 1);
      else return;
      e.preventDefault();
      this.drawHover();
    });
    this.times = [];
    this.series = [];
  }

  update(times, series, range) {
    this.times = times;
    this.series = series;
    this.range = range;
    this.draw();
  }

  draw() {
    const { cfg, svg: s } = this;
    if (this.card.hasAttribute("data-collapsed") || !this.range) return;
    const W = Math.max(280, s.clientWidth || 440), H = cfg.height || 190;
    const m = { l: 54, r: this.series.length > 1 ? 112 : 70, t: 10, b: 22 };
    this.dims = { W, H, m };
    s.setAttribute("viewBox", `0 0 ${W} ${H}`);
    s.replaceChildren();
    const multi = this.series.length > 1;
    this.legend.replaceChildren(...(multi ? this.series.map((ser) =>
      el("span", {}, el("i", { style: `background:var(${ser.color})` }), ser.name)) : []));
    const has = this.series.some((ser) => ser.values.some((v) => v !== null && v !== undefined));
    const now = Date.now() / 1000;
    const x0 = now - this.range, x1 = now;
    this.x = (t) => m.l + ((t - x0) / (x1 - x0)) * (W - m.l - m.r);
    let ymax = cfg.yMax ?? 0;
    if (cfg.yMax === undefined) for (const ser of this.series) for (const v of ser.values) if (v > ymax) ymax = v;
    let ticks = niceTicks(ymax || cfg.yFloor || 1);
    /* The scale grows at once and shrinks only when the data use less than 60 % of it, so that it does not jump at
       each refresh while the values move near a tick. */
    const keep = this.scale && this.scale.range === this.range && ymax <= this.scale.top && ymax >= 0.6 * this.scale.top;
    if (keep) ticks = this.scale.ticks;
    const top = ticks[ticks.length - 1];
    this.scale = { range: this.range, top, ticks };
    this.top = top;
    this.y = (v) => H - m.b - (v / top) * (H - m.t - m.b);
    for (const tv of ticks) {
      const yy = this.y(tv);
      s.append(svg("line", { class: tv === 0 ? "axis-line" : "grid-line", x1: m.l, x2: W - m.r, y1: yy, y2: yy, "shape-rendering": "crispEdges" }));
      const t = svg("text", { class: "tick", x: m.l - 6, y: yy + 3.5, "text-anchor": "end" });
      t.textContent = cfg.tick ? cfg.tick(tv) : fmt.num(tv, 2);
      s.append(t);
    }
    const long = this.range > 86400;
    const nx = Math.max(2, Math.min(6, Math.floor((W - m.l - m.r) / 90)));
    for (let i = 0; i <= nx; i++) {
      const t = x0 + ((x1 - x0) * i) / nx;
      const lbl = svg("text", { class: "tick", x: this.x(t), y: H - 6, "text-anchor": i === 0 ? "start" : i === nx ? "end" : "middle" });
      lbl.textContent = fmt.time(t, long);
      s.append(lbl);
    }
    if (!has) {
      const t = svg("text", { class: "nodata", x: (m.l + W - m.r) / 2, y: (m.t + H - m.b) / 2, "text-anchor": "middle" });
      t.textContent = cfg.empty || "No data in this range";
      s.append(t);
      this.renderTable();
      return;
    }
    const ends = [];
    this.series.forEach((ser) => {
      const color = css(ser.color);
      let d = "", area = "", open = false, firstX = 0, lastX = 0, last = null;
      ser.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(v)) {
          if (open && !multi) area += `L${lastX},${this.y(0)}L${firstX},${this.y(0)}Z`;
          open = false;
          return;
        }
        const px = this.x(this.times[i]), py = this.y(Math.min(v, top));
        if (!open) { d += `M${px},${py}`; if (!multi) area += `M${px},${this.y(0)}L${px},${py}`; firstX = px; open = true; }
        else { d += `L${px},${py}`; if (!multi) area += `L${px},${py}`; }
        lastX = px;
        last = [px, py, v];
      });
      if (open && !multi) area += `L${lastX},${this.y(0)}L${firstX},${this.y(0)}Z`;
      if (!multi && area) s.append(svg("path", { d: area, fill: color, "fill-opacity": 0.1, stroke: "none" }));
      s.append(svg("path", { d, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      if (last) ends.push({ ser, color, x: last[0], y: last[1], v: last[2] });
    });
    ends.sort((a, b) => a.y - b.y);
    let prevY = -1e9;
    for (const e of ends) {
      s.append(svg("circle", { class: "dot", cx: e.x, cy: e.y, r: 4, fill: e.color }));
      if (e.y - prevY < 13) continue;
      prevY = e.y;
      const t = svg("text", { x: e.x + 8, y: e.y + 4, class: "end-label" });
      t.textContent = (multi ? e.ser.name + " " : "") + (cfg.fmt || fmt.num)(e.v);
      s.append(t);
    }
    this.hoverLayer = svg("g");
    s.append(this.hoverLayer);
    this.drawHover();
    this.renderTable();
  }

  onMove(e) {
    if (!this.times.length || !this.dims) return;
    const r = this.svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * this.dims.W;
    let best = 0, bd = Infinity;
    this.times.forEach((t, i) => { const d = Math.abs(this.x(t) - px); if (d < bd) { bd = d; best = i; } });
    this.hover = best;
    this.drawHover();
  }

  drawHover() {
    const tip = $("tooltip");
    if (!this.hoverLayer) return;
    this.hoverLayer.replaceChildren();
    if (this.hover === null || this.hover >= this.times.length) { if (tip.owner === this) tip.hidden = true; return; }
    const i = this.hover, { H, m } = this.dims, x = this.x(this.times[i]);
    this.hoverLayer.append(svg("line", { class: "cross", x1: x, x2: x, y1: m.t, y2: H - m.b }));
    const rows = [];
    for (const ser of this.series) {
      const v = ser.values[i];
      if (v !== null && v !== undefined) this.hoverLayer.append(svg("circle", { class: "dot", cx: x, cy: this.y(Math.min(v, this.top)), r: 4, fill: css(ser.color) }));
      rows.push(el("div", {}, el("i", { style: `background:var(${ser.color})` }),
        el("strong", {}, v === null || v === undefined ? "–" : (this.cfg.fmt || fmt.num)(v)), el("span", { class: "muted" }, ser.name)));
    }
    tip.replaceChildren(el("div", { class: "muted" }, new Date(this.times[i] * 1000).toLocaleString()), ...rows);
    tip.hidden = false;
    tip.owner = this;
    const r = this.svg.getBoundingClientRect();
    const cx = r.left + (x / this.dims.W) * r.width;
    const w = tip.offsetWidth || 160;
    tip.style.left = (cx + 14 + w > innerWidth ? cx - w - 14 : cx + 14) + "px";
    tip.style.top = (r.top + 10) + "px";
  }

  renderTable() {
    if (!$("show-tables").checked || !this.times.length) { this.table.replaceChildren(); return; }
    const head = el("tr", {}, el("th", {}, "Time"), ...this.series.map((s) => el("th", { class: "num" }, s.name + (this.cfg.unit ? ` (${this.cfg.unit})` : ""))));
    const body = [];
    for (let i = this.times.length - 1; i >= 0; i--) {
      body.push(el("tr", {}, el("td", {}, new Date(this.times[i] * 1000).toLocaleTimeString()),
        ...this.series.map((s) => el("td", { class: "num" }, s.values[i] === null || s.values[i] === undefined ? "–" : (this.cfg.fmt || fmt.num)(s.values[i])))));
    }
    this.table.replaceChildren(el("table", { class: "dtable auto" }, el("thead", {}, head), el("tbody", {}, ...body)));
  }
}

const RANGES = [["5 min", 300], ["15 min", 900], ["1 h", 3600], ["6 h", 21600], ["24 h", 86400], ["7 days", 604800]];
let range = +(localStorage.getItem("seventy-range") || 900);
function renderRanges() {
  $("ranges").replaceChildren(...RANGES.map(([label, secs]) => el("button", { type: "button", "aria-pressed": String(secs === range), "data-label": label,
    onclick: () => { range = secs; localStorage.setItem("seventy-range", secs); renderRanges(); refreshDashboard(true); } }, label)));
}
renderRanges();
$("show-tables").addEventListener("change", () => { localStorage.setItem("seventy-show-tables", $("show-tables").checked ? "1" : "0"); redrawCharts(); });
$("show-tables").checked = localStorage.getItem("seventy-show-tables") === "1";

const charts = {};
let hist = [];
const eng = (k) => hist.map((h) => (h.engine ? h.engine[k] ?? null : null));
const gpuSeries = (k, scale = 1) => {
  const n = Math.max(0, ...hist.map((h) => (h.gpus || []).length));
  return Array.from({ length: n }, (_, g) => ({
    name: "GPU " + g, color: COLORS[g % 8],
    values: hist.map((h) => (h.gpus && h.gpus[g] && h.gpus[g][k] !== null && h.gpus[g][k] !== undefined ? h.gpus[g][k] * scale : null)),
  }));
};
const CHARTS = [
  ["gen", { title: "Generated tokens per second", sub: "all streams together", unit: "tok/s" },
    () => [{ name: "Generated", color: COLORS[0], values: eng("gen_tps") }]],
  ["prompt", { title: "Prompt tokens per second", sub: "prompt tokens computed (prefix-cache hits excluded)", unit: "tok/s" },
    () => [{ name: "Prompt", color: COLORS[0], values: eng("prompt_tps") }]],
  ["ttft", { title: "Time to first token", sub: "median (p50) and 95th percentile (p95) of the requests in each interval", unit: "s", fmt: fmt.secs, tick: fmt.secs },
    () => [{ name: "p50", color: COLORS[0], values: eng("ttft_p50") }, { name: "p95", color: COLORS[1], values: eng("ttft_p95") }]],
  ["reqs", { title: "Requests", sub: "in the running batch and waiting for a slot", fmt: fmt.int },
    () => [{ name: "Running", color: COLORS[0], values: eng("running") }, { name: "Waiting", color: COLORS[1], values: eng("waiting") }]],
  ["kv", { title: "KV cache in use", sub: "share of the KV cache blocks", yMax: 1, fmt: fmt.pct, tick: (v) => Math.round(v * 100) + "%" },
    () => [{ name: "KV cache", color: COLORS[0], values: eng("kv_usage") }]],
  ["spec", { title: "Tokens per verify step", sub: "accepted drafts plus the target's own token", fmt: (v) => v.toFixed(2) },
    () => [{ name: "Tokens per step", color: COLORS[0], values: eng("tokens_per_step") }]],
  ["cache", { title: "Prompt tokens from the prefix cache", sub: "share of prompt tokens not computed again", yMax: 1, fmt: fmt.pct, tick: (v) => Math.round(v * 100) + "%" },
    () => [{ name: "Reused", color: COLORS[0], values: eng("cache_hit") }]],
  ["gutil", { title: "GPU utilization", yMax: 100, fmt: (v) => Math.round(v) + "%", tick: (v) => v + "%" }, () => gpuSeries("util")],
  ["gpow", { title: "GPU power", fmt: (v) => Math.round(v) + " W", tick: (v) => v + " W" }, () => gpuSeries("power")],
  ["gmem", { title: "GPU memory used", fmt: (v) => v.toFixed(1) + " GiB", tick: (v) => +v.toFixed(2) + " GiB" }, () => gpuSeries("memory_used", 1 / 2 ** 30)],
  ["gtemp", { title: "GPU temperature", fmt: (v) => Math.round(v) + " °C", tick: (v) => v + " °C" }, () => gpuSeries("temperature")],
  ["cpu", { title: "Host CPU", yMax: 100, fmt: (v) => Math.round(v) + "%", tick: (v) => v + "%" },
    () => [{ name: "CPU", color: COLORS[0], values: hist.map((h) => h.cpu ?? null) }]],
];

function redrawCharts() {
  if (view !== "dashboard") return;
  const times = hist.map((h) => h.t);
  for (const [key, cfg, fn] of CHARTS) {
    if (!charts[key]) charts[key] = new LineChart($("charts"), key, cfg);
    charts[key].update(times, fn(), range);
  }
  renderTiles();
}

let lastHistory = 0;
let histError = null;
async function refreshDashboard(force) {
  if (view !== "dashboard") return;
  const now = Date.now();
  if (!force && range > 3600 && now - lastHistory < 30000) return;
  lastHistory = now;
  const dim = force ? setTimeout(() => { for (const c of Object.values(charts)) c.card.classList.add("loading"); }, 250) : null;
  try { hist = await api(`/api/history?seconds=${range}&points=${range <= 900 ? 450 : 600}`); histError = null; }
  catch (e) { histError = e.message; }
  clearTimeout(dim);
  const box = $("dash-error");
  box.hidden = !histError;
  box.textContent = histError ? `The history cannot be read: ${histError}. The charts show the last reading that worked.` : "";
  for (const c of Object.values(charts)) c.card.classList.remove("loading");
  redrawCharts();
}

/* The dashboard tiles from the last reading. A reading that failed (last.errors) shows "not read" with no value,
   never "no engine" or 0; a GPU value that NVML cannot give is null and leaves the sum of the others unknown. */
function renderTiles() {
  const last = hist.length ? hist[hist.length - 1] : null;
  const errs = (last && last.errors) || {};
  const e = last && last.engine;
  const gpus = (last && last.gpus) || [];
  const watts = gpus.map((g) => g.power);
  const power = watts.length && watts.every((w) => typeof w === "number") ? watts.reduce((a, w) => a + w, 0) : null;
  const info = state && state.engine;
  const noEngine = histError && !last ? "not read" : errs.engine ? "metrics not read" : "no engine";
  const verify = info && info.draft ? `${info.draft_method || "drafter"} verify` : "no drafter";
  fillTiles($("tiles"), [
    ["Tokens per second", e ? fmt.num(e.gen_tps, 1) : "–", e ? `generated · prompt ${fmt.num(e.prompt_tps, 0)}` : noEngine],
    ["Requests running", e ? fmt.int(e.running) : "–", e ? `${fmt.int(e.waiting)} waiting` : ""],
    ["Time to first token", e && e.ttft_p50 !== null && e.ttft_p50 !== undefined ? fmt.secs(e.ttft_p50) : "–", e && e.ttft_p95 ? `p95 ${fmt.secs(e.ttft_p95)}` : "p50, last interval"],
    ["KV cache in use", e ? fmt.pct(e.kv_usage) : "–", info ? `${info.kv_dtype ? `${KV_LABELS[info.kv_dtype] || info.kv_dtype.toUpperCase()} · ` : ""}${fmt.num(info.kv_tokens)} tokens per GPU` : ""],
    ["Tokens per step", e && e.tokens_per_step ? e.tokens_per_step.toFixed(2) : "–", verify],
    ["Prefix cache reuse", e && e.cache_hit !== null && e.cache_hit !== undefined ? fmt.pct(e.cache_hit) : "–", "of prompt tokens"],
    ["GPU power", power !== null ? Math.round(power) + " W" : "–", errs.gpus ? "GPU readings not read" : gpus.length ? (power === null ? "not available from NVML" : `${gpus.length} GPUs`) : ""],
    ["System memory", last && typeof last.seventy_ram === "number" ? fmt.gib(last.seventy_ram) : "–", errs.seventy_ram ? "not read" : "used by seventy"],
  ]);
  renderFallbacks(info && info.fallbacks ? info.fallbacks : []);
}

/* The slower paths that the running engine reported at its start (its /info "fallbacks"), each with its reason. */
function renderFallbacks(list) {
  const box = $("fallbacks");
  const key = JSON.stringify(list);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.hidden = !list.length;
  box.replaceChildren(...list.map((text) => el("div", {}, el("b", {}, "Slower path: "), text)));
}

function fillTiles(box, tiles) {
  if (box.children.length !== tiles.length)
    box.replaceChildren(...tiles.map(() => el("div", { class: "tile" }, el("div", { class: "k" }), el("div", { class: "v" }), el("div", { class: "s" }))));
  tiles.forEach((t, i) => [...box.children[i].children].forEach((node, j) => { if (node.textContent !== t[j]) node.textContent = t[j]; }));
}

/* ---------- Dashboard: totals, the engine's counters since it started or since the last reset ---------- */
let totals = null;
let totalsError = null;
function showTotals(on) {
  $("show-totals").checked = on;
  $("totals-box").hidden = !on;
  $("btn-totals-reset").hidden = !on;
}
showTotals(localStorage.getItem("seventy-show-totals") === "1");
$("show-totals").addEventListener("change", () => {
  localStorage.setItem("seventy-show-totals", $("show-totals").checked ? "1" : "0");
  showTotals($("show-totals").checked);
  refreshTotals();
});
$("btn-totals-reset").addEventListener("click", async () => {
  try { totals = await api("/api/totals/reset", { method: "POST" }); totalsError = null; } catch (e) { alert(`The totals were not reset: ${e.message}`); return; }
  renderTotals();
  refreshDashboard(true);
});
async function refreshTotals() {
  if (!$("show-totals").checked) return;
  try { totals = await api("/api/totals"); totalsError = null; } catch (e) { totals = null; totalsError = e.message; }
  renderTotals();
}
function renderTotals() {
  const t = totals;
  const c = t ? t.totals : null;
  const when = (s) => fmt.time(s, new Date(s * 1000).toDateString() !== new Date().toDateString());
  const s = state && state.status.settings;
  const hostOff = s && (s.prefix_cache === false || s.host_cache_gib === 0);
  const restarts = state && state.status.restarts ? state.status.restarts.length : 0;
  const prompt = c ? c.computed + c.cached : 0;
  const rows = c ? c.verify_rows : 0;
  const watts = c && c.energy !== null && t.energy_from && t.t > t.energy_from ? c.energy / (t.t - t.energy_from) : null;
  const wh = c && c.energy !== null ? c.energy / 3600 : null;
  fillTiles($("totals"), [
    ["Tokens generated", c ? fmt.num(c.generated) : "–", c ? `${fmt.int(c.generated)} tokens` : totalsError ? `not read: ${totalsError}` : "no engine"],
    ["Requests", c ? fmt.int(c.requests) : "–", c ? `${fmt.int(c.aborted)} cancelled` : ""],
    ["Uptime", t ? fmt.span(t.t - t.since) : "–",
      restarts ? `${restarts} automatic restart${restarts === 1 ? "" : "s"}` : t ? `since ${when(t.since)}` : ""],
    ["Prompt computed", c ? fmt.num(c.computed) : "–", c ? `${fmt.int(c.computed)} tokens` : ""],
    ["Tokens per step", rows ? ((c.accepted + rows) / rows).toFixed(2) : "–", c ? (s && s.draft_model ? "mean of all steps" : "no drafter") : ""],
    ["Prompt from cache", c ? fmt.num(c.cached) : "–", prompt ? `${fmt.pct(c.cached / prompt)} of the prompt` : ""],
    ["GPU energy", wh === null ? "–" : wh >= 1000 ? (wh / 1000).toFixed(2) + " kWh" : Math.round(wh) + " Wh",
      watts !== null ? `mean ${Math.round(watts)} W` : c ? "no energy counter" : ""],
    ["From host memory", c ? fmt.num(c.host) : "–", hostOff ? "host cache off" : c && c.cached ? `${fmt.pct(c.host / c.cached)} of cache hits` : ""],
  ]);
}
addEventListener("resize", () => { clearTimeout(window.resizeTimer); window.resizeTimer = setTimeout(redrawCharts, 150); });

PAGES.dashboard = {
  show() { refreshDashboard(true); refreshTotals(); },
  tick() { refreshDashboard(false); refreshTotals(); },
};

/* ---------- Log ---------- */
async function loadLog() {
  const text = await api("/api/log?lines=1000").catch((e) => `The engine log cannot be read: ${e.message}`);
  const pre = $("log");
  const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  if (pre.textContent === (text || "No engine log yet.")) return;
  pre.textContent = text || "No engine log yet.";
  if ($("log-follow").checked && atEnd) pre.scrollTop = pre.scrollHeight;
}
PAGES.log = {
  show() { loadLog(); },
  tick() { if ($("log-follow").checked) loadLog(); },
};

/* ---------- Error reports ---------- */
async function loadReports(open) {
  let list;
  try { list = await api("/api/reports"); }
  catch (e) { $("reports").replaceChildren(el("div", { class: "msg bad" }, `The error reports cannot be read: ${e.message}`)); $("report-card").hidden = true; return; }
  $("reports").replaceChildren(list.length ? el("table", { class: "dtable auto list" },
    el("thead", {}, el("tr", {}, el("th", {}, "Time"), el("th", {}, "Reason"), el("th", {}, "Stage"))),
    el("tbody", {}, ...list.map((r) => el("tr", {}, el("td", {}, el("a", { href: `#reports/${encodeURIComponent(r.name)}` }, r.time ? new Date(r.time * 1000).toLocaleString() : r.name)),
      el("td", { class: r.error ? "bad-ink" : null }, r.error || r.reason || ""), el("td", {}, r.stage || ""))))) : el("div", { class: "field-note" }, "No error reports."));
  if (open) openReport(open);
  else $("report-card").hidden = true;
}
async function openReport(name) {
  let r;
  try { r = await api("/api/reports/" + encodeURIComponent(name)); } catch (e) { r = { name, error: e.message }; }
  $("report-card").hidden = false;
  if (r.error) {
    $("report-title").textContent = name;
    $("report-meta").textContent = `This report cannot be read: ${r.error}`;
    $("report-log").textContent = "";
    return;
  }
  $("report-title").textContent = r.reason || name;
  $("report-meta").textContent = `${new Date(r.time * 1000).toLocaleString()} · run ${r.run} · stage ${r.stage || "?"} · exit code ${r.exit_code ?? "?"}`;
  $("report-log").textContent = r.log_tail || "";
}
PAGES.reports = { show(args) { loadReports(args[0]); } };

/* ---------- Settings ---------- */
/* The machine's facts (GPUs, driver, CPU, RAM, disk, NVLink links), which the Start page showed before. */
function renderMachine(inv) {
  if (!inv || inv.error) { $("machine").replaceChildren(el("div", { class: "msg bad" }, inv ? inv.error : "The machine cannot be read.")); return; }
  const facts = el("dl", { class: "facts-grid" }, el("dt", {}, "Version"), el("dd", {}, `seventy ${state ? state.version : ""}`),
    el("dt", {}, "GPUs"), el("dd", {}, inv.gpus.length ? `${inv.gpus.length} × ${inv.gpus[0].name}` : "none found"),
    el("dt", {}, "Driver"), el("dd", {}, inv.driver),
    el("dt", {}, "CPU"), el("dd", {}, `${inv.cpu} (${inv.cpu_threads} threads)`),
    el("dt", {}, "RAM"), el("dd", {}, `${fmt.gib(inv.ram_available)} free of ${fmt.gib(inv.ram_total)}`),
    el("dt", {}, "Disk"), el("dd", {}, `${fmt.gib(inv.disk_free)} free`));
  const ids = inv.gpus.map((g) => g.id);
  const links = ids.length > 1 ? el("table", { class: "dtable auto links" },
    el("thead", {}, el("tr", {}, el("th", {}, "NVLink"), ...ids.map((i) => el("th", { class: "num" }, "GPU " + i)))),
    el("tbody", {}, ...inv.gpus.map((g) => el("tr", {}, el("th", {}, "GPU " + g.id), ...ids.map((j) => el("td", { class: "num" }, j === g.id ? "–" : g.links ? String(g.links[j] || 0) : "?")))))) : "";
  const unknown = inv.gpus.filter((g) => !g.links).map((g) => g.id);
  const note = unknown.length ? `The links of GPU ${unknown.join(", ")} cannot be read.` : "";
  $("machine").replaceChildren(facts, links, note ? el("div", { class: "field-note bad-ink" }, note) : "");
}
/* The download source: two pills and the address field, always shown; the field is disabled unless "Custom mirror" is
   selected, so that no click moves the page. A click selects at once; Save keeps the choice. */
const SOURCE_PILLS = [["huggingface", "Hugging Face"], ["custom", "Custom mirror"]];
let downloadSource = "huggingface";
Object.assign(TIPS, {
  source: ["Download source", "Where the panel finds and downloads models. A custom mirror is a server on your network that answers as Hugging Face does."],
  autostarts: ["Automatic starts", "Both switches start the last engine that worked. After a crash, the panel restarts it at most 3 times in 10 minutes."],
  checkheaders: ["Read model headers on check", "A Hub check reads the file headers of each build, a few MB per build and never the weights, to show what fits on these GPUs."],
  refreshrec: ["Refresh recommended model headers", "Checks the Hub for newer versions of the recommended models and reads only their headers to update their fit."],
  gpusize: ["GPU size", "The panel and the engine use at most this much memory of each GPU. Whole GPU uses all of it."],
});
/* The GPU size of the Settings page: a slider from 2 GiB to the smallest GPU's own size (its right end: the whole
   GPU, saved as none). seventy panel --gpu-memory sets it instead: the slider is then off and shows that size. */
let gpuSize = null, gpuSizeFixed = null, gpuSizeMax = 32;
function renderGpuSize() {
  const fixed = gpuSizeFixed !== null && gpuSizeFixed !== undefined;
  $("s-gpusize").replaceChildren(sliderEl({ key: "gpusize", label: "GPU size", min: 2, max: gpuSizeMax, step: 1, value: fixed ? Math.min(gpuSizeFixed, gpuSizeMax) : gpuSize,
    ends: { max: "Whole GPU" }, format: (v) => `${v} GiB`, disabled: fixed, onInput: (v) => { gpuSize = v; } }));
  $("s-gpusize-label").querySelector("button.tip").dataset.note = fixed ? `It is set to ${gpuSizeFixed} GiB when the panel starts.` : "";
}
function renderSource() {
  $("s-source").replaceChildren(pillsEl(SOURCE_PILLS, downloadSource, (v) => { downloadSource = v; renderSource(); if (v === "custom") $("s-endpoint").focus(); }, "Download source", { "aria-labelledby": "s-source-label" }));
  $("s-endpoint").disabled = downloadSource !== "custom";
}
async function loadSettings() {
  let p;
  try { p = await api("/api/prefs"); }
  catch (e) { $("s-saved").classList.add("bad-ink"); $("s-saved").textContent = `The settings cannot be read: ${e.message}.`; return; }
  const inv = await api("/api/inventory").catch((e) => ({ error: `The machine cannot be read: ${e.message}` }));
  $("s-name").value = p.instance_name || "";
  $("s-endpoint").value = p.hf_endpoint || "";
  downloadSource = p.download_source === "custom" ? "custom" : "huggingface";
  renderSource();
  $("s-autostart").checked = !!p.autostart;
  $("s-restart").checked = !!p.auto_restart;
  $("s-headers").checked = p.check_headers !== false;
  const sizes = ((inv && inv.gpus) || []).map((g) => (g.memory_physical || g.memory_total) / 2 ** 30);
  gpuSizeMax = sizes.length ? Math.max(3, Math.floor(Math.min(...sizes))) : 32;
  gpuSize = p.gpu_size && p.gpu_size < gpuSizeMax ? p.gpu_size : null;
  gpuSizeFixed = p.gpu_size_fixed ?? null;
  renderGpuSize();
  renderMachine(inv);
}
$("btn-save").addEventListener("click", async () => {
  const saved = $("s-saved"), btn = $("btn-save");
  saved.classList.remove("bad-ink");
  btn.disabled = true;
  saved.replaceChildren(busyEl("Saving…"));
  try {
    await api("/api/prefs", { body: { instance_name: $("s-name").value, download_source: downloadSource, hf_endpoint: $("s-endpoint").value.trim(), autostart: $("s-autostart").checked, auto_restart: $("s-restart").checked, check_headers: $("s-headers").checked,
      ...(gpuSizeFixed === null ? { gpu_size: gpuSize } : {}) } });
  } catch (e) {
    saved.classList.add("bad-ink");
    saved.textContent = `Not saved: ${e.message}.`;
    if (downloadSource === "custom") $("s-endpoint").focus();
    return;
  } finally { btn.disabled = false; }
  saved.textContent = "Saved.";
  setTimeout(() => (saved.textContent = ""), 2000);
  refreshState();
});
/* Refresh recommended model headers: the user's click runs it (POST /api/catalog/refresh); a spinner while it runs. */
$("btn-refresh").addEventListener("click", async () => {
  const btn = $("btn-refresh"), out = $("s-refresh");
  btn.disabled = true;
  out.classList.remove("bad-ink");
  out.replaceChildren(busyEl("Refreshing…"));
  try {
    const r = await api("/api/catalog/refresh", { body: {} });
    out.textContent = r.refreshed.length ? `${r.refreshed.length} of ${r.checked} refreshed.` : `All ${r.checked} are up to date.`;
    if (r.failed.length) { out.classList.add("bad-ink"); out.textContent += ` ${r.failed.length} could not be checked.`; }
    if (typeof MODELS !== "undefined") MODELS.catalog = null;
  } catch (e) {
    out.classList.add("bad-ink");
    out.textContent = `Not refreshed: ${e.message}.`;
  } finally { btn.disabled = false; }
});
/* Settings opens at one item with #settings/ITEM (headers: Read model headers on check). */
PAGES.settings = {
  async show(args) {
    await loadSettings();
    const item = { headers: "s-headers" }[args && args[0]];
    if (item) { $(item).scrollIntoView({ block: "center" }); $(item).focus(); }
  },
};

/* ---------- boot and the refresh loop ---------- */
async function tick() {
  await refreshState();
  const page = PAGES[view];
  if (page && page.tick) page.tick();
}
document.addEventListener("DOMContentLoaded", async () => {
  await refreshState();
  showPage();
  if (view !== "start" && view !== "models") api("/api/models").then((list) => setNoModel(!list.some((m) => m.kind === "target" && m.ok))).catch((e) => console.warn(`the model list cannot be read (${e.message}); the Start tab shows no "no model" mark`));
  setInterval(tick, 2000);
});
