"use strict";
/* The Models page: Recommended (by family tab), Installed, and Find and import (check a Hub repository, check and
   add a folder, search the Hub). All three tabs use one table: the model and build, its size, one column for each
   GPU count of this machine (the plan of an installed model, the estimate of a build that is not on the machine)
   and an action. */

const MODELS = {
  tab: "recommended", family: null, instFamily: "all",
  catalog: null, list: null, inv: null, prefs: null, downloads: [], confirm: null, removePlans: {}, removeMode: "list", tables: {},
  notice: null, removing: false, readErrors: {},
  plans: {}, errors: {}, checking: {}, updates: {}, loraBusy: {},
  find: { view: null, check: null, checkRepo: "", folder: null, folderPath: "", search: null, query: "", busy: null, error: null },
};

const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");
const sentence = (s) => (s ? cap(s).replace(/\.?$/, ".") : "");

function gpuCount() { return Math.max(1, Math.min(8, (MODELS.inv && MODELS.inv.gpus.length) || 4)); }

/* One cell of a GPU column, from a row of /api/models/plans or of the catalog (shipped facts). */
function fitCell(row) {
  if (!row || !row.state && MODELS.readErrors.plans) return el("span", { class: "cell no", title: `The plans cannot be read: ${MODELS.readErrors.plans}` }, "not read");
  if (!row.state) return el("span", { class: "cell na", title: "Planning…" }, spinEl());
  const kind = ["split", "unknown"].includes(row.state) ? "na" : row.state;
  const tokens = row.tokens ? `${fmt.short(row.tokens)} tokens` : "";
  const text = ["yes", "tight", "ram"].includes(row.state) ? tokens || "Fits" : row.state === "no" ? "No" : row.state === "unknown" ? "?" : "–";
  const words = { yes: "Fits", tight: "Fits, with little room", ram: "Fits", no: "Does not fit", split: "Does not run on this count", unknown: "Not known yet", na: "" }[row.state] || "";
  const title = [words + (row.tokens ? `: ${fmt.int(row.tokens)} tokens of conversation memory` : ""), row.note ? cap(row.note.split("; ")[0]) : ""].filter(Boolean).join(". ") + ".";
  return el("span", { class: `cell ${kind}`, title }, text);
}
function fitPips(rows) {
  return el("span", { class: "pips", role: "img", "aria-label": rows.map((r) => `${r.gpus} GPU${r.gpus > 1 ? "s" : ""}: ${r.state}`).join(". ") },
    ...rows.map((r) => el("span", { class: `pip ${["split", "unknown"].includes(r.state) ? "na" : r.state}`, title: r.note || "" }, String(r.gpus))));
}

/* The host-memory cell of a build: what the GPU counts that run it need in host memory (n-gram tables, experts in
   host memory, the smallest prefix cache in host memory), the least of them against the free host memory
   (planner.host_fit). "loading": the plan is not there yet; null: no GPU count runs the build. */
const HOST_WORDS = { yes: "Fits in the free host memory", tight: "Fits, with little host memory left for the rest", no: "Needs more host memory than is free" };
function hostText(h) { return h.most - h.least > 2 ** 30 ? `${fmt.gib(h.least)} to ${fmt.gib(h.most)}` : fmt.gib(h.most); }
function hostCell(h) {
  if (h === "loading") return MODELS.readErrors.plans ? el("span", { class: "cell no", title: `The plans cannot be read: ${MODELS.readErrors.plans}` }, "not read") : el("span", { class: "cell na", title: "Planning…" }, spinEl());
  if (h === "unknown") return el("span", { class: "cell na", title: "Not known without the headers of its files." }, "–");
  if (!h) return el("span", { class: "cell na", title: "No GPU count of this machine runs the build." }, "–");
  const text = hostText(h);
  const counts = h.rows.map((r) => `${r.gpus} GPU${r.gpus > 1 ? "s" : ""} ${fmt.gib(r.host)}`).join(", ");
  const head = h.state ? `${HOST_WORDS[h.state]}: ${fmt.gib(h.ram_available)} free.` : "";
  return el("span", { class: `cell ${h.state || "na"}`, title: [head, counts ? `${counts}.` : ""].filter(Boolean).join(" ") }, text);
}

/* Every tab of the Models page has the same columns: name, size, one per GPU count, host memory, actions. A Hub
   check made with Read model headers on check off shows one quiet link over the GPU and host-memory columns
   (fitOffLink) instead of fit cells. */
const hostColumn = true;
function fitCount() { return gpuCount(); }
function fitOffLink() {
  return el("button", { class: "btn link quiet", type: "button", "data-key": "header-reads-off", onclick: () => go("settings/headers") },
    "Turn On header reads to see fit");
}
function colCount() { return fitCount() + 3 + (hostColumn ? 1 : 0); }
function colClasses() { return ["col-name", "col-size", ...Array(fitCount()).fill("col-gpu"), ...(hostColumn ? ["col-host"] : []), "col-act"]; }
Object.assign(TIPS, {
  hostcol: ["Host memory", "What the build needs in host memory besides the GPUs. Green fits easily, amber fits with little room left."],
  findcheck: ["Check a Hub repository", "Checks a model on the Hub and shows what fits. Nothing is downloaded."],
  findfolder: ["Import a folder", "Adds a model folder, or a folder of them, from this machine. Nothing is copied."],
  findsearch: ["Search the Hub", "Finds text models by name, most downloaded first."],
});
function modelsTable(rows, label) {
  const n = fitCount();
  return el("div", { class: "dtable-wrap" }, el("table", { class: "dtable", "aria-label": label },
    el("colgroup", {}, ...colClasses().map((c) => el("col", { class: c }))),
    el("thead", {}, el("tr", {}, el("th", {}, "Model and build"), el("th", { class: "c-size" }, "Size"),
      ...Array.from({ length: n }, (_, i) => el("th", { class: "c-gpu" }, `${i + 1} GPU${i ? "s" : ""}`)),
      hostColumn ? el("th", { class: "c-host" }, "Host memory ", tipButton("hostcol", "Host memory")) : "", el("th", { class: "c-act" }, ""))),
    el("tbody", {}, ...rows)));
}
function groupRow(name, sub, extra) {
  return el("tr", { class: "group" }, el("td", { colspan: String(colCount()) }, el("span", { class: "gname" }, name), sub ? el("span", { class: "gsub" }, sub) : "", extra || ""));
}
/* One row of the table. o: name, tags, repo, about, size, rows (one per GPU count), span (text over the GPU
   columns instead), host (the host-memory cell: hostCell's argument; undefined leaves it empty), action, sub (an
   add-on of the model above), bad, extra (more lines under the name). */
function itemRow(o) {
  const n = fitCount();
  return el("tr", { class: [o.sub ? "sub" : "", o.bad ? "bad" : "", o.picked ? "picked" : ""].filter(Boolean).join(" ") },
    el("td", {}, el("div", { class: "iname" }, o.name, ...(o.tags || [])), o.repo ? el("div", { class: "irepo" }, o.repo) : "",
      o.about ? el("div", { class: "iabout" }, o.about) : "", ...(o.extra || []),
      o.rows ? el("div", { class: "phone-fit" }, el("span", { class: "xsmall" }, o.size || ""), fitPips(o.rows),
        hostColumn && o.host && typeof o.host === "object" ? el("span", { class: "xsmall" }, `host memory ${hostText(o.host)}`) : "") : ""),
    el("td", { class: "c-size" }, o.size || ""),
    ...(o.fitNote ? [el("td", { class: "c-gpu fit-note", colspan: String(n + (hostColumn ? 1 : 0)) }, o.fitNote)]
      : [...(o.span !== undefined || !o.rows ? [el("td", { class: "c-gpu", colspan: String(n) }, el("span", { class: "cell na span" }, o.span || ""))]
        : o.rows.map((r) => el("td", { class: "c-gpu" }, fitCell(r)))),
      hostColumn ? el("td", { class: "c-host" }, o.host === undefined ? "" : hostCell(o.host)) : ""]),
    el("td", { class: "c-act" }, o.action || ""));
}
function fitLegend() {
  return el("span", { class: "legend-fit" }, el("span", { class: "cell yes" }, "Fits"), "on that many GPUs",
    el("span", { class: "cell tight" }, "Fits"), "with little room", el("span", { class: "cell no" }, "No"), "does not fit");
}
function emptyBlock(title, text, actions) {
  return el("tr", { class: "empty-row" }, el("td", { colspan: String(colCount()) }, el("div", { class: "empty" }, el("h2", {}, title), el("p", {}, text), actions ? el("div", { class: "row" }, ...actions) : "")));
}

/* ---------- facts of a model in one line ---------- */
const WEIGHT_NAMES = { nvfp4: "NVFP4", modelopt: "NVFP4", mxfp4: "MXFP4 experts, the rest BF16", bf16: "BF16", fp16: "FP16", fp8: "FP8", gguf: "GGUF" };
function mediaWords(d) {
  return d.vision ? (d.video === false ? "text and images" : "text, images and video") : "text";
}
function aboutTarget(d) {
  const parts = [];
  if (d.weights) parts.push(`${WEIGHT_NAMES[d.weights] || d.weights} weights`);
  parts.push(d.moe ? `${d.experts} experts, ${d.experts_per_token} per token` : "dense");
  parts.push(mediaWords(d));
  if (d.max_context) parts.push(`up to ${fmt.short(d.max_context)} tokens per conversation`);
  if (d.mtp === true) parts.push(d.mtp_file ? `its own ${(d.mtp_name || "MTP drafter file").replace(/ \(.*\)$/, "")}` : "MTP layer");
  return sentence(parts.join(", "));
}
/* A Hub check's LoRA adapter repository: its base model and rank, from its adapter_config.json. */
function aboutRemoteAdapter(d) {
  return sentence(`LoRA adapter${d.base ? ` for ${d.base}` : ""}${d.rank ? `, rank ${d.rank}` : ""}`);
}
function aboutAdapter(d, list) {
  const names = (d.targets || []).map((p) => modelName((list.find((m) => m.path === p) || { name: p }).name));
  return sentence(`LoRA adapter, ${names.length ? `fits ${names.join(", ")}` : "fits no model on this machine"}`);
}
function aboutDrafter(d, list) {
  const names = (d.targets || []).map((p) => modelName((list.find((m) => m.path === p) || { name: p }).name));
  const what = `${drafterLabel(d)}, ${d.drafts ? `${d.drafts} drafts per step` : `block of ${d.block_size}`}`;
  return sentence(`${what}, ${d.targets ? (names.length ? `fits ${names.join(", ")}` : "fits no model on this machine") : d.base ? `for ${d.base}` : ""}`);
}

/* ---------- loading ---------- */
/* A request of the page that failed: its error under the tabs (MODELS.readErrors[what]) until it works again. */
function readError(what, e) {
  if (e) MODELS.readErrors[what] = e.message; else delete MODELS.readErrors[what];
}
async function loadModelsPage(full) {
  const want = [api("/api/downloads").then((d) => { readError("downloads"); return d; }).catch((e) => { readError("downloads", e); return MODELS.downloads; })];
  if (full || !MODELS.catalog) want.push(api("/api/models").then(async (list) => [await api("/api/catalog"), list]), api("/api/inventory"), api("/api/prefs"));
  let downloads, pair, inv, prefs;
  try { [downloads, pair, inv, prefs] = await Promise.all(want); readError("page"); }
  catch (e) {
    if (!MODELS.catalog) { $("page-models").replaceChildren(pageHead("Models"), el("div", { class: "msg bad" }, `The panel cannot read the models, the catalog or the GPUs: ${e.message}`)); return; }
    readError("page", e); renderModels(); return;
  }
  const [catalog, list] = pair || [];
  MODELS.downloads = downloads;
  if (catalog) {
    Object.assign(MODELS, { catalog, list, inv, prefs });
    MODELS.family = MODELS.family || catalog.tabs[0].tab;
    setNoModel(!list.some((m) => m.kind === "target" && m.ok));
    renderModels();
    const paths = list.filter((m) => m.kind === "target" && m.ok).map((m) => m.path);
    if (paths.length) {
      try { Object.assign(MODELS.plans, await api("/api/models/plans", { body: { paths } })); readError("plans"); } catch (e) { readError("plans", e); }
    }
  }
  renderModels();
}

const fitKey = (e) => `${e.repo}|${e.variant || ""}`;
function downloadOf(repo, variant) {
  return MODELS.downloads.filter((d) => d.repo === repo && (!variant || (d.gguf && d.gguf.variant === variant) || d.file === variant)).slice(-1)[0];
}

/* ---------- downloads ---------- */
function watchCheck(id, onStep) {
  let busy = true;
  (async () => {
    while (busy) {
      await new Promise((r) => setTimeout(r, 400));
      const p = await api(`/api/models/check-progress?id=${id}`).catch((e) => ({ error: e.message }));
      if (busy) onStep(p);
    }
  })();
  return () => { busy = false; };
}
async function startDownload(key, body, btn) {
  const id = Math.random().toString(36).slice(2);
  if (btn) { btn.disabled = true; btn.replaceChildren(spinEl(), "Checking…"); }
  const stop = watchCheck(id, (p) => { if (btn && p && p.error) btn.replaceChildren(spinEl(), "Checking (progress not read)"); else if (btn && p && p.total) btn.replaceChildren(spinEl(), `Checking ${p.done} of ${p.total}`); });
  delete MODELS.errors[key];
  try { await api("/api/downloads", { body: { ...body, check_id: id } }); }
  catch (e) { MODELS.errors[key] = e.message; }
  finally { stop(); }
  await loadModelsPage(false);
}
/* What a queued download waits for: another download of the same repository, which runs first. */
function queuedText(d) {
  const ahead = MODELS.downloads.find((x) => x.id === d.after);
  return `Queued: starts after ${ahead && ahead.gguf ? ahead.gguf.variant : ahead && ahead.file ? ahead.file : "the download of this repository"}`;
}
function downloadAction(key, entry, size, body) {
  const d = downloadOf(entry.repo, entry.variant);
  if (d && d.state === "queued" && d.after) return el("div", { class: "dl-progress" }, el("div", { class: "xsmall ink2", title: "One download of a repository runs at a time; this one waits for the other." }, queuedText(d)));
  if (d && ["queued", "running"].includes(d.state)) {
    const share = d.total ? Math.min(1, d.done / d.total) : 0;
    return el("div", { class: "dl-progress" }, el("div", { class: "xsmall ink2" }, d.total ? `${fmt.gb(d.done)} of ${fmt.gb(d.total)}` : "Starting…"),
      el("div", { class: "meter-thin" }, el("div", { style: `width:${(share * 100).toFixed(1)}%` })));
  }
  const free = MODELS.inv ? MODELS.inv.disk_free : null;
  if (free !== null && size && size > free) return el("span", { class: "badge bad", title: `Needs ${fmt.gb(size)}; the disk has ${fmt.gb(free)} free.` }, "Disk too full");
  const again = d && d.state === "failed";
  return el("button", { class: "btn small primary", type: "button", onclick: (e) => startDownload(key, body, e.currentTarget) }, again ? "Download again" : "Download");
}
function startWith(path) {
  if (typeof startWithModel === "function") startWithModel(path);
  go("start");
}

/* ---------- Recommended ---------- */
function recommendedRows() {
  const { catalog, list } = MODELS;
  const entries = catalog.entries.filter((e) => e.tab === MODELS.family);
  const groups = [];
  const builds = entries.filter((e) => !e.drafter && !e.adapter), addons = entries.filter((e) => e.drafter || e.adapter);
  for (const e of [...builds, ...addons]) {
    let g = groups.find((x) => x.model === e.model);
    if (!g) { g = { model: e.model, builds: [], addons: [] }; groups.push(g); }
    (e.drafter || e.adapter ? g.addons : g.builds).push(e);
  }
  const rows = [];
  for (const g of groups) {
    const first = g.builds[0] || g.addons[0];
    rows.push(groupRow(g.model, cap(first.kind.replace(/^for .*/, ""))));
    for (const e of g.builds) rows.push(recommendedRow(e, list));
    for (const a of g.addons) {
      const key = fitKey(a);
      const action = a.installed ? el("span", { class: "badge ok" }, "On this machine")
        : downloadAction(key, a, a.size, { repo: a.repo, ...(a.adapter ? { adapter: true } : {}) });
      rows.push(itemRow({ sub: true, name: a.label, repo: a.repo, about: sentence(a.about) + (MODELS.errors[key] ? ` ${MODELS.errors[key]}` : ""),
        size: fmt.gb(a.size), span: "with its model", action }));
    }
    if (!g.addons.length && g.builds.some((b) => /MTP/.test(b.about))) rows.push(itemRow({ sub: true, name: "Drafter", about: "MTP layer, in the model", span: "with its model" }));
  }
  return rows;
}
function recommendedRow(e, list) {
  const key = fitKey(e);
  const m = e.installed ? list.find((x) => x.path === e.path) : null;
  const plan = m ? MODELS.plans[m.path] : null;
  let rows = null;
  if (m && m.ok) rows = plan && plan.rows ? plan.rows : Array.from({ length: gpuCount() }, (_, i) => ({ gpus: i + 1 }));
  else if (e.rows) rows = e.rows.slice(0, gpuCount());
  const tags = [];
  if (e.installed) tags.push(e.ok ? el("span", { class: "badge ok" }, "On this machine") : el("span", { class: "badge bad" }, "Cannot serve"));
  const free = MODELS.inv ? MODELS.inv.disk_free : null;
  const disk = !e.installed && free !== null && e.size > free ? ` Needs ${fmt.gb(e.size)}, the disk has ${fmt.gb(free)} free.` : "";
  const err = MODELS.errors[key] ? ` ${MODELS.errors[key]}` : "";
  const download = downloadAction(key, e, e.size, { repo: e.repo, ...(e.variant ? { variant: e.variant, mtp: true } : {}) });
  const check = el("button", { class: "btn small", type: "button", title: "Reads the repository's configuration and file list from the Hub",
    onclick: () => { go("models/find"); runCheck(e.repo); } }, "Check");
  const action = e.installed ? (e.ok ? el("button", { class: "btn small", type: "button", onclick: () => startWith(e.path) }, "Start with this")
    : el("span", { class: "small muted" }, (m && m.reasons[0]) || ""))
    : rows ? download : el("span", { class: "row" }, check, download);
  const host = m && m.ok ? (plan && plan.rows ? plan.host || null : "loading") : m ? null : e.rows ? e.host || null : undefined;
  return itemRow({ name: e.label, tags, repo: e.repo + (e.variant ? ` (${e.variant})` : ""), about: sentence(e.about) + disk + err,
    size: fmt.gb(e.installed && m ? m.size : e.size), rows, span: rows ? undefined : "not known before a check", host, action });
}

/* ---------- Installed ---------- */
/* The group of an installed model on the Installed tab: the family tab of its catalog entry (by repository, or by
   the folder that a GGUF download makes), else its model family; a drafter goes with the first model that it fits. */
function familyOf(m, list) {
  const { catalog } = MODELS;
  const tabName = (tab) => (catalog.tabs.find((t) => t.tab === tab) || {}).name;
  const folder = m.path.split("/").pop();
  const entry = catalog.entries.find((e) => (e.path && e.path === m.path) || e.repo === m.name || (e.variant && folder.endsWith(`${e.repo.split("/")[1]}-${e.variant}`)));
  if (entry) return tabName(entry.tab);
  if (m.kind === "target") return (m.details && m.details.family_name) || "Other";
  if (m.kind !== "drafter" && m.kind !== "lora") return "Other";
  const t = (m.details && m.details.targets) || [];
  const first = list.find((x) => t.includes(x.path));
  return first ? familyOf(first, list) : m.kind === "lora" ? "Adapters" : "Drafters";
}
function installedRows() {
  const list = MODELS.list;
  const fams = {};
  for (const m of list) (fams[familyOf(m, list)] ||= []).push(m);
  const rows = [];
  for (const [fam, items] of Object.entries(fams)) {
    if (MODELS.instFamily !== "all" && MODELS.instFamily !== fam) continue;
    rows.push(groupRow(fam, `${items.length} item${items.length > 1 ? "s" : ""}`));
    items.sort((a, b) => (a.kind === b.kind ? a.name.localeCompare(b.name) : a.kind === "target" ? -1 : 1));
    for (const m of items) rows.push(...installedRow(m, list));
  }
  return rows;
}
/* ---------- updates of installed models ---------- */
/* "Check for updates" of a model or drafter whose Hub repository the panel knows (m.source: a folder of the Hugging
   Face cache or a GGUF build that the panel downloaded). Only a click asks the download source: for the newest
   revision and the hashes of the files that the folder holds (the cache names its files by their hashes, so no
   model file is read). An update fetches the changed files only. MODELS.updates[path]: { busy } while a request
   runs, { result } of the last check, { error }. */
function updateDownload(m) {
  return MODELS.downloads.filter((d) => d.update && (d.update.path === m.path || d.path === m.path)).slice(-1)[0];
}
async function checkUpdates(path) {
  MODELS.updates[path] = { busy: true };
  renderModels();
  try { MODELS.updates[path] = { result: await api("/api/models/check-updates", { body: { path } }) }; }
  catch (e) { MODELS.updates[path] = { error: e.message }; }
  renderModels();
}
async function runUpdate(path) {
  MODELS.updates[path] = { ...MODELS.updates[path], busy: true };
  renderModels();
  try {
    const r = await api("/api/models/update", { body: { path } });
    MODELS.updates[path] = r.state === "current" ? { result: r.check } : {};
  } catch (e) { MODELS.updates[path] = { error: e.message }; }
  await loadModelsPage(false);
}
const shortRev = (r) => (r ? r.slice(0, 7) : "unknown");
/* The tooltip of a check: per repository, the revisions and the files to fetch with their sizes. */
function updateTitle(r) {
  const lines = [];
  for (const x of r.repos) {
    const fetch = [...x.changed.map((f) => `${f.file} (${fmt.gb(f.bytes)}, changed)`), ...x.added.map((f) => `${f.file} (${fmt.gb(f.bytes)}, new)`)];
    lines.push(`${x.repo}: Hub revision ${shortRev(x.hub)}, this machine ${x.local.map(shortRev).join(", ")}; ${x.same} file${x.same === 1 ? "" : "s"} the same`
      + (fetch.length ? `; to fetch: ${fetch.join(", ")}` : "") + (x.gone.length ? `; no longer on the Hub (kept): ${x.gone.join(", ")}` : "")
      + (x.note ? `; ${x.note}` : ""));
  }
  return lines.join(". ") + ".";
}
const UPDATE_IDLE = "Compares the files on this machine with the newest files on the Hub. It downloads nothing.";
const UPDATE_NONE = "The panel knows the Hub repository only of the models that it downloaded.";
function updateControl(m) {
  const base = { class: "btn small upd", type: "button" };
  const check = () => checkUpdates(m.path);
  if (!m.source) return el("button", { ...base, disabled: true, title: UPDATE_NONE }, "Check for updates");
  const d = updateDownload(m);
  const u = MODELS.updates[m.path] || {};
  if (d && d.state === "queued" && d.after) return el("div", { class: "dl-progress upd" }, el("div", { class: "xsmall ink2", title: "One download of a repository runs at a time; this update waits for the other." }, "Update queued"));
  if (d && ["queued", "running"].includes(d.state)) {
    const share = d.total ? Math.min(1, d.done / d.total) : 0;
    return el("div", { class: "dl-progress upd", title: `Fetching ${d.update.files} changed file${d.update.files === 1 ? "" : "s"} of ${d.repo}` },
      el("div", { class: "xsmall ink2" }, d.total ? `Update: ${fmt.gb(d.done)} of ${fmt.gb(d.total)}` : "Update: starting…"),
      el("div", { class: "meter-thin" }, el("div", { style: `width:${(share * 100).toFixed(1)}%` })));
  }
  if (u.busy) return el("button", { ...base, disabled: true }, spinEl(), "Checking…");
  if (u.error) return el("button", { ...base, title: `The check failed: ${sentence(u.error)} Click to check again.`, onclick: check }, "Check again");
  if (u.result && u.result.state === "incomplete") {
    const miss = u.result.missing;
    return el("button", { ...base, disabled: true, title: `The folder lacks ${miss.length} file${miss.length === 1 ? "" : "s"} that it names (for example ${miss[0]}), so it gets no update. Download the model again.` }, "Incomplete");
  }
  if (u.result && u.result.state === "update") {
    const r = u.result;
    const why = r.blocked ? ` The update cannot start now: ${r.blocked}.` : " Click to fetch these files.";
    return el("button", { ...base, class: "btn small primary upd", disabled: r.blocked ? true : null, title: updateTitle(r) + why, onclick: () => runUpdate(m.path) },
      `Update · ${fmt.gb(r.bytes)}`);
  }
  if (u.result) return el("button", { ...base, title: `Up to date. ${updateTitle(u.result)} Click to check again.`, onclick: check }, "Up to date");
  if (d && d.state === "done") {
    const kept = d.update.kept ? ` ${sentence(d.update.kept)}` : d.update.removed ? ` ${d.update.removed} old file${d.update.removed === 1 ? "" : "s"} left the cache.` : "";
    return el("button", { ...base, title: `Updated: fetched ${d.update.fetched} file${d.update.fetched === 1 ? "" : "s"} (${fmt.gb(d.total)}).${kept} Click to check again.`, onclick: check }, "Updated");
  }
  if (d && d.state === "failed") return el("button", { ...base, title: `The update failed: ${sentence(d.error)} Click to check again.`, onclick: check }, "Update failed");
  return el("button", { ...base, title: UPDATE_IDLE, onclick: check }, "Check for updates");
}

/* The quiet lines under a model folder for the cache repositories that it links to (m.parts): the base model's
   configuration and tokenizer that a GGUF download put into the cache, an MTP file of another repository. They are a
   part of the build, not models of their own: the Installed tab has no row for them. */
function partLines(m) {
  return (m.parts || []).map((p) => {
    const files = `${p.files} file${p.files === 1 ? "" : "s"} of ${p.repo}`;
    const title = p.own ? `Remove of this build keeps these files. Remove of ${p.repo} keeps the files that this build uses.`
      : `The download of this build added these files. Remove of this build removes them too, unless another model uses them.`;
    return el("div", { class: "iabout xsmall muted", title }, p.own ? `Also uses ${files}, a model of its own on this machine.`
      : `Also uses ${files} in the Hugging Face cache (${fmt.gb(p.bytes)}${p.shared ? `, shared with ${p.shared} other model${p.shared === 1 ? "" : "s"}` : ""}).`);
  });
}
function removeButton(m) {
  return el("button", { class: "btn small danger", type: "button", "aria-expanded": String(MODELS.confirm === m.path), onclick: () => openRemove(m.path) }, "Remove");
}
function installedRow(m, list) {
  const d = m.details || {};
  const short = modelName(m.name).split("/").pop();
  const repo = m.name.includes("/") ? m.name : null;
  const rows = [];
  const saved = savedUse(m.path) ? el("span", { class: "badge acc", title: "The saved start settings use it." }, "In the saved start settings") : "";
  if (m.kind === "lora") {
    const live = engineAdapter(m);
    rows.push(itemRow({ sub: true, name: d.name || short, tags: [el("span", { class: "badge acc" }, "Adapter"), m.ok ? el("span", { class: "badge ok" }, "Ready") : el("span", { class: "badge bad" }, "Cannot serve"), saved,
      live ? el("span", { class: "badge ok", title: "The engine that runs has this adapter loaded." }, "In the engine") : ""],
      repo: m.name, about: m.ok ? aboutAdapter(d, list) : sentence(m.reasons.join(". ")),
      size: fmt.gb(m.size), span: "with its model", bad: !m.ok, extra: partLines(m),
      action: el("div", { class: "acts" }, el("span", { class: "row" }, engineAdapterButton(m, live), removeButton(m)), updateControl(m)) }));
  } else if (m.kind === "drafter") {
    rows.push(itemRow({ sub: true, name: drafterLabel(d), tags: [m.ok ? el("span", { class: "badge ok" }, "Ready") : el("span", { class: "badge bad" }, "Cannot serve"), saved],
      repo: m.name, about: m.ok ? aboutDrafter(d, list) : sentence(m.reasons.join(". ")),
      size: fmt.gb(m.size), span: "with its model", bad: !m.ok, extra: partLines(m),
      action: el("div", { class: "acts" }, el("span", { class: "row" }, removeButton(m)), updateControl(m)) }));
  } else if (!m.ok) {
    const again = repo && !MODELS.downloads.some((x) => x.repo === repo && ["queued", "running"].includes(x.state));
    rows.push(itemRow({ bad: true, name: short, tags: [el("span", { class: "badge bad" }, "Cannot serve"), saved], repo: repo || m.path,
      about: sentence(m.reasons.join(". ")), size: fmt.gb(m.size), span: "cannot start", extra: partLines(m),
      action: el("span", { class: "row" }, again ? el("button", { class: "btn small", type: "button", onclick: (e) => startDownload(m.path, { repo, force: true }, e.currentTarget) }, "Download again") : "", removeButton(m)) }));
  } else rows.push(readyRow(m, list, short, repo, saved));
  if (MODELS.confirm === m.path) rows.push(confirmRow(m, short));
  return rows;
}
/* The running engine's entry of adapter m (GET /lora-adapters of the engine: id, name, path), or null. */
function engineAdapter(m) {
  return state && state.status.state === "ready" ? (state.adapters || []).find((a) => a.path === m.path) || null : null;
}
/* Why adapter m cannot load into or unload from the engine now, or "" (it can). */
function engineAdapterBlock(m, live) {
  const run = state && state.status.state === "ready" ? state.status.settings : null;
  if (!run) return "Load and unload work while an engine runs.";
  if (!m.ok) return "This adapter cannot serve.";
  if (!live && !((m.details || {}).targets || []).includes(run.model)) return "The model of the engine that runs does not take this adapter.";
  return "";
}
/* Load adapter m into the engine that runs, or unload it (the requests that use it finish first). */
function engineAdapterButton(m, live) {
  const busy = MODELS.loraBusy[m.path], why = busy ? "" : engineAdapterBlock(m, live);
  const label = busy === "load" ? "Loading…" : busy === "unload" ? "Unloading…" : live ? "Unload from the engine" : "Load into the engine";
  return el("button", { class: "btn small", type: "button", disabled: !!busy || !!why, title: why || null,
    onclick: () => engineAdapterRun(m, live) }, label);
}
async function engineAdapterRun(m, live) {
  MODELS.loraBusy[m.path] = live ? "unload" : "load";
  renderModels();
  try {
    const r = await api(live ? "/api/lora/unload" : "/api/lora/load", { body: live ? { name: live.name } : { path: m.path } });
    if (state) state.adapters = r.adapters;
  } catch (e) { alert(`The adapter was not ${live ? "unloaded" : "loaded"}: ${e.message}`); }
  delete MODELS.loraBusy[m.path];
  renderModels();
}
/* Whether the saved start settings (or the engine that runs) use this folder as model or drafter. */
function savedUse(path) {
  const s = state && (state.last_settings || state.last_good);
  const live = state && ["starting", "ready", "stopping"].includes(state.status.state) ? state.status.settings : null;
  return [s, live].some((x) => x && (x.model === path || x.draft_model === path || (x.lora_modules || []).includes(path)));
}
async function openRemove(path) {
  if (MODELS.confirm === path) { MODELS.confirm = null; renderModels(); return; }
  MODELS.confirm = path;
  MODELS.removeMode = "list";
  MODELS.removePlans[path] = null;
  renderModels();
  try { MODELS.removePlans[path] = await api("/api/models/remove-plan", { body: { path } }); }
  catch (e) { MODELS.removePlans[path] = { blocked: e.message, actions: [] }; }
  if (MODELS.confirm === path) renderModels();
}
async function doRemove(m, label, action) {
  MODELS.removing = true;
  renderModels();
  try {
    const r = await api("/api/models/remove", { body: { path: m.path, action } });
    MODELS.notice = { kind: "ok", text: action === "unlist" ? `Removed ${label} from the list. The files stay.`
      : `Removed ${label}. Freed ${fmt.gb(r.bytes)}; the disk has ${fmt.gb(r.disk_free)} free.` };
    MODELS.confirm = null;
    START.loaded = false;
    await refreshState();
    await loadModelsPage(true);
  } catch (e) {
    MODELS.notice = { kind: "bad", text: `${label} was not removed: ${e.message}` };
  }
  MODELS.removing = false;
  renderModels();
}
function confirmRow(m, short) {
  const p = MODELS.removePlans[m.path];
  const label = m.name.includes("/") ? short : m.path.split("/").pop();
  const span = gpuCount() + 3;
  const close = el("button", { class: "btn", type: "button", onclick: () => { MODELS.confirm = null; renderModels(); } }, "Cancel");
  const box = (...kids) => el("tr", { class: "confirm" }, el("td", { colspan: String(span) }, el("div", { class: "confirm-box" }, ...kids)));
  if (!p) return box(el("p", {}, "Reading what the removal would delete…"));
  if (p.blocked) {
    return box(el("h3", {}, `${label} cannot be removed now`), el("div", { class: "msg bad" }, el("span", {}, el("b", {}, cap(p.blocked) + "."))),
      el("div", { class: "row" }, el("a", { class: "btn primary", href: "#start" }, "Open Start"), el("button", { class: "btn", type: "button", onclick: () => { MODELS.confirm = null; renderModels(); } }, "Close")));
  }
  const files = p.kind !== "folder" || MODELS.removeMode === "files";
  const action = p.kind === "folder" && MODELS.removeMode === "list" ? "unlist" : "delete";
  const freed = files ? p.bytes : 0;
  const free = MODELS.inv ? MODELS.inv.disk_free : null;
  const path = (x) => el("span", { class: "path" }, x);
  const what = p.kind === "cache" && p.keep.length ? [el("p", {}, `Deletes the files of ${p.repo} in the Hugging Face cache, except the files that other model folders link to:`), path(p.delete[0])]
    : p.kind === "cache" ? [el("p", {}, `Deletes the entry of ${p.repo} in the Hugging Face cache, with every file and snapshot in it (${p.revisions.length} revision${p.revisions.length > 1 ? "s" : ""}):`), path(p.delete[0])]
    : p.kind === "gguf" ? [el("p", {}, "Deletes the folder that the panel made for this GGUF build, and the files in the Hugging Face cache that no other model uses (its GGUF files, and the base model's configuration and tokenizer that its download put there):"), path(p.delete[0])]
      : [pillsEl([["list", "Remove from the list"], ["files", "Delete the files", p.delete_blocked ? cap(p.delete_blocked) + "." : null]], MODELS.removeMode, (v) => { MODELS.removeMode = v; renderModels(); }, "What to remove"),
        MODELS.removeMode === "list" ? el("p", {}, `seventy stops reading the folder `, path(p.unlist.folder), ` (${p.unlist.models} model${p.unlist.models === 1 ? "" : "s"}). The files stay where they are.`)
          : el("p", {}, "Deletes the folder and everything in it: ", path(p.delete[0]), ". seventy did not make this folder, so check that nothing else needs it."),
        p.delete_blocked ? el("p", { class: "small muted" }, `Delete the files is not offered: ${p.delete_blocked}.`) : ""];
  const notes = [];
  if (p.keep && p.keep.length && files) notes.push(`Stays: ${p.keep.join("; ")}.`);
  const startModel = START.base ? START.base.model : null;
  if (startModel === m.path) {
    const next = MODELS.list.find((x) => x.kind === "target" && x.ok && x.path !== m.path);
    notes.push(next ? `Start uses this model now; it then chooses ${modelName(next.name).split("/").pop()}.` : "Start uses this model now; it then has no model.");
  }
  const confirm = el("button", { class: "btn danger solid", type: "button", disabled: MODELS.removing || null, onclick: () => doRemove(m, label, action) },
    MODELS.removing ? [spinEl(), "Removing…"] : action === "unlist" ? "Remove from the list" : `Remove and free ${fmt.gb(freed)}`);
  return box(el("h3", {}, `Remove ${label}?`), ...what, ...notes.map((t) => el("p", {}, t)),
    el("p", { class: "strong ink" }, freed ? `Frees ${fmt.gb(freed)}.${free !== null ? ` The disk then has ${fmt.gb(free + freed)} free.` : ""}` : "Frees no disk space."),
    el("div", { class: "row" }, confirm, close));
}
/* " The plan uses the <drafter>." for a plan's draft_model (the MTP layer or a drafter folder of list), else "". */
function readyRow(m, list, short, repo, saved) {
  const d = m.details || {};
  const plan = MODELS.plans[m.path];
  const rows = plan && plan.rows ? plan.rows : Array.from({ length: gpuCount() }, (_, i) => ({ gpus: i + 1 }));
  return itemRow({ name: short, tags: [el("span", { class: "badge ok" }, "Ready"), saved], repo: repo || m.path,
    about: `${aboutTarget(d)}${plan && plan.drafter_error ? ` ${sentence(plan.drafter_error)}` : ""}`, size: fmt.gb(m.size), rows,
    host: plan && plan.rows ? plan.host || null : "loading", extra: partLines(m),
    action: el("div", { class: "acts" }, el("span", { class: "row" }, el("button", { class: "btn small", type: "button", onclick: () => startWith(m.path) }, "Start with this"), removeButton(m)),
      updateControl(m)) });
}

/* ---------- Find and import ---------- */
function setFind(patch) { Object.assign(MODELS.find, patch); renderModels(); }
async function runCheck(repo) {
  repo = (repo || "").trim();
  if (!repo) return;
  const id = Math.random().toString(36).slice(2);
  setFind({ view: "check", checkRepo: repo, check: null, error: null, busy: "Checking the repository…" });
  const t0 = Date.now();
  const stop = watchCheck(id, (p) => {
    MODELS.find.busy = `${(p && p.step) || "Checking the repository"}${p && p.total ? ` (${p.done} of ${p.total})` : ""}… ${Math.round((Date.now() - t0) / 1000)} s`;
    const b = $("find-busy");
    if (b) b.textContent = MODELS.find.busy;
  });
  try { setFind({ check: await api("/api/models/check-remote", { body: { repo, check_id: id } }), busy: null }); }
  catch (e) { setFind({ error: e.message, busy: null }); }
  finally { stop(); }
}
async function runFolder(path) {
  path = (path || "").trim();
  if (!path) return;
  setFind({ view: "folder", folderPath: path, folder: null, error: null, busy: "Reading the folder…" });
  try { setFind({ folder: await api("/api/models/check-folder", { body: { path } }), busy: null }); }
  catch (e) { setFind({ error: e.message, busy: null }); }
}
async function runSearch(q, publicHub) {
  q = (q || "").trim();
  if (!q) return;
  setFind({ view: "search", query: q, search: null, error: null, busy: publicHub ? "Searching the public Hub…" : "Searching the Hub…" });
  try { setFind({ search: await api(`/api/hub/search?q=${encodeURIComponent(q)}${publicHub ? "&public=true" : ""}`), busy: null }); }
  catch (e) { setFind({ error: e.message, busy: null }); }
}
async function addFolder(path) {
  const prefs = await api("/api/prefs");
  await api("/api/prefs", { body: { model_dirs: [...new Set([...(prefs.model_dirs || []), path])] } });
  MODELS.find.folder = null;
  MODELS.find.view = null;
  await loadModelsPage(true);
  go("models/installed");
}
async function removeFolder(path) {
  const prefs = await api("/api/prefs");
  await api("/api/prefs", { body: { model_dirs: (prefs.model_dirs || []).filter((d) => d !== path) } });
  await loadModelsPage(true);
}

/* The facts of the GGUF files of a repository (a GGUF repository, or the GGUF files of a mixed one). */
function ggufWhat(d) {
  const n = (d.variants || []).length;
  return [d.base_model ? `GGUF files of ${d.base_model.split("/").pop()}` : "GGUF files", d.vision ? (d.video === false ? "images" : "images and video") : "text only",
    d.mtp_file ? `${d.mtp_file.kind || "MTP"} file added by Download` : d.mtp_problem || "", tablesText(d), `${n} variant${n === 1 ? "" : "s"}`].filter(Boolean).join(", ");
}
/* The n-gram table of the GGUF variants of a repository whose split models keep their last file apart (one shared
   table serves every build): one choice for the repository (MODELS.tables[repo]), the largest, most exact table by
   default. tableChoice gives a variant's table file and its size with it; tablePills the choice, shown once. */
function tableKind(file) { return file.replace(/\.gguf$/i, "").split("-").pop(); }
function tableChoice(repo, v) {
  if (!v.tables || !v.tables.length) return { pick: null, size: v.size };
  const pick = v.tables.some((t) => t.file === MODELS.tables[repo]) ? MODELS.tables[repo] : v.table;
  const sizeOf = (f) => (v.tables.find((t) => t.file === f) || {}).size || 0;
  return { pick, size: v.size - sizeOf(v.table) + sizeOf(pick) };
}
function tablePills(repo, d) {
  const v = (d.variants || []).find((x) => !x.reasons.length && x.tables && x.tables.length > 1);
  if (!v) return [];
  return [pillsEl(v.tables.map((t) => [t.file, `${tableKind(t.file)} table · ${fmt.gb(t.size)}`]), tableChoice(repo, v).pick,
    (f) => { MODELS.tables[repo] = f; renderModels(); }, "N-gram table")];
}
/* Whether the builds of a repository take an n-gram table (once, in "What it is"). */
function tablesText(d) {
  const v = (d.variants || []).find((x) => x.tables && x.tables.length);
  return v ? "n-gram table in host memory" : "";
}
/* One row per GGUF variant that seventy reads (with its Download), and one row for the others. off: the check read
   no header (Read model headers on check off), so the rows have no fit cells. */
function variantHost(v) {
  if (!v.rows || v.rows.every((r) => r.state === "unknown")) return "unknown";
  return v.host || null;
}
function ggufVariantRows(repo, d, off) {
  const rows = [];
  const variants = (d.variants || []).slice().sort((a, b) => a.size - b.size);
  const ok = variants.filter((v) => !v.reasons.length), bad = variants.filter((v) => v.reasons.length);
  for (const v of ok) {
    const tested = MODELS.catalog.entries.some((e) => e.repo === repo && e.variant === v.name);
    const key = `${repo}|${v.name}`;
    const table = tableChoice(repo, v);
    rows.push(itemRow({ name: `GGUF ${v.name}`, tags: [tested ? el("span", { class: "badge acc" }, "Recommended") : "", v.mtp ? el("span", { class: "badge acc" }, "MTP layer") : ""],
      about: MODELS.errors[key] || "",
      size: fmt.gb(table.size), rows: off ? undefined : v.rows || undefined, span: off ? "" : v.rows ? undefined : "not known before Download",
      host: off ? undefined : variantHost(v),
      action: downloadAction(key, { repo, variant: v.name }, table.size, { repo, variant: v.name, mtp: true, ...(table.pick ? { table: table.pick } : {}) }) }));
  }
  if (bad.length) {
    const why = [...new Set(bad.map((v) => v.reasons[0]))].join(". ");
    rows.push(itemRow({ sub: true, name: `${bad.length} other variant${bad.length > 1 ? "s" : ""}`, about: `${bad.map((v) => v.name).join(", ")}: ${why}.`, span: "seventy cannot read these" }));
  }
  return rows;
}
/* The GGUF LoRA files of an adapter repository's check: one row per file, each with its own Download. */
function ggufAdapterRows(c, d) {
  return (d.files || []).map((f) => {
    const key = `${c.name}|${f.file}`;
    const ok = !f.reasons.length;
    const installed = MODELS.list.some((m) => m.kind === "lora" && m.name === c.name && (m.details || {}).file === f.file);
    const action = installed ? el("span", { class: "badge ok" }, "On this machine")
      : ok ? downloadAction(key, { repo: c.name, variant: f.file }, f.size, { repo: c.name, lora: true, file: f.file }) : "";
    return itemRow({ name: f.file, tags: [el("span", { class: "badge acc" }, "Adapter")], bad: !ok,
      about: (ok ? aboutRemoteAdapter(f) : sentence(f.reasons.join(". "))) + (MODELS.errors[key] ? ` ${MODELS.errors[key]}` : ""),
      size: fmt.gb(f.size), span: ok ? "with its model" : "cannot start", action });
  });
}
function checkRows(c) {
  const rows = [];
  const d = c.details || {};
  const badge = c.ok ? el("span", { class: "badge ok" }, "Compatible") : el("span", { class: "badge bad" }, "Cannot serve yet");
  const off = d.header_reads === false;
  rows.push(groupRow(c.name, "", badge));
  const installed = MODELS.list.find((m) => m.name === c.name);
  if (c.kind === "gguf") {
    rows.push(itemRow({ sub: true, name: "What it is", about: sentence(ggufWhat(d)) + (c.reasons.length ? ` ${sentence(c.reasons.join(". "))}` : ""), extra: tablePills(c.name, d), span: "",
      fitNote: off ? fitOffLink() : undefined }));
    rows.push(...ggufVariantRows(c.name, d, off));
    return rows;
  }
  if (c.kind === "lora" && d.format === "gguf") {
    rows.push(...ggufAdapterRows(c, d));
    return rows;
  }
  const key = c.name;
  const facts = c.kind === "drafter" ? aboutDrafter(d, MODELS.list) : c.kind === "lora" ? aboutRemoteAdapter(d) : c.kind === "target" && d.architecture ? aboutTarget(d) : "";
  const action = installed ? el("span", { class: "badge ok" }, "On this machine")
    : c.ok ? downloadAction(key, { repo: c.name }, c.size, c.kind === "lora" ? { repo: c.name, lora: true } : { repo: c.name })
      : el("button", { class: "btn small quiet", type: "button", title: "Downloads the repository although it fails the checks", onclick: (e) => startDownload(key, { repo: c.name, force: true }, e.currentTarget) }, "Download anyway");
  rows.push(itemRow({ name: c.name.split("/").pop(), repo: c.name, bad: !c.ok,
    about: (c.ok ? facts : sentence(c.reasons.join(". "))) + (MODELS.errors[key] ? ` ${MODELS.errors[key]}` : ""),
    size: c.size ? fmt.gb(c.size) : "", rows: c.kind === "target" && c.ok && d.rows && !off ? d.rows : undefined,
    host: c.kind === "target" && c.ok && !off ? (d.rows ? d.host || null : "unknown") : undefined,
    fitNote: off && c.kind === "target" ? fitOffLink() : undefined,
    span: c.kind === "drafter" || c.kind === "lora" ? "with its model" : !c.ok ? "cannot start" : d.rows ? undefined : "not known before a check", action }));
  if (d.gguf && (d.gguf.variants || []).length) {
    rows.push(itemRow({ sub: true, name: "Also GGUF files", about: sentence(ggufWhat(d.gguf)), extra: tablePills(c.name, d.gguf), span: "",
      fitNote: off && !(c.kind === "target") ? fitOffLink() : undefined }));
    rows.push(...ggufVariantRows(c.name, d.gguf, off));
  }
  return rows;
}
function folderRows(f) {
  const rows = [];
  const names = { ok: ["ok", "Compatible"], problems: ["bad", "Cannot serve yet"], added: ["acc", "Already on the page"], empty: ["warn", "No model found"],
    missing: ["bad", "Not found"], file: ["warn", "Not a folder"], denied: ["bad", "No permission"], system: ["bad", "Cannot add"] };
  const [kind, word] = names[f.state] || ["warn", f.state];
  const add = ["ok", "problems"].includes(f.state) ? el("button", { class: "btn small primary", type: "button", onclick: () => addFolder(f.path) }, "Add folder") : "";
  rows.push(groupRow(f.path, "", el("span", { class: `badge ${kind}` }, word)));
  if (f.reasons.length || !f.models.length) rows.push(itemRow({ sub: true, name: f.state === "ok" ? "Note" : "Why", about: sentence(f.reasons.join(". ")), span: "", action: f.models.length ? "" : add }));
  f.models.forEach((m, i) => {
    const d = m.details || {};
    rows.push(itemRow({ name: m.name.split("/").pop(), tags: [m.ok ? el("span", { class: "badge ok" }, m.kind === "drafter" ? "Drafter" : "Ready") : el("span", { class: "badge bad" }, "Cannot serve")],
      repo: m.path, bad: !m.ok, size: fmt.gb(m.size),
      about: m.ok ? (m.kind === "drafter" ? aboutDrafter(d, f.models) : aboutTarget(d)) : sentence(m.reasons.join(". ")),
      rows: m.kind === "target" && m.ok && d.rows ? d.rows : undefined,
      span: m.kind === "drafter" ? "with its model" : !m.ok ? "cannot start" : d.rows ? undefined : "not planned", action: i === 0 ? add : "" }));
  });
  return rows;
}
function searchRows(s) {
  const rows = [groupRow(`Search: ${MODELS.find.query}`, `${s.results.length} repositor${s.results.length === 1 ? "y" : "ies"}, most downloaded first, from ${s.endpoint}`)];
  if (!s.results.length) rows.push(itemRow({ name: "Nothing found", about: "No text model on the Hub has these words in its name. Try fewer words, or the name of the organization.", span: "" }));
  for (const r of s.results) {
    const installed = MODELS.list.some((m) => m.name === r.repo);
    const facts = [r.format ? (r.format === "gguf" ? "GGUF files" : r.format === "safetensors" ? "safetensors" : `${r.format} (another engine's format)`) : "",
      r.family ? `${r.family} family` : r.architecture ? r.architecture : r.gguf_arch ? `GGUF architecture ${r.gguf_arch}` : "",
      r.params ? `${r.params >= 1e9 ? (r.params / 1e9).toFixed(1).replace(/\.0$/, "") + "B" : Math.round(r.params / 1e6) + "M"} parameters` : "",
      `${fmt.int(r.downloads)} downloads`, r.modified ? `changed ${new Date(r.modified).toLocaleDateString([], { dateStyle: "medium" })}` : ""].filter(Boolean);
    const hint = r.likely === true ? "seventy reads this family and format" : r.likely === false ? "seventy cannot serve this format or family" : "check to know";
    rows.push(itemRow({ name: r.repo.split("/").pop(), repo: r.repo, about: sentence(facts.join(", ")),
      tags: [r.likely === true ? el("span", { class: "badge ok" }, "likely") : r.likely === false ? el("span", { class: "badge warn" }, "unlikely") : ""],
      span: installed ? "on this machine: see Installed" : hint,
      action: installed ? el("span", { class: "badge ok" }, "On this machine") : el("button", { class: "btn small", type: "button", onclick: () => runCheck(r.repo) }, "Check") }));
  }
  return rows;
}
/* The state of Read model headers on check (Settings) on the Find tab: a pill that opens Settings at that item. */
function headerReadsPill() {
  const on = !MODELS.prefs || MODELS.prefs.check_headers !== false;
  return el("div", { class: "row" }, el("button", { type: "button", class: "pill" + (on ? " on" : ""), "data-key": "header-reads",
    title: "Change it in Settings", onclick: () => go("settings/headers") }, `Header reads: ${on ? "on" : "off"}`));
}
function findPage() {
  const f = MODELS.find;
  const input = (id, value, label, placeholder, onEnter) => el("input", { id, type: "text", class: "grow", value, "aria-label": label, placeholder, spellcheck: "false", autocomplete: "off",
    onkeydown: (e) => { if (e.key === "Enter") onEnter(e.currentTarget.value); } });
  const dirs = (MODELS.prefs && MODELS.prefs.model_dirs) || [];
  const endpoint = (state && state.download_endpoint) || "https://huggingface.co";
  const boxes = el("div", { class: "cols-3 find-boxes" },
    sectionEl("f-check", el("span", { class: "row" }, "Check a Hub repository", tipButton("findcheck", "Check a Hub repository")), el("div", { class: "stack tight" },
      el("div", { class: "row" }, input("find-repo", f.checkRepo, "Repository", "owner/name", runCheck), el("button", { class: "btn primary", type: "button", disabled: f.busy ? true : null, onclick: () => runCheck($("find-repo").value) }, "Check")),
      headerReadsPill()), { collapsible: false }),
    sectionEl("f-folder", el("span", { class: "row" }, "Import a folder", tipButton("findfolder", "Import a folder")), el("div", { class: "stack tight" },
      el("div", { class: "row" }, input("find-folder", f.folderPath, "Folder", "/path/to/models", runFolder), el("button", { class: "btn", type: "button", disabled: f.busy ? true : null, onclick: () => runFolder($("find-folder").value) }, "Check")),
      dirs.length ? el("div", { class: "added-dirs" }, el("div", { class: "xsmall ink2" }, "Added folders:"),
        ...dirs.map((d) => el("div", { class: "row added-dir" }, el("span", { class: "mono grow" }, d), el("button", { class: "btn small quiet", type: "button", onclick: () => removeFolder(d), "aria-label": `Remove ${d}` }, "Remove")))) : ""), { collapsible: false }),
    sectionEl("f-search", el("span", { class: "row" }, "Search the Hub", tipButton("findsearch", "Search the Hub")), el("div", { class: "stack tight" },
      el("div", { class: "row" }, input("find-query", f.query, "Search words", "MiniCPM5", runSearch), el("button", { class: "btn", type: "button", disabled: f.busy ? true : null, onclick: () => runSearch($("find-query").value) }, "Search"))), { collapsible: false }));
  let body;
  if (f.busy) body = el("div", { class: "empty" }, el("p", { class: "busy-inline", role: "status" }, spinEl(), el("span", { id: "find-busy" }, f.busy)));
  else if (f.error) body = el("div", { class: "section-pad" }, el("div", { class: "msg bad" }, el("span", {}, el("b", {}, "It did not work. "), f.error)));
  else if (f.view === "check" && f.check) body = modelsTable(checkRows(f.check), "Check of the repository");
  else if (f.view === "folder" && f.folder) body = modelsTable(folderRows(f.folder), "Check of the folder");
  else if (f.view === "search" && f.search && f.search.error) body = el("div", { class: "section-pad stack tight" },
    el("div", { class: "msg warn" }, el("span", {}, el("b", {}, cap(f.search.error) + ". "), `${f.search.endpoint} did not answer the search (${f.search.detail}).`)),
    f.search.public ? "" : el("div", { class: "row" }, el("button", { class: "btn", type: "button", onclick: () => runSearch(f.query, true) }, "Search the public Hub (metadata only)"),
      el("span", { class: "small muted" }, "Only the names and facts of the models come from huggingface.co; checks and downloads still use your download source.")))
  else if (f.view === "search" && f.search) body = modelsTable(searchRows(f.search), "Search results");
  else body = el("div", { class: "empty" }, el("p", {}, "No result yet"));
  const c = f.view === "check" && f.check, legend = fitLegend();
  if (c && (c.details || {}).header_reads === false) { legend.style.visibility = "hidden"; legend.setAttribute("aria-hidden", "true"); }
  const out = [el("div", { class: "toolbar" }, el("span", { class: "grow" }), legend),
    boxes, sectionEl("f-result", "Result", body, { collapsible: false, flush: true })];
  const downs = MODELS.downloads.slice().reverse();
  if (downs.length) out.push(sectionEl("f-downloads", "Downloads", el("div", { class: "downloads" }, ...downs.map((d) => {
    const share = d.total ? Math.min(1, d.done / d.total) : 0;
    const label = d.state === "failed" ? "failed" : d.state === "done" ? "done" : d.state === "queued" && d.after ? queuedText(d) : d.total ? `${fmt.gb(d.done)} of ${fmt.gb(d.total)}` : d.state;
    return el("div", { class: "download" }, el("div", { class: "row" }, el("strong", { class: "grow" }, d.repo + (d.gguf ? ` (${d.gguf.variant})` : "")), el("span", { class: "small muted" }, label)),
      ["queued", "running"].includes(d.state) ? el("div", { class: "meter-thin" }, el("div", { style: `width:${(share * 100).toFixed(1)}%` })) : "",
      d.error ? el("div", { class: "small bad-ink" }, d.error) : "", d.progress_error ? el("div", { class: "small bad-ink" }, d.progress_error) : "");
  })), { meta: `${downs.filter((d) => ["queued", "running"].includes(d.state)).length} running` }));
  return out;
}

/* ---------- the page ---------- */
function renderModels() {
  const box = $("page-models");
  if (!MODELS.catalog) { box.replaceChildren(pageHead("Models", "Reading the model folders…")); return; }
  const { inv, list } = MODELS;
  const nInst = list.length;
  const mem = inv && inv.gpus.length ? [...new Set(inv.gpus.map((g) => fmt.gib(g.memory_total)))] : [];
  const sub = inv ? `Free Disk: ${fmt.gb(inv.disk_free)} · GPU Size: ${mem.join(", ")}` : "";
  const tabs = el("div", { class: "tabs-page", role: "tablist", "aria-label": "Models" },
    ...[["recommended", "Recommended"], ["installed", "Installed", nInst], ["find", "Find and import"]].map(([k, l, c]) =>
      el("button", { type: "button", role: "tab", "aria-selected": String(MODELS.tab === k), onclick: () => go(k === "recommended" ? `models/recommended/${MODELS.family}` : `models/${k}`) },
        l, c !== undefined ? el("span", { class: "count" }, String(c)) : "")));
  const out = [pageHead("Models", sub), tabs];
  const READ_WHAT = { plans: "the plans of the GPU columns", downloads: "the downloads", page: "the models, the catalog or the GPUs again (the page shows the last answer)" };
  for (const [what, err] of Object.entries(MODELS.readErrors)) out.push(el("div", { class: "msg bad notice", "data-read-error": what }, el("span", {}, `The panel cannot read ${READ_WHAT[what] || what}: ${err}`)));
  if (MODELS.tab === "recommended") {
    const fam = MODELS.catalog.tabs.find((t) => t.tab === MODELS.family) || MODELS.catalog.tabs[0];
    out.push(el("div", { class: "toolbar" }, pillsEl(MODELS.catalog.tabs.map((t) => [t.tab, t.name]), fam.tab, (v) => go(`models/recommended/${v}`), "Model family"),
      el("span", { class: "small ink2" }, fam.about), el("span", { class: "grow" }), fitLegend()));
    out.push(el("section", { class: "section flush" }, el("div", { class: "section-body" }, modelsTable(recommendedRows(), `Recommended ${fam.name} models`))));
  } else if (MODELS.tab === "installed") {
    const fams = [...new Set(list.map((m) => familyOf(m, list)))];
    if (MODELS.instFamily !== "all" && !fams.includes(MODELS.instFamily)) MODELS.instFamily = "all";
    if (MODELS.notice) out.push(el("div", { class: `msg ${MODELS.notice.kind} notice` }, el("span", {}, MODELS.notice.text),
      el("button", { class: "btn small", type: "button", onclick: () => { MODELS.notice = null; renderModels(); } }, "Close")));
    out.push(el("div", { class: "toolbar" }, pillsEl([["all", "All"], ...fams.map((f) => [f, f])], MODELS.instFamily, (v) => { MODELS.instFamily = v; renderModels(); }, "Model family"),
      el("span", { class: "grow" }), fitLegend()));
    out.push(el("section", { class: "section flush" }, el("div", { class: "section-body" }, modelsTable(list.length ? installedRows()
      : [emptyBlock("No models yet", "Models that you download or add show here, with what fits on how many GPUs.",
        [el("a", { class: "btn primary", href: `#models/recommended/${MODELS.family}` }, "Get a recommended model"), el("a", { class: "btn", href: "#models/find" }, "Find and import")])], "Models on this machine"))));
  } else out.push(...findPage());
  const focus = document.activeElement && document.activeElement.id;
  box.replaceChildren(...out);
  if (focus && $(focus) && box.contains($(focus))) $(focus).focus();
}

PAGES.models = {
  show(args, changed) {
    const [tab, family] = args;
    MODELS.tab = ["recommended", "installed", "find"].includes(tab) ? tab : MODELS.tab;
    if (family && MODELS.catalog && MODELS.catalog.tabs.some((t) => t.tab === family)) MODELS.family = family;
    else if (family) MODELS.family = family;
    if (changed || !MODELS.catalog) loadModelsPage(true); else renderModels();
  },
  tick() {
    const running = MODELS.downloads.some((d) => ["queued", "running"].includes(d.state));
    if (!running) return;
    api("/api/downloads").then((list) => {
      const done = list.some((d) => d.state === "done" && MODELS.downloads.some((o) => o.id === d.id && o.state !== "done"));
      MODELS.downloads = list;
      readError("downloads");
      if (done) loadModelsPage(true); else renderModels();
    }).catch((e) => { readError("downloads", e); renderModels(); });
  },
};
