// DocFlow reviewer screen. Plain JS, no build step. It talks to the /v1 API, or, on the public demo, replays a
// session recorded from that API (window.DOCFLOW_REPLAY = "replay/session.json"), where nothing reaches a server.
"use strict";

const REPLAY = window.DOCFLOW_REPLAY || null;
const FIELDS = [
  ["merchant", "Merchant"], ["date", "Date"], ["invoice_number", "Receipt no."], ["currency", "Currency"],
  ["subtotal", "Subtotal"], ["discount", "Discount"], ["service_charge", "Service charge"], ["tax", "Tax"],
  ["total", "Total"], ["cash", "Cash"], ["change", "Change"],
];
const AMOUNTS = ["subtotal", "discount", "service_charge", "tax", "total", "cash", "change"];
const STATUS = { auto_approved: "Auto-approved", needs_review: "Needs review", approved: "Approved", rejected: "Rejected" };

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const store = { get: (k) => localStorage.getItem("docflow." + k) || "", set: (k, v) => localStorage.setItem("docflow." + k, v) };
const state = { tab: "needs_review", current: null };

// ── Data: the live API, or a recorded session ───────────────────────────────

function liveApi() {
  async function call(path, opts = {}) {
    const headers = Object.assign({}, opts.headers);
    if (store.get("apikey")) headers["X-API-Key"] = store.get("apikey");
    const r = await fetch(path, Object.assign({}, opts, { headers }));
    if (r.status === 401) throw new Error("The server needs an API key. Add it under Settings.");
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }
  return {
    stats: () => call("/v1/stats"),
    list: (tab) => (tab === "needs_review" ? call("/v1/review-queue?limit=100") : call("/v1/documents?limit=100")),
    get: (id) => call("/v1/documents/" + encodeURIComponent(id)),
    fileUrl: async (id) => {
      const headers = store.get("apikey") ? { "X-API-Key": store.get("apikey") } : {};
      const r = await fetch("/v1/documents/" + encodeURIComponent(id) + "/file", { headers });
      if (!r.ok) return null;
      return { url: URL.createObjectURL(await r.blob()), type: r.headers.get("content-type") || "" };
    },
    upload: (file) => {
      const body = new FormData();
      body.append("file", file);
      body.append("source", "web");
      return call("/v1/documents", { method: "POST", body });
    },
    review: (id, action, reviewer, corrections, note) =>
      call("/v1/documents/" + encodeURIComponent(id) + "/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, reviewer, corrections: corrections || null, note: note || null }),
      }),
  };
}

async function replayApi(url) {
  const session = await (await fetch(url)).json();
  const docs = session.documents;
  const counts = () => {
    const c = { auto_approved: 0, needs_review: 0, approved: 0, rejected: 0 };
    docs.forEach((d) => (c[d.status] += 1));
    return Object.assign(c, { total: docs.length });
  };
  return {
    recorded: session.recorded,
    stats: async () => counts(),
    list: async (tab) => docs.filter((d) => tab === "all" || d.status === "needs_review")
      // Like the live API, only the review queue carries the reasons a document was flagged.
      .map((d) => d.status !== "needs_review" ? d
        : Object.assign({}, d, { reasons: d.issues_detail.filter((i) => i.severity === "error").map((i) => i.message) })),
    get: async (id) => docs.find((d) => d.id === id),
    fileUrl: async (id) => {
      const d = docs.find((x) => x.id === id);
      return d && d.file ? { url: d.file, type: "image/" } : null;
    },
    upload: async () => { throw new Error("Uploads need the real service. Run it locally: see the README."); },
    review: async (id, action, reviewer, corrections, note) => {
      if (action === "correct") throw new Error("Corrections are re-checked by the server, so they only work in the real service.");
      const d = docs.find((x) => x.id === id);
      d.status = action === "approve" ? "approved" : "rejected";
      d.history = d.history.concat([{ action, reviewer, changes: {}, note, at: new Date().toISOString() }]);
      return d;
    },
  };
}

// ── Rendering ────────────────────────────────────────────────────────────────

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 3200);
}

const badge = (s) => `<span class="badge ${esc(s)}">${esc(STATUS[s] || s)}</span>`;
// Totals arrive as decimal strings ("1565938.00"); show them grouped, without trailing zeros.
const amount = (v) => { const n = Number(v); return Number.isFinite(n) ? n.toLocaleString("en-US", { maximumFractionDigits: 2 }) : String(v); };
const money = (d) => (d.total ? esc((d.currency ? d.currency + " " : "") + amount(d.total)) : "<span class='sub'>no total</span>");

async function refresh() {
  const s = await api.stats();
  $("stats").innerHTML = [
    ["total", "documents"], ["auto_approved", "auto-approved"], ["needs_review", "to review"], ["approved", "approved"], ["rejected", "rejected"],
  ].map(([k, label]) => `<span class="chip"><b>${s[k] ?? 0}</b> ${label}</span>`).join("");
  $("n-review").textContent = s.needs_review ? `(${s.needs_review})` : "";
  const docs = await api.list(state.tab);
  $("docs").innerHTML = docs.length
    ? docs.map((d) => `<li data-id="${esc(d.id)}" aria-current="${d.id === state.current}">
        <span class="name">${esc(d.merchant || d.filename)}</span><span class="amt">${money(d)}</span>
        <span class="meta">${esc(d.date || d.filename)}</span><span>${badge(d.status)}</span>
        ${d.reasons && d.reasons.length ? `<span class="why">${esc(d.reasons[0])}</span>` : ""}</li>`).join("")
    : `<li class="sub">${state.tab === "needs_review" ? "Nothing waiting for review." : "No documents yet."}</li>`;
}

// The OCR text, with every extracted amount marked where it is printed, and the total marked more strongly.
function markedText(text, fields) {
  const found = AMOUNTS.map((k) => fields[k]).filter((v) => v && String(v).length >= 2);
  let html = esc(text);
  if (!found.length) return html;
  const words = [...new Set(found.map((v) => esc(v)))].sort((a, b) => b.length - a.length);
  const re = new RegExp("(?<![\\d.,])(" + words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")(?![\\d])", "g");
  const total = fields.total ? esc(fields.total) : null;
  return html.replace(re, (m) => `<mark class="${m === total ? "total" : ""}">${m}</mark>`);
}

async function open(id) {
  state.current = id;
  document.querySelectorAll("#docs li").forEach((li) => li.setAttribute("aria-current", li.dataset.id === id));
  const d = await api.get(id);
  const f = d.fields || {};
  const errors = d.issues_detail.filter((i) => i.severity === "error");
  const warnings = d.issues_detail.filter((i) => i.severity !== "error");
  const done = d.status === "approved" || d.status === "rejected";
  const latency = d.extractor === "rules" ? "under 1 ms" : (d.latency_ms / 1000).toFixed(1) + " s";
  $("detail").innerHTML = `
    <div class="head">
      <div><h1>${esc(d.merchant || d.filename)}</h1>
        <div class="sub">${esc(d.filename)} · ${esc(d.extractor)}${d.model ? " (" + esc(d.model) + ")" : ""} · ${latency} · from ${esc(d.source)}</div></div>
      <div><div class="total">${money(d)}</div><div style="text-align:right">${badge(d.status)}</div></div>
    </div>
    <div class="panes">
      <div class="card original"><h2>Original</h2><div id="original" class="sub">Loading…</div></div>
      <div class="card"><h2>Extracted</h2>
        <form class="fields" id="fields">${FIELDS.map(([k, label]) =>
          `<label for="f-${k}">${label}</label><input id="f-${k}" name="${k}" value="${esc(f[k] ?? "")}" data-was="${esc(f[k] ?? "")}" ${done ? "disabled" : ""}>`).join("")}
        </form>
        ${(f.items || []).length ? `<table class="items"><tr><th>Item</th><th>Qty</th><th class="n">Price</th></tr>${f.items.map((i) =>
          `<tr><td>${esc(i.name)}</td><td>${esc(i.quantity ?? "")}</td><td class="n">${esc(i.price ?? "")}</td></tr>`).join("")}</table>` : ""}
      </div>
    </div>
    <div class="row">
      <div class="card"><h2>Checks</h2><ul class="checks">
        ${errors.map((i) => `<li class="error"><code>${esc(i.code)}</code>${esc(i.message)}</li>`).join("")}
        ${warnings.map((i) => `<li class="warning"><code>${esc(i.code)}</code>${esc(i.message)}</li>`).join("")}
        ${errors.length ? "" : `<li class="pass">The amounts add up${d.history.some((h) => h.action === "correct") ? "" : ", and the total appears in the text"}.</li>`}
      </ul>
      <div class="review">
        <input id="note" placeholder="Note for the audit trail (optional)" ${done ? "disabled" : ""}>
        <button class="btn good" data-act="approve" ${done ? "disabled" : ""}>Approve</button>
        <button class="btn" data-act="correct" disabled>Save correction</button>
        <button class="btn bad" data-act="reject" ${done ? "disabled" : ""}>Reject</button>
      </div></div>
      <div class="card"><h2>History</h2><ul class="history">
        <li>${esc(new Date(d.created_at).toLocaleString())} · received and checked</li>
        ${d.history.map((h) => `<li>${esc(new Date(h.at).toLocaleString())} · <b>${esc(h.action)}</b> by ${esc(h.reviewer)}${
          Object.keys(h.changes || {}).length ? ": " + Object.entries(h.changes).map(([k, v]) => `${esc(k)} ${esc(v.from ?? "–")} → ${esc(v.to ?? "–")}`).join(", ") : ""}${
          h.note ? ` · “${esc(h.note)}”` : ""}</li>`).join("")}
      </ul></div>
    </div>
    <div class="card" style="margin-top:16px"><h2>Text the extractor read</h2><pre class="text">${markedText(d.text || "", f)}</pre></div>`;

  const fileUrl = await api.fileUrl(id);
  if (state.current !== id) return;
  $("original").innerHTML = !fileUrl ? "The original isn't stored on this server (set DOCFLOW_STORAGE_DIR). The text it read is below."
    : fileUrl.type.includes("pdf") ? `<iframe src="${esc(fileUrl.url)}" title="Original document" sandbox></iframe>`
    : `<img src="${esc(fileUrl.url)}" alt="The uploaded document">`;

  const fields = $("fields");
  const corrections = () => Object.fromEntries([...fields.elements].filter((el) => el.value !== el.dataset.was)
    .map((el) => [el.name, el.value.trim() === "" ? null : el.value.trim()]));
  fields.addEventListener("input", (ev) => {
    ev.target.classList.toggle("changed", ev.target.value !== ev.target.dataset.was);
    document.querySelector("[data-act=correct]").disabled = !Object.keys(corrections()).length;
  });
  document.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", async () => {
    const reviewer = store.get("reviewer");
    if (!reviewer) { toast("Add your name under Settings first; it goes in the audit trail."); openSettings(); return; }
    try {
      const out = await api.review(id, b.dataset.act, reviewer, b.dataset.act === "correct" ? corrections() : null, $("note").value);
      toast((STATUS[out.status] || out.status) + ": " + (out.merchant || out.filename));
      await refresh();
      await open(id);
    } catch (e) { toast(e.message); }
  }));
}

function openSettings() {
  const s = $("settings");
  s.hidden = !s.hidden;
  $("settings-btn").setAttribute("aria-expanded", String(!s.hidden));
  $("reviewer").value = store.get("reviewer");
  $("apikey").value = store.get("apikey");
}

async function uploadFiles(files) {
  for (const file of files) {
    toast("Reading " + file.name + "…");
    try {
      const d = await api.upload(file);
      toast((STATUS[d.status] || d.status) + ": " + (d.merchant || d.filename));
      state.tab = d.status === "needs_review" ? "needs_review" : "all";
      selectTab(state.tab);
      await refresh();
      await open(d.id);
    } catch (e) { toast(e.message); }
  }
}

function selectTab(tab) {
  state.tab = tab;
  document.querySelectorAll("[data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
}

let api;
(async function main() {
  api = REPLAY ? await replayApi(REPLAY) : liveApi();
  if (REPLAY) {
    $("mode").textContent = "replay";
    $("banner").hidden = false;
    $("banner").innerHTML = `A replay of a session recorded on ${esc(api.recorded.date)}: ${esc(api.recorded.what)} No server runs behind this page; approve and reject change only this tab. <a href="https://github.com/Arnav-Sinha01/docflow">Code and results</a>`;
    $("upload-label").classList.remove("primary");
    $("upload-label").title = "Uploads need the real service";
    if (!store.get("reviewer")) store.set("reviewer", "demo reviewer");
  }
  $("docs").addEventListener("click", (ev) => { const li = ev.target.closest("li[data-id]"); if (li) open(li.dataset.id); });
  document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => { selectTab(b.dataset.tab); refresh(); }));
  $("settings-btn").addEventListener("click", openSettings);
  $("settings").addEventListener("submit", (ev) => {
    ev.preventDefault();
    store.set("reviewer", $("reviewer").value.trim());
    store.set("apikey", $("apikey").value.trim());
    openSettings();
    toast("Saved");
    refresh().catch((e) => toast(e.message));
  });
  $("upload").addEventListener("change", (ev) => uploadFiles(ev.target.files));
  document.addEventListener("dragover", (ev) => { ev.preventDefault(); document.body.classList.add("drop"); });
  document.addEventListener("dragleave", () => document.body.classList.remove("drop"));
  document.addEventListener("drop", (ev) => { ev.preventDefault(); document.body.classList.remove("drop"); uploadFiles(ev.dataTransfer.files); });
  try {
    await refresh();
    const first = document.querySelector("#docs li[data-id]");
    if (first) open(first.dataset.id);
  } catch (e) {
    $("detail").innerHTML = `<p class="empty">${esc(e.message)}</p>`;
  }
})();
