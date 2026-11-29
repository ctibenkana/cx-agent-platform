// Acme Wallet support console. Plain modules, no framework.
// Everything shown is built with textContent (never innerHTML), so customer
// text and tool output can't inject markup.

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(node.dataset, v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === undefined || c === null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

async function api(path, options = {}) {
  const r = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `${r.status} ${r.statusText}`);
  return data;
}

// --- tooltip (any element with data-tip) -----------------------------------------
const tip = $("#tooltip");
document.addEventListener("mouseover", (e) => {
  const t = e.target.closest("[data-tip]");
  if (!t) return;
  tip.textContent = t.dataset.tip;
  tip.hidden = false;
});
document.addEventListener("mousemove", (e) => {
  if (tip.hidden) return;
  const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${e.clientY + 16}px`;
});
document.addEventListener("mouseout", (e) => {
  if (e.target.closest("[data-tip]")) tip.hidden = true;
});

// --- theme -------------------------------------------------------------------------
const THEME_KEY = "cx-theme";
function applyTheme(t) { if (t) document.documentElement.dataset.theme = t; }
try { applyTheme(localStorage.getItem(THEME_KEY)); } catch { /* storage may be blocked */ }
$("#theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  const next = dark ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore */ }
});

// --- status labels (icon + word, never colour alone) -----------------------------
const STATUS = {
  pass: { icon: "✓", label: "passed" },
  citation: { icon: "◐", label: "facts right, no citation" },
  fail: { icon: "✗", label: "failed" },
};
const statusTag = (s) => el("span", { class: `status ${s}` }, STATUS[s].icon, " ", STATUS[s].label);

// --- inspector: what happened behind one reply -----------------------------------
function renderInspector(target, turn) {
  target.replaceChildren();
  if (!turn) { target.append(el("p", { class: "muted", text: "Nothing yet." })); return; }

  const route = turn.route || [];
  if (route.length) {
    target.append(el("div", { class: "section" },
      el("h3", { text: "Who handled it" }),
      route.map((r) => el("span", { class: "chip", "data-tip": r.reason || "" },
        `${r.specialist} · ${r.how}`)),
    ));
  }

  const calls = turn.tool_calls || [];
  target.append(el("div", { class: "section" },
    el("h3", { text: `Tool calls (${calls.length})` }),
    calls.length ? calls.map((c) => el("div", { class: `call ${c.write ? "write" : ""} ${c.ok ? "" : "error"}` },
      el("div", {},
        el("strong", { class: "mono", text: c.name }), " ",
        el("span", { class: "muted small", text: `${c.write ? "write" : "read"} · ${c.ms} ms` }), " ",
        c.ok ? el("span", { class: "status pass" }, "✓ ok") : el("span", { class: "status fail" }, `✗ ${c.error || "error"}`),
      ),
      el("div", { class: "args mono", text: JSON.stringify(c.args) }),
    )) : el("p", { class: "muted small", text: "No tools used." }),
  ));

  const consulted = turn.consulted || [];
  if (consulted.length) {
    target.append(el("div", { class: "section" },
      el("h3", { text: "Help-centre sections consulted" }),
      consulted.map((s) => el("span", { class: "chip mono", text: s })),
      (turn.reply.sources || []).length
        ? el("p", { class: "small" }, "Cited by the model: ", turn.reply.sources.join(", "))
        : el("p", { class: "muted small", text: "The model cited none (small models rarely do)." }),
    ));
  }

  const held = turn.rejected || [];
  target.append(el("div", { class: "section" },
    el("h3", { text: `Drafts held back by the checks (${held.length})` }),
    held.length ? held.map((d) => el("div", { class: "held" },
      el("div", { class: "small", text: d.message }),
      d.problems.map((p) => el("div", { class: "why" }, "✗ ", p)),
    )) : el("p", { class: "muted small", text: "None: the first draft passed." }),
  ));

  target.append(el("div", { class: "section" },
    el("h3", { text: "Cost" }),
    el("div", { class: "kv" },
      "Outcome", el("span", { text: turn.reply.outcome }),
      "Model calls", el("span", { text: turn.model_calls }),
      "Tokens", el("span", { text: `${turn.input_tokens} in / ${turn.output_tokens} out` }),
      "Time", el("span", { text: `${turn.seconds.toFixed(1)} s` }),
    ),
  ));
}

function renderTurns(list, inspector, turns, initial) {
  list.replaceChildren();
  if (initial) list.append(el("div", { class: "bubble system", text: initial }));
  let last = null;
  turns.forEach((t, i) => {
    if (t.customer === "[approval decided]") {
      list.append(el("div", { class: "bubble system", text: "A human reviewer decided the approval; the agent continued." }));
    } else {
      list.append(el("div", { class: "bubble customer", text: t.customer }));
    }
    const bubble = el("div", { class: "bubble agent", tabindex: 0 },
      t.reply.message,
      el("span", { class: "meta", text: `${t.reply.outcome} · ${t.seconds.toFixed(1)} s · click for details` }));
    const select = () => {
      list.querySelectorAll(".bubble.agent").forEach((b) => b.classList.remove("selected"));
      bubble.classList.add("selected");
      renderInspector(inspector, t);
    };
    bubble.addEventListener("click", select);
    bubble.addEventListener("keydown", (e) => { if (e.key === "Enter") select(); });
    list.append(bubble);
    if (i === turns.length - 1) last = select;
  });
  if (last) last(); else renderInspector(inspector, null);
  list.scrollTop = list.scrollHeight;
}

// --- chat --------------------------------------------------------------------------
const chat = { customers: [], selected: null, id: null, turns: [], poll: null };

async function loadChat() {
  const status = await api("/api/status");
  const banner = $("#chat-unavailable");
  banner.hidden = status.live_chat;
  banner.textContent = status.reason;
  chat.live = status.live_chat;
  chat.customers = await api("/api/customers");
  const list = $("#customer-list");
  list.replaceChildren(...chat.customers.map((c) => el("li", {
    role: "option", "data-tip": c.notes || c.try,
    onclick: () => pickCustomer(c.id),
  }, el("span", { class: "id", text: c.id }), " ", el("span", { class: "muted small", text: c.scenario }))));
  updateComposer();
}

function pickCustomer(id) {
  chat.selected = chat.customers.find((c) => c.id === id);
  document.querySelectorAll("#customer-list li").forEach((li) =>
    li.setAttribute("aria-selected", li.querySelector(".id").textContent === id));
  updateComposer();
}

function updateComposer() {
  $("#start-chat").disabled = !(chat.live && chat.selected);
  const ready = Boolean(chat.id);
  $("#input").disabled = !ready;
  $("#send").disabled = !ready;
  const suggest = $("#suggest");
  suggest.hidden = !(ready && chat.selected && chat.turns.length === 0);
  if (chat.selected) suggest.textContent = `Try: “${chat.selected.try}”`;
}

$("#start-chat").addEventListener("click", async () => {
  const team = document.querySelector("input[name=mode]:checked").value === "team";
  $("#start-chat").disabled = true;
  $("#messages").replaceChildren(el("p", { class: "thinking", text: "Opening a ticket…" }));
  try {
    const c = await api("/api/chats", { method: "POST", body: { customer_id: chat.selected.id, team } });
    chat.id = c.id;
    chat.turns = [];
    $("#chat-title").textContent = `${c.customer_id} · ${team ? "team" : "single agent"}`;
    $("#chat-meta").textContent = `ticket ${c.id}`;
    renderTurns($("#messages"), $("#inspector"), [], "Chat started. Write as the customer.");
    setWaiting(null);
    history.replaceState(null, "", `#chat/${c.id}`);  // a refresh keeps the chat
  } catch (e) {
    $("#messages").replaceChildren(el("p", { class: "banner", text: e.message }));
  }
  updateComposer();
});

$("#suggest").addEventListener("click", () => { $("#input").value = chat.selected.try; $("#input").focus(); });

$("#composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#input").value.trim();
  if (!text || !chat.id) return;
  $("#input").value = "";
  $("#send").disabled = true;
  const list = $("#messages");
  list.append(el("div", { class: "bubble customer", text }), el("p", { class: "thinking", text: "The agent is working… (10–25 s)" }));
  list.scrollTop = list.scrollHeight;
  try {
    const turn = await api(`/api/chats/${chat.id}/messages`, { method: "POST", body: { text } });
    chat.turns.push(turn);
    renderTurns(list, $("#inspector"), chat.turns, "Chat started.");
    setWaiting(turn.waiting_for);
  } catch (err) {
    list.append(el("p", { class: "banner", text: err.message }));
  }
  updateComposer();
});

$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); }
});

function setWaiting(approvalId) {
  const box = $("#waiting");
  clearInterval(chat.poll);
  if (!approvalId) { box.hidden = true; return; }
  box.hidden = false;
  box.replaceChildren(
    el("strong", { text: "Paused for a human. " }),
    `Approval ${approvalId} is waiting. Open the `, el("a", { href: "#reviewer", text: "Reviewer" }),
    " tab and decide it; this chat continues by itself.",
  );
  chat.poll = setInterval(async () => {
    try {
      const r = await api(`/api/chats/${chat.id}/resume`, { method: "POST" });
      if (r.resumed) {
        chat.turns.push(r.turn);
        renderTurns($("#messages"), $("#inspector"), chat.turns, "Chat started.");
        setWaiting(r.turn.waiting_for);
      }
    } catch { /* keep polling */ }
  }, 4000);
}

async function openChat(id) {
  if (chat.id === id) return;
  try {
    const c = await api(`/api/chats/${encodeURIComponent(id)}`);
    chat.id = c.id;
    chat.turns = c.turns;
    pickCustomer(c.customer_id);
    $("#chat-title").textContent = `${c.customer_id} · ${c.team ? "team" : "single agent"}`;
    $("#chat-meta").textContent = `ticket ${c.id}`;
    renderTurns($("#messages"), $("#inspector"), chat.turns, "Chat started.");
    setWaiting(c.waiting_for);
  } catch (e) {
    $("#messages").replaceChildren(el("p", { class: "banner", text: `${e.message} (chats live only as long as the console runs)` }));
  }
  updateComposer();
}

// --- reviewer ---------------------------------------------------------------------
async function loadQueue() {
  const box = $("#queue");
  let items;
  try { items = await api("/api/approvals"); } catch (e) {
    box.replaceChildren(el("p", { class: "banner", text: e.message })); return;
  }
  const count = $("#queue-count");
  count.hidden = !items.length;
  count.textContent = items.length;
  if (!items.length) { box.replaceChildren(el("p", { class: "muted", text: "Nothing waiting for review." })); return; }
  box.replaceChildren(el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {}, ["Request", "Customer", "What", "Why (from the agent)", "Decision"].map((h) => el("th", { text: h })))),
    el("tbody", {}, items.map((a) => {
      const note = el("input", { type: "text", placeholder: "Note (internal, required)", "aria-label": "Reviewer note" });
      const decide = async (approve) => {
        try {
          await api(`/api/approvals/${a.id}/decision`, { method: "POST", body: { approve, note: note.value || (approve ? "Approved." : "Not approved.") } });
          loadQueue();
        } catch (e) { alert(e.message); }
      };
      return el("tr", {},
        el("td", { class: "mono", text: a.id }),
        el("td", { text: a.customer_id }),
        el("td", {}, el("span", { class: "mono", text: a.action }), el("div", { class: "muted small", text: JSON.stringify(a.params) })),
        el("td", { class: "small", text: a.reason }),
        el("td", {}, note, " ",
          el("button", { type: "button", class: "small", onclick: () => decide(true), text: "Approve" }), " ",
          el("button", { type: "button", class: "small danger", onclick: () => decide(false), text: "Reject" })),
      );
    })),
  )));
}
$("#refresh-queue").addEventListener("click", loadQueue);

// --- results ------------------------------------------------------------------------
const results = { runs: [], step: 5 };
const STEP_NAMES = { 3: "Step 3 · one agent", 4: "Step 4 · retrieval setups", 5: "Step 5 · team vs single" };

function meter(value, max, label, tipText) {
  const pct = max ? Math.round((value / max) * 100) : 0;
  return el("div", { class: "meter", "data-tip": tipText },
    el("div", { class: "track" }, el("div", { class: "fill", style: `width:${pct}%` })),
    el("span", { class: "val", text: label }));
}

function setupText(r) {
  if (r.step === 3) return "procedures prompt";
  return [r.team ? "team" : "single agent", r.knowledge ? "help centre" : "no help centre",
    r.auto_retrieve ? "auto-retrieval" : null, r.prompt === "rag" ? "slim prompt" : null].filter(Boolean).join(" · ");
}

async function loadResults() {
  results.runs = await api("/api/runs");
  const steps = [...new Set(results.runs.map((r) => r.step))];
  $("#step-filter").replaceChildren(...steps.map((s) => el("button", {
    type: "button", class: "small", "aria-pressed": String(s === results.step),
    onclick: () => { results.step = s; drawResults(); },
    text: STEP_NAMES[s] || `Step ${s}`,
  })));
  drawResults();
  drawRetrieval();
}

function drawResults() {
  document.querySelectorAll("#step-filter button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.textContent === (STEP_NAMES[results.step] || `Step ${results.step}`))));
  const runs = results.runs.filter((r) => r.step === results.step);

  $("#runs-table").replaceChildren(el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {},
      el("th", { text: "Run" }), el("th", { text: "Setup" }), el("th", { text: "Passed" }),
      el("th", { text: "Ignoring citations" }), el("th", { class: "num", text: "Time / conv." }),
      el("th", { class: "num", text: "Tokens / conv." }), el("th", { class: "num", text: "Drafts held back" }))),
    el("tbody", {}, runs.map((r) => el("tr", {},
      el("td", { text: r.label }),
      el("td", { class: "small muted", text: setupText(r) }),
      el("td", {}, meter(r.passed, r.scenarios, `${r.passed}/${r.scenarios}`, `${r.passed} of ${r.scenarios} scenarios passed every check`)),
      el("td", {}, meter(r.passed_ignoring_citations, r.scenarios, `${r.passed_ignoring_citations}/${r.scenarios}`,
        "Counting a scenario as passed when its only problem is a missing citation")),
      el("td", { class: "num", text: `${r.mean_seconds} s` }),
      el("td", { class: "num", text: `${(r.mean_tokens / 1000).toFixed(1)}k` }),
      el("td", { class: "num", text: r.held_back }),
    ))),
  )));

  $("#grid-legend").replaceChildren(...Object.keys(STATUS).map(statusTag));
  const scenarios = [...new Set(runs.flatMap((r) => r.results.map((x) => x.scenario)))];
  $("#grid").replaceChildren(el("div", { class: "table-wrap" }, el("table", { class: "grid" },
    el("thead", {}, el("tr", {}, el("th", { text: "Scenario" }), runs.map((r) => el("th", { class: "run", text: r.label })))),
    el("tbody", {}, scenarios.map((s) => el("tr", {},
      el("td", { class: "small", text: s }),
      runs.map((r) => {
        const x = r.results.find((y) => y.scenario === s);
        if (!x) return el("td", { class: "cell muted", text: "–", "data-tip": "Not in this run" });
        const tipText = `${r.label}: ${STATUS[x.status].label}` + (x.problems.length ? `\n• ${x.problems.join("\n• ")}` : "") + "\nClick to replay";
        return el("td", { class: "cell" }, el("a", {
          class: `cellbtn ${x.status}`, href: `#replay/${r.name}/${s}`, "data-tip": tipText,
          "aria-label": `${s} in ${r.label}: ${STATUS[x.status].label}`, text: STATUS[x.status].icon,
        }));
      }),
    ))),
  )));
}

async function drawRetrieval() {
  let data;
  try { data = await api("/api/retrieval"); } catch { $("#retrieval").textContent = "No retrieval evaluation recorded."; return; }
  $("#retrieval-note").textContent =
    `${data.cases} customer-style questions, ${data.embedder}. recall@k: share of questions with a right section in the top k. MRR: mean of 1/rank of the first right one.`;
  const cols = ["recall@1", "recall@3", "recall@5", "mrr"];
  const best = Object.fromEntries(cols.map((c) => [c, Math.max(...Object.values(data.summary).map((m) => m[c]))]));
  $("#retrieval").replaceChildren(el("div", { class: "table-wrap" }, el("table", {},
    el("thead", {}, el("tr", {}, el("th", { text: "Search" }), cols.map((c) => el("th", { text: c === "mrr" ? "MRR" : c })))),
    el("tbody", {}, Object.entries(data.summary).map(([name, m]) => el("tr", {},
      el("td", { class: m["recall@3"] === best["recall@3"] ? "best" : "", text: name }),
      cols.map((c) => el("td", { class: m[c] === best[c] ? "best" : "" },
        meter(m[c], 1, m[c].toFixed(2), `${name}: ${c} = ${m[c].toFixed(2)}${m[c] === best[c] ? " (best)" : ""}`))),
    ))),
  )));
}

// --- replay -------------------------------------------------------------------------
async function loadReplay(run, scenario) {
  try {
    const r = await api(`/api/runs/${encodeURIComponent(run)}/${encodeURIComponent(scenario)}`);
    $("#replay-title").textContent = `${scenario} · ${r.label}`;
    const s = r.problems.length ? (r.problems.every((p) => p.startsWith("didn't cite")) ? "citation" : "fail") : "pass";
    $("#replay-meta").replaceChildren(`Customer ${r.customer} · `, statusTag(s),
      r.problems.length ? ` (${r.problems.join("; ")})` : "");
    renderTurns($("#replay-messages"), $("#replay-inspector"), r.turns, "Recorded conversation (no model needed to view it).");
  } catch (e) {
    $("#replay-title").textContent = e.message;
  }
}

// --- routing ------------------------------------------------------------------------
async function route() {
  const [name, ...rest] = (location.hash.slice(1) || "chat").split("/");
  const tab = ["chat", "reviewer", "results", "replay"].includes(name) ? name : "chat";
  document.querySelectorAll(".tab").forEach((t) => { t.hidden = t.id !== `tab-${tab}`; });
  document.querySelectorAll(".tabs a").forEach((a) =>
    a.setAttribute("aria-selected", String(a.dataset.tab === (tab === "replay" ? "results" : tab))));
  if (tab === "reviewer") loadQueue();
  if (tab === "results" && !results.runs.length) loadResults();
  if (tab === "replay") loadReplay(rest[0], rest.slice(1).join("/"));
  if (tab === "chat" && rest[0]) await chatReady.then(() => openChat(rest[0]));
}
window.addEventListener("hashchange", route);

const chatReady = loadChat();
loadQueue();
route();
setInterval(() => { if (location.hash === "#reviewer" || !$("#queue-count").hidden) loadQueue(); }, 5000);
