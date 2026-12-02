const state = {
  bootstrap: null,
  profileId: "ava-rahman",
  threshold: 0.55,
  volume: 50000,
  humanCost: 12,
  autoCost: 0.35,
  dataset: "banking77",
  evalDataset: null,
  threads: {},
  sending: false,
  engineMode: "auto",
  ollamaModel: "",
  agent: null,
  simulate: null,
  evaluation: null,
  upload: null,
  timer: null,
};

const $ = (id) => document.getElementById(id);

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  Object.entries(attrs || {}).forEach(([key, value]) => {
    if (value === null || value === undefined || value === false) return;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;
    else node.setAttribute(key, value);
  });
  (children || []).forEach((child) => {
    if (child) node.append(child);
  });
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const type = response.headers.get("content-type") || "";
  if (!response.ok) {
    let detail = response.statusText;
    if (type.includes("json")) {
      const body = await response.json();
      detail = body.detail || detail;
      if (Array.isArray(detail)) {
        detail = detail.map((item) => item.msg || JSON.stringify(item)).join(" ");
      }
    }
    throw new Error(typeof detail === "string" ? detail : "Request failed.");
  }
  if (type.includes("json")) return response.json();
  return response;
}

function pct(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return `${(value * 100).toFixed(1)}%`;
}

function usd(value, digits) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

function tierClass(tier) {
  if (tier === "auto_resolve" || tier === "guardrailed_action" || tier === "escalate") return tier;
  return "escalate";
}

function showError(error) {
  const node = $("notice");
  node.hidden = false;
  node.textContent = error.message || "Something went wrong.";
}

function clearError() {
  $("notice").hidden = true;
}

function setView(name) {
  document.querySelectorAll("[data-view]").forEach((node) => {
    node.hidden = node.dataset.view !== name;
  });
  document.querySelectorAll("[data-tab]").forEach((node) => {
    node.setAttribute("aria-selected", node.dataset.tab === name ? "true" : "false");
  });
}

function selectedDataset(which) {
  const status = state.bootstrap.status;
  if (which === "eval") return state.evalDataset || status.scorecard_dataset;
  return state.dataset || status.pnl_dataset;
}

function agentLabel() {
  const engine = state.agent && state.agent.resolved;
  return engine ? engine.label : "Agent: checking";
}

function renderStatus() {
  const status = state.bootstrap.status;
  const engine = state.agent && state.agent.resolved;
  const row = $("status-row");
  row.replaceChildren();
  row.append(
    el("span", { class: "pill", text: `Model: ${status.model_label}` }),
    el("span", { class: "pill", text: agentLabel() }),
    el("span", { class: "pill", text: `P&L mix: ${datasetLabel(state.dataset || status.pnl_dataset)}` }),
  );
  const classifier = status.model_label || "Banking77";
  const local = `Local classifier: ${classifier}. Guardrails stay on this laptop.`;
  let agentLine = local;
  if (engine && engine.provider === "ollama") {
    agentLine = `${engine.label}. The ${classifier} classifier still monitors every turn on this laptop.`;
  } else if (engine && (engine.provider === "openai" || engine.provider === "anthropic")) {
    agentLine = `${engine.label}. The model can choose tools. The fee cap and handoffs stay in server code.`;
  } else if (engine) {
    agentLine = engine.fallback_reason ? `${engine.label}. ${engine.fallback_reason}` : engine.label;
  }
  $("model-line").textContent = status.model_custom
    ? `${status.model_label} is live. Reset on the upload tab to return to Banking77.`
    : agentLine;
  renderAgentControls();
}

function renderAgentControls() {
  const mode = $("engine-mode");
  const models = $("ollama-model");
  const note = $("agent-note");
  if (!mode || !models || !state.agent) return;
  mode.value = state.engineMode;
  const ollama = state.agent.ollama || { models: [], reachable: false };
  const names = ollama.models || [];
  models.replaceChildren();
  if (!names.length) {
    models.append(el("option", { value: "", text: ollama.reachable ? "No model installed" : "Ollama not running" }));
    models.disabled = true;
  } else {
    names.forEach((name) => models.append(el("option", { value: name, text: name })));
    const preferred = state.ollamaModel || ollama.selected || names[0];
    models.value = names.includes(preferred) ? preferred : names[0];
    state.ollamaModel = models.value;
    models.disabled = state.engineMode === "openai" || state.engineMode === "anthropic";
  }
  Array.from(mode.options).forEach((option) => {
    if (option.value === "openai") option.disabled = !state.agent.openai.configured;
    if (option.value === "anthropic") option.disabled = !state.agent.anthropic.configured;
    if (option.value === "ollama") option.disabled = !ollama.reachable || !names.length;
  });
  const resolved = state.agent.resolved;
  note.textContent = resolved && resolved.fallback_reason
    ? resolved.fallback_reason
    : "Auto uses Ollama when it is running, then a cloud key if one is set, then the offline router.";
}

function datasetLabel(id) {
  const found = datasetById(id);
  return found ? found.label : "Banking77";
}

function datasetById(id) {
  const status = state.bootstrap && state.bootstrap.status;
  if (!status) return null;
  return (status.datasets || []).find((item) => item.id === id) || null;
}

function datasetOptionText(item) {
  const total = Number(item.total_rows);
  const holdout = Number(item.test_rows);
  if (total && holdout && total !== holdout) {
    return `${item.label} (${total.toLocaleString()} total / ${holdout.toLocaleString()} holdout)`;
  }
  return `${item.label} (${Number(item.rows).toLocaleString()} rows)`;
}

function sizeSentence(item) {
  if (!item) return "";
  const total = Number(item.total_rows);
  const holdout = Number(item.test_rows);
  const train = Number(item.train_rows);
  if (total && holdout && total !== holdout) {
    const trained = train ? ` Trained on ${train.toLocaleString()}.` : "";
    const license = item.license ? ` ${item.license}.` : "";
    return `${total.toLocaleString()} total records.${trained} ${holdout.toLocaleString()} holdout rows on this screen.${license}`;
  }
  return `${Number(item.rows).toLocaleString()} scored rows.`;
}

function fillDatasetSelect(select, current) {
  const previous = select.value;
  select.replaceChildren();
  state.bootstrap.status.datasets.forEach((item) => {
    select.append(el("option", { value: item.id, text: datasetOptionText(item) }));
  });
  const ids = state.bootstrap.status.datasets.map((item) => item.id);
  select.value = ids.includes(current) ? current : ids[0];
  return select.value !== previous;
}

function fillBenchmarkSelect(current) {
  const select = $("benchmark");
  if (!select) return;
  const items = state.bootstrap.status.benchmarks || state.bootstrap.status.datasets.filter((item) => item.id !== "batch");
  select.replaceChildren();
  items.forEach((item) => {
    select.append(el("option", { value: item.id, text: datasetOptionText(item) }));
  });
  const ids = items.map((item) => item.id);
  const active = state.bootstrap.status.active_benchmark;
  select.value = ids.includes(current) ? current : (ids.includes(active) ? active : ids[0]);
  const note = $("benchmark-note");
  if (note) {
    const chosen = items.find((item) => item.id === select.value);
    note.textContent = chosen
      ? `${sizeSentence(chosen)} Sample queries and the local classifier follow this benchmark. The chat and the Python guardrails stay.`
      : "";
  }
}

function threadFor(id) {
  if (!state.threads[id]) {
    state.threads[id] = { turns: [], activeId: null, profile: null, loaded: false, epoch: 0 };
  }
  return state.threads[id];
}

function shownProfile(profile) {
  const live = state.threads[profile.id] && state.threads[profile.id].profile;
  if (!live) return profile;
  return {
    ...profile,
    status: live.status || profile.status,
    frozen: live.frozen,
    pin_blocked: live.pin_blocked,
    network: live.network || profile.network,
    last4: live.last4 || profile.last4,
  };
}

function activeTurn() {
  const thread = state.threads[state.profileId];
  if (!thread || !thread.turns.length) return null;
  return thread.turns.find((turn) => turn.turn_id === thread.activeId) || thread.turns[thread.turns.length - 1];
}

function renderProfiles() {
  const wrap = $("profiles");
  wrap.replaceChildren();
  state.bootstrap.profiles.forEach((profile) => {
    const live = shownProfile(profile);
    const thread = state.threads[profile.id];
    const count = thread ? thread.turns.length : 0;
    const button = el("button", {
      type: "button",
      class: "profile",
      "aria-pressed": profile.id === state.profileId ? "true" : "false",
    });
    button.append(
      el("strong", { text: profile.name }),
      el("span", { text: "Synthetic" }),
      el("span", { text: `${live.network} ${live.last4} · ${live.status}` }),
      el("span", { text: count ? `${profile.blurb} · ${count} in this chat` : profile.blurb }),
    );
    button.addEventListener("click", () => {
      selectProfile(profile.id);
    });
    wrap.append(button);
  });
}

function renderSamples() {
  const select = $("sample-select");
  select.replaceChildren(el("option", { value: "", text: "Choose a sample query" }));
  state.bootstrap.samples.forEach((sample, index) => {
    select.append(el("option", { value: String(index), text: sample.title || sample.intent }));
  });
  const chips = $("chips");
  chips.replaceChildren();
  state.bootstrap.samples.slice(0, 6).forEach((sample) => {
    const button = el("button", { type: "button", class: "chip", text: sample.text });
    button.addEventListener("click", () => {
      $("query").value = sample.text;
      $("query").focus();
    });
    chips.append(button);
  });
}

function renderConversation(scroll) {
  const wrap = $("conversation");
  const thread = threadFor(state.profileId);
  const profile = state.bootstrap.profiles.find((item) => item.id === state.profileId);
  const name = profile ? profile.name : "this cardholder";
  wrap.replaceChildren();
  if (!thread.turns.length && !state.sending) {
    wrap.append(el("p", {
      class: "empty",
      text: `No messages with ${name} yet. Ask about the card, or pick a sample to start.`,
    }));
    return;
  }
  thread.turns.forEach((turn) => {
    wrap.append(el("div", { class: "bubble customer" }, [
      el("p", { class: "who", text: "Customer" }),
      el("p", { text: turn.query }),
    ]));
    const reply = turn.reply || {};
    const selected = turn.turn_id === (thread.activeId || thread.turns[thread.turns.length - 1].turn_id);
    const agent = el("button", {
      type: "button",
      class: selected ? "bubble agent selected" : "bubble agent",
      "data-turn-id": turn.turn_id,
      "aria-pressed": selected ? "true" : "false",
    });
    agent.append(
      el("p", { class: "who", text: "Agent" }),
      el("p", { text: reply.text || "" }),
    );
    agent.addEventListener("click", () => {
      thread.activeId = turn.turn_id;
      renderConversation(false);
      renderHood();
    });
    wrap.append(agent);
  });
  if (state.sending) {
    wrap.append(el("div", { class: "bubble agent pending" }, [
      el("p", { class: "who", text: "Agent" }),
      el("p", { text: "Checking the card now." }),
    ]));
  }
  if (scroll) {
    const last = wrap.lastElementChild;
    if (last) last.scrollIntoView({ block: "nearest" });
  }
}

function bar(value) {
  const width = Math.max(0, Math.min(100, value * 100));
  return el("div", { class: "bar" }, [el("span", { style: `width:${width}%` })]);
}

function renderHood() {
  const wrap = $("hood");
  wrap.replaceChildren();
  const result = activeTurn();
  if (!result) {
    wrap.append(el("p", { class: "empty", text: "Send a message to see the intent, the confidence, the policy guardrails, the tool calls, and the handoff brief." }));
    return;
  }
  const thread = threadFor(state.profileId);
  const index = Math.max(0, thread.turns.findIndex((turn) => turn.turn_id === result.turn_id));
  const intent = result.intent;
  const engine = result.engine;
  const sourceLine = escalationLine(result.escalation_source);
  wrap.append(
    el("p", { class: "hint", text: `Turn ${index + 1} of ${thread.turns.length}. Click an earlier agent reply to inspect that turn.` }),
  );
  if (engine) wrap.append(el("p", { class: "hint", text: engineLine(engine, result.reply) }));
  if (sourceLine) wrap.append(el("p", { text: sourceLine }));
  wrap.append(
    el("span", { class: `badge ${tierClass(result.tier)}`, text: result.tier_label }),
    el("h3", { class: "intent-name", text: intent.title }),
    el("p", { class: "mono", text: intent.name }),
    bar(intent.confidence),
    el("p", { class: "hint", text: classifierLine(result) }),
  );
  const followed = result.context && result.context.applied;
  const ranked = followed && result.context.classifier_top3 ? result.context.classifier_top3 : result.top3;
  const top = el("div", { class: "top3" });
  ranked.forEach((item, rank) => {
    top.append(
      el("div", {}, [
        el("p", { class: "hint", text: `${rank + 1}. ${item.title} · ${pct(item.confidence)}` }),
        bar(item.confidence),
      ]),
    );
  });
  if (followed) {
    wrap.append(el("h3", { text: "Conversation context" }), el("p", { text: result.context.note }));
  }
  const llm = engine && engine.provider && engine.provider !== "offline";
  wrap.append(el("h3", { text: llm ? "Classifier shadow check" : (followed ? "Classifier, before this follow-up" : "Top 3 intents") }), top);
  const reasons = el("ul", { class: "reason-list" });
  result.reasons.forEach((reason) => reasons.append(el("li", {}, [el("span", { text: reason })])));
  wrap.append(el("h3", { text: "Why this tier" }), reasons);
  wrap.append(el("h3", { text: "Policy guardrails" }));
  const checks = el("ul", { class: "check-list" });
  result.policy_checks.forEach((check) => {
    checks.append(
      el("li", {}, [
        el("span", { class: `badge ${check.result}`, text: check.result }),
        el("span", {}, [el("strong", { text: check.label }), document.createTextNode(` ${check.detail}`)]),
      ]),
    );
  });
  wrap.append(checks);
  wrap.append(el("h3", { text: "Tool calls" }));
  if (!result.tool_calls.length) {
    wrap.append(el("p", { class: "empty", text: "No tool ran. The reply comes from the policy text." }));
  }
  result.tool_calls.forEach((call) => {
    const details = el("details", {}, [
      el("summary", { text: toolSummary(call) }),
      el("p", { class: "hint", text: call.effect }),
      el("pre", { text: JSON.stringify({ input: call.input, output: call.output }, null, 2) }),
    ]);
    wrap.append(details);
  });
  if (result.handoff) renderHandoff(wrap, result.handoff);
}

function engineLine(engine, reply) {
  const writer = reply && reply.source === "guardrail"
    ? "The server guardrail wrote the customer reply."
    : reply && reply.source && reply.source !== "template"
      ? "The model wrote the customer reply."
      : "The deterministic router wrote the customer reply.";
  return `${engine.label}. ${writer}`;
}

function escalationLine(source) {
  if (source === "llm") return "The agent chose to hand this to a specialist.";
  if (source === "guardrail") return "A server guardrail forced the handoff. The model cannot bypass it.";
  if (source === "both") return "The agent handed this off, and a server guardrail required it too.";
  return "";
}

function classifierLine(result) {
  const shadow = result.shadow;
  if (shadow && shadow.role && result.engine && result.engine.provider !== "offline") {
    return `Classifier ${pct(result.intent.confidence)} versus threshold ${pct(result.threshold)}. ${shadow.role}`;
  }
  return `Calibrated confidence ${pct(result.intent.confidence)} versus threshold ${pct(result.threshold)}.`;
}

function toolSummary(call) {
  const kind = call.mutating ? "writes the sandbox" : "read only";
  if (call.forced) return `${call.title} · server guardrail · ${kind}`;
  if (call.source === "llm") return `${call.title} · model chose this · ${kind}`;
  return `${call.title} · ${kind}`;
}

function renderHandoff(wrap, brief) {
  const box = el("div", { class: "handoff" }, [
    el("p", { class: "eyebrow", text: "Handoff" }),
    el("h3", { text: brief.title }),
    el("p", { text: `${brief.customer_name} · ${brief.customer_note}` }),
    el("p", { text: `${brief.card_network} ending ${brief.card_last4}, status ${brief.card_status}.` }),
    el("p", { text: `${brief.intent_title} at ${pct(brief.confidence)} confidence.` }),
  ]);
  const why = el("ul", { class: "reason-list" });
  brief.why.forEach((line) => why.append(el("li", {}, [el("span", { text: line })])));
  box.append(why);
  box.append(
    el("p", { text: `Tools already run: ${brief.tools_already_run.length ? brief.tools_already_run.join(", ") : "none"}.` }),
    el("p", { text: brief.recommended_next_step }),
    el("p", { class: "hint", text: brief.do_not }),
  );
  wrap.append(box);
}

function kpi(label, value, sub) {
  return el("article", { class: "kpi" }, [
    el("p", { class: "label", text: label }),
    el("p", { class: "value", text: value }),
    sub ? el("p", { class: "sub", text: sub }) : null,
  ]);
}

function renderKpis() {
  const wrap = $("kpis");
  wrap.replaceChildren();
  const sim = state.simulate;
  if (!sim) {
    wrap.append(el("p", { class: "empty", text: "The mix is loading." }));
    return;
  }
  const error = sim.error_risk === null ? "n/a" : pct(sim.error_risk);
  const errorSub = sim.high_risk_rows
    ? `${sim.high_risk_missed} of ${sim.high_risk_rows} true high-risk queries would still be contained.`
    : "This mix has no ground-truth high-risk labels.";
  wrap.append(
    kpi(
      "Projected containment",
      pct(sim.containment_rate),
      sim.total_rows && Number(sim.total_rows) !== sim.rows
        ? `${sim.contained.toLocaleString()} of ${sim.rows.toLocaleString()} holdout calls, from ${Number(sim.total_rows).toLocaleString()} total records.`
        : `${sim.contained.toLocaleString()} of ${sim.rows.toLocaleString()} calls in this mix.`,
    ),
    kpi(
      "Escalation rate",
      pct(sim.escalation_rate),
      `Mandatory ${pct(sim.mandatory_rate)} · low confidence ${pct(sim.low_confidence_rate)}`,
    ),
    kpi("Annual cost savings", usd(sim.annual_savings, 0), "Illustrative. Not a client forecast."),
    kpi("Error risk", error, errorSub),
  );
}

function renderChart() {
  const host = $("chart");
  host.replaceChildren();
  const sim = state.simulate;
  if (!sim) return;
  const curve = sim.curve || [];
  const width = 760;
  const height = 320;
  const pad = { l: 78, r: 16, t: 16, b: 42 };
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart-svg");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Annual savings plotted against escalation rate for each confidence threshold.");
  const xs = curve.map((point) => point.escalation_rate);
  const ys = curve.map((point) => point.annual_savings);
  let xMin = Math.min(...xs, 0);
  let xMax = Math.max(...xs, 0.01);
  let yMin = Math.min(0, ...ys);
  let yMax = Math.max(0, ...ys);
  if (xMax - xMin < 0.04) {
    xMin -= 0.04;
    xMax += 0.04;
  }
  if (yMax - yMin < 1) {
    yMin -= 1;
    yMax += 1;
  }
  const xSpan = (xMax - xMin) || 1;
  const ySpan = (yMax - yMin) || 1;
  xMin -= xSpan * 0.06;
  xMax += xSpan * 0.06;
  yMin -= ySpan * 0.08;
  yMax += ySpan * 0.1;
  const X = (value) => pad.l + ((value - xMin) / (xMax - xMin)) * (width - pad.l - pad.r);
  const Y = (value) => pad.t + ((yMax - value) / (yMax - yMin)) * (height - pad.t - pad.b);
  const add = (name, attrs) => {
    const node = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    svg.append(node);
    return node;
  };
  for (let tick = 0; tick <= 4; tick += 1) {
    const yValue = yMin + ((yMax - yMin) * tick) / 4;
    const y = Y(yValue);
    add("line", { x1: pad.l, x2: width - pad.r, y1: y, y2: y, stroke: "#E6E2DA", "stroke-width": "1" });
    add("text", { x: pad.l - 8, y: y + 4, "text-anchor": "end", fill: "#5C5852", "font-size": "11" }).textContent = usd(yValue, 0);
  }
  const ordered = curve.slice().sort((a, b) => a.escalation_rate - b.escalation_rate);
  const line = ordered.map((point) => `${X(point.escalation_rate)},${Y(point.annual_savings)}`).join(" ");
  add("polyline", { points: line, fill: "none", stroke: "#1A1A1A", "stroke-width": "1.5" });
  ordered.forEach((point) => {
    const dot = add("circle", {
      cx: X(point.escalation_rate),
      cy: Y(point.annual_savings),
      r: point.selected ? 6 : 3.5,
      fill: point.selected ? "#D95D24" : "#1A1A1A",
    });
    dot.style.cursor = "pointer";
    const readout = () => {
      const risk = point.error_risk === null ? "error risk n/a" : `error risk ${pct(point.error_risk)}`;
      $("chart-readout").textContent = `Threshold ${point.threshold.toFixed(2)}: escalation ${pct(point.escalation_rate)}, annual savings ${usd(point.annual_savings, 0)}, ${risk}.`;
    };
    dot.addEventListener("mouseenter", readout);
    dot.addEventListener("focus", readout);
  });
  add("text", { x: width / 2, y: height - 8, "text-anchor": "middle", fill: "#5C5852", "font-size": "12" }).textContent = "Escalation rate";
  host.append(svg);
  const selected = curve.find((point) => point.selected) || curve[0];
  if (selected) {
    const risk = selected.error_risk === null ? "error risk n/a" : `error risk ${pct(selected.error_risk)}`;
    $("chart-readout").textContent = `Threshold ${selected.threshold.toFixed(2)}: escalation ${pct(selected.escalation_rate)}, annual savings ${usd(selected.annual_savings, 0)}, ${risk}.`;
  }
}

function renderEval() {
  const wrap = $("eval-metrics");
  wrap.replaceChildren();
  const score = state.evaluation;
  if (!score) return;
  const size = $("eval-size");
  if (size) {
    const total = Number(score.total_rows);
    const holdout = Number(score.test_rows || score.rows);
    const train = Number(score.train_rows);
    if (total && holdout && total !== holdout) {
      const trained = train ? ` Trained on ${train.toLocaleString()}.` : "";
      const license = score.license ? ` ${score.license}.` : "";
      size.textContent = `${total.toLocaleString()} total records.${trained} ${holdout.toLocaleString()} holdout rows scored here.${license}`;
    } else {
      size.textContent = `${Number(score.rows).toLocaleString()} scored rows.`;
    }
  }
  $("eval-definition").textContent = `${score.dataset_label}. ${score.scored_by}. ${score.definition}`;
  const labeled = score.labeled_rows
    ? `${score.labeled_rows.toLocaleString()} holdout rows${score.total_rows ? ` from ${Number(score.total_rows).toLocaleString()} total` : ""}.`
    : "No ground-truth intent column.";
  wrap.append(
    kpi("Overall accuracy", score.accuracy === null ? "n/a" : pct(score.accuracy), labeled),
    kpi("Macro F1", score.macro_f1 === null ? "n/a" : score.macro_f1.toFixed(3), "Equal weight per intent."),
    kpi("High-risk handoff recall", score.high_risk_recall === null ? "n/a" : pct(score.high_risk_recall), score.high_risk_support ? `${score.high_risk_caught} of ${score.high_risk_support} caught at ${pct(score.threshold)}.` : "No high-risk labels in this set."),
    kpi("Brier score", score.brier === null ? "n/a" : score.brier.toFixed(3), "Lower means the probabilities are better calibrated."),
  );
  const tableHost = $("confusion");
  tableHost.replaceChildren();
  const rows = score.confusion_highlights || [];
  if (!rows.length) {
    tableHost.append(el("p", { class: "empty", text: score.labeled_rows ? "No misclassifications in this set." : "Confusion pairs need a ground-truth intent column." }));
    return;
  }
  const table = el("table");
  table.append(el("thead", {}, [el("tr", {}, [
    el("th", { text: "True intent" }),
    el("th", { text: "Predicted" }),
    el("th", { text: "Count" }),
  ])]));
  const body = el("tbody");
  rows.forEach((row) => {
    body.append(el("tr", {}, [
      el("td", { text: `${row.true_title} (${row.true_intent})` }),
      el("td", { text: `${row.pred_title} (${row.pred_intent})` }),
      el("td", { text: String(row.count) }),
    ]));
  });
  table.append(body);
  tableHost.append(table);
}

function activePolicy() {
  const score = state.evaluation;
  if (score && score.dataset_id === selectedDataset("eval") && Array.isArray(score.policy)) {
    return { rows: score.policy, meta: score.policy_meta || {} };
  }
  return {
    rows: state.bootstrap.policy,
    meta: {
      intent_count: state.bootstrap.intent_count,
      core_count: state.bootstrap.core_card_count,
      filter_label: "Core card intents only",
      dataset_label: "Banking77",
    },
  };
}

function renderPolicy() {
  const source = activePolicy();
  const query = $("policy-filter").value.trim().toLowerCase();
  const coreOnly = $("core-only").checked;
  const label = $("core-only-label");
  if (label) label.textContent = source.meta.filter_label || "Core card intents only";
  const rows = source.rows.filter((row) => {
    if (coreOnly && !row.core_card) return false;
    if (!query) return true;
    return row.intent.includes(query) || row.title.toLowerCase().includes(query);
  });
  const coreCount = source.meta.core_count ?? source.rows.filter((row) => row.core_card).length;
  const intentCount = source.meta.intent_count ?? source.rows.length;
  const filterName = (source.meta.filter_label || "Filtered intents").replace(/ only$/, "");
  const datasetName = source.meta.dataset_label || "This dataset";
  $("policy-title").textContent = coreOnly
    ? `${coreCount} ${filterName}`
    : `${intentCount} ${datasetName} intents`;
  const host = $("policy");
  host.replaceChildren();
  const table = el("table");
  table.append(el("thead", {}, [el("tr", {}, [
    el("th", { text: "Intent" }),
    el("th", { text: "Route" }),
    el("th", { text: "Tools" }),
    el("th", { text: "Rule" }),
  ])]));
  const body = el("tbody");
  rows.forEach((row) => {
    body.append(el("tr", {}, [
      el("td", {}, [el("strong", { text: row.title }), el("div", { class: "mono", text: row.intent })]),
      el("td", {}, [el("span", { class: `badge ${tierClass(row.tier)}`, text: row.tier_label })]),
      el("td", { class: "mono", text: row.tools.length ? row.tools.join(", ") : "none" }),
      el("td", { text: row.summary }),
    ]));
  });
  table.append(body);
  host.append(table);
}

function renderUpload() {
  const host = $("upload-result");
  host.replaceChildren();
  const result = state.upload;
  if (!result) {
    host.append(el("p", { class: "empty", text: "No file scored in this session yet." }));
    return;
  }
  if (result.kind === "batch") {
    const cards = el("div", { class: "summary-grid" });
    [
      ["Rows", String(result.total_rows)],
      ["Auto-resolve", pct(result.auto_resolve_pct)],
      ["Guardrailed action", pct(result.guardrailed_pct)],
      ["Escalated", pct(result.escalated_pct)],
      ["Low confidence", String(result.low_confidence_count)],
      ["Accuracy", result.accuracy === null ? "n/a" : pct(result.accuracy)],
      ["High-risk recall", result.high_risk_recall === null ? "n/a" : pct(result.high_risk_recall)],
    ].forEach(([label, value]) => {
      cards.append(el("article", { class: "kpi" }, [
        el("p", { class: "label", text: label }),
        el("p", { class: "value", text: value }),
      ]));
    });
    host.append(
      el("h3", { text: `Scored ${result.filename}` }),
      el("p", { class: "hint", text: result.note }),
      cards,
      el("p", {}, [el("a", { class: "button", href: "/api/upload/scored.csv", text: "Download scored CSV" })]),
    );
    return;
  }
  const evaluation = result.evaluation;
  host.append(
    el("h3", { text: `Trained on ${result.filename}` }),
    el("p", { text: result.note }),
    el("p", { class: "hint", text: `${result.train_rows} train rows, ${result.test_rows} holdout rows, ${result.labels.length} intents.` }),
    el("div", { class: "summary-grid" }, [
      kpi("Holdout accuracy", evaluation.accuracy === null ? "n/a" : pct(evaluation.accuracy)),
      kpi("Macro F1", evaluation.macro_f1 === null ? "n/a" : evaluation.macro_f1.toFixed(3)),
      kpi("High-risk recall", evaluation.high_risk_recall === null ? "n/a" : pct(evaluation.high_risk_recall)),
    ]),
  );
}

function renderStaticBits() {
  $("assumptions").textContent = state.bootstrap.assumptions_note;
  $("upload-privacy").textContent = state.bootstrap.product.privacy;
  $("attribution").textContent = state.bootstrap.status.attribution;
  $("threshold-note").textContent = `Workbench uses the confidence threshold on the P&L tab, currently ${state.threshold.toFixed(2)}.`;
  $("volume-value").textContent = Math.round(state.volume).toLocaleString();
  $("human-value").textContent = usd(state.humanCost, 2);
  $("auto-value").textContent = usd(state.autoCost, 2);
  $("threshold-value").textContent = state.threshold.toFixed(2);
}

async function refreshNumbers() {
  const [sim, evaluation] = await Promise.all([
    api("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        monthly_volume: state.volume,
        human_cost: state.humanCost,
        auto_cost: state.autoCost,
        threshold: state.threshold,
        dataset: selectedDataset("pnl"),
      }),
    }),
    api(`/api/eval?threshold=${encodeURIComponent(state.threshold)}&dataset=${encodeURIComponent(selectedDataset("eval"))}`),
  ]);
  state.simulate = sim;
  state.evaluation = evaluation;
  const note = $("dataset-note");
  if (note) {
    note.textContent = sizeSentence({
      total_rows: sim.total_rows,
      test_rows: sim.test_rows,
      train_rows: sim.train_rows,
      license: sim.license,
      rows: sim.rows,
    });
  }
  renderKpis();
  renderChart();
  renderEval();
  renderPolicy();
}

function scheduleNumbers() {
  clearTimeout(state.timer);
  state.timer = setTimeout(() => {
    refreshNumbers().catch(showError);
  }, 120);
}

function selectProfile(id) {
  state.profileId = id;
  renderProfiles();
  renderConversation(false);
  renderHood();
  const thread = threadFor(id);
  if (!thread.loaded) loadConversation(id).catch(showError);
}

async function loadConversation(id) {
  const thread = threadFor(id);
  const epoch = thread.epoch;
  const body = await api(`/api/conversation?customer_id=${encodeURIComponent(id)}`);
  if (thread.epoch !== epoch) return;
  if (body.turns.length >= thread.turns.length) {
    thread.turns = body.turns;
    if (!thread.turns.some((turn) => turn.turn_id === thread.activeId)) {
      thread.activeId = thread.turns.length ? thread.turns[thread.turns.length - 1].turn_id : null;
    }
  }
  thread.profile = body.profile;
  thread.loaded = true;
  if (state.profileId === id) {
    renderProfiles();
    renderConversation(false);
    renderHood();
  }
}

async function runTriage() {
  if (state.sending) return;
  const text = $("query").value.trim();
  if (!text) {
    showError(new Error("Enter a customer message."));
    return;
  }
  clearError();
  const profileId = state.profileId;
  const thread = threadFor(profileId);
  const epoch = thread.epoch;
  state.sending = true;
  const button = $("run");
  const resetButton = $("new-chat");
  button.disabled = true;
  resetButton.disabled = true;
  button.textContent = "Sending";
  renderConversation(true);
  try {
    const turn = await api("/api/triage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        customer_id: profileId,
        threshold: state.threshold,
        engine: state.engineMode,
        ollama_model: state.ollamaModel || null,
      }),
    });
    if (thread.epoch !== epoch) return;
    thread.turns.push(turn);
    thread.activeId = turn.turn_id;
    thread.profile = turn.profile;
    thread.loaded = true;
    if ($("query").value.trim() === text) $("query").value = "";
  } catch (error) {
    showError(error);
  } finally {
    state.sending = false;
    button.disabled = false;
    resetButton.disabled = false;
    button.textContent = "Send";
    if (state.profileId === profileId && thread.epoch === epoch) {
      renderProfiles();
      renderConversation(true);
      renderHood();
    }
  }
}

async function resetChat() {
  if (state.sending) return;
  const profileId = state.profileId;
  const thread = threadFor(profileId);
  thread.epoch += 1;
  clearError();
  const button = $("new-chat");
  button.disabled = true;
  try {
    const body = await api("/api/conversation/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ customer_id: profileId }),
    });
    thread.turns = body.turns || [];
    thread.activeId = null;
    thread.profile = body.profile;
    thread.loaded = true;
    if (state.profileId === profileId) {
      renderProfiles();
      renderConversation(false);
      renderHood();
    }
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
  }
}

async function uploadFile(file) {
  if (!file) return;
  clearError();
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const body = new FormData();
  body.append("file", file);
  const path = mode === "train" ? "/api/upload/train" : `/api/upload/batch?threshold=${encodeURIComponent(state.threshold)}`;
  $("drop").classList.add("hot");
  try {
    const result = await api(path, { method: "POST", body });
    result.kind = mode === "train" ? "train" : "batch";
    state.upload = result;
    state.bootstrap = await api("/api/bootstrap");
    state.dataset = state.bootstrap.status.pnl_dataset;
    state.evalDataset = state.bootstrap.status.scorecard_dataset;
    fillDatasetSelect($("dataset"), state.dataset);
    fillDatasetSelect($("eval-dataset"), state.evalDataset);
    fillBenchmarkSelect(state.bootstrap.status.active_benchmark);
    renderStatus();
    renderSamples();
    renderPolicy();
    renderUpload();
    await refreshNumbers();
    setView("upload");
  } catch (error) {
    showError(error);
  } finally {
    $("drop").classList.remove("hot");
    $("file").value = "";
  }
}

function bind() {
  document.querySelectorAll("[data-tab]").forEach((button) => {
    button.addEventListener("click", () => setView(button.dataset.tab));
  });
  $("run").addEventListener("click", runTriage);
  $("new-chat").addEventListener("click", resetChat);
  $("engine-mode").addEventListener("change", () => {
    state.engineMode = $("engine-mode").value;
    refreshAgent().catch(showError);
  });
  $("ollama-model").addEventListener("change", () => {
    state.ollamaModel = $("ollama-model").value;
    refreshAgent().catch(showError);
  });
  $("query").addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    runTriage();
  });
  $("sample-select").addEventListener("change", () => {
    const sample = state.bootstrap.samples[Number($("sample-select").value)];
    if (sample) $("query").value = sample.text;
  });
  const slider = (id, key, parser) => {
    $(id).addEventListener("input", () => {
      state[key] = parser($(id).value);
      renderStaticBits();
      scheduleNumbers();
    });
  };
  slider("volume", "volume", Number);
  slider("human-cost", "humanCost", Number);
  slider("auto-cost", "autoCost", Number);
  slider("threshold", "threshold", Number);
  $("benchmark").addEventListener("change", () => {
    clearError();
    api("/api/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset: $("benchmark").value }),
    })
      .then(() => api("/api/bootstrap"))
      .then((body) => {
        state.bootstrap = body;
        fillBenchmarkSelect(body.status.active_benchmark);
        renderStatus();
        renderSamples();
        if (body.samples[0]) $("query").value = body.samples[0].text;
      })
      .catch(showError);
  });
  $("dataset").addEventListener("change", () => {
    state.dataset = $("dataset").value;
    refreshNumbers().then(renderStatus).catch(showError);
  });
  $("eval-dataset").addEventListener("change", () => {
    state.evalDataset = $("eval-dataset").value;
    refreshNumbers().catch(showError);
  });
  $("core-only").addEventListener("change", renderPolicy);
  $("policy-filter").addEventListener("input", renderPolicy);
  $("reset").addEventListener("click", async () => {
    clearError();
    try {
      await api("/api/reset", { method: "POST" });
      state.threads = {};
      state.sending = false;
      state.upload = null;
      state.bootstrap = await api("/api/bootstrap");
      state.dataset = "banking77";
      state.evalDataset = "banking77";
      fillDatasetSelect($("dataset"), "banking77");
      fillDatasetSelect($("eval-dataset"), "banking77");
      fillBenchmarkSelect("banking77");
      renderStatus();
      renderSamples();
      renderProfiles();
      renderConversation();
      renderHood();
      renderPolicy();
      renderUpload();
      await refreshNumbers();
    } catch (error) {
      showError(error);
    }
  });
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((name) => {
    drop.addEventListener(name, (event) => {
      event.preventDefault();
      drop.classList.add("hot");
    });
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("hot"));
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("hot");
    uploadFile(event.dataTransfer.files[0]);
  });
  $("file").addEventListener("change", () => uploadFile($("file").files[0]));
}

async function refreshAgent() {
  const params = new URLSearchParams({ engine: state.engineMode });
  if (state.ollamaModel) params.set("ollama_model", state.ollamaModel);
  state.agent = await api(`/api/agent?${params.toString()}`);
  renderStatus();
}

async function boot() {
  state.bootstrap = await api("/api/bootstrap");
  state.agent = await api("/api/agent?engine=auto");
  const defaults = state.bootstrap.defaults;
  state.threshold = defaults.threshold;
  state.volume = defaults.monthly_volume;
  state.humanCost = defaults.human_cost;
  state.autoCost = defaults.auto_cost;
  state.dataset = state.bootstrap.status.pnl_dataset;
  state.evalDataset = state.bootstrap.status.scorecard_dataset;
  $("threshold").value = state.threshold;
  $("volume").value = state.volume;
  $("human-cost").value = state.humanCost;
  $("auto-cost").value = state.autoCost;
  await loadConversation(state.profileId);
  if (!threadFor(state.profileId).turns.length && state.bootstrap.samples[0]) {
    $("query").value = state.bootstrap.samples[0].text;
  }
  fillDatasetSelect($("dataset"), state.dataset);
  fillDatasetSelect($("eval-dataset"), state.evalDataset);
  fillBenchmarkSelect(state.bootstrap.status.active_benchmark);
  renderStatus();
  renderProfiles();
  renderSamples();
  renderPolicy();
  renderStaticBits();
  renderUpload();
  await refreshNumbers();
}

boot()
  .then(bind)
  .catch(showError);
