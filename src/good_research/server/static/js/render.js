/* 渲染层：事件 → 时间线 DOM（不发起网络请求，不管理 SSE 连接） */

import { dom, tokenTotals, ui } from "./state.js?v=20261211b";
import { escapeHtml, fmt, renderMarkdown, usageBadge } from "./utils.js?v=20261211b";

/* ---------- 内部：统计与滚动 ---------- */
function addUsage(usage) {
  if (!usage) return;
  tokenTotals.input += usage.input_tokens || 0;
  tokenTotals.output += usage.output_tokens || 0;
  tokenTotals.calls += 1;
  dom.tokenStatsEl.textContent =
    `${tokenTotals.calls} 次推理 · ↑${fmt(tokenTotals.input)} · ↓${fmt(tokenTotals.output)} tok`;
}

function nearBottom() {
  return dom.eventsLogEl.scrollHeight - dom.eventsLogEl.scrollTop - dom.eventsLogEl.clientHeight < 140;
}

function appendNode(node) {
  const stick = nearBottom();
  const empty = dom.eventsLogEl.querySelector(".empty");
  if (empty) empty.remove();
  dom.eventsLogEl.appendChild(node);
  if (stick) dom.eventsLogEl.scrollTop = dom.eventsLogEl.scrollHeight;
}

/* ---------- 思考块（仅有内容时渲染） ---------- */
function buildThinkBlock(thinking, open = false) {
  if (!thinking || !thinking.trim()) return null;
  const details = document.createElement("details");
  details.className = "think-block";
  if (open) details.open = true;
  const summary = document.createElement("summary");
  summary.textContent = "🧠 思考过程";
  const content = document.createElement("div");
  content.className = "think-content";
  content.textContent = thinking.trim();
  details.append(summary, content);
  return details;
}

/* ---------- 时间线条目 ---------- */
export function appendUserTurn(text) {
  const turn = document.createElement("div");
  turn.className = "turn user";
  turn.innerHTML = `
    <div class="bubble">${escapeHtml(text).replace(/\n/g, "<br/>")}</div>
    <div class="avatar user">我</div>`;
  appendNode(turn);
}

function appendAiMessage(ev) {
  addUsage(ev.usage);
  const hasText = ev.text && ev.text.trim();
  const think = buildThinkBlock(ev.thinking);
  if (!hasText && !think) return;
  const turn = document.createElement("div");
  turn.className = "turn ai";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (think) bubble.appendChild(think);
  if (hasText) {
    const md = document.createElement("div");
    md.className = "md";
    md.innerHTML = renderMarkdown(ev.text);
    bubble.appendChild(md);
  }
  if (ev.usage) {
    const usage = document.createElement("div");
    usage.className = "usage-line";
    usage.textContent = usageBadge(ev.usage);
    bubble.appendChild(usage);
  }
  turn.append(bubble, (() => { const a = document.createElement("div"); a.className = "avatar ai"; a.textContent = "AI"; return a; })());
  appendNode(turn);
}

/* 每个工具调用渲染为一张独立折叠卡片；同一事件里的多个工具不再合并 */
function appendToolCall(ev) {
  addUsage(ev.usage);
  const tools = ev.tools || [];
  const think = buildThinkBlock(ev.thinking);
  tools.forEach((tool, i) => {
    const details = document.createElement("details");
    details.className = "tool-card";
    details.dataset.name = tool.name || "";

    const summary = document.createElement("summary");
    const tokens = i === 0
      ? `<span class="tool-tokens">${escapeHtml(usageBadge(ev.usage))}</span>`
      : "";
    summary.innerHTML = `<span class="tool-name">${escapeHtml(tool.name || "")}</span>${tokens}
      <span class="tool-status running">执行中</span>`;
    details.appendChild(summary);

    const body = document.createElement("div");
    body.className = "tool-body";
    // thinking / usage 属于整条 AI 消息，只在第一张卡片展示一次，避免重复
    if (i === 0 && think) body.appendChild(think);

    let argsText = "";
    try {
      argsText = JSON.stringify(tool.args ?? {}, null, 2);
    } catch (_) {
      argsText = String(tool.args ?? {});
    }
    if (argsText.length > 1200) argsText = argsText.slice(0, 1200) + "\n…（已截断）";
    const item = document.createElement("div");
    item.className = "tool-item";
    item.innerHTML = `
      <div class="section-label">⚙ 调用参数</div>
      <pre class="args">${escapeHtml(argsText)}</pre>
      <div class="section-label">↩ 返回结果</div>
      <pre class="result pending">等待结果…</pre>`;
    body.appendChild(item);
    details.appendChild(body);
    appendNode(details);
    ui.pendingToolCards.push({ card: details, name: tool.name || "", filled: false });
  });
}

/* 填充单个工具项的返回结果；后端仅存 300 字预览，被截断时加标记提示 */
function fillResultPre(item, preview) {
  const target = item.querySelector("pre.result");
  if (!target) return;
  target.textContent = preview || "（空返回）";
  target.classList.remove("pending");
  target.classList.add("result-ok");
  if ((preview || "").endsWith("...")) {
    const hint = document.createElement("div");
    hint.className = "result-truncated";
    hint.textContent = "结果已截断：事件仅记录前 300 字预览，完整内容需后端支持";
    target.after(hint);
  }
}

/* 队列里没有等待卡片时，独立展示一条结果 */
function appendStandaloneResult(res) {
  const details = document.createElement("details");
  details.className = "tool-card";
  const summary = document.createElement("summary");
  summary.innerHTML = `<span class="tool-name">${escapeHtml(res.name || "")}</span>
    <span class="tool-status done">完成</span>`;
  details.appendChild(summary);
  const body = document.createElement("div");
  body.className = "tool-body";
  const item = document.createElement("div");
  item.className = "tool-item";
  item.innerHTML = `<div class="section-label">↩ 返回结果</div><pre class="result result-ok"></pre>`;
  body.appendChild(item);
  details.appendChild(body);
  appendNode(details);
  fillResultPre(item, res.preview);
}

function fillToolResult(ev) {
  // 已回填的卡片移出队列，保持队列只包含等待结果的工具
  ui.pendingToolCards = ui.pendingToolCards.filter(e => !e.filled);
  const results = ev.results || [];
  for (const res of results) {
    const name = res.name || "";
    // 按工具名从等待队列里找第一张同名卡片；同名并行调用按先后顺序配对
    let entry = ui.pendingToolCards.find(e => !e.filled && e.name === name);
    if (!entry) entry = ui.pendingToolCards.find(e => !e.filled && !e.name);
    if (entry) {
      entry.filled = true;
      const item = entry.card.querySelector(".tool-item");
      if (item) fillResultPre(item, res.preview);
      const status = entry.card.querySelector(".tool-status");
      if (status) {
        status.className = "tool-status done";
        status.textContent = "完成";
      }
    } else {
      appendStandaloneResult(res);
    }
  }
}

function appendStatusLine(text) {
  const line = document.createElement("div");
  line.className = "status-line";
  line.textContent = text;
  appendNode(line);
}

function appendNotice(kind, title, bodyText) {
  const card = document.createElement("div");
  card.className = `notice-card ${kind}`;
  card.innerHTML = `<div class="notice-title">${escapeHtml(title)}</div>
    <div class="notice-body md">${bodyText ? renderMarkdown(bodyText) : ""}</div>`;
  appendNode(card);
  return card;
}

// 完成事件到达时，去掉时间线末尾与回复重复的 AI 气泡（保留绿色完成卡片）
function removeTrailingAiBubble(replyText) {
  const nodes = dom.eventsLogEl.querySelectorAll(":scope > *");
  const last = nodes[nodes.length - 1];
  if (!last || !last.classList.contains("ai")) return null;
  if (!(replyText || "").trim()) return null;
  const mdEl = last.querySelector(".bubble .md");
  if (!mdEl) return null; // 仅有思考块无正文时保留原气泡
  const usage = last.querySelector(".usage-line")?.textContent || "";
  const think = last.querySelector("details.think-block");
  last.remove();
  return { usage, think };
}

/* ---------- 中断卡片 ---------- */
export function appendInterruptCard(question) {
  return appendNotice("interrupt", "⏸ 需要用户介入", question);
}

// 在中断卡片上挂回复输入行；onSubmit(input, row) 由编排层注入（避免渲染层依赖网络/SSE）
export function attachAskRow(card, onSubmit) {
  const row = document.createElement("div");
  row.className = "ask-row";
  const input = document.createElement("input");
  input.type = "text";
  input.placeholder = "输入回复，或完成浏览器登录后确认...";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.textContent = "提交并继续";
  btn.onclick = () => onSubmit(input, row);
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") btn.click();
  });
  row.append(input, btn);
  card.appendChild(row);
  input.focus();
}

/* ---------- 统一事件渲染（SSE 实时与历史回放共用） ---------- */
export function renderCompletedEvent(data) {
  const carried = removeTrailingAiBubble(data.reply);
  const card = appendNotice("completed", "✅ 调研完成", data.reply || "完整报告见右侧。");
  if (carried) {
    const body = card.querySelector(".notice-body");
    if (carried.think) body.appendChild(carried.think);
    if (carried.usage) {
      const u = document.createElement("div");
      u.className = "usage-line";
      u.textContent = carried.usage;
      body.appendChild(u);
    }
  }
}

export function renderEvent(event) {
  switch (event.type) {
    case "user_message":
      appendUserTurn(event.text || "");
      break;
    case "status":
      appendStatusLine(`任务状态：${event.status}`);
      break;
    case "ai_message":
      appendAiMessage(event);
      break;
    case "tool_call":
      appendToolCall(event);
      break;
    case "tool_result":
      fillToolResult(event);
      break;
    case "interrupt":
      appendInterruptCard(event.question);
      break;
    case "completed":
      renderCompletedEvent(event);
      break;
    case "error":
      appendNotice("error", "✖ 执行失败", event.message);
      break;
  }
}

export function clearTimeline(emptyText) {
  dom.eventsLogEl.innerHTML = `<div class="empty">${escapeHtml(emptyText || "")}</div>`;
  ui.pendingToolCards = [];
  tokenTotals.input = 0;
  tokenTotals.output = 0;
  tokenTotals.calls = 0;
  dom.tokenStatsEl.textContent = "";
}
