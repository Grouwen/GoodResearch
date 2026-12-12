/* 入口编排层：交互事件绑定 / 页面流程（任务创建、历史选择、中断回复、追问） */

import * as api from "./api.js?v=20261211b";
import { appendUserTurn, attachAskRow, clearTimeline, renderEvent } from "./render.js?v=20261211b";
import { dom, ui } from "./state.js?v=20261211b";
import { escapeHtml, renderMarkdown } from "./utils.js?v=20261211b";
import { connectEvents } from "./sse.js?v=20261211b";

/* ---------- 任务列表 / 报告 ---------- */
async function loadTasks() {
  const tasks = await api.listTasks();
  dom.taskListEl.innerHTML = "";
  for (const t of tasks) {
    const div = document.createElement("div");
    div.className = `task-item ${t.task_id === ui.activeTaskId ? "active" : ""}`;
    div.innerHTML = `
      <div class="task-meta">
        <span>${escapeHtml(t.platform || "web")}</span>
        <span class="badge ${escapeHtml(t.status)}">${escapeHtml(t.status)}</span>
      </div>
      <div class="task-url" title="${escapeHtml(t.product_url)}">${escapeHtml(t.product_url)}</div>`;
    div.onclick = () => selectTask(t.task_id);
    dom.taskListEl.appendChild(div);
  }
}

async function loadTaskReport(taskId) {
  const data = await api.getTaskDetail(taskId);
  if (!data) return { status: null };
  let html = renderMarkdown(data.report_markdown);
  if (!data.report_markdown) html = '<div class="empty">该任务暂无报告（可能未完成或中断）。</div>';
  if (data.images && data.images.length) {
    html += "<h3>页面与长图切片证据</h3><div class='images-grid'>";
    for (const img of data.images) {
      const src = `/api/tasks/${encodeURIComponent(taskId)}/images/${encodeURIComponent(img)}`;
      html += `<a href="${src}" target="_blank" rel="noopener"><img src="${src}" alt="${escapeHtml(img)}" title="${escapeHtml(img)}" /></a>`;
    }
    html += "</div>";
  }
  dom.reportBodyEl.innerHTML = html;
  return { status: data.task ? data.task.status : null };
}

async function selectTask(taskId) {
  ui.activeTaskId = taskId;
  await loadTasks();

  // 1) 报告与截图
  const { status } = await loadTaskReport(taskId);

  // 2) 回放完整执行流程（含思考 / 工具调用 / token 消耗）
  const items = await api.getTaskEvents(taskId);
  clearTimeline(
    items.length
      ? ""
      : "该任务创建于事件落库功能上线之前，运行时的工具调用与思考过程未被记录；报告仍可查看。"
  );
  for (const item of items) renderEvent(item.event);

  // 3) 按当前状态恢复交互：待回复的中断重新挂上输入行；运行中的任务接续实时流
  if (status === "waiting_user") {
    attachAskRowToLastInterrupt();
  } else if (status === "running" || status === "pending") {
    const lastOffset = items.length ? items[items.length - 1].offset : -1;
    attachLiveStream(taskId, lastOffset + 1);
  }
}

/* ---------- 实时流 / 中断回复 ---------- */
function attachLiveStream(taskId, since) {
  connectEvents(taskId, since, {
    onEvent: renderEvent,
    onStatus: loadTasks,
    onInterrupt: () => {
      attachAskRowToLastInterrupt();
      loadTasks();
    },
    onCompleted: async () => {
      await loadTaskReport(taskId);
      loadTasks();
    },
    onError: loadTasks,
  });
}

function attachAskRowToLastInterrupt() {
  const cards = dom.eventsLogEl.querySelectorAll(".notice-card.interrupt");
  if (cards.length) attachAskRow(cards[cards.length - 1], submitInterruptAnswer);
}

async function submitInterruptAnswer(input, row) {
  if (!ui.activeTaskId) return;
  const answer = input.value.trim();
  if (!answer) { input.focus(); return; }
  row.remove();  // 卡片保留作为历史，仅移除输入行
  appendUserTurn(answer);
  const data = await api.resumeTask(ui.activeTaskId, answer);
  attachLiveStream(ui.activeTaskId, data.event_offset || 0);
}

/* ---------- 交互 ---------- */
dom.startBtn.onclick = async () => {
  const productUrl = dom.urlInput.value.trim();
  if (!productUrl) { dom.urlInput.focus(); return; }
  clearTimeline();
  dom.reportBodyEl.innerHTML = '<div class="empty">正在调研中...</div>';
  const userTurnText = `调研商品：${productUrl}` + (dom.promptInput.value.trim() ? `\n关注：${dom.promptInput.value.trim()}` : "");
  appendUserTurn(userTurnText);
  const data = await api.createTask(productUrl, dom.promptInput.value.trim());
  ui.activeTaskId = data.task_id;
  await loadTasks();
  attachLiveStream(data.task_id, data.event_offset || 0);
};

dom.followupBtn.onclick = async () => {
  if (!ui.activeTaskId) return;
  const message = dom.followupInput.value.trim();
  if (!message) { dom.followupInput.focus(); return; }
  dom.followupInput.value = "";
  appendUserTurn(message);
  const data = await api.sendFollowup(ui.activeTaskId, message);
  attachLiveStream(ui.activeTaskId, data.event_offset || 0);
};
dom.followupInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") dom.followupBtn.click();
});

dom.newChatBtn.onclick = () => {
  if (ui.activeSource) { ui.activeSource.close(); ui.activeSource = null; }
  ui.activeTaskId = null;
  clearTimeline("输入商品链接开始新的调研，或从左侧选择历史任务查看完整流程与报告。");
  dom.reportBodyEl.innerHTML = '<div class="empty">任务完成后将在此展示完整调研报告与截图证据。</div>';
  dom.urlInput.value = "";
  dom.promptInput.value = "";
  loadTasks();
  dom.urlInput.focus();
};

dom.refreshBtn.onclick = loadTasks;
loadTasks();
