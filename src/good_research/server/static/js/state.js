/* 状态层：DOM 元素引用 + 页面可变状态（全应用共享的唯一状态源） */

export const dom = {
  urlInput: document.getElementById("urlInput"),
  promptInput: document.getElementById("promptInput"),
  startBtn: document.getElementById("startBtn"),
  refreshBtn: document.getElementById("refreshBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  taskListEl: document.getElementById("taskList"),
  eventsLogEl: document.getElementById("eventsLog"),
  reportBodyEl: document.getElementById("reportBody"),
  tokenStatsEl: document.getElementById("tokenStats"),
  followupInput: document.getElementById("followupInput"),
  followupBtn: document.getElementById("followupBtn"),
};

export const ui = {
  activeTaskId: null,
  activeSource: null,      // 当前 EventSource 连接
  pendingToolCards: [],    // 等待结果回填的工具卡片队列（每个工具独立一张卡片）
};

export const tokenTotals = { input: 0, output: 0, calls: 0 };
