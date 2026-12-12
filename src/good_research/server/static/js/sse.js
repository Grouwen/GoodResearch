/* SSE 传输层：EventSource 连接管理与事件分发（回调注入，不直接渲染） */

import { ui } from "./state.js?v=20261211b";

/**
 * 连接任务事件流。hooks:
 *  - onEvent(event)        所有事件统一分发（含渲染）
 *  - onStatus()            status 事件后的副作用（如刷新任务列表）
 *  - onInterrupt()         中断事件后的副作用（如挂输入行）
 *  - onCompleted()         完成事件后的副作用（如刷新报告）
 *  - onError()             错误/断连后的副作用
 */
export function connectEvents(taskId, since = 0, hooks = {}) {
  const { onEvent = () => {}, onStatus, onInterrupt, onCompleted, onError } = hooks;
  if (ui.activeSource) ui.activeSource.close();
  const src = new EventSource(`/api/tasks/${encodeURIComponent(taskId)}/events?since=${since}`);
  ui.activeSource = src;
  const dispatch = (e) => onEvent(JSON.parse(e.data));

  // status 与普通事件统一分发一次；onStatus 仅作为副作用钩子（刷新任务列表）
  for (const type of ["user_message", "ai_message", "tool_call", "tool_result"]) {
    src.addEventListener(type, dispatch);
  }
  src.addEventListener("status", (e) => {
    dispatch(e);
    onStatus?.();
  });
  src.addEventListener("interrupt", (e) => {
    dispatch(e);
    onInterrupt?.();
    src.close();
  });
  src.addEventListener("completed", async (e) => {
    dispatch(e);
    await onCompleted?.();
    src.close();
  });
  src.addEventListener("error", (e) => {
    if (e.data) dispatch(e);
    onError?.();
    src.close();
  });
}
