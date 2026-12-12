/* API 层：后端接口的唯一网络入口（fetch 封装） */

export async function listTasks() {
  const resp = await fetch("/api/tasks");
  return resp.json();
}

export async function getTaskDetail(taskId) {
  const resp = await fetch(`/api/tasks/${encodeURIComponent(taskId)}`);
  if (!resp.ok) return null;
  return resp.json();
}

export async function getTaskEvents(taskId) {
  const resp = await fetch(`/api/tasks/${encodeURIComponent(taskId)}/events/history`);
  return resp.ok ? resp.json() : [];
}

export async function createTask(productUrl, userPrompt) {
  const resp = await fetch("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      product_url: productUrl,
      user_prompt: userPrompt || null,
    }),
  });
  return resp.json();
}

export async function resumeTask(taskId, answer) {
  const resp = await fetch(`/api/tasks/${encodeURIComponent(taskId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answer }),
  });
  return resp.json();
}

export async function sendFollowup(taskId, message) {
  const resp = await fetch(`/api/tasks/${encodeURIComponent(taskId)}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  return resp.json();
}
