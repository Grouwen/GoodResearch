/* 工具层：纯函数，不触碰 DOM 与网络 */

export function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function fmt(n) {
  return (Number(n) || 0).toLocaleString("en-US");
}

export function usageBadge(usage) {
  if (!usage) return "";
  return `↑${fmt(usage.input_tokens)} · ↓${fmt(usage.output_tokens)} tok`;
}

/* Markdown 轻量渲染（输入已转义） */
export function renderMarkdown(md) {
  const lines = escapeHtml(md || "").split("\n");
  let html = "";
  let inCode = false;
  let inList = false;
  const closeList = () => { if (inList) { html += "</ul>"; inList = false; } };
  for (const line of lines) {
    if (line.startsWith("```")) {
      if (inCode) { html += "</code></pre>"; inCode = false; }
      else { closeList(); html += "<pre><code>"; inCode = true; }
      continue;
    }
    if (inCode) { html += line + "\n"; continue; }
    const inline = (s) => s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    if (line.startsWith("### ")) { closeList(); html += `<h3>${inline(line.slice(4))}</h3>`; }
    else if (line.startsWith("## ")) { closeList(); html += `<h2>${inline(line.slice(3))}</h2>`; }
    else if (line.startsWith("# ")) { closeList(); html += `<h1>${inline(line.slice(2))}</h1>`; }
    else if (line.startsWith("> ")) { closeList(); html += `<blockquote>${inline(line.slice(2))}</blockquote>`; }
    else if (/^\s*[-*]\s+/.test(line)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inline(line.replace(/^\s*[-*]\s+/, ""))}</li>`;
    }
    else if (/^\s*(---|===)\s*$/.test(line)) { closeList(); html += "<hr style='border:none;border-top:1px solid #1f2b47;margin:14px 0;'/>"; }
    else if (!line.trim()) { closeList(); }
    else { closeList(); html += `<p style="margin:5px 0;">${inline(line)}</p>`; }
  }
  if (inCode) html += "</code></pre>";
  closeList();
  return html;
}
