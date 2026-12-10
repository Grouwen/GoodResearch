# GoodResearch — 商品真实反馈调研 Agent

个人免费、开源、本地部署的商品调研 Agent。输入一个商品链接，自动从 **评论区、商品详情、店铺客服、公司主体与站外口碑** 四个维度采集并交叉验证，输出客观调研报告。

---

## 核心特性

1. **四维一体真实调研**
   - **评论区去伪存真**：分页精读差评与追评；好评仅统计数量并将纯文字落盘至任务目录，按需通过向量检索核实争议点。
   - **详情页长图 Vision 解析**：Playwright 滚动触发懒加载并切片截图，分批交由支持 Vision 的多模态模型提取关键规格参数。
   - **AI / 转人工客服状态机**：优先与 AI 客服沟通；当 AI 超时（默认 10s）或回答“不知道”时自动发送 `转人工`，并等待人工客服回复（默认 30s 超时）。
   - **公司主体与站外舆情**：Vision 识别店铺营业执照主体，配合 Tavily 检索品牌/代工厂（OEM/ODM）关系、成立年限、注册资本、行政处罚/涉诉与黑猫投诉等口碑。
2. **LangGraph 编排与安全持久化**
   - **零外部数据库依赖**：使用本地 SQLite（含 `langgraph-checkpoint-sqlite` 断点恢复）、任务隔离的 Chroma 向量库与本地文件系统。
   - **持久化登录态**：Playwright 登录凭证保存于 `browser_profile/`；遇到未登录或滑块验证时通过 `ask_user` 暂停，由用户亲自操作浏览器后恢复。
   - **动态工具加载与上下文管理**：总工具数 `<= 12` 时直接绑定，超过 `12` 个时启用 `tool_search` 检索并动态绑定；大工具结果自动落盘；仅保留最近 20 个完整用户轮并注入更早轮次的用户输入索引；每次推理将 `Agent.md` 动态注入最近一次对话轮次。
   - **技能与经验闭环**：内置 `agent-skill` 渐进式披露技能（`skills/`）及按平台沉淀与自愈的经验库（`experiences/`，仅在任务成功时更新日期与内容）。

---

## 快速开始

### 1. 环境准备（Python 3.12.3 + `uv`）

```bash
# 安装依赖并创建虚拟环境
uv sync --python 3.12.3

# 安装 Playwright Chromium 浏览器内核（若在 user_config.json 指定本地 Chrome/Edge 路径则可跳过）
uv run playwright install chromium
```

### 2. 配置文件

复制模板文件并填入你的密钥与偏好：

```bash
cp .env.example .env
cp user_config.example.json user_config.json
```

* **`.env`**：填写 `LLM_PROVIDER`（`openai` 或 `anthropic`，模型需支持 Vision）、`LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`、OpenAI 兼容 `EMBEDDING_*` 配置，以及 `TAVILY_API_KEY`。
* **`user_config.json`**：调整浏览器 `headless`（默认 `false` 有头模式，方便扫码登录）、`executable_path`（可选指定本地 Chrome/Edge/Chromium 可执行文件路径）或 `channel`（如 `"chrome"` / `"msedge"`）、客服等待超时、好评落盘上限、20 轮与大结果截断阈值等参数。

---

## 使用方式

### 方式一：启动本地 Web UI（推荐）

```bash
uv run good-research serve --host 127.0.0.1 --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000`，粘贴商品链接即可查看实时工具执行进度、处理登录/验证中断卡片、阅读最终报告与切片截图，并支持多轮追问。

### 方式二：CLI 终端交互

```bash
# 发起商品调研
uv run good-research research "https://item.jd.com/1000123456.html" --prompt "重点核实噪音与售后条款"

# 查看历史任务
uv run good-research tasks
```

---

## 目录说明

* `src/good_research/agent/`：`Agent.md` 安全与行为红线、LangGraph 状态图、20 轮上下文与记忆管理、动态工具注册与编排器
* `src/good_research/browser/`：Playwright 持久化浏览器与 XHR 拦截、长图切片、AI/转人工客服状态机
* `src/good_research/storage/`：SQLite 任务与轮次持久化、Chroma 向量检索、`agent_space/<task_id>/` 任务隔离空间
* `src/good_research/server/`：FastAPI 后端（SSE 流式推送）与本地单页 Web UI
* `skills/`：渐进式披露技能（`SKILL.md`）
* `experiences/`：按电商平台自动沉淀的操作经验（含更新日期）

---

## 安全与隐私提示

* `.gitignore` 已默认忽略 `.env`、`user_config.json`、`browser_profile/`、`agent_space/`、`data/`、`memory/`，切勿将包含登录态 Cookie 与 API Key 的目录提交到公开仓库。
* `Agent.md` 内置强红线：**严禁**利用登录态执行加购、下单、付款、改地址、发评价等交易/账号写操作。

## 开发测试

```bash
uv run pytest -v
```
