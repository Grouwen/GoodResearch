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
* **`user_config.json`**：非敏感的运行参数。所有字段均有默认值，可只写需要覆盖的项。完整参数如下：

  **browser（浏览器）**

  | 字段 | 类型 | 默认值 | 说明 |
  |---|---|---|---|
  | `mode` | `"launch"` / `"cdp"` | `"launch"` | `launch` 由 Playwright 启动持久化浏览器；`cdp` 附加到真实 Chrome，详见下文「CDP 附加模式」 |
  | `headless` | bool | `false` | 是否无头模式；默认有头，方便扫码登录（`cdp` 模式下无效，浏览器由外部启动） |
  | `profile_dir` | string | `"browser_profile"` | 浏览器 profile 目录，登录态存于此；相对路径基于项目根目录解析 |
  | `executable_path` | string / null | `null` | 本地 Chrome/Edge/Chromium 可执行文件绝对路径；留空则由 Playwright/系统查找 |
  | `channel` | string / null | `null` | 浏览器频道，如 `"chrome"` / `"msedge"`；与 `executable_path` 二选一 |
  | `cdp_endpoint` | string | `"http://127.0.0.1:9222"` | `cdp` 模式下的调试端口地址（自动去除尾部 `/`） |
  | `cdp_auto_launch` | bool | `true` | `cdp` 模式下端口未就绪时是否自动拉起带调试端口的 Chrome |
  | `close_on_exit` | bool | `true` | 服务退出时是否同步关闭「自动拉起」的浏览器；手动启动的浏览器不受影响 |

  **customer_service（店铺客服）**

  | 字段 | 类型 | 默认值 | 说明 |
  |---|---|---|---|
  | `ai_timeout_seconds` | int (≥1) | `10` | AI 客服回复超时秒数，超时后转人工 |
  | `human_trigger_text` | string | `"转人工"` | 触发转人工的关键词 |
  | `human_timeout_seconds` | int (≥1) | `30` | 人工客服回复等待超时秒数 |

  **reviews（评论采集）**

  | 字段 | 类型 | 默认值 | 说明 |
  |---|---|---|---|
  | `max_positive_reviews_dump` | int (≥0) | `500` | 纯文字好评落盘上限（好评仅统计数量，文字落盘供向量检索核实争议点） |

  **context（上下文管理）**

  | 字段 | 类型 | 默认值 | 说明 |
  |---|---|---|---|
  | `max_recent_turns` | int (≥1) | `20` | 保留完整消息的最近轮数；更早轮次仅注入用户输入索引 |
  | `tool_output_truncate_chars` | int (≥200) | `4000` | 单条工具结果落盘/截断阈值 |

  **vision（长图视觉解析）**

  | 字段 | 类型 | 默认值 | 说明 |
  |---|---|---|---|
  | `slice_max_height_px` | int (≥200) | `2000` | 长图切片的最大高度（像素） |
  | `slices_per_batch` | int (≥1) | `4` | 每批送 Vision 模型处理的切片数量 |

  完整示例见 `user_config.example.json`。

#### CDP 附加模式（`browser.mode = "cdp"`）

Playwright 通过 CDP 附加到真实 Chrome 实例（零 Playwright 启动参数、真实指纹与登录态），在其中新开专属标签页执行任务；服务停止时只断开连接、只关闭自己的标签页，**不会关闭你的浏览器**。

默认 `cdp_auto_launch: true`：启动服务时若 9222 端口没有就绪的 Chrome，程序会自动以独立进程拉起本机 Chrome/Edge（仅带 `--remote-debugging-port` 与 `--user-data-dir=browser_profile/` 两个参数），并等待其就绪后连接。若中途手动关闭了该浏览器，下次任务会自动检测断线并重新拉起连接（登录态落盘不丢），无需重启服务。

默认 `close_on_exit: true`：服务退出（Ctrl+C）时**自动拉起的浏览器**同步关闭；你手动启动的浏览器不受影响。若希望服务退出后浏览器保持运行（登录态热存、下次秒连），将其设为 `false`。

也可手动提前启动（与自动拉起完全等效，例如想在别的机器路径放 profile 时）：

```bash
# Chrome 136+ 不允许对默认用户目录开启调试端口，必须指定独立 --user-data-dir
chrome.exe --remote-debugging-port=9222 --user-data-dir="F:\chrome-gr-profile"
```

首次运行时在该浏览器窗口中登录一次电商账号即可长期复用（登录态存于 `browser_profile/`，与 `launch` 模式共用同一份 profile）。若 `cdp_auto_launch` 设为 `false` 且未手动启动，服务会在启动阶段给出明确的连接失败报错。

---

## 使用方式

启动本地 Web UI（唯一入口）：

```bash
uv run good-research --host 127.0.0.1 --port 8000
```

打开浏览器访问 `http://127.0.0.1:8000`，粘贴商品链接即可查看实时工具执行进度、处理登录/验证中断卡片、阅读最终报告与切片截图，并支持多轮追问与历史任务完整回放。

`Ctrl+C` 可在约 20 秒内有界退出（uvicorn 优雅关闭超时 + 浏览器连接有界断开，无需强制结束进程）。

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
