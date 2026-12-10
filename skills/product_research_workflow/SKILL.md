---
name: product_research_workflow
description: 商品调研全流程标准作业程序（页面打开与登录接管、长图规格识别、差评追评精读、客服问询、公司核查与报告输出）。
---

# 商品调研全流程 SOP

## 1. 启动与平台经验复用
1. 先调用 `browser_open_page` 打开商品链接，识别电商平台（如 `taobao` / `jd` / `pinduoduo` / `1688`）。
2. 若平台已有历史经验，调用 `read_experience(platform)` 获取登录、评论、详情与客服选择器定位；若页面已改版导致经验失效，回退至 `browser_inspect_dom` 与 `browser_get_xhr_responses` 实时分析。
3. 若检测到 `login_suspected=true` 或出现滑块/扫码拦截，立即调用 `ask_user` 通知用户在本地浏览器中亲自完成登录/验证后再恢复。

## 2. 四维信息采集
1. **参数详情**：提取 DOM 结构化参数；对图片化长详情页使用 `browser_scroll_and_screenshot` 或 `analyze_detail_images_vision` 切片并调用 Vision 模型提炼参数。
2. **评论真实反馈**：
   - 分页精读**差评**与**追评**；
   - **好评**只记录总数，调用 `dump_positive_reviews` 按上限落盘纯文字，再按需用 `search_positive_reviews` 检索核实具体优点或争议点。
3. **客服询问**：汇总 2~4 个最关键的客观参数/质保/售后问题，调用 `chat_customer_service`（遵守 AI 超时转人工及人工等待超时规则）。
4. **公司与站外口碑**：使用 `inspect_business_license_vision` 识别店铺营业执照主体，再用 `tavily_web_search` 调研企业主体/代工厂关系、成立年限、注册资本、处罚涉诉、黑猫投诉及知乎/B站/小红书评价。

## 3. 报告交付与经验沉淀
1. 调用 `save_research_report` 输出结构化 Markdown 报告，明确区分“已核实事实（含证据出处）”与“待确认/未能核实项”。
2. **仅当全部核心环节正常完成且未发生未解决报错时**，调用 `save_experience(platform, content)` 总结或更新当前平台的操作经验（同步刷新写入日期）。
