---
platform: pinduoduo
updated_at: 2026-12-10
---

## 拼多多（pinduoduo）商品调研操作经验（2026-12 更新）

### 1. 打开与登录
- 商品 URL：`https://mobile.yangkeduo.com/goods2.html?goods_id=<id>`（`goods.html` 同效）。
- 未登录时会 302 到 `login.html`，工具返回 `login_suspected=true` → 必须 ask_user 让用户在窗口中登录（推荐「扫码登录」，手机号验证码易触发频控）。
- 登录成功后再次打开商品页，URL 会带 `&uin=...` 参数，表示已登录态。登录态持久化在 `browser_profile/`，一次登录多轮可用。
- PC 站 `www.yangkeduo.com/goods.html?goods_id=` 会重定向到首页，不可用。

### 2. 商品详情页（H5 外链版）特征
- 页面为极简 H5：仅显示主图、补贴价（常被遮挡为「¥5?.?」，提示「前往APP查看价格」）、商品标题、「百亿补贴/品牌」标、参数（品牌/直径/容量/控制方式/食物接触材质/功率）和详情长图。
- **无店铺入口、无客服入口**：点击「商品详情」「品牌」标、「点击查看商品价格及其他说明」均无跳转或响应；`customer_service.html` 会重定向 `portal.html`。因此 **H5 端无法查营业执照、无法联系客服**，需在报告中如实记录「客服与店铺主体不可核实」。
- 商品参数直接通过 `browser_inspect_dom` 的 text 提取即可（在 DOM 中为纯文本）。

### 3. 详情长图规格识别
- 用 `browser_scroll_and_screenshot`（full_page=true, auto_slice=true）生成切片，再用 `analyze_detail_images_vision` 传入 `local_image_paths` 批量识别。
- 注意：页面截图分辨率有限时容易漏掉小字认证标志；也可尝试直接传详情图 URL 列表，但偶发无返回，需重试或改用本地切片。
- 长图通常只含功能卖点，**3C 证书/执行标准/额定电压常见缺失**，需在报告中列为「未公示」。

### 4. 评论页（关键）
- 评论页：`https://mobile.yangkeduo.com/goods_comments.html?goods_id=<id>`，可直接打开，首屏为 SSR 渲染，`browser_inspect_dom` 可拿到：
  - 标签统计（全部/最新/追加/有图/视频/回头客 + 好评标签 + 负面标签及数量）
  - **「此外该商品及同款有 N 条默认好评」**——判断好评真实性的关键指标
  - 首屏约 10–20 条评论正文、用户名、SKU、点赞数、商家/小助手回复、用户追问。
- **分页与标签切换受限**：点击「最新」「粘锅(x)」等标签后，接口 `https://mobile.yangkeduo.com/proxy/api/reviews/<goods_id>/list?label_id=...&page=1&size=20` 恒定返回 `{"data":[]}`（无 anti-content 签名被风控），页面显示「没有更多评价了」；直接导航该接口（带 cookie）同样返回空。http_fetch_public 无 cookie 访问返回 403。
- 因此 **差评/追评原文只能靠首屏 SSR + 标签数量统计推断**，务必在报告注明「差评详情受平台接口限制未能逐条核验」，不要臆造差评内容。
- 评论真实性审计点：比对首屏不同用户名下的评论文本，拼多多该类目常见**两条评论逐字相同**的模板刷评，以及「刚收到/刚拆开」式的开箱模板文。

### 5. 其他
- 商品搜索页 `search_result.html?search_key=...` 可用，但 H5 只显示价格/销量，不显示店铺名。
- 分享接口 `proxy/api/api/goods/share?goods_id=` 返回 `error_code 40003`；`customer_service.html`、`goods_detail.html` 均重定向门户。
- 站外口碑/企业核验走 tavily（黑猫投诉、天眼查、抽检通报、消费者报道），效果稳定。
