# 智枢星 设计系统（单一事实源）

> 用途：v3.0.0「枢纽指挥台」设计系统的令牌、语义色与刻度口径。**令牌取值、信号色语义、
> 设施三元编码、排印/圆角/间距刻度的唯一事实源就是本文件**；`style.css`、
> `web/mobile/mobile_app.html`、`static/admin_login.html` 的 `:root` 与之逐项一致，
> 由 `tests/test_design_tokens.py` 按 WCAG 相对亮度公式钉死。动效口径仍以
> [docs/CODE-STYLE.md](CODE-STYLE.md) 为准，本文件只定义颜色/排印/图形语言。

## 1. 两套主题

| 主题 | 载体 | 气质 | 取值要点 |
|---|---|---|---|
| **站厅白昼**（light） | `:root` | 纸白面 / 墨蓝字 / 角色拆分后的深靛蓝交互 | `--bg #f5f6fa`、`--surface #ffffff`、`--surface-2 #f7f8fc`；中性点阵与静态动线底图 |
| **夜间调度**（dark） | `html[data-theme="dark"]`（admin_login 为 `prefers-color-scheme: dark`） | 深海军蓝三级面 / 提亮信号色 / 去极光去发光 / 1px 发丝边 | `--bg #0b101e`、`--surface #131a2e`、`--surface-2 #1a2340` |

- 暗色是独立取值而不是反色；`#view-welcome` 欢迎页始终是夜间场景，页内局部覆盖
  `--t1: #f2f5fb`，因此 `.hstat b { color: var(--t1) }` 在欢迎页仍解析为浅色。
- 主题切换沿用 CODE-STYLE 口径：桌面 `theme-fading` 全站颜色过渡、移动端 `vtCircle` 优先，
  两处都先查 `prefers-reduced-motion`。

## 2. 品牌主色：按角色拆分

旧版单一 `--primary` 同时承担文字色与按钮底色，暗色下出现「白字 on `#818cf8` = 2.98:1」
的系统性失败。v3.0.0 起**不再定义或引用 `--primary`**，拆为五个角色令牌（三端同值）：

| 令牌 | 角色 | 站厅白昼 | 夜间调度 | 对比度（公式计算） |
|---|---|---|---|---|
| `--brand-fill` | 实心主按钮底 / 图标底 / 激活药丸填充 | `#4f46e5` | `#5b52e8` | 白字 on light = **6.29:1**；白字 on dark = **5.50:1** |
| `--brand-fill-hover` | fill 的悬停/按压深化（唯一 hover 明度机制） | `#4338ca` | `#4f46e5` | 白字 on light = **7.90:1**；白字 on dark = **6.29:1** |
| `--brand-on` | fill 之上的文字/图标 | `#ffffff` | `#ffffff` | 同上两行 |
| `--brand-text` | 文本、图标、激活态、链接、聚焦边框 | `#4338ca` | `#a5b4fc` | light on 白 **7.90:1** / on `--brand-soft` **7.02:1** / on bg **7.32:1**；dark on `--surface` **8.67:1** / on `--bg` **9.52:1** / on `--surface-2` **7.75:1** / on `--brand-soft` **6.91:1** |
| `--brand-soft` | 浅底（徽章 info / 选中 chip / 图标徽托） | `#eef1ff` | `#232a52` | 与 `--brand-text` 成对，见上 |

规则：底色/白字控件用 `fill` / `fill-hover` / `on`；文本、图标、激活态、链接用 `brand-text`；
浅底用 `brand-soft`。hover 明度只走 `--brand-fill-hover` / `--surface-2`，**不引入 brightness**。
`admin_login.html` 的 `.back` 链接恒在深色页背板上，固定使用浅品牌字 `#a5b4fc`
（on `#0b1020` = **9.50:1**，on `#141b33` = **8.53:1**），不随亮色取 `--brand-text` 深值。

## 3. 状态色与灰阶

| 令牌 | 站厅白昼 | 夜间调度 | 关键对比度 |
|---|---|---|---|
| `--ok` / `--ok-soft` | `#047857` / `#e7f6ef` | `#34d399` / `#0e2b22` | light on 白 **5.48:1**、on soft **4.92:1**；dark on surface **8.99:1**、on soft **7.87:1** |
| `--warn` / `--warn-soft` | `#b54708` / `#fef4e6` | `#fbbf24` / `#2e2410` | light on soft **4.99:1**；dark on soft **9.14:1** |
| `--bad` / `--bad-soft` | `#b42318` / `#feecea` | `#f87171` / `#331414` | light on soft **5.76:1**；dark on soft **6.07:1** |
| `--accent` | `#06b6d4` | `#22d3ee` | 装饰/路径辅助色，不承载正文 |
| `--t1` | `#0f1728` | `#e8edf8` | on surface：light **17.90:1** / dark **14.73:1** |
| `--t2` | `#3f4c63` | `#c3cce1` | on surface：light **8.66:1** / dark **10.74:1** |
| `--t3` | `#5b6780` | `#93a0bd` | light on 白 **5.68:1** / on bg **5.26:1** / on `--surface-2` **5.35:1**；dark on `--surface` **6.59:1** / on bg **7.23:1** / on `--surface-2` **5.89:1** |
| `--t4` | `#98a2b8` | `#5f6c8f` | **仅保留给非关键装饰描边，不承载文本、也不用做有意义的 UI 图标**（light on 白 **2.56:1**、dark on surface **3.32:1**，均低于非文本 3:1 门槛） |

- 文本最低使用 `--t3`：表头 `th`、图注、地图说明、placeholder、pending 占位、cmdk 副标、
  移动端眉题 `.ph-over` 与底栏 `.nav-item` 均已从 `--t4` 提到 `--t3`。
- 有意义的 UI 图标（关闭/悬浮/折叠箭头、设置行入口图标等）与输入框悬停描边使用 `--t3`
  （on surface：light **5.68:1** / on bg **5.26:1**；dark **6.59:1** / **5.89:1**），
  不再使用 `--t4`，满足 WCAG 1.4.11 非文本对比 ≥3:1。
- 深色侧栏/欢迎页为固定夜间场景，文本阈值同样 ≥4.5:1：`.nav-label` `#9aa8c2`
  （on `#0b1020` 7.89:1 / on `#141b33` 7.09:1）、`.brand .bt span` `#8d99b3`（6.62 / 5.95）、
  `.meta-row` `#8d99b3`、`.hero-foot` `#9aa8c2`（on `#070b17` 8.19:1）。

## 4. 焦点环

| 令牌 | 站厅白昼 | 夜间调度 | 对比度（对 surface / bg / surface-2） |
|---|---|---|---|
| `--focus-ring` | `#4338ca` | `#a5b4fc` | light **7.90 / 7.32 / 7.45**；dark **8.67 / 9.52 / 7.75** |

- 唯一键盘焦点指示：`:focus-visible { outline: 2px solid var(--focus-ring); outline-offset: 2px; }`
  （替换旧版低透明 `--ring` 盒阴影；`--ring` 已从三端移除）。
- **固定夜间场景的局部覆盖**：深色侧栏（`--side-1 #0b1020` / `--side-2 #141b33`）与欢迎页
  （`#070b17`）在明暗两主题下都是固定深色，亮色主题基准 `--focus-ring #4338ca` 在其上只有
  **2.40:1 / 2.15:1 / 2.49:1**（均低于 3:1）。因此 `style.css` 对
  `.sidebar, #view-welcome { --focus-ring: #a5b4fc; }` 做局部覆盖：`#a5b4fc`
  on `#0b1020` = **9.50:1**、on `#141b33` = **8.53:1**、on `#070b17` = **9.85:1**，
  覆盖侧栏全部 `nav-item` / `theme-btn` / `side-toggle` 与欢迎页 `.btn-hero` / `hero-nav` 链接。
  `tests/test_design_tokens.py` 对 `--side-1` / `--side-2` / `#070b17` 求对比并断言该局部覆盖存在。
- 输入框/下拉/文本域聚焦：`border-color: var(--focus-ring)` + 2px 实色 outline（替换 `#a5b0fc`）。
  命令面板搜索框改用 `.cmdk-head:focus-within::after` 在圆角搜索行内侧绘制 2px 容器级焦点环，
  输入框自身不再绘制贴边直角方框。
- 防遮挡：桌面滚动容器 `.main` 设 `scroll-padding-top: 72px; scroll-padding-bottom: 96px`，
  移动端 `.page`/`.chat-scroll` 设 `scroll-padding-top: 72px; scroll-padding-bottom: 104px`，
  聚焦元素统一 `scroll-margin-block: 96px`（WCAG 2.4.11）。
- `admin_login.html` 同源使用 `--focus-ring`；`.back:focus-visible` 在深色背板上用 `#a5b4fc`。

## 5. 枢纽导向标识语法：信号色语义

中性墨色底上只让信号色说话：

| 颜色 | 语义 | 承载令牌 / 场景 |
|---|---|---|
| 靛蓝 | **交互**：主操作、焦点、激活、链接 | `--brand-fill` / `--brand-fill-hover` / `--brand-on` / `--brand-text` / `--brand-soft` / `--focus-ring` |
| 青 | **路径 / 起点** | `--path-route`、`--path-origin`、`--accent`、KPI 动线顶线、悬停准星 |
| 绿 | **终点 / 到达 / 正常** | `--path-dest`、`--ok`、健康点在线态、面板路线头 |
| 琥珀 | **等待与设施**：楼梯 / 扶梯 / 直梯 / 提醒 | `--warn`、`--fac-stairs`、`--fac-escalator`、`--fac-elevator`、`--canvas-landmark` |
| 红 | **拥挤 / 阻断 / 错误** | `--bad`、`--fac-crowd` |
| 紫 | **退出动线**：已从全站动线清除（无 `rgba(124,58,237,…)` / `rgba(139,92,246,…)`） | 动线改走 靛 → 青 → 绿 |

- 路径起终点令牌：`--path-origin`（light `#0e7490` on `--canvas-bg #eef1f8` = **4.74:1**；
  dark `#22d3ee` on `#0a1224` = **10.33:1**）、`--path-dest`（light `#047857` = **4.85:1**；
  dark `#34d399` = **9.71:1**）、`--path-route`（light `#0284c7` = 3.62:1；dark `#38bdf8` = 8.71:1）。
  三者与设施色令牌值互不相同，起终点不再与直梯/设施撞色。
- 数据数字去渐变：`.kpi.accent .kpi-value` 与 `.hstat b` 为纯色 `var(--t1)` + `tabular-nums`；
  全仓仅保留 `.hero h1 em` 一处品牌渐变字（`background-clip: text` 唯一命中）。

## 6. 设施「色 + 纹样 + 字」三元编码

同一张表在桌面 `static/app.js` 与移动端 `mobile_app.html` 的 `FACILITY_STYLE` 中逐项一致，
图例 `.sw-*` 与 CSS 令牌同值（`--fac-*`）；Canvas 用 `facilityFill()` 以 8px tile 生成
`CanvasPattern` 填充纹样，图例以 CSS 渐变纹样 + 中文标签呈现，**不只靠颜色区分**（WCAG 1.4.1）：

| 设施 | 键 | 中文标签 | 颜色令牌 / 取值 | 纹样键 | 纹样（图案） | 图例类 |
|---|---|---|---|---|---|---|
| 直梯 | `elevator` | 直梯 | `--fac-elevator` `#f59e0b`（琥珀） | `solid` | 实心 | `.sw-elevator` |
| 扶梯 | `escalator` | 扶梯 | `--fac-escalator` `#fbbf24`（琥珀） | `diagonal` | 斜纹（45°） | `.sw-escalator` |
| 楼梯 | `stairs` | 楼梯 | `--fac-stairs` `#b45309`（深琥珀） | `horizontal` | 横纹（0°） | `.sw-stairs` |
| 拥挤区 | `crowd` | 拥挤区 | `--fac-crowd` `#ef4444`（红） | `dots` | 点阵 | `.sw-crowd` |

`patternLabel` 同步记录中文纹样名（实心 / 斜纹 / 横纹 / 点阵）。桌面地图图例 9 项与
微调图例全部由 `.swatch.sw-*` 类驱动，`index.html` 不再有内联 hex 背景。

图表序列色同样只走令牌：`--chart-1..5`（light `#0284c7 / #b45309 / #059669 / #64748b / #dc2626`；
dark `#38bdf8 / #f59e0b / #34d399 / #94a3b8 / #f87171`）。微调图固定映射
`[损失, BLEU-4, ROUGE-1, ROUGE-L] = [chart-5, chart-1, chart-3, chart-2]`。

## 7. 排印

- **字栈（三端同值）**：拉丁优先 `"SF Pro Text", "Segoe UI", system-ui, -apple-system` →
  中文 `"PingFang SC", "HarmonyOS Sans SC", "MiSans", "Microsoft YaHei"` → `sans-serif`；
  令牌 `--font-sans`。不加载外部字体、不依赖 `@font-face`。
- **字重诚实化**：`font-synthesis-weight: none`；中文展示字重封顶 **700**，清掉 800/900 声明。
- **等宽族**：`--font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace`，用于
  ID / 坐标 / 分数 / 步数与代码块（`code`、`pre`、`.kbd`、`details.raw pre`、设置输入框、
  `#rlObs`、`#llmTuneConfig`）。
- 数字一律 `font-variant-numeric: tabular-nums`（`.num` / KPI / 表格计数）。
- Canvas 字体读 `getComputedStyle(document.body).fontFamily`，不硬编码字体名。
- 移动端英文眉题（ROUTE DETAILS / HUB NAVIGATION / PASSENGER / PREFERENCES / SYSTEM）
  已改为中文微标签：行程票 / 站内导向 / 我的 / 偏好 / 系统。

## 8. 圆角、间距与图标

- **圆角三档**：面板 `--r-panel: 16px`、次级面板 `--r-panel-sm: 14px`、
  控件 `--r-ctl: 10px`、胶囊 `--r-pill: 999px`；圆形用 `50%`。微型内嵌标记
  （色块 / 内联代码 / 气泡角）允许 `4px`。`--r-lg/--r-md/--r-sm` 为三档别名。
  桌面 `style.css`、`admin_login.html` 与移动端 `mobile_app.html` 已全量归位，不再出现
  7/8/9/11/12/15/17/18/22/26 等散值（移动端组件级圆角/间距在 v3.0.0 第 5 批收口并由
  `tests/test_frontend_regression.py` 静态断言）。
- **间距刻度（4px 基准）**：`--space-1: 4px`、`--space-2: 8px`、`--space-3: 12px`、
  `--space-4: 16px`、`--space-5: 20px`、`--space-6: 24px`；桌面 `style.css` 与
  `admin_login.html` 的 padding / margin / gap 全量归位（9/11/13/15/22 等散值清零）。
  移动端组件级圆角/间距已在 v3.0.0 第 5 批全量归位（`:root` 同一令牌 + 组件值全量替换）。
- **图标规范**：`static/assets/icons.svg`（v6.1），24×24 网格、`stroke-width: 1.8` 圆头描边、
  `stroke="currentColor"` 随主题着色；不混用 emoji 与字形符号（`⟳` / `✓` / `✕` 已替换为
  sprite / CSS mask 图形）。v6.1 新增 `i-walk`、`i-crowd-off`、`i-restroom`、`i-luggage`、
  `i-clock`、`i-wheelchair`、`i-train`、`i-refresh`；所有 sprite 引用为 `?v=6.1`。
  新增 symbol 必须升版本号并同步 `index.html`、`app.js` 引用。

## 9. 文件映射与守护

| 文件 | 承载 |
|---|---|
| `src/zhishuxing/webapp/static/style.css` | 桌面令牌 + 分层（tokens → base → shell/layout → components → states → motion → responsive → reduced） |
| `web/mobile/mobile_app.html` | 移动端 `:root` / 暗色令牌同值、焦点环、字栈/字重、中文眉题、设施表与纹样图例 |
| `src/zhishuxing/webapp/static/admin_login.html` | 管理登录页同源角色令牌、焦点环、无 JS 跟随 `prefers-color-scheme` |
| `src/zhishuxing/webapp/static/assets/icons.svg` | 图标 sprite（v6.1） |
| `tests/test_design_tokens.py` | 解析三端令牌 + WCAG 相对亮度公式断言对比对与同值 |
| `tests/test_frontend_regression.py` | 结构回归：无 `var(--primary)`、无 emoji、sprite 版本、设施表一致、分层/无重复覆盖等 |

**诚实边界**：本文件的对比度均为按 WCAG 相对亮度公式计算的结果，不是渲染工具实测；
字体回退、纹样辨识度与真实浏览器观感须在真实浏览器复核。
