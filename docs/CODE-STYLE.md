# 智枢星 代码风格

> 用途：给改本仓代码的人与 AI。静态检查是 pyflakes（0 告警门禁）；约定来自四条设计原则与
> 既有实践（详见 `docs/ARCHITECTURE.md`）。
> 设计令牌、语义色、设施三元编码与排印/圆角/间距刻度的单一事实源见
> [docs/DESIGN.md](DESIGN.md)（v3.0.0 起；本文件只保留代码风格与动效口径）。

## 代码风格

- Python ≥3.10；分层：`core/`（领域内核，不依赖 torch 与网络）→ `rl/`（算法与环境）→
  `llm/`（对话链路）→ `planning/`（高德）→ `analysis/`（报告与绘图）→ `webapp/`（Flask）。
- 单一来源纪律：字体配置、`moving_average`、CSV IO、合成数据生成器只在 `analysis/`；
  别处再写一份就是回归（已修过的历史问题，见 ARCHITECTURE）。

## 命名与结构约定

- 产物命名是契约：`{algorithm}_env_{env_name}_number_{n}_seed_{s}.npy` 与
  `{algorithm}_actor_number_{n}_step_{k}k_agent_{id}.pth`，读写双方都依赖，不能改。
- 配置键走 `SETTINGS` 注册表；退出码与降级状态写进注册表（`degrades_to`）。
- 跨端偏好契约：`POST /api/chat` 移动端发送 `prefs = {strategy, walk, crowd, note}`（不生效的
  `transit`/`pace` 不得进入请求体）；桌面 `/api/chat` 只发 `{strategy, walk, crowd}`，桌面
  `/api/plan` 另发 `prefer_elevator`/`need_restroom` 布尔。后端 `profile_from_api_prefs` 统一读
  `prefs.note` 自由文本与结构化键；改契约同步 `static/app.js`、`web/mobile/mobile_app.html`、
  `llm/profile.py` 与 `tests/test_api.py` / `tests/test_frontend_regression.py`。
- 设置写回只走 `settings.py`（模块级锁 + 同目录唯一临时文件原子替换 + `reload_env()`）；保存后
  回调同步运行层 LLM 适配器，清空密钥切回 Mock 并关闭旧客户端，不在路由层直接写 `.env`。
- 可选依赖隔离：`torch`/`mlagents_envs`/`openai` 全部懒加载或可选组，core 对它们无硬依赖。

## 错误处理与已知陷阱

- 在线能力必须可降级：LLM 失败 → 确定性模板（`real_adapter_error` 如实上报），不许 500 糊脸。
- 对外输出一律掩码（`mask_value()`），任何新接口不得回显明文密钥。
- 路径只由 `config.paths` 推导，禁止相对 CWD 的 `Path("data/...")` 写法。
- `matplotlib.use("Agg")` 在 `analysis/plotting.py` 顶层——绘图模块必须先 import 它再 pyplot。
- Windows 控制台 cp936：中文输出先 `set PYTHONIOENCODING=utf-8`。
- 全链路都是请求/响应，没有 SSE/WebSocket（`/api/chat` 一次返回完整回答）。

## 前端动效规范(v3.0.0 动效减法与因果化定型)

适用面:控制台(templates/index.html + static/style.css + app.js)与移动端 PWA
(web/mobile/mobile_app.html);令牌事实来源是三端 `:root` 与 [docs/DESIGN.md](DESIGN.md),
动效口径以本章为准。

- **语义判据(一句话)**:每个动效必须能翻译成交通语义——到站、开门、发车、沿线行进;
  翻译不出来的就不做。悬停 = 到站微抬升(translateY(-1px)+shadow-sm,transform `--dur-1`、
  阴影 `--dur-2`);面板/侧栏/弹层开合 = 开门关门(退场比进场快约 20%);页面切换 = 旧页
  发车离站、新页到站定格;数据解释动效 = 沿动线行进与到站(路线/图表描线、到站环、
  KPI 信号条、行状态交叉)。
- **频次门(先看触发频次,再挑时长)**:
  - 键盘高频入口(Ctrl/⌘+K 命令面板、Alt+1..7 切视图、快捷键切换)**0ms**:命令面板打开
    不做入场动画(`fadeIn/popIn` 不再挂 `.cmdk`),只留选中行 ≤120ms 背景过渡;
  - 几十次/日(hover、按压、chip、行高亮、屏内药丸滑轨)≤120–180ms(`--dur-1`/`--dur-2`);
  - 偶发(弹层、抽屉、Dock 开合、对话引擎面板)180–240ms(`--dur-3`/`--dur-4`),
    退场用 `--dur-2`(比进场快约 20%);
  - 罕见(欢迎页编排、空态描线、图片加载淡入、路线/曲线首次描线)≤700ms,确有需要超出时
    必须就地注释豁免原因(如欢迎页特性卡光泽 `0.6s`、`.reveal` `0.55s`)。
- **三缓动 + 时长阶梯**:进场/出现/到站 = `--ease-out`;屏内移动(滑动药丸、滑轨) =
  `--ease-in-out`;几何开合(侧栏/抽屉/页面 push)= `--ease-drawer`;常速行进(巡航点、进度)
  = `linear`;UI 禁用 `ease-in`。时长只取四档 `--dur-1..4`(.12/.18/.24/.30s);主题过渡
  使用专项令牌 `--dur-theme`(.26s,两端口径一致),不再写散数;不新增第 4 缓动或第 5 时长档。
- **侧栏图标到站(v3.0.0)**:`.nv-ico::before` 渐变光晕在精确指针悬停/激活态旋入展开
  (`--dur-2`/`--dur-3`、`--ease-out`),悬停图标微抬倾转(`translateY(-2px) scale(1.14) rotate(-6deg)`,
  仅在 `@media (hover: hover) and (pointer: fine)` 生效);切换活动项时 `switchTab()` 给新活动
  `.nv-ico` 加一次性 `.nav-pop` 播放 `navIconPop`(`--dur-3`/`--ease-out`,`animationend` + 300ms
  兜底摘除,reduced-motion 不触发),无新增缓动/时长档。
- **`--ease-spring` 具名豁免**:仅移动端 sheet 与气泡落定使用(bounce ≤ .3 并就地注释);
  桌面与其它组件一律不用。
- **数据解释动效(因果化、一次性)**:
  - 路线描线与图表描线统一 **560ms**(`easeOutCubic`;同一画布 `WeakMap` rAF 互斥取消旧帧);
    路线抵达终点播一次到站环(`scale .9→1`,`--dur-3`);主题切换重绘走 `animate:false`
    不重放描线;
  - KPI 顶部信号条静态呈现,数据到站时一次性 `scaleX 0→1`(`--dur-4`/`--ease-out`),
    同值不重播;健康点静态环,仅在线/离线翻转播一次;
  - 奖励图最新值标牌淡入(`--dur-3`);报告表行 `spinner → 徽章` 180ms 交叉(`--dur-2`);
    画廊错峰 60ms/张、封顶 120ms 保留;
  - 空/单点/异常图表走 `drawChartEmpty` 并给下一步提示,不画假曲线。
- **氛围预算(减法红线)**:
  - 工作台/控制台应用壳**常驻无限动画 0 个**;无限动画只允许 `transform`/`opacity`
    (按需加载指示 `spin` 与 `skeletonPulse`、欢迎页 `hubTravel`),**禁止**对
    `background-position`/`box-shadow`/`filter` 做无限循环;
  - 光点巡航(`.hub-lines`/`hubTravel`)、hero 流光、全屏颗粒只留在欢迎页(移动端只留启动屏);
    `.main` 底图改静态单层,不再 `background-attachment: fixed` 多层叠加;
  - 桌面同时生效的 `backdrop-filter` ≤2(仅 `.topbar` 与 `.chat-dock-bar`);`.hero-nav`/
    `.hstat`/`.feat`/各遮罩均为实色或半透明实色;移动端静止态 ≤1(仅 `.bottom-nav` 保留
    backdrop-filter,顶栏/输入条/toast 为实色,第 5 批已收口)。
- **页面与主题切换口径**:控制台 = 内容层纵向到站(新页子元素 `pageIn` stagger `--dur-3`)
  + 旧页发车淡出(`.leaving`,opacity+上行 `--dur-2`,absolute 豁免回流);移动端 = 页面层
  方向性 push(±64px,`pageInR/L` + `pageOutL/R` `--dur-4`)。主题切换:桌面 `theme-fading`
  全站颜色过渡 `--dur-theme`(不用页面级 View Transition);移动端优先 `vtCircle` 圆形揭示
  .45s,不支持/reduced-motion 回退 `theme-fading` `.26s`。两处都必须先查
  `prefers-reduced-motion`。
- **手势动效**:悬浮球/抽屉/面板拖拽、磁吸、气泡绽放保留自有节奏(.24~.34s,已注释豁免),
  结束统一优先 `animationend`/`transitionend`(`onceAnimationEnd`/`onceTransitionEnd`),
  `setTimeout` 只作 reduced-motion/无动画兜底并一律使用具名常量(`FLOAT_MS`);必须可中断、
  松手能滑回,悬浮体 `transform-origin` 绑定触发点,模态居中豁免。
- **降级要求(逐动效同批)**:
  - `prefers-reduced-motion: reduce`:全局动画/过渡关闭,每个动效显式落终态——空态插画
    `stroke-dashoffset: 0`/`opacity: 1`(哨兵注释「必须显式落到终态」),到站环不显示,
    信号条/徽章/标牌保持静态完整;JS 描线(`drawLineChart`/`animateRoute`/`animatePolyline`/
    `animateGridCanvas`)入口先判 `reduceMotion()` 直出终态;
  - `prefers-reduced-transparency: reduce`:所有带 `backdrop-filter` 的选择器(`.topbar`、
    `.chat-dock-bar`、`.hero-nav`、`.hstat`、`.feat` 及各遮罩/灯箱 `::backdrop`)回退实色,
    新增 `backdrop-filter` 必须同步 `08 REDUCED` 块(块首有哨兵注释);
  - hover 位移只在 `@media (hover: hover) and (pointer: fine)` 下生效。
- **不回潮红线**:2.10.0 已否决滚动耦合 reveal(进过视口即定格,git c20ccda);
  主按钮保持 2.11.1 纯色口径不回升渐变;hover 明度反馈单一机制 = `--brand-fill-hover`/
  `--surface-2` 背景换色,不引入 brightness;不从 `scale(0)` 起;UI 禁 `ease-in`。
