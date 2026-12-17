# TODO —— 开发计划与当前进度

> 用途：给开发者与 AI。当前在做哪个任务、每个任务按什么标准验收、接下来做什么。
> 完成一项就勾一项并写明下一项；历史性记录写进 [HISTORY.md](HISTORY.md)，这里只留计划。

## 当前进度

- 刚完成：v3.0.0 侧栏图标动效（2026-12-17，未发版）——新增类 Muse.ai 的“到站”微交互：
  `.nv-ico::before` 渐变光晕在精确指针悬停/激活态旋入展开，悬停图标微抬缩放倾转（仅
  `@media (hover:hover) and (pointer:fine)`），按压短促压缩；切换活动项时 `switchTab()` 给新
  活动 `.nv-ico` 加一次性 `.nav-pop` 播放 `navIconPop` 弹起落定（`--dur-3`/`--ease-out`，
  `animationend` + 300ms 兜底摘除，reduced-motion 不触发）；无新增无限动画/缓动/时长档。
- 刚完成：v3.0.0 界面体验修复（2026-12-17，未发版，覆盖截图走查发现的五类问题）——侧栏活动
  药丸随收起/展开与宽度过渡实时校准（ResizeObserver + 单活动指示，移除双竖条）并隐藏收起态
  9px 分组小字；助手 Dock 头部标题/“新会话”防折行、浮窗紧凑头部与底栏（底栏隐藏重复徽章与
  快捷键提示，≤520px 视口隐藏头部重复徽章）、空会话内容贴底对齐；命令面板搜索框改为
  `:focus-within` 容器级圆角焦点环；
  设置页改非对称粘性双栏并在 1101–1380px 将右卡降级表格转为纵向，统一中文冒号/掩码括号/不拆词
  与顶栏不透明度；新增 4 条前端结构回归（收集 446）。Chrome headless 实测：侧栏药丸与当前项
  误差 0px、400px/390px 浮窗不折行、设置 1440/1280/1024 无横向溢出、页面与控制台错误 0。
- 刚完成：v3.0.0「枢纽指挥台」六批开发与发布整理（2026-12-17，版本号 pyproject/`__version__`
  已统一为 3.0.0 并重装 editable 元数据，未提交/未打 tag/未推送，待人工确认）——批次 1 后端
  运行层加固（高德异常脱敏、档案持久化、设置热同步、并发与关闭钩子、RL 路径白名单与
  `weights_only`、verify 鉴权/远程异常修复）；批次 2 接口契约统一与多枢纽接入（路由层 400
  校验、`/api/plan` via 偏好对齐、高德 OD 提取共享客户端与空结果回退、`core/hubs.py` 注册表、
  `core/hub_import.py` 导入器、`GET /api/hubs` 与可选 `hub` 参数、`zhishuxing hub-import` CLI）；
  批次 3 设计系统基座（`docs/DESIGN.md`、角色令牌、WCAG AA 对比、导向语法与设施三元编码、
  `icons.svg` v6.1、排印/圆角/间距刻度、`style.css` 分层）；批次 4 桌面主舞台（`.stage-grid`/
  `.band`、DPR 画布与图表读数、报告灯箱与分屏对比、Dock/命令面板 dialog 语义、动效减法与
  reduced-transparency）；批次 5 移动端站牌与行程票（站序条、粘性主按钮、下一步指令、氛围减法、
  触控/键盘无障碍、prefs `note`、离线徽章、manifest 同步）；批次 6 联调与测试补齐（跨端契约、
  设施三元表一致性、收口断言、finding 12 空白逐条负向验证、文档同步）。发布复核实跑：
  `python -m pytest` 442 passed（40.44s，1 warning）、collect-only 442、pyflakes 0 告警、
  `zhishuxing smoke` 过、`zhishuxing verify` PASS（2 条 WARN：授权试用、未设 ADMIN_PASSWORD）、
  `zhishuxing analyze --report all` 7 行 OK；路由 28 注册/27 路径、CLI 12 个。
- 待人工复核（v3.0.0 遗留，本环境未自动验证，不宣称通过）：真实浏览器渲染走查与对比截图
  （1024×768 / 1280×720 首屏主对象、暗色主题、报告纸面与灯箱分屏）、真机 PWA 走查（iOS/Android
  添加主屏、safe-area、软键盘弹起）、帧率/GPU 负载与中低端安卓 blur/颗粒开销、Windows 字体回退
  与纹样/色弱目视辨识度、中文输入法真机组合态、真实外网/高德/硅基流动/Unity `train` 路径。
- 刚完成：v2.12.0 发布（2026-11-11，tag `v2.12.0`）——后端优化批（PERF-05/06/07）+ 请求入口健壮性
  + 前端动效升级批（F1–F7）整批随版收口；版本判定为「加能力升次版本」（逐项核对无
  契约破坏，判定理由与全部变更见 HISTORY v2.12.0 条目）；发布时门禁 pytest 255 + pyflakes 0
  + smoke 过。待办残留：真机视觉走查待有真实渲染环境人工复核（本机渲染帧冻结）
- 刚完成：v2.12.0 验收收尾批——F2 遗留清单核销 + 验收非阻塞项收口（2026-11-12，
  未发版，随发版后追加）。F2 残留按清单核销（不称「全仓归零」）：mobile .btn-primary 半截死代码与
  .15s/.12s transition 两项 grep 实测 0 残留（a637173 已清，探针所见应为旧检出），
  theme-fading 按钮 transform 已在 --dur-1、.26s 属 CODE-STYLE 主题过渡规范值；
  非阻塞项逐项独立提交：app.js 微调序列/回退折线画布随明暗取色（亮 600 系）、
  .feat::after 光泽按 Rare 登记并收缓动、.card 死 transition 行删除、移动端三药丸
  .3s/.34s 归 --dur-4（CODE-STYLE scopeNote 已清账）、parse_groups 空值防护四条
  500 路径回 400（+1 测试）；门禁 pytest 267 + pyflakes 0 + smoke 过
- 刚完成：SQLite 上线三件套（2026-11-12）——会话库 sessions.db 连接统一 journal_mode=WAL
  + busy_timeout=5000 + updated_at 索引（综合路线图 §3.2-1「上线硬前置」，深评 §2 指出
  purge_expired 全表扫描的补点），存量库打开时原位升级、无需迁移脚本；新增
  tests/test_session_store.py 4 条（新连接即 WAL/busy_timeout + WAL 重开持久 + 索引
  EXPLAIN QUERY PLAN 走 SEARCH 不 SCAN + 旧库原位升级，负向验证：回退实现 4 条全红）；
  DEPLOY.md 备份提示补 -wal/-shm 伴生文件；门禁 pytest 266 + pyflakes 0 + smoke 过
  （未发版，版本号不动）
- 刚完成：体检拍板快项 X2-02 前端结构回归网 + ZX2-1 移动端贴底跟随修复（2026-11-12）——
  mobile_app.html finish() 贴底测量挪到 append 前（与桌面 appendChatMessage 同构）；
  新增 tests/test_frontend_regression.py 7 条结构断言（回读保护次序 2 + a11y 锚点 5，
  负向验证：回退次序/删 aria-live 各红一条）；README「244 个测试」漂移一并收口；
  门禁 pytest 262 + pyflakes 0 + smoke 过（未发版，版本号不动）
- 下一个：v3.0.0 发布确认（人工复核通过后打 tag 与推送，由发布流程执行）及上列「待人工复核」
  清单；之后为 SEC-07 Ed25519 签名升级（任务 5）；移动端真机 PWA 走查（任务 2）与 Unity 录屏
  判据（任务 3）待真实设备/Unity 环境

## 任务计划

| # | 任务 | 验收标准（可验证） | 状态 |
|---|---|---|---|
| 1 | Docker 部署首次实测（2.3 建了 Dockerfile/compose，本机无 Docker，镜像内契约只做过静态校验） | 按 `docs/DEPLOY.md` 完成 `docker compose up --build`，`/health` 通过、控制台与 `/mobile` 可用 | 完成（2026-10-07，随任务 4 一并实测：镜像构建 + compose up 25s healthy + `/health`、`/`、`/mobile` 全 200） |
| 2 | 移动端 PWA 真机走查（本机浏览器已过，真机未验；v3.0.0 新增站牌/行程票、安全区与 44px 热区、离线徽章待真机复核） | 真机上对话流/站内导航/主题切换各验一遍，结论登记 HISTORY | 待开始 |
| 3 | `unity/` 路线 3.0 的录屏判据在真实 Unity 环境验证 | 按路线 3.0 判据录屏一次并归档（场景由使用者自建） | 待开始 |
| 4 | 私有化交付包在有 Docker 的机器实测 | `python packaging/build_deploy.py` 出真包 → 目标机 `docker load` + `compose up -d` → 容器内 `verify --url` 全 PASS（允许 WARN），含 license 激活与 ADMIN_PASSWORD 登录各走一遍 | 完成（2026-10-07，本机 Docker Desktop 29.8.2，详见 HISTORY 2.5.0 验证节） |
| 5 | 授权签名升级为非对称（Ed25519） | 签发私钥离厂商环境保管、交付物只含公钥校验；`licensing.py` 与 `make_license.py` 同步改造，存量 license 兼容策略写明 | 待开始 |
| 6 | 多枢纽接入工具（产品深度） | 新枢纽平面图/CAD → 导航图 JSON 的导入链路 + 文档，两套以上枢纽数据通过全量测试 | 完成（2026-12-17，随 v3.0.0 批次 2 交付：`core/hubs.py` 注册表 + `core/hub_import.py` 交换 JSON 导入器 + `zhishuxing hub-import` + `GET /api/hubs` 与可选 `hub` 参数；`tests/test_hub_import.py` 与 `tests/fixtures/hubs/` 双枢纽 E2E 通过） |
| 7 | C 端小程序（第一个枢纽客户落地后） | 复用姊妹项目 miniprogram 架构对接 `/api/chat`、`/api/plan`，登录与管理动作不进小程序 | 待开始 |

状态取值：待开始 / 进行中 / 待确认 / 完成。

## 完成记录

- [x] 移动端 PWA 重写 1740 行落库 + 本机大文件清理约 220 MB —— 2026-10-05（核查报告整理轮）
- [x] 文档九件体系迁移 —— 2026-10-05（见 HISTORY.md 对应条目）
