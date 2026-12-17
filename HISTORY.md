# HISTORY —— 版本更新记录

> 用途：记录 zhishuxing 的版本演进。只追加，禁止删除或改写既有条目；写错了就追加一条更正。
> 本文件从 v2.2.0 起向前记录（更早版本不追溯补写，历史见 git 提交记录）。
> 版本遵循语义化版本：破坏契约 = 主版本，加能力 = 次版本，修缺陷 = 补丁。
> v2.3.0 及以前的条目由原 `CHANGELOG.md` 逐条无损转入（2026-10-05），内容未改写。

## 2026-09-29 · v2.2.0 安全收口与 Web 控制台重构

### Security(安全)

- **git 历史重写收口(P0)**:剥离 `UI/`、`picture/`、`ml-agents-release_18_branch/`、
  `node_modules/`、`__pycache__/` 历史路径并替换全部密钥字面量
  (高德 Key 已轮换、DeepSeek Key 经平台侧实测 401 确认作废)。
  `.git` 体积 214 MB → 约 18 MB;全历史字节级检索密钥字面量 0 命中
- **`serve` 默认监听 `127.0.0.1`**(原 `0.0.0.0`):公网部署显式传 `--host 0.0.0.0`
- **密钥写接口按监听地址裁决**:监听非回环地址时默认关闭(须显式 `--allow-remote-settings`),
  不再因"开发模式"而放行;请求侧 loopback 校验保留,双层防线

### Added(新增)

- `LICENSE`(Proprietary 全文):教学/科研内部使用,第三方需书面授权
- Pillow 声明进 `[dev]` 依赖组(`scripts/render_brand_assets.py` 此前为未声明依赖)
- Web 控制台 v3.1 视觉精修:主操作渐变语言统一、卡片/KPI 悬浮质感、主区极光底光
- LLM 对话失败可见化:真实适配器异常记入会话并在响应中呈现(`real_adapter_error`,
  与 `load_llm` 同口径),不再静默吞掉

### Changed(变更 · 前端布局重构,同日追加)

- **智能换乘助手移到页面底部 Dock**(仿主流大模型对话形态):输入条常驻底部,
  发送或点按左侧圆形按钮即展开对话面板;原右侧竖轨 + 侧滑面板移除。
  面板展开后为**单列对话布局**(消息流为主体,分析详情限高内滚),
  对话引擎与微调实验收进底部「对话引擎 · 模型微调」折叠区;
  **顶边手柄可拖拽调整面板高度**(240px~78vh,记忆在浏览器,双击恢复默认)
- **侧栏可收起**:顶栏按钮把侧栏收成 64px 图标栏(状态记忆在浏览器),
  再点恢复;窄屏(<960px)下不收起
- **主栏排版精修(重构)**:RL/客流/报告/设置统一两列节奏(卡片等高),
  路线规划空状态入卡;**枢纽导航页重排(地图为中心)** —— 网格画布整幅居中放大(点击坐标
  按缩放比换算,交互不受影响)、图例居中;「规划参数」改为画布左上工具条
  按钮弹出的居中弹窗(规划成功自动收起),「规划结果」与网格画布**并排各占真空间**(工具条移到画布上方,
  布局留位零遮挡;窄屏上下堆叠),未规划时显示操作提示、规划后展示
  路径长度/途经点/完整坐标;
  移除仅此页使用的 `layout-split` 样式;修复 Dock「✕ 关不掉」—— `.chat-dock-body` 的
  `display:flex` 覆盖了 `hidden` 属性的浏览器默认样式,现显式声明
  `.chat-dock-body[hidden]{display:none}`;顺带修复重构引入的
  引导仿真卡片缺开标签与重复 `</section>`(全标签平衡校验通过)

### Added(新增 · 2.2 真实数据通路)

- **`data/real/` 真实客流数据约定目录**:`zhishuxing analyze` 自动发现 ——
  `congestion_before/after.csv` 供 heatmap、`transfer_summary.csv`(≥30 行)供
  transfer 与 efficiency;文件齐备即改用真实数据,输出行与图题标注
  `来源:真实数据:<文件名>`,缺文件自动回退合成并标注 `来源:合成(固定种子)`
- 格式模板与说明:`data/real/README.md` + 3 个 `*.example.csv`
  (真实 CSV 已进 `.gitignore` 不入库,防误提交敏感数据;模板入库)
- `run_congestion_report` / `run_transfer_time_report` 新增 `source_note` 参数

### Added(新增 · 3.0 起步与定位声明)

- **`unity/` 成为 UPM 本地包**(`package.json` + `HubTransferAgent.asmdef`,
  依赖 `com.unity.ml-agents@2.2.1-exp.1`):Package Manager → Add package from disk
  即可导入,脚本不再手工拷贝;仍不是可独立打开的工程(场景需自建,边界写进 AGENTS)
- **README「定位与边界」声明**:演示/教学工程 —— 会话仅内存、无账号、单实例、
  默认启发式回退与合成数据;走向「可用」的前置是会话持久化与多实例方案
- `render_reward_curve` 支持复用调用方已加载的奖励序列,`/api/rl/rewards`
  从两次全量 npy 加载降为一次

### Added(新增 · 智能体动作协议,同日追加)

- **类 MCP 工具调用**:对话助手可触发界面动作 —— 新增 `llm/actions.py`
  动作注册表(白名单:switch_tab × 7 个看板板块)+ JSON 动作信封解析
  (`{"say","action"}`,非法信封按原文返回、白名单外 tab 不下发)
- 双通道触发:① **规则短路** —— "打开/切换 + 板块名" 明确指令不经 LLM
  直接下发动作(离线确定、零延迟);② **LLM 信封** —— 自然语言泛化请求
  由真实模型按注入合成提示词的工具说明输出信封,服务端校验后下发
- 前端 `sendChat` 按动作执行 `switchTab` 并 toast;移动端 PWA 因 payload
  新增可选字段天然兼容(profile 容错已具备)
- 新增 9 个测试(动作协议 7 + API 快路径 2),全量 **193 passed**

### Added(新增 · 2.3 落地基建)

- **会话持久化(SQLite,零依赖)**:新增 `llm/session_store.py` —— 对话历史/需求档案
  写穿到 `data/runs/sessions.db`,服务重启后按 session_id 惰性回填;30 天不活跃自动清理
  (启动时 purge);档案序列化往返兼容、损坏记录按"无档案"处理;**持久化失败不阻断对话**
  (save/load_missing/delete 三处兜底,失败仅打印警告)
- **Docker 单容器部署**:`Dockerfile`(python:3.12-slim、非 root UID 1000、
  `/health` HEALTHCHECK、waitress 生产托管)+ `docker-compose.yml`(三数据卷:
  outputs/model/runs,端口只绑 127.0.0.1 交给反代)+ `.dockerignore`;
  DEPLOY.md 重写为 Docker 优先路线(本机无 Docker,镜像内契约已做静态校验,
  首次 `docker compose up --build` 请按 DEPLOY.md 验证)

### Fixed(修复 · LLM 自动挂载,同日追加)

- **密钥已配置即自动挂载真实适配器**:`zhishuxing serve` 启动时检测
  `SILICONFLOW_API_KEY` 并自动 `load_llm(prefer_real=True)`(模型留空回退
  `SILICONFLOW_MODEL`),不再要求每次重启后手动到对话面板点「加载模型」——
  此前密钥明明在、聊天却一直本地模板。自动挂载放在 serve 路径而非
  `create_app`:保证测试与 smoke 全程离线确定性(真实 `.env` 密钥不会在
  测试里发起网络调用)
- **适配器 HTTP 客户端直连化 + 失败重建重试**:`OpenAI(http_client=…,
  trust_env=False)` 忽略环境代理快照(校园端点直连可达,走代理出口会被
  网关按来源 IP 拦截);调用失败时重建客户端重试一次 —— 修复长驻服务进程
  反复拿到网关拦截页、而新起进程正常的环境态问题(实测同机同参:
  旧进程失败/新进程成功)
- **看板引导文案补降级路径**:`generate_guidance_text` 直接调 `llm.infer`
  无任何兜底,真实适配器 + 网络抖动时看板直接 500 —— 现失败即降级为
  确定性规则文案并打印原因(与 assistant 模板降级同口径,对齐
  「LLM 只有增强、必须可降级」约定)
- 模板回复尾注改写:两种 Mock 原因(未配置密钥 / 真实调用失败)都说清,
  指向 `real_adapter_error`

### Fixed(修复 · LLM 默认值清理,同日追加)

- 清理六处写死的 DeepSeek 旧默认:config 内置默认模型、设置页"留空降级"文案、
  Dock 模型输入框预填值(改为留空 = 服务器默认 `SILICONFLOW_MODEL`)、
  微调接口示例模型、微调模拟图标题、`.env.example` 注释 —— 全部统一为
  服务器配置的 `qwen3.8-27b`;设置页当前值本就正确(掩码 qw***)。

### Fixed(修复)

- `zhishuxing train` 在未装 `mlagents_envs` 的机器上给出带安装指引的报错
  (懒加载替代顶层 import;PyPI 无对应版本,需源码安装 `third_party/` 镜像)
- 启发式朝向策略双实现合并:`core/simulation.heuristic_action` 单一来源,
  `rl/runtime` 与仿真回退共用(此前逐行重复两份,改一漏一)
- `webapp.app` 模块级 `app` 改为 PEP 562 惰性构建:import 模块不再付出
  "加载导航图 + 扫描模型 + 建 BM25" 的全系统代价

### Changed(变更)

- 本地 LLM 端点配置示例:`SILICONFLOW_BASE_URL` 支持任意 OpenAI 兼容服务
  (当前指向 SEU openapi / qwen3.8-27b);高德 Key 与 API Key 均为部署者自填配置

## 2026-09-29 · v2.3.0 版本收纳

(本节收纳 2.2.0 tag 之后、原 CHANGELOG 创建时点之前落在 main 的全部变更:
LLM 自动挂载/直连化、动作协议、Dock 布局重构、导航页地图中心重排,以及 2.3 落地基建
——这些内容以 Added · 2.3 落地基建等小节形式并入了上一节,此处保留原说明。
更早内容见 v2.2.0 节与 git 历史。)

## 2026-10-05 · 文档规范体系落位（原 [Unreleased] 收纳）

- **移动端 PWA 对齐乘客侧功能 + 全面美化**:`web/mobile/mobile_app.html` 重写——新增真对话流
  (气泡消息、输入中动效,消费后端一直返回但此前被丢弃的 `kb_refs` 经验引用/`action` 动作信封/
  `real_adapter_error`,`POST /api/chat/reset` 新会话);结构化路线(步骤卡+沿途设施徽章+里程 KPI,
  替换 `<br>` 拼文本);站内导航页(13 地标选起终点/必经点,`/api/navigation/grid|plan` Canvas
  动画描线,演示场景一键填充);客流提示卡(`/api/dashboard/run` 三档拥挤度,失败静默收起)。
  免登录直达(移除纯前端演示登录);设计令牌与控制台同源(靛蓝紫渐变/阴影三档/缓动两族)+
  iOS 质感(毛玻璃顶栏底栏、按下即反馈、页面入场过渡、骨架屏、`prefers-reduced-motion` 降级),
  emoji 图标全部换内联 SVG;深色模式三态(浅/深/跟随系统,`data-theme` 对齐控制台机制,
  兼容旧 `darkMode` 键);补换乘方式偏好 UI,清理 quick-tag 与 aiConfig 死代码;SW 缓存 v5 → v7。
  质感与切换打磨:方向感知的双页滑动过渡(旧页滑出/新页滑入,返回保留滚动位)、底部导航滑动
  高亮药丸(弹簧曲线)、主题切换 View Transition 圆形揭示(不支持时退化为颜色交叉过渡)、
  顶栏滚动感知投影、卡片内高光、KPI/状态数值入场动效、导航画线 easeOutCubic、启动屏分层入场、
  hub 路线 KPI 智能收纳为里程+步数(不再以「-」占位)。
- **Windows 启动器** `启动器.bat`(仓库根):双击即用——7860 端口未监听时最小化窗口拉起
  `zhishuxing serve`,就绪后自动打开浏览器;已在运行则直接开浏览器,不重复起服务。
- **修复**：悬浮面板收回悬浮泡的「白球无图标」——`[hidden]` 的 `display` 过渡(allow-discrete)
  留 ~260ms 离场窗口,480px 高的对话体仍占布局,把输入条连同 FAB 挤出 56px 圆窗;现在泡泡态
  强制 `.chat-dock-body` 即时 `display: none; transition: none`,落位脉冲 `bubbleSettle`
  补 0→40% 透明度渐入。静态资源版本号 v5.8 → v5.9。
- **变更**：界面精修一轮（主题切换走 View Transitions、顶部导航滑动指示条、toast 图标语义、
  图标库补 2 个符号）；首页禁用启发式缓存（`Cache-Control: no-cache`）。
- **文档迁移**：五件套 → 九件体系（新增 ARCHITECTURE/CODE-STYLE/TESTING/GIT 与 HISTORY/TODO，
  `docs/getting-started.md` 更名 `docs/GET-START.md`，AGENTS 重写为规范入口，仓库地图/
  数据流/关键约定/迁移映射/历史问题表移入 ARCHITECTURE，改动后的验证移入 TESTING）；
  `CHANGELOG.md` 并入本文件后删除；README 规模行测试数 180 → 201 对齐实测。
- 变更缘由：落位《项目整体规范.md》九件必建。

## 2026-10-06 · 文档全仓核查修复（只动文档与 CHANGELOG 兑现删除）

- **packaging/ 落说明**：新建 `packaging/README.md`（exe_entry.py / app.ico / _build_version.txt
  三件的职责与门禁盲区），`目录说明.md` 树、一级目录表、快捷路径补 `packaging/`；
  README/GIT/ARCHITECTURE 的目录表同步收录。
- **数字对齐实测**：tests/README 180→201（补 test_actions/test_real_data/test_session_store 三行，
  test_api 19→21）；src/README 33→35 个 .py、llm 5→7（补 actions.py/session_store.py 两行）、
  版本 2.1.0→2.3.0；web/README 1830→2058 行、磁盘 14→12 个文件（VR.png/图标.png 已删）、
  「三个不入库的资源」改「不入库的资源」、别动段 v5→v7；data/README 入库 42→46、
  子目录表补 `real/`；GET-START 安装样例 2.2.0→2.3.0。
- **AGENTS**：HTTP 路由复核命令从表格内含 `|` 的交替写法改为两条无交替 grep（原样粘贴会得 0）。
- **GET-START kb-ingest 示例改为可直接粘贴**（以演示语料自指，幂等报 changed: 0）。
- **CHANGELOG.md 兑现删除**：上节声明的「并入后删除」至此执行，内容已逐条在档（复核：
  2.3.0 收纳节含 SILICONFLOW_BASE_URL 等全部条目）。

## 2026-10-06 · v2.4.0 桌面版交付（不走浏览器的原生窗口 + 便携 zip）

### Added(新增)

- **桌面模式交付物**:`packaging/desktop_entry.py` —— PyInstaller onedir 入口,双击 exe 弹出
  pywebview 原生应用窗口(Edge WebView2 渲染),不再打开浏览器;后台 daemon 线程复用
  `serve --production`(waitress),品牌 loading 页(侧栏同族渐变 + 主题靛蓝)随端口就绪
  `load_url` 切入 `/?desktop=1` 控制台;关窗即进程退出。
- **单实例互斥**:Windows 命名互斥体 `Local\zhishuxing-desktop-singleton`——重复双击不再起
  第二个后端,而是新开窗口连接既有服务(viewer 模式);后端归首实例进程所有。
- **WebView2 运行时预检**:winreg 只读查询 Evergreen 运行时,缺失时原生 MessageBox 给出
  官方下载指引(替代黑控制台);桌面模式的致命错误同样走原生对话框。
- **便携分发包**:`scripts/package_zip.py` —— onedir 产物 + `使用说明.txt`(快速开始/数据
  位置/离线说明/常见问题,UTF-8 BOM) + LICENSE 组装为
  `dist/zhishuxing-<版本>-win64-portable.zip`,解压即用、删除即卸载。

### Changed(变更)

- **packaging/ 引导重构**:workspace 选择、资源解压、端口探测、致命错误兜底抽出为共享
  `packaging/bootstrap.py`;`exe_entry.py` 改为引用,浏览器模式(onefile)行为不变,降级为
  兼容回退链路。
- **构建脚本** `scripts/build_exe.py` 增加 `--mode onedir|onefile`(默认 onedir 桌面模式):
  桌面模式入口换 `desktop_entry.py` 并 `--collect-all webview/clr_loader/pythonnet` +
  `--hidden-import clr`;onefile 模式保持原 onefile + `exe_entry.py`。
- **前端桌面壳适配**:`app.js` 识别 `?desktop=1`(由 desktop_entry 注入)——禁右键菜单、
  禁 Ctrl+滚轮页面缩放与 Ctrl +/-/0 快捷键,WebView2 窗口行为对齐原生应用。
- **版本** `2.3.0 → 2.4.0`;`pyproject.toml` 增 `desktop = ["pywebview>=5.1"]` 可选依赖组。
- **文档**:packaging/README 重写为双模式说明;README 交付章节、`目录说明.md`、本节同步。

### 验证

- WebView2 真窗口冒烟(`loaded` 事件 + JS 求值)通过;onedir exe 冷启动:端口 7860 就绪、
  loading 页切入控制台、WM_CLOSE 干净退出;pytest 全量回归见当次提交说明。

## 2026-10-07 · 代码简洁清理（桶导出/重复方法/死参数收口）

- **包级桶导出删除**:`src/zhishuxing/__init__.py` 只保留 docstring 与 `__version__`,
  6 个子包 `__init__.py` 清空——全仓 grep 证实符号一律从具体子模块导入
  (`from zhishuxing.core.navigation import ...` 等),桶从未被消费;
  `import zhishuxing` 不再连带加载 core/llm/rl。**`__version__` 补齐为 `2.4.0`**
  (2.4.0 升版时只改了 pyproject,漏了这份)。
- **`HubTransferAnimator` 死方法删除**:`_local_density()` 与 `_social_forces()` 与
  `step()` 内联计算逐行重复(内联版复用 `_pairwise()` 结果,方法版会重算),全仓零调用。
- **`amap.plan_route` 死参数删除**:`llm_api_key/llm_model/llm_base_url` 三个形参从未被
  传入(唯一调用方 `service.plan_route` 只传 `question/prefs`),LLM 配置本就全部来自
  `siliconflow_config()`。
- **文档**:src/README 同步(`__init__` 职责、rl 惰性导出描述、envs.py 早已懒加载的
  过期描述);AGENTS/GET-START 版本样例 2.3.0 → 2.4.0。

## 2026-10-07 · 2.5.0 可发售私有化 v1(离线授权 / 部署验收 / 管理端鉴权 / 离线交付包)

### Added(新增)

- **离线授权机制** `src/zhishuxing/licensing.py`:HMAC-SHA256 签名 + 客户名 + 有效期的
  `license.lic`;状态机 missing(试用)/valid/expiring(剩≤30天)/grace(过期≤14天宽限)/
  expired(拒启)/invalid(篡改按试用,如实标注);状态并入 `settings.read_state()` →
  GET /api/settings、doctor、移动端 keyStatus 三端展示;CLI `license` 子命令(查看/
  `--file` 激活);`serve` 启动门禁(过期超宽限打印原因、退出码 3);厂商签发工具
  `scripts/make_license.py`(不进镜像与交付包);桌面顶栏 `#lic-chip` 与移动端授权提醒
  横幅(`web/mobile/sw.js` CACHE_NAME v8→v9)。HMAC 对称密钥防复制不防逆向,v1 明示边界,
  升级路径 Ed25519 记 TODO。
- **部署验收** `src/zhishuxing/verify.py` + CLI `verify` 子命令:本地体检(配置/授权/核心
  端点/密钥不泄漏/数据目录可写/管理鉴权自检/镜像无 samples 时 WARN)与远程模式(`--url`
  探测运行实例);PASS/WARN/FAIL 三态 + 末行 `VERIFY PASS` + 退出码 0/1,markdown 验收
  报告落 `data/outputs/`(容器内 `verify --url` 即部署后验收,客户机免 Python)。
- **管理端鉴权** `src/zhishuxing/webapp/auth.py` + `app.py` before_request 分域门禁:
  `ADMIN_PASSWORD` 设置才启用(未设置 = 历史行为不变);保护域仅管理动作 POST 9 条
  (换导航图/微调/模拟指标/LLM 加载/RL 权重/RL 仿真/面板/报告/改配置),乘客对话/规划、
  `/mobile`、演示 GET、`/health` 保持公开;PBKDF2 口令校验 + HMAC 会话令牌(Cookie 与
  Bearer 同一枚,12h)+ 登录失败 5 次锁 10 分钟;`/admin/login` 独立登录页 +
  `/api/admin/login|logout`;`POST /api/settings` 的 loopback 双闸不放宽。
- **离线交付包** `packaging/build_deploy.py` + `packaging/deploy-compose.yml`:docker
  build → save|gzip → 组装 `dist/zhishuxing-deploy-<版本>.zip`(镜像/compose/.env.example/
  LICENSE/EULA/DEPLOY-PRIVATE/交付说明);镜像名与 tar 对号入座,数据三卷,license 挂载位。
- **文档** `docs/DEPLOY-PRIVATE.md`(离线部署五步/安全模型/升级回滚/排障)、
  `docs/eula-template.md`(明示需法务复核);`.env.example` 增 `ADMIN_PASSWORD` 项。

### Changed(变更)

- 版本 2.4.0 → 2.5.0;AGENTS「当前状态」:测试 234、CLI 子命令 11、路由 27/26;
- `packaging/exe_entry.py`、`desktop_entry.py`:serve 启动前加授权门禁,过期弹原生
  错误窗(onefile 弹控制台/onedir 弹对话框),退出码 3。

### 验证

- `python -m pytest` 234 passed(含新增 test_licensing 14 例、test_auth 13 例、
  test_verify 6 例,全部离线确定性);`python -m pyflakes src/ scripts/ tests/` 0 告警;
- 签发→激活→判定往返(测试客户/365 天 → valid);过期超宽限 `serve` 退出码 3;
  分域鉴权:未设口令全端点行为不变、设口令后管理 POST 401/Cookie 与 Bearer 放行/
  锁定生效/公开域不受影响;verify 本地模式出报告、过期授权转 FAIL;
- **Docker 交付包真机实测(本机 Docker Desktop 29.8.2)**:`build_deploy.py` 出真包
  `dist/zhishuxing-deploy-2.5.0.zip`(120 MB)→ 删本地镜像后 `docker load` 交付 tar
  (5.8s)→ `compose up -d` 25s healthy → 容器内 `verify --url` **VERIFY PASS** →
  验收报告经 `/outputs/` 下载(200)→ 厂商签发 license 拷入容器即生效(WARN 清零,
  无需重启)→ 宿主机验证管理端鉴权(未登录 401 / Bearer 200)→ `compose down -v`
  清场。授权有效态 `license` 子命令的"文件:"字段空显示 bug 当场发现并修复
  (test_licensing 补一条断言钉住)。

## 2026-10-21 · 更正:存量乘客档案恢复失败留痕

- `llm/assistant.py` 从 SQLite 恢复序列化档案 dict 的路径里,`except Exception: pass` 按
  「解析失败即无档案」设计(对不可信存量数据防御本身是对的),但零痕迹——档案损坏只会
  表现为「对话怎么都不记得偏好」,无从排查。
- 修法:捕获后打印 `[profile] 存量乘客档案恢复失败,按无档案处理:<type>: <msg>`(一行,
  与 webapp/service.py `_autoload_real_llm` 的「降级可见」约定一致),行为不变。
- 验证:pyflakes 0(src/scripts/tests)、`python -m pytest -o addopts="" -q` 234 passed
  (测试数与基线一致)。

## 2026-10-31 · 2.6.0 前端体验精修(移动端 PWA + Web 控制台)

### Added(新增 · 移动端 PWA)

- **语音输入(Web Speech API)**:输入条新增麦克风键,识别实时填入输入框但不自动发送
  (让乘客先确认听到什么);不支持/无权限的浏览器入口不出现或如实提示,无硬依赖
- **PWA 安装引导**:个人中心新增「安装到主屏」,`beforeinstallprompt` 触发才露出,
  standalone 运行时自动隐藏;`appinstalled` 后入口消失
- **系统分享**:路线分享优先走 `navigator.share` 系统面板,不支持/用户取消再退回复制
- **触感反馈**:发送与路线落地时 `navigator.vibrate` 轻震(iOS 无此 API 静默忽略)
- **点气泡重问**:点击自己的历史气泡把原文填回输入框重新编辑

### Fixed(修复 · 移动端 PWA)

- **对话页输入条被悬浮胶囊底栏盖住(存量 bug)**:底栏改悬浮胶囊(60px+10px)时
  `#chatPage` 的 composer 底距没跟上,输入条(含麦克风键)整体被压在底栏之下;
  现 composer-wrap 底距对齐滚动页的 96px 基准(浏览器实测确认)
- 输入框长 placeholder 折行挤出 Windows 原生滚动条箭头:placeholder 缩短 +
  `scrollbar-width: none`(高度自适应仍由 autosize 负责)

### Changed(变更 · 移动端 PWA 动画/质感)

- 客流卡展开/收起改 `grid-template-rows 0fr→1fr` 过渡:高度连续、可中断,
  替代 display:none 硬切(快速连点不再闪跳)
- 「3D/AR 导航模式」与「主题三态分段」改滑动药丸指示器(与底部导航同一语言);
  页面隐藏时定位自动跳过,resize/切页即时落位
- 规划结果整组错峰入场(车票→KPI→预览→步骤,约 60ms 阶梯);欢迎卡分层入场;
  历史弹层行微错峰;恢复历史消息不再重放入场动画(只让新消息动)
- KPI/客流数字等宽排印(`font-variant-numeric: tabular-nums`);主按钮按压阴影收紧;
  发送键请求中变加载环;底部弹层加 iOS 式抓握条
- **新路线红点**:路线落地且用户不在路线页时「路线」tab 点亮红点,进入即消
- route-mini 卡补键盘 Enter/Space 支持;mode-tab 补键盘支持
- `sw.js` 缓存 `v9` → `v10`;`web/README.md` 行数/缓存名/行号引用同步

### Added(新增 · Web 控制台)

- **折线图描线入场**(奖励曲线/微调指标):坐标轴常驻、折线自左向右 0.56s ease-out
  落笔;同画布新数据到达即取消旧帧,reduced-motion 直出终态
- **画廊图片点击放大**(新标签页原图,`cursor: zoom-in`)
- 命令面板(Ctrl+K)图标从 emoji 统一为 sprite 体系;`icons.svg` 新增 `i-phone`,
  引用版本号 `?v=5.8` → `?v=6.0`,`style.css`/`app.js` 引用升 `?v=6.0`

### Changed(变更 · Web 控制台)

- KPI/规划/仿真/导航结果数值更新加轻换位 tick(与顶栏标题 swap 同语言)
- 站内路径落笔改 easeOutCubic(先快后慢,与移动端同语言)
- 待回复消息加内联 spinner;规划参数弹窗支持 Escape 关闭(与 cmdk/LLM 面板同习惯)

### Changed(变更 · 管理登录页)

- `admin_login.html` 品牌对齐控制台:靛蓝紫渐变主按钮/焦点环、logo 徽标、
  卡片入场、错误 shake、登录中 spinner、reduced-motion 降级

### 验证

- `python -m pytest` 234 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  `zhishuxing smoke` 通过;`tests/test_api.py -k mobile` 通过
- 浏览器实测(Chrome + 本机 serve):移动端对话流/客流卡展开/路线页 mode-tabs 药丸/
  高德真实底图/设置页 seg 药丸/输入条修复后布局全部走查通过;控制台欢迎页/
  命令面板 sprite 图标/RL 奖励曲线描线动画走查通过

## 2026-10-31 · 2.7.0 体验精修第二轮(动线底图 / 瞄准准星 / 图例高亮)

### Added(新增)

- **品牌「动线」底图母题落进两端背景**:虚线换乘路径 + 站点圆标的极淡 SVG 层,
  与 KPI 顶线、四步串联线同一设计语言;纯静态层零动画成本,明/暗主题各自取值
- **枢纽网格悬停准星格**(控制台):鼠标悬停高亮当前格(青色描边),拾取起终点有瞄准感;
  点击/悬停共用 `cellFromEvent`,触屏不触发无副作用
- **奖励曲线图例悬停高亮**:悬停某个 seed 图例键,对应曲线加粗高亮、其余淡化为灰色
  参考线,移出恢复(`drawLineChart` 支持 per-series 线宽;图例改按钮形态)
- 顶栏滚动投影(内容滑入顶栏之下时加深,与移动端 `.scrolled` 同款)

### Changed(变更 · 微交互)

- 画廊图片悬停轻抬 + 加载淡入(`img-fade`/`img-in`,缓存命中直显)
- Toast 状态徽章弹入;主按钮悬停图标微动;折叠原始数据展开淡入;Dock 引擎钮悬停缩放
- 侧栏项/地图钮/命令面板项/顶栏搜索钮按压物理补全;欢迎页统计卡悬停轻抬(精确指针门控)
- 移动端:客流卡头按压态、路线迷你卡悬停箭头轻推、场景卡悬停轻抬(hover 门控)、
  通知/预警开关触感 buzz(6)

### Fixed(修复)

- **侧栏滑动药丸在 View Transition 快照期间测量失真残留**(浏览器实测 pill 宽 1416px,
  约为窄屏断点侧栏宽度):交换完成后按真实布局补定位一次

### 验证

- `python -m pytest` 全量通过;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  浏览器实测:动线底图/顶栏投影/网格准星/图例高亮/画廊悬停逐项目视确认
- `sw.js` 缓存 `v10` → `v11`;版本 2.6.0 → 2.7.0

## 2026-10-31 · 2.8.0 视觉高级化(活体动线 / 胶片颗粒 / 玻璃层级)

### Added(新增 · 控制台)

- **活体动线**:低透明度光点沿换乘路径巡航(CSS `offset-path` 合成器动画,
  常速 linear、首尾淡入淡出;欢迎页与工作台各一层,`reduced-motion` 自动消失)——
  枢纽"有乘客在流动"的标志性瞬间
- **全屏胶片颗粒**:固定合成层 + `feTurbulence` 噪声(3.2% overlay),大面积平色获得打印质感
- **侧栏质感**:青色底光球 + 颗粒纹理 + 滑动药丸辉光
- 顶栏发丝渐变线 + 玻璃强化(blur 16 saturate 165%);Dock 底条玻璃化 + 顶部发丝线
  (`color-mix` 带 `@supports` 回退)

### Changed(变更 · 动效)

- 主按钮/欢迎页主按钮**悬停光泽扫过**(transform 斜切高光带,离场瞬时归位)
- KPI 顶线改**沿线流动的数据脉冲**(渐变首尾相接平滑循环)
- 欢迎页主标题**流光**(em 渐变 7s 缓慢滑动);卡片悬停电致描边(1px 靛蓝光环);
  统计卡悬停辉光加强

### Changed(变更 · 移动端 PWA)

- 发送键**呼吸辉光**(CTA 心跳);底栏激活图标辉光;车票中心圆标路线"心脏"脉冲;
  拥挤徽章告警辉光(与客流脉冲柱同语言);欢迎卡标识入场后一次光泽扫过;
  用户气泡顶部内高光(玻璃弧面)
- `sw.js` 缓存 v12 → v13;资产引用 style/app.js 升 v6.3

### 验证

- `python -m pytest` 全量通过;`python -m pyflakes` 0 告警;
  浏览器实测:`hubTravel` 6 动画运行中(offset-distance 推进/透明度按关键帧变化),
  欢迎页流光标题、工作台 KPI 脉冲、顶栏/Dock 发丝线、移动端呼吸辉光逐项目视确认
- 版本 2.7.0 → 2.8.0

## 2026-10-31 · 2.8.1 移动端背景重设计「星穹站台」

### Changed(变更)

- **天穹纵深**:body 底色从平涂 `--bg` 改为垂直三段式渐变(顶部深→中部过渡→底部微亮,
  明/暗各自取值),替代原两层顶部极光
- **四球呼吸光层**:左上青/右上靛/右中紫/左下青绿四颗网格光球对角流动,
  整层 11s opacity 呼吸(纯合成动画);左下青绿球特意藏在毛玻璃输入条/底栏后面,
  磨砂玻璃透出流动颜色
- **纹理层合并**:点阵网格与「动线」母题合入 `body::after` 同一伪元素(明/暗双套);
  新增 `html::after` 胶片颗粒层(4.5% overlay,与控制台同源)
- **光点巡航**:两颗 offset-path 光点沿路径滑行,下段路径穿过毛玻璃化作一团柔光
  (与控制台 hubTravel 同语言;`reduced-motion` 下不出现)
- **启动屏场景化**:平涂渐变 → 双光球 + 超大白色动线母题斜贯 + 提示文字呼吸
  (hint 呼吸与入场动画合并声明,避免 shorthand 互相覆盖)

### 验证

- `tests/test_api.py -k mobile` 通过;浏览器实测:暗色/浅色对话页四球透光、
  毛玻璃透色、启动屏动线光带逐项目视确认
- `sw.js` 缓存 v13 → v14;版本 2.8.0 → 2.8.1

## 2026-11-01 · 安全补课批(ZX-01~05):桌面 XSS 全量转义/请求预算/会话主键恢复/产物 UUID 化/打包路径

> 10-26 专项审查(周报-2026-10-26)排定的安全批,11-01 全矩阵核查确认仍未修,本次一次性关闭五项 P1。
> 移动端 PWA 此前已 escapeHtml 全覆盖,本批只动桌面控制台与后端;SEC-07(Ed25519)仍随 TODO 任务 5 排期。

### Security(安全)

- **桌面端 DOM XSS 全量转义(SEC-01/ZX-01)**:`webapp/static/app.js` 渲染链路上所有
  裸拼 API 数据的 sink 统一过 `esc()`——`route_error`/`profile.summary`/路线
  `details`/`tips`/`kb_refs`(title/score/source)/`cost`/检查点表(算法与路径)/地标下拉
  与安检口 chips/RL 策略标签/客流分组表/需求徽章/微调结果/报告失败标题/报告画廊文件名,
  共 15 处;此前仅移动端全覆盖,桌面端 `renderChatAnalysis` 是唯一成片裸拼区。
- **管理令牌 localStorage 副本清除(ZX-01)**:`admin_login.html` 登录成功后不再把令牌
  写入 localStorage——主链路本就走 HttpOnly Cookie(auth.py COOKIE_NAME),该写入是
  历史遗留死代码,只构成 XSS 可达面;改为顺手清除存量旧副本。body 里的 token 保留给
  脚本/CI 的 Bearer 用法(app.py 登录路由注释口径)。
- **公开端点请求预算(SEC-02/ZX-02)**:应用级 `MAX_CONTENT_LENGTH=256KiB`(超限 413)+
  字段级预算——`message`/`question` 2k 字符、`prefs`/`config`/`via` 4k、`groups` 60k、
  `title` 120、`observations` 64 智能体×128 维;`session_id` 强制 1-64 位
  `[A-Za-z0-9_-]` 格式(防任意长串灌库,PERF-01 配套)。`/api/rl/act`、`/api/rl/simulate`、
  `/api/dashboard/run`、`/api/chat/reset`、`/api/navigation/plan` 补齐 ValueError→400
  细分(此前 ValueError 统一走 500)。

### Performance(性能)

- **会话恢复只走主键(PERF-01/ZX-03)**:`TransferAssistant.handle` 重启恢复从整表
  `load_missing()` 回填改为按 session_id 主键 `load()` 单行;`purge_expired()` 在
  TransferAssistant 构造(即服务启动)时真实调用,30 天 TTL 兑现;session_store.py 与
  assistant.py 的 docstring 同步转真(原「启动清理」「不做持久化」均为失实声明)。
- **Web 产物按请求 UUID 化(PERF-03/ZX-04)**:`run_dashboard`/`rl_simulate` 的固定
  `zhishuxing_web_dashboard.png`/`rl_guided_simulation.png` 与
  `rl/runtime.render_reward_curve` 的固定 `rl_reward_curve_web.png` 改为按请求 uuid
  后缀命名,并发请求不再互相覆盖;新增 `_sweep_outputs()` 同前缀产物只留最近 30 张,
  防 output_dir 无限增长(固定名历史产物不受影响)。

### Fixed(修复)

- **便携包构建路径(MAINT-01/ZX-05)**:`packaging/package_zip.py` 构建脚本引用从
  `scripts/build_exe.py`(已不存在,默认命令 100% 失败,exit 2 实测)修正为
  `packaging/build_exe.py`,提为模块常量 `BUILD_SCRIPT` 并以测试钉住。

### Tests(测试)

- 新增 6 条:`test_api.py` 请求预算三连(413/message 超限/session_id 格式)、
  `test_session_store.py` 会话主键恢复(替换空转断言——旧跨实例测试只验「内存里存在」,
  实际由 setdefault 兜底恒真且恢复路径从未真正断言;新测试 monkeypatch 封死
  `load_missing` 并断言历史内容从库恢复)、`test_packaging.py` 脚本存在性两查。
- 门禁:pytest 240 passed;`node --check app.js` 通过;pyflakes 0 告警;`zhishuxing smoke` 通过。

## 2026-11-02 · v2.9.0 动效体系定型与体验收口(设计纪律轮)

> 依据 2026-11-01 全矩阵周报「研究一 · 前端品味」对 zhishuxing 的落地建议(§7.5)与 Emil 动效
> 方法论:本轮不堆新装饰,做「受限的令牌系统 + 一处签名件 + 细节纪律」。随批关闭体检卡 P2/P3
> 四项诚实度问题(ZX-08/09/11/12);ZX-14(dist/build 磁盘残留)同步清理。

### Added(新增)

- **动效时长阶梯(两端)**:`style.css` 与 `mobile_app.html` 新增 `--dur-1(.12s 按压)/--dur-2(.18s
  悬停与焦点)/--dur-3(.24s 入场与弹层)/--dur-4(.3s 抽屉与大面板)`,高频交互过渡(按钮/输入/
  chips/侧栏/卡片/KPI/toast/命令面板/页面切换/抽屉)全部改从阶梯取值,替代原先约 19 个散落时长;
  欢迎页动效与悬浮球拖拽编排属 Rare 场景,保留自有节奏并注释说明。
- **空状态插画人格**:桌面 6 处空态(枢纽导航未规划/规划结果/RL 无权重/无仿真/报告画廊/微调预览)
  与移动端换乘历史空态,从「图标+虚线徽托」换为框线风格迷你 SVG 插画(与 sprite 同语言:圆头描边、
  动线虚线、站点圆标、accent 青色点);实线以 `pathLength=100` 归一做描线入场(0.7s ease-out,
  虚线与色点错峰淡入),`prefers-reduced-motion` 下直出终态(显式落 `stroke-dashoffset:0`,
  防全局禁动画规则把插画藏掉)。
- **报告画廊错峰入场**:7 类报告图片按 `--gi` 索引 60ms 阶梯上浮淡入,与移动端错峰语言同源。

### Changed(变更)

- **移动端输入控件 ≥16px**(iOS 聚焦缩放防护):对话输入框 14→16px、偏好备注 13→16px、
  站点下拉 13→16px。
- **移动端中文排版**:正文 `line-height 1.75`;`hanging-punctuation: allow-end`(Safari 生效,
  其余引擎忽略)。
- **天穹渐变防 banding**:`@supports` 渐进改用 `in oklch` 插值(明/暗两套),不支持处保持原 sRGB。
- **移动端 ServiceWorker 壳文档改网络优先**:`mobile_app.html` 与 manifest 拉网优先、离线回退缓存
  (旧策略 cache-first,漏 bump `CACHE_NAME` 用户就拿不到新壳);图标等静态资产维持 cache-first;
  缓存名 v14 → v15。
- 控制台/移动端资产引用升 `?v=6.4`;侧栏版本号 v2.9.0。

### Fixed(修复 · 诚实度与性能,随批搭车)

- **od_source 如实上报(ZX-08)**:`call_llm_extract_od` 失败静默回退正则时,返回值携带
  `_source=regex`,`plan_with_amap` 按真实来源上报——配了 LLM Key 但 LLM 挂掉时,响应不再谎称
  `od_source: "llm"`(降级可见约定在这条链路恢复)。
- **模拟微调不再冒充真实型号(ZX-11)**:`simulate_finetune_metrics` 的 `model_id` 从编造的
  `qwen3.8-27b` 改为 `demo-mock`(配置里的 `SILICONFLOW_MODEL` 默认值是真实服务器配置,不动)。
- **/api/rl/rewards 渲染记忆化(ZX-09)**:新增 `MADDPGRuntime.reward_fingerprint()`(文件名/大小/
  mtime),服务层按指纹复用上次响应——数据未变的公开 GET 不再每次读全部 NPY 并重绘 PNG。
- **/api/navigation/load 路径白名单(ZX-12)**:`file_path` 解析后必须位于 `configs/` 目录,
  否则 400——防换 token 后以管理域端点探测盘上任意路径。

### Removed(清理)

- 本机 `dist/`(883MB)与 `build/`(86MB)历史构建产物删除(ZX-14,均可由 packaging 脚本重建)。

### 验证

- 新增 4 条行为断言:`test_amap.py` LLM 回退上报 `_source=regex`/成功上报 `_source=llm`、
  `test_api.py` rewards 指纹记忆化(命中缓存不读 NPY,指纹变化才重绘)、simulate_metrics
  `model_id == "demo-mock"`、navigation/load 白名单外 400(含穿越路径)。
- 门禁:pytest 244 passed;pyflakes 0 告警;`zhishuxing smoke` 通过;`node --check` app.js/sw.js 通过。
- 浏览器实测(Chrome + 本机 serve,亮/暗双主题):欢迎页 → 工作台入场、枢纽导航/RL/报告三处空态
  描线插画终态正确、7/7 报告画廊 `--gi` 0-8 错峰落位、主题切换过渡正常;移动端 390×844——输入框
  computed 16px、`linear-gradient(in oklch, …)` 实际生效、正文行高 28px、历史空态时钟插画、
  对话流发送/气泡/spinner 正常。

## 2026-11-02 · 更正:ZX-08 两测补 openai 可选守卫(2.9.0 CI 红灯修正)

- 2.9.0 新增的 `test_call_llm_extract_od_fallback_reports_regex` / `..._success_reports_llm`
  经 `monkeypatch.setattr("openai.OpenAI", …)` 依赖 `openai` 可导入,而 openai 属可选 `[llm]`
  extra——CI 只装 `.[dev]` 无 openai,两测 ModuleNotFoundError 致 CI failure;本机全局装有
  openai 故本地绿,属环境差异漏检(2.9.0 提交信息声称的 pytest 244 在本机为真)
- 修正:两测开头 `pytest.importorskip("openai", …)`,与缺 torch 跳过 RL 用例同口径;
  本机 `pytest tests/test_amap.py` 11 项仍全绿(总数 244 不变),CI 口径为 242 passed + 2 skipped

## 2026-11-04 · v2.10.0 微交互与回读保护(体验精修第三轮)

> 2.9.0 动效体系的小步续航:不新增装饰,补两处真实的体验缺口(对话流拽人回读、分析卡硬切),
> 并把管理登录页纳入全站时长阶梯。含两项调查结论(见文末),均不产码。

### Added(新增)

- **对话流回读保护(两端)**:此前每条消息落地都无条件 `scrollTop = scrollHeight`,用户向上翻阅
  历史时会被新回复拽回底部。现仅当视口离底 ≤80px(本就在跟随)或消息来自用户本人发送时才滚底;
  桌面 `appendChatMessage` 与移动端 `chatNearBottom()` 同一口径——用户发送/typing 指示器/切页/
  新会话四处仍无条件滚底(均为主动行为或初始定位)。
- **对话分析卡换新轻入场(桌面)**:`renderChatAnalysis` 整块换新时挂 `ca-in` 走 0.18s ease-out
  淡入上浮,替代硬切 teleport;reduced-motion 由全局规则抑制为直出。

### Changed(变更)

- **管理登录页时长并入全站阶梯**:`admin_login.html` 补 `--dur-1/--dur-2`,输入框与按钮过渡取令牌;
  `cardIn(.4s)`/错误 `shake(.3s)` 属首次抵达与错误反馈的 Rare 场景,保留自有节奏。
- `app.js` 顶部补章节索引横幅(①API→⑬启动):单文件 PWA 不引打包器的前提下的最低成本可维护性
  改进(体检卡建议项);资产引用升 `?v=6.5`,侧栏版本号 v2.10.0。

### 调查结论(只记录,不改码)

- **欢迎页按钮命中核查**:上轮浏览器走查中 Playwright 对「进入系统/进入工作台」点击超时,
  本轮 `elementFromPoint` 复核两点均无覆盖、按钮自身命中——超时系自动化工具对无限装饰动画
  (heroSheen/光点巡航)的稳定性误判,非产品缺陷,真实鼠标不受影响。
- **欢迎页滚动显现迁移 CSS scroll-driven:评估后否决**——scroll timeline 的进度与滚动双向绑定,
  会把「进过视口定格,回读不再打扰」的一次性 reveal 变成可逆显现,与既有设计决策冲突;
  3 个元素的一次性 0.55s 过渡本就不构成主线程压力,不值得为合成器收益换语义。

### 验证

- 浏览器实测(Chrome + 本机 serve):桌面对话流撑满后(内容 1020px),请求期间上翻到顶,
  回复落地 `scrollTop` 保持 0;回到底部场景回复照常跟随(atBottom=true);`ca-in` 挂载确认;
  移动端同法验证保护生效。管理登录页走查过渡正常。
- 门禁:pytest 244 passed;pyflakes 0 告警;`zhishuxing smoke` 通过;`node --check` 通过。

## 2026-11-04 · v2.11.0 可访问性收尾 + 首访主题跟随(体验精修第四轮)

### Added(新增)

- **控制台首访跟随系统明暗**:`initTheme` 无记忆偏好时改按 `prefers-color-scheme` 初始化
  (原固定 light),与移动端三态「auto」同口径;已有记忆偏好则尊重记忆,切换行为不变。
- **对话流读屏播报**:桌面 `#chatMessages` 与移动端 `#chatLog` 加 `aria-live="polite"`,
  新回复对读屏用户可感知;桌面 `#toastHost` 同加(移动端 toast 已有 role="status")。
- **画廊键盘可达**:报告图片补 `tabindex=0`+`role="button"`+`aria-label`,Enter/Space 与点击
  同效打开原图(与移动端 route-mini 键盘支持同一先例);img 补 `alt=文件名`。

### Changed(变更)

- 六处 canvas 补 `role="img"` + 中文 `aria-label`(枢纽网格/奖励曲线/规划路线小图/对话内路线小图/
  微调损失/微调指标);dock 输入框补 `aria-label`(与移动端同文案)。
- 资产引用升 `?v=6.6`;侧栏版本号 v2.11.0。

### 验证

- 浏览器实测:清空记忆偏好后首访,环境系统偏好 dark → 页面正确落 dark(回退分支实测命中);
  `aria-live`/canvas role/label/dock aria-label 逐项读取确认;画廊 img 可聚焦,Enter/Space 打桩
  验证均打开对应原图 URL。
- 门禁:pytest 244 passed;pyflakes 0 告警;`zhishuxing smoke` 通过;`node --check` 通过。

## 2026-11-05 · v2.11.1 桌面+移动端主按钮纯色化(研究二轮 taste 批)

### Changed(变更)

- **主色渐变纯色化**(研究二轮口径,照 rr-studio 6163925 同决策):删除
  「靛蓝→紫」同族明度渐变 `--grad`/`--grad-h`(135deg #4f46e5→#7c3aed 族),
  主按钮 `.btn`/悬浮球 `.dock-fab`/用户气泡 `.chat-msg.user`/欢迎页
  `.btn-hero.primary` 一律改 `--primary` 纯色,hover 走 `--primary-h` 或
  `filter: brightness(1.08)` 明度深化。依据:品味研究第 1 条「同一族的明度
  渐变是最偷懒的渐变」。`--grad-glow` 随批更名 `--btn-glow`(值不变,名实一致)。
- **移动端 mobile_app.html 同款渐变一并纯色化**:`--grad` 两处定义(明/暗)
  改 `var(--primary)`,变量名沿用以减 diff(10 处引用零改动,行为等价)。
- 保留的两处 135deg(`.feat .f-ico`/`.hstat .hs-ico`)为靛蓝→青跨色相低透明
  洗底(动线母题双色),补品牌豁免注释,非同族明度渐变。
- 资产引用 `style.css?v=6.6` → `?v=6.7`(缓存穿透)。

### 验证

- 门禁:pytest 244 passed;`node --check app.js` 通过;浏览器不可开,
  代码层验证:style.css 花括号配平(684/684)、`grep --grad` 归零、
  `135deg` 仅剩 2 处品牌豁免注释在案。

## 2026-11-11 · 后端优化批之一:A* 热路径 blocked set 惰性缓存(PERF-05)

### Changed(变更)

- `NavigationMap._blocked_set` 由"每次访问重建 `set(tuple(...))`"改为加载/构造后惰性缓存
  一次(`__post_init__` 置空缓存,首访构建 `frozenset`,之后返回同一份)。A* 每展开一个邻居
  都走 `is_valid → _blocked_set`,不缓存时每次重建 25 格 set;前提已核:全仓 `blocked` 无
  append/extend/add 写入(只读引用仅 simulation.py:213、system.py:70 传渲染器与
  service.py 取数),缓存安全。
- cProfile 实测(20 次 `plan_with_preferences`,tag_penalties+soft_via 场景):总耗时
  0.389s → 0.092s(约 4.4×),`_blocked_set` 累计占比 68.6% → 2.9%。
- API 契约、产物命名、`configs/hub_default.json` 结构零变化。

### 验证

- 门禁:`pytest tests/test_navigation.py tests/test_navigation_prefs.py tests/test_simulation.py`
  21 passed;`python -m pytest` 245 passed(244→245,新增缓存行为断言 1 条);
  `python -m pyflakes src/ scripts/ tests/` 0 告警;`zhishuxing smoke` 通过
  (真实规划 [1,2]→[28,12] 含 via=security)。

## 2026-11-11 · 后端优化批之二:请求入口健壮性——校验前置 400 + 错误信封统一

### Changed(变更)

- **输入校验前置**(客户端可触发的 500 归零):
  - `parse_groups` 缺 name/start/goal、坐标非两项、组非对象一律 `ValueError`
    (原 KeyError/IndexError/TypeError 落 500),走路由层既有 ValueError→400 通道;
  - `plan_landmark_path` 未知 via 由 `KeyError` 改用户可读 `ValueError`(原 500→400),
    `test_unknown_landmark_raises` 同步改钉 ValueError;
  - `/api/chat` 与 `/api/plan` 的 prefs 非 dict(如字符串「行李多」)回 400,不再进业务层;
  - `/api/plan` 的 engine 非 amap/hub 回 400(原静默落 hub)。
- **错误信封统一**:9 处裸 `jsonify({"error": ...})` 全部补 `"ok": false`
  (`grep -c 'jsonify({"error"'` 归零);`fail()` 非 HTTPException 分支改回固定文案
  「服务器内部错误…」,异常原文不再 str(exc) 直传客户端,详情只进服务端日志
  (logger.exception 已在打)。
- **兼容性**:error 键读取不变——`static/app.js:44` 判 `response.ok || payload.ok===false`、
  `:45` 读 `payload.error`,本批为纯增量(成功路径契约零变化),已复核无需改前端。
- 缘由:此前 `/api/navigation/plan` 带 `via:["不存在"]`、`/api/dashboard/run` 缺字段等
  纯客户端输入错误会以 500+异常原文落响应,既污染故障观测又泄露内部信息。

### 验证

- 门禁:`zhishuxing smoke` 通过('Web smoke test passed.');`pytest tests/test_api.py`
  + `pytest tests/test_navigation.py` 40 passed;`python -m pytest` 251 passed
  (245→251,新增 6 条:prefs/engine 校验、未知 via 400、缺字段 400、500 固定信封);
  `python -m pyflakes src/ scripts/ tests/` 0 告警。

## 2026-11-11 · 后端优化批之三:对话会话运行期有界化(PERF-06)

### Changed(变更)

- **内存侧 LRU 上限**:`TransferAssistant._sessions` 加 `SESSION_CAPACITY = 512` 容量上限,
  新增 `_touched` 记账(sid → 最近活跃时刻,monotonic,不污染会话本体与落库 payload),
  每次 handle 记活跃,超限按最近活跃淘汰最久不动者;被淘汰会话已写穿 SQLite,
  再次到访走既有主键 load 恢复——命中恢复/重置语义(assistant.py)零改动。
  此前 `/api/chat` 的新 session_id 命中即常驻,内存随新 sid 无界增长直到重启。
- **DB 侧低频清理**:30 天 TTL `purge_expired()` 原「仅服务启动清一次」改为
  「启动一次 + 写入路径机会式清理(每 `PURGE_EVERY_N_SAVES = 50` 次落库触发一次)」;
  清理与落库同锁串行(`_purge_expired_locked` 内部实现体,避免 Lock 不可重入死锁),
  清理失败只打印告警不阻断本次落库。零新依赖、schema 不变。
- `session_store.py` 与 `assistant.py` 模块 docstring 同步新语义;
  AGENTS「对话会话已持久化」条目的「30 天不活跃自动清理」语义仍成立,核对未改。

### 验证

- 门禁:`pytest tests/test_session_store.py` 11 passed(新增上限淘汰与低频清理用例 2 条);
  `python -m pytest` 253 passed(251→253);`python -m pyflakes src/ scripts/ tests/` 0 告警;
  跑完 `git status` 干净(data/outputs/ 等运行时产物未入库)。

## 2026-11-11 · 后端优化批之四:LLM 调用超时可配置 + 重试收窄到连接类异常(PERF-07)

### Added(新增)

- **`SILICONFLOW_TIMEOUT` 设置项**(可选、数值型):LLM(OpenAI 兼容端点)单次请求超时秒数,
  默认 60。照 `AMAP_TIMEOUT` 先例落地——`settings.SETTINGS` 注册表(第 8 键,ARCHITECTURE
  「写回 .env 五道闸」计数同步 7→8)+ `config._llm_timeout()` 容错读取(非数值/0/负数/inf
  一律回落 60.0)。它是运行参数设置项、不是密钥项;`.env.example` 在 `AMAP_TIMEOUT` 旁补
  `SILICONFLOW_TIMEOUT=` 一行(AGENTS 对 .env.example 作为新 clone 配置清单的权威记录要求)。

### Changed(变更)

- `adapters.SiliconFlowLLMAdapter` 两处 `httpx.Client(timeout=60.0)` 硬编码(建客户端/
  失败重建)改读 `siliconflow_config()["timeout"]`,防慢端点按固定 60s 占满 waitress 线程池。
- chat 失败重试由「裸 `except Exception` 必重试一次」收窄到连接类异常
  `(APITimeoutError, APIConnectionError)`(openai SDK 把传输层错误包成这两类,已核
  本机 openai 1.55.3 源码);4xx/5xx 等响应类失败原样抛出交上层降级,不再白等一次重试。
- 降级路径不变:无密钥/离线行为同现状;真实 LLM 自动挂载仍只在 cmd_serve 路径。

### 验证

- 门禁:`pytest tests/test_settings.py` 100 passed(新增写路径有限正数拒绝 + 读路径回落
  默认 2 用例);`zhishuxing doctor` 退出码 0(新项如实列为可选项,默认 60);
  `python -m pytest` 255 passed(253→255);`python -m pyflakes src/ scripts/ tests/` 0 告警。
- 手工验证(离线打桩,不入门禁):SILICONFLOW_TIMEOUT=45 生效到 httpx 客户端;
  超时(APITimeoutError)→ 重建客户端重试一次成功返回;4xx(BadRequestError)→ 原样抛出
  零重试。

## 2026-11-11 · 前端动效升级批(F1):弹层「关门」补全(未发版)

### Changed(变更)

- **cmdk / llm-panel / plan-params 三个弹层补退场过渡**(此前关闭是 `hidden` 直切,
  与 popIn 入场不对称):关门 = 面板下沉 4px 淡出 + mask 底同步淡出,`--dur-2 --ease-out`
  (比进场 `--dur-3` 快约 20%),`display` 经 `transition-behavior:allow-discrete` 延迟到
  过渡结束再翻转(复用 Dock 开合 v3.4 先例,style.css 新增 v6.6 层);不支持 allow-discrete
  的浏览器自动回退为现状直关,`fadeIn`/`popIn` 入场不受影响,Escape/点 mask 关闭路径
  (app.js)零改动。实现要点:`fadeIn`/`popIn` 声明了 `fill both`,动画填充值会压过普通
  声明的 opacity,隐藏态须一并 `animation: none` 才能让退场过渡生效;入场不加
  `@starting-style`(keyframes 在 display 翻转时自会重放,叠加过渡会双重入场)。
- **details.raw 收起过渡**:纯 CSS 渐进增强,仅 `@supports (selector(::details-content))
  and (transition-behavior: allow-discrete)`(Chrome 131+)生效——收起时内容随
  `::details-content` 淡出,`content-visibility` 延迟翻转;不满足即维持原生瞬时关闭 = 现状。
  支持态下 `pre` 内层 rawIn 摘除,避免与内容整体淡入叠加两层;summary 箭头回转由既有
  `transition: transform`(v6.2 层)在 `[open]` 摘除时自然完成,不重复实现。明确不做
  JS 拦截 summary 点击的方案(复杂度违反最简优先)。

### 无障碍

- reduced-motion 下全局块(transition/animation:none)使关门瞬时落终态,退场纯 CSS、
  JS 不依赖 transitionend、无残留类;`chatMessages`/`toastHost` aria-live 常驻行为不变。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警。
- CSS 括号配平自查(694/694);本批为纯 CSS 增量,app.js 未改。浏览器逐项手检归入
  动效升级批收尾统一执行(门禁不阻塞)。

## 2026-11-11 · 前端动效升级批(F2):悬停语言统一与死动效清理(未发版)

### Changed(变更)

- **删除主按钮 background-position 悬停滑动空转遗物(两端)**:控制台 v3.4.2 层
  `.btn` 的 `background-size/position` + 悬停 0%→92% 滑动与重复 transition 定义整块删除
  (2.11.1 纯色化后纯色不可见滑动,层注释同步修正);移动端 `.btn-primary` 的
  background-size/position(:576 基础规则 + :579 hover)同删——评审指出的「半截死代码」
  一并收口。
- **.15s/.12s 硬编码归位 --dur 阶梯**(清理面 = transition 时长,animation-delay 豁免):
  控制台 :138(theme-btn)/:243(icon-btn)/:254(input border/box-shadow)/:290(chip)/:298(kpi)
  就地换 `var(--dur-2)`;:627(kpi transition)与 :638(chip transition)系被 v6.4 层
  完全覆盖的死代码,整行删除;移动端 :577(.btn-primary transition)随 F2① 重写归阶梯、
  :760(theme-fading button transform .12s)换 `var(--dur-1)`。grep 复核口径:两端
  `transition` 中 .15s/.12s 归零(shimmer/lineFlow/heroSheen 等 keyframes 的
  background-position 属功能性渐变动画、欢迎页/插画 .12s 属 animation-delay 豁免,
  实测 grep 仅剩令牌定义与豁免点);其余时长档(.18s/.26s 等)不属本版清理面。
- **卡片 hover 统一「到站微抬升」**:`.card`(新增位移)/`.kpi`(-2px→-1px、
  shadow-md→shadow-sm)/`.feat`(-3px→-1px、自绘辉光影→shadow-sm)同语言,
  transform `--dur-1`、阴影 `--dur-2`,均 `--ease-out`;同屏只留一种位移语言。
- **主按钮明度反馈归一(单一机制 = 背景换色)**:`.btn-hero.primary:hover` 与
  `.dock-fab:hover` 的 brightness(1.06~1.08) 改 `background: var(--primary-h)`
  (与 `.btn` 同口径);dock-open 态按钮为 surface 底,hover 沿 surface 系换
  `--surface-2`,同一机制。移动端 `.btn-primary:hover` 同步改 `--primary-h`。
  grep 复核:两端 `brightness(` 归零(0 命中),明度反馈机制单一可证。
- **触屏门控补漏**:`@media (hover:none),(pointer:coarse)` 纳入 `.card:hover` 位移
  (F2③ 新增)、`.feat:hover::after` 光泽扫过(触屏点特性卡不再误播 0.8s 扫光)与
  `#gallery .output-frame img:hover` 位移;hover 效果的键盘等价路径沿用既有全局
  `:focus-visible` ring。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  CSS 括号配平(693/693)。明暗两主题浏览器手检归入动效升级批收尾统一执行。

## 2026-11-11 · 前端动效升级批(F3):侧栏收合双轨 + 药丸曲线统一(未发版)

### Changed(变更)

- **控制台侧栏收合双轨**:几何 width/min-width 保持 `--dur-4 --ease-drawer`(v3.4 层
  既有不动);nav-item 文字/nv-flag、品牌区文字、侧栏底部文字由 `display:none` 直切改为
  opacity 交叉淡出 `--dur-2 --ease-out` + `display` 经 allow-discrete 延迟翻转(style.css
  新增 v6.8 层,机制同 F1 弹层关门):文字先淡出、宽度后收,收口瞬间无截断跳变;展开时经
  `@starting-style` 淡入与开抽屉同步。窄屏(≤960px)侧栏整宽形态由既有媒体块管可见性,
  交叉淡出在该断点回退 opacity:1;不支持 allow-discrete 的浏览器回退现状直切。
  本版未新增布局属性动画(dock-resizer width、gliding left/top 既有豁免原样)。
- **控制台 nav-pill 曲线归位**:`--ease-drawer` → `--ease-in-out`(--dur-3 不变)——
  药丸属「在屏内移动」口径,同时激活 `--ease-in-out` 定义后 0 引用的孤儿令牌
  (grep `var(--ease-in-out)` 0 → 1,已核)。
- **移动端三处药丸曲线统一**::root 补 `--ease-in-out` 令牌(与控制台同值);
  nav-pill/mode-pill/seg-pill 由 `--ease-spring` 归位 `--ease-in-out`——只统一曲线
  不统一实现;.3s/.34s 硬编码时长本版不动,记入 CODE-STYLE 动效章节 scopeNote
  (F4 落文档)。splashPop/sheet/nv-dot 的 spring 属既有 Rare 豁免不动(grep 复核
  仅剩此三处)。

### 不变

- 控制台 moveNavPill 首次定位(内联 transition:none + 强制重排)与移动端 no-anim 类
  各自保留;两端 reduced-motion 兜底(全局块 / .01ms 钳制)各自生效。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  CSS 括号配平(699/699)。浏览器手检侧栏开合无跳字归入动效升级批收尾统一执行。

## 2026-11-11 · 前端动效升级批(F4):页面切换「发车-到站」+ 两端过渡口径文档化(未发版)

### Added(新增)

- **控制台页面切换补旧页退场**(此前旧页瞬时 `display:none`,与新页 `pageIn` stagger
  不对称):`switchTab` 给旧页挂 `.leaving`——淡出 + 上行 6px(发车离站,`--dur-2
  --ease-out`,比新页 `--dur-3` 快约 20%),淡出期间 `absolute + pointer-events:none`
  豁免布局回流,JS 定时(200ms)摘类落 `display:none`,不依赖 transitionend;
  reduceMotion 与「应用壳未显示」(首次进入)分支不加退场类;快速连切先把上一退场页
  立即落定。新页子元素 `pageIn` stagger 原样,总切换 ≈360ms ≤400ms。实施前置(评审
  补充):内容列 `main` 补 `position:relative` 作退场页定位祖先(此前 `.main#scroll-area`
  无定位,absolute 须先补定位祖先或由退场页搬运宽度)——退场页与新页同一内容列宽/
  内边距,免宽度搬运,窄屏 ≤960px 内边距对齐 16px。

### Changed(变更)

- **docs/CODE-STYLE.md 新增「前端动效规范」章节**(此前全文件 0 处动效条目,已核):
  「到站/开门/发车/沿线行进」语义判据、三缓动分工与四档阶梯、两端页面切换口径
  (控制台 = 内容层纵向到站 + 旧页发车淡出;移动端 = 页面层 push ±64px)、主题切换
  规范(桌面 theme-fading `--dur-3` / 移动端 vtCircle .45s + .26s 回退,定为规范不再
  另起)、不回潮红线(2.10.0 否决滚动耦合 reveal、主按钮纯色不回升、hover 单一机制)、
  scopeNote(移动端三药丸 .3s/.34s 时长未归阶梯、sheet/toast 时长不一致,下一批收)。
- **docs/TESTING.md 不再复述会过期的死数字**::9「N 项」与 :19「N passed」内联数字
  改为指回 AGENTS.md「当前状态」(单一事实来源;核查时两处当前同为 255、暂未失同步,
  但内联数字历史上已过期过 201→255 两次,按决策去重)。

### 不变

- 移动端页面 push、`.reveal` 滚动显现(进过视口即定格)均不动,不回潮已否决方案。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  `node --check app.js` 通过;`grep -n "255\|201" docs/TESTING.md` 0 命中。
  真机明暗+窄屏手检归入动效升级批收尾统一执行(首轮提交后补)。

## 2026-11-11 · 前端动效升级批(F5):画布主题感知——控制台枢纽图/曲线图随明暗主题取色重绘(未发版)

### Changed(变更)

- **画布取色令牌化**:drawGrid/drawLineChart/drawPolyline/drawChartEmpty 不再硬编码
  `#0a1224`/`#33477a`/`rgba(126,168,220,.10~.12)`/`#dce6f7`/`#6e7fa0`(grep 复核 0 残留),
  改从 `getComputedStyle` 读 `--canvas-bg/--canvas-line/--canvas-blocked/--canvas-text/
  --canvas-text-dim`(移动端 mobile_app.html drawGrid 为同款先例);style.css 补齐
  明暗两组令牌——暗色组与原硬编码逐值一致(暗色外观零变化),亮色组为新增
  (浅底浅网格 + 600 系文字,对比度可读)。导航图例「阻挡区域」色板同步改
  `var(--canvas-blocked)`。
- **图表序列色明暗两组**:`CHART_COLORS` 改 `dark/light` 两组 + `chartColors()` 取用
  (暗组维持原色,亮组取 600 系:#0284c7/#b45309/#059669/#7c3aed/#dc2626);
  奖励曲线图例色板随主题同步。
- **applyTheme 触发可见画布重绘**:导航画布 `repaintNav`、RL 奖励曲线与微调指标
  `drawLineChart`、对话内小图 `chatRouteCanvas`、路线规划回退折线 `planCanvas` 全部
  走**既有瞬时路径**——`drawLineChart` 传 `opts.animate=false`(reduced-motion/
  animate:false 直绘终态的既有分支),`drawGrid/drawPolyline` 直接画终态,
  切主题不重放 560ms 描线动画;canvas 像素不参与 theme-fading 颜色过渡,重绘即终态,
  不双画布、不逐帧。工作台未初始化时跳过(画布由 initAppOnce 首绘)。
- 为重绘留档:对话小图视图(`chatRouteView`)、微调指标序列(`ftSeriesCache`)、
  回退折线数据(`polylineCache`)在各自渲染处缓存;奖励曲线缓存按主题重映射序列色
  并同步图例色板(图例悬停高亮联动不受影响)。

### 不变

- canvas `role=img` 与中文 aria-label(2.11.0 口径)不动;重绘为瞬时非动画,无画布过渡。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  `node --check app.js` 通过;CSS 括号配平(703/703);grep 硬编码画布色 0 残留。
  明暗切换后全部画布的浏览器手检归入动效升级批收尾统一执行。

## 2026-11-11 · 前端动效升级批(F6):管理登录页对齐 2.11.x 语言(未发版)

### Changed(变更)

- **主按钮纯色化**:`--grad` 靛蓝→紫渐变(2.11.1 提交 2c9897c 纯色化的唯一漏网页面,
  该页最后触达 2.10.0)改 `--primary` 纯色 + `--btn-glow` 阴影(照控制台 2.11.1 改名);
  hover 明度反馈与 F2④ 归一结果同口径——brightness(1.06) 改 `background:
  var(--primary-h)` 背景换色,明暗两态取控制台同源值(light #4f46e5/#4338ca、
  dark #818cf8/#6d78f0)。
- **跟随系统明暗**:替换固定 `color-scheme: light`,新增 `prefers-color-scheme: dark`
  媒体查询暗色令牌组并同步 `color-scheme`;无需 JS、不引入主题存储(登录页不记忆)。
  暗色覆盖面按评审判据逐枚举收编全页硬编码浅色值——card 底 #fff、正文 #1f2d3d、
  次级文字 #8a97a5/#5a6b7b、输入框描边 #d5dde5 与焦点描边 #a5b0fc、`#msg.err`
  #c0392b、`#msg.ok` #1e8449、`.back`/caret #4f46e5 全部进令牌(dark 组逐一覆盖:
  #141b33/#e8edf8/#93a0bd/#a7b2ca/#2d3957/#818cf8/#f87171/#34d399),不留白底不可读的
  裸色值;页背板本就是深色品牌底,明暗两态沿用。亮色组与改前逐值一致,亮色外观不变。

### 不变

- cardIn 入场与错误 shake 保留(shake .3s 与 `--dur-4` 同值改用令牌;cardIn .4s 就地
  注明 Rare 豁免不并入阶梯);reduced-motion 局部降级(:67-70)继续生效;
  登录流程(HttpOnly Cookie 会话、登录脚本)零改动。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  grep 复核:admin_login.html 内 `--grad`/裸浅色值仅存在于亮色令牌定义行(0 使用处),
  `brightness` 仅存于说明注释,大括号配平(52/52)。
  `/admin` 登录页明暗两态浏览器手检归入动效升级批收尾统一执行。

## 2026-11-11 · 前端动效升级批(F7):等待与到站反馈补齐(未发版)

### Added(新增)

- **首屏骨架落地**:`.skeleton` 样式此前在而 index.html 0 处使用(grep 已核)——进入
  工作台 `refreshTopbar`/`loadGrid` 期间,概览 4 张 KPI 卡等待 **>300ms** 才显示等高
  骨架(`.kpi-value.skeleton`,短等待禁闪骨架防噪);数据到站复用 `tickIn --dur-3` 淡入
  替换(骨架出现过则重放一次 tick);初始化失败骨架退为「—」可读占位 + toast。
  reduced-motion 下骨架为静色块(全局块兜底),消息/toast 文本照常先入 DOM 不等动画。
- **画廊错峰封顶(评审修订数值)**:`delay = min(--gi, 2)×60ms`——封顶 120ms,第 3 张起
  同帧,叠加 `--dur-3` 入场后总感知 ≈360ms ≤400ms(按手册红线「60ms/项先例 + 总时长
  封顶 400ms」反推;原「封顶 5 档」提算 480ms 违线故收紧)。欢迎页
  `Math.min(i*70,210)` + .5s riseIn 属 Rare 编排既有豁免,不动。
- **输出图首次 show 入场**:`#simImageFrame.show` 与 `#panelResult .output-frame.show`
  补一次 `galleryIn --dur-3 --ease-out`(与画廊同语言、不做错峰;display 翻转时自播)。
- **破图占位**:`bindImgFade` error 分支挂 `.img-error`——等高框线占位、alt 文案保留,
  不再裸破图。
- **withBusy 防跳宽**:换装 spinner 期间 `min-width` 锁定为换装前宽度,还原后解除,
  按钮不再跳宽。

### 验证

- 门禁:`python -m pytest` 255 passed;`python -m pyflakes src/ scripts/ tests/` 0 告警;
  `node --check app.js` 通过;CSS 括号配平(707/707)。
- 浏览器实测(本机 serve + Chromium;IAB 标签页渲染帧冻结,只做了计算样式/状态机/
  canvas 像素级验证,视觉动效无法录看):画廊错峰封顶实测 `--gi:5 → animation-delay
  0.12s`、`--gi:0 → 0s`;withBusy 换装期间 `min-width` 锁定、还原后解除(等宽语义
  成立)。**实测发现并修复一处集成缺陷**:`.tick`(v6.0 层)与 `.skeleton` 同特异性
  且靠后,数值元素残留 `.tick` 类时骨架 shimmer 被压成静帧——`.kpi-value.skeleton`
  内重声明一次 `animation: shimmer` 提高特异性,复测「skeleton + tick 残留 →
  animationName: shimmer」通过。

## 2026-11-11 · 前端动效升级批(F1–F7)收尾:浏览器实测记录与遗留(未发版)

### 验证(本机 serve :7871 + Chromium/IAB,渲染帧冻结环境)

- 环境限制如实声明:IAB 标签页 `document.visibilityState === "visible"` 但 rAF 不触发
  (渲染冻结),过渡/动画的**视觉过程**无法录看;本轮完成的是计算样式、CSSOM 规则、
  状态机与 canvas 像素级验证。真机视觉走查(明暗两主题 hover 手感、侧栏开合跳字、
  药丸手感、切页发车观感)仍待有真实渲染环境的人复核,不阻塞门禁。
- F1 实测:mask 计算过渡 = `opacity .18s cubic-bezier(.23,1,.32,1), display .18s
  allow-discrete`;关门瞬间 `.hidden` 已挂而 computed display 保持 `flex`、mask/面板
  opacity→0、面板 translateY(4px)——**allow-discrete 的 display 延迟翻转对 `!important`
  的全局 `.hidden` 规则同样生效**(机制关键点,实测证实);退场过渡在冻结环境无法播完,
  display 翻转完成未观测(真实渲染环境 180ms 后翻转,与 Dock 先例同机制)。
  `CSS.supports('selector(::details-content)')&&CSS.supports('transition-behavior',
  'allow-discrete')` 本环境为 true,渐进增强分支会生效。
- F2/F3 实测:`.nav-pill` 计算过渡含 `var(--ease-in-out)`;CSSOM 规则复核
  `.btn-hero.primary:hover`/`.dock-fab:hover` = `var(--primary-h)`、
  `#app.dock-open .dock-fab:hover` = `var(--surface-2)`(两端 hover 规则内
  background-position/brightness 均 0 命中,见 F2 条目)。
- F4 实测:switchTab 旧页立即 `.leaving` + `position:absolute` + `pointer-events:none`,
  新页 `.active` 与标题换位正常,260ms 后 `.leaving` 全部摘除、旧页 `display:none`
  (定时摘类状态机闭环);窄屏 375px 下退场页 padding 16px 对齐,过渡结束及清场后
  `scrollWidth(366) < innerWidth(375)` 无横向溢出。
- F5 实测:明→暗→明切换,navCanvas 同一采样点像素 暗 `(15,25,45)` → 亮
  `(229,233,239)` → 暗 `(15,25,45)`,令牌取色重绘闭环且瞬时(像素读数不依赖渲染帧)。
- F6 实测(系统深色偏好下):`/admin/login` computed `color-scheme: dark`、按钮底
  `rgb(129,140,248)`(= --primary 暗值,纯色)、hover 规则 `var(--primary-h)`、卡底
  `rgb(20,27,51)`、`#msg.err` = `var(--err)+shake var(--dur-4)`、`.back` =
  `var(--primary)`;亮色组与改前逐值一致(diff 核对),亮色渲染目检待有真实环境复核。
- F7 实测:见 F7 条目(画廊封顶 0.12s/0s、withBusy 锁宽语义、skeleton shimmer
  压过 .tick 残留的缺陷修复)。
- 截图留档失败:IAB 渲染冻结环境 `tab.screenshot()` 报错,无画面可存。

### 遗留(如实)

- 版本号未动:本批只动 templates/static/web/mobile/docs,pyproject.toml 与
  `src/zhishuxing/__init__.py` 的 `__version__` 不在边界内,发版号(HISTORY 正式条目 +
  pyproject + tag)留待维护者确认后统一执行。
- 真机视觉走查清单:控制台明暗两主题 hover/关门/切页/侧栏开合、移动端三药丸手感、
  /admin 登录页亮色目检与暗色目检、reduced-motion 下各终态。

## 2026-11-11 · v2.12.0 后端优化批(PERF-05/06/07) + 请求入口健壮性 + 前端动效升级 F1–F7

### 版本判定(为何是 2.12.0)

- **加能力升次版本:2.11.1 → 2.12.0**。本版主体为能力新增/增强:后端性能优化三项
  (PERF-05 A* 提速 / PERF-06 会话有界化 / PERF-07 超时可配置)、请求入口健壮性与
  错误信封统一、前端动效升级七项(F1–F7);既有修复成分(500→400、漏网纯色化)不足以
  落补丁,无破坏契约故不升主版本。
- 「破坏契约」逐项核对(结论:无):B1(PERF-05)API 契约与 `configs/hub_default.json`
  零变化;B2 错误信封补 `ok:false` 为纯增量(`static/app.js:44-45` 判
  `payload.ok===false`、读 `payload.error`,兼容已复核),未知 via `KeyError`→
  `ValueError` 是错误路径缺陷修复(客户端可触发的 500→400),成功路径契约零变化;
  B3(PERF-06)schema/依赖零变化;B4(PERF-07)设置注册表新增可选键、读路径非法值
  回落默认;F1–F7 为表现层,弹层/侧栏 JS 关闭路径零改动。既有消费者无需改任何代码。
- 「下一个大版本」按仓内先例口径执行 = 下一个正式版本发布条目:2.9.0/2.10.0/2.11.0
  三轮体验/动效批均为次版本发布,本版同口径;确有契约破坏才升主版本(仓内暂无先例)。
- **版本口径收口**:2.11.1 发布提交(2c9897c)只改了 `__init__.py`、漏改
  pyproject.toml(留在 2.11.0),两处自 2.11.1 起不一致——本版发布两处一并落
  **2.12.0**,恢复「pyproject 与 `__version__` 一致」口径(AGENTS「当前状态」版本行
  已注明)。

### Added(新增)

- **`SILICONFLOW_TIMEOUT` 设置项(PERF-07)**:LLM(OpenAI 兼容端点)单次请求超时秒数,
  可选/数值型/默认 60(照 `AMAP_TIMEOUT` 先例,读路径非数值/0/负数/inf 回落);
  `adapters` 两处 `timeout=60.0` 硬编码改读配置,chat 重试由裸 `except Exception`
  收窄到 `(APITimeoutError, APIConnectionError)`(4xx 不再白等重试;离线打桩手工验证:
  `SILICONFLOW_TIMEOUT=45` 生效、超时→重建客户端重试一次成功、BadRequest 原样抛出
  零重试,不入门禁);`.env.example` 补项(设置项非密钥项);设置注册表 7→8 键同步
  ARCHITECTURE,陈旧测试计数(201/98)同步 255/100。
- **前端动效升级 F1–F7**(设计手册「光沿动线走」落地,逐条详见 2026-11-11 各批次
  条目):
  - F1 弹层「关门」:cmdk/llm-panel/plan-params 退场过渡(`allow-discrete` 延迟
    display 翻转,Dock v3.4 先例)+ `details.raw ::details-content` 纯 CSS 渐进增强
    (@supports 守卫);JS 零改动;
  - F2 悬停语言统一与死动效清理:两端主按钮 `background-position` 空转遗物整块删除
    (控制台 v3.4.2 层 + mobile :576/:577/:579),`.15s`/`.12s` transition 时长归
    `--dur` 阶梯(style :138/:243/:254/:290/:298 换 token、:627/:638 死行删除、
    mobile :577/:760 同清),卡片到站微抬升统一,明度反馈归一 `--primary-h` 背景换色、
    两端 `brightness()` 归零,触屏门控补漏;
  - F3 侧栏收合双轨 + 药丸曲线统一:侧栏文字 opacity 交叉淡出 + `allow-discrete`
    延迟翻转,控制台 nav-pill 归位 `--ease-in-out`(激活孤儿令牌),移动端补令牌、
    三药丸归位(只统一曲线不统一实现,.3s/.34s 时长记 scopeNote 下一批);
  - F4 页面切换「发车-到站」:switchTab 旧页 `.leaving` 淡出+上行(absolute 豁免
    回流,定时摘类不依赖 transitionend),`main` 补 `position:relative` 定位祖先;
    docs/CODE-STYLE.md 新增「前端动效规范」章节(语义判据/三缓动分工/两端切换口径/
    主题切换规范/不回潮红线/scopeNote);
  - F5 画布主题感知:画布硬编码色改 `--canvas-*` 令牌(明暗两组,暗组与原值逐值
    一致),CHART_COLORS 明暗两组,applyTheme 触发可见画布 `animate:false` 瞬时重绘
    (不重放描线;对话小图/微调序列/回退折线留缓存);
  - F6 管理登录页对齐 2.11.x 语言:主按钮纯色化 + hover `--primary-h` 换色,
    `prefers-color-scheme:dark` 媒体查询暗色令牌组(无 JS 无存储),shake 对齐
    `--dur-4`;登录流程零改动;
  - F7 等待与到站反馈补齐:首屏骨架(>300ms 才出现,tickIn 淡入,失败退「—」+toast),
    画廊错峰封顶 `min(--gi,2)×60ms`,output-frame 首次 show 入场,破图占位,
    withBusy 锁宽。
  - 资产版本递进:style v=6.7→6.12、app v=6.6→6.9(终值,缓存穿透)。
- **错误信封契约进 docs/ARCHITECTURE.md 关键约定**(随 B2)。

### Changed(变更)

- **PERF-05 A* 热路径提速**:`NavigationMap._blocked_set` 加载后惰性缓存一次
  (`frozenset`;blocked 全仓只读已核,写入 0 处)——cProfile 20 次
  `plan_with_preferences`(tag_penalties+soft_via 场景)总耗时 0.389s→0.092s
  (约 4.4×),`_blocked_set` 累计占比 68.6%(0.267s/42,120 次)→2.9%(0.0026s)。
- **PERF-06 对话会话运行期有界化**:`_sessions` LRU 容量上限 512(`_touched` 记最近
  活跃,超限淘汰最久不动者,淘汰会话经 SQLite 主键恢复,命中/重置语义不动);
  30 天 TTL 清理由「仅启动一次」改「启动 + 写入路径每 50 次落库机会式清理」
  (同锁串行,失败不阻断落库);零新依赖、schema 不变。
- **请求入口健壮性(B2)**:客户端可触发的 500 归零——`parse_groups` 缺字段/坏坐标、
  未知 via(`KeyError`→`ValueError`)、prefs 非 dict、engine 非 amap/hub 全部前置
  校验回 400;9 处裸 `jsonify({"error"})` 补 `ok:false` 归零;`fail()` 非
  HTTPException 分支固定文案不泄异常原文(详情只进服务端日志)。
- **前端动效文档化**:docs/CODE-STYLE.md 新增前端动效规范章节;docs/TESTING.md
  内联死数字(:9/:19)改指回 AGENTS.md「当前状态」(单一事实来源)。
- **版本联动**:pyproject.toml(2.11.0 漏改收口)与 `__init__.py`(2.11.1)→
  **2.12.0**;侧栏 `side-ver` v2.12.0;AGENTS「当前状态」版本行同步。

### Fixed(修复)

- 客户端可触发的 500 归零(B2,见 Changed);管理登录页纯色化漏网(2.11.1 唯一漏网
  页面,F6 收编);F7 实测发现并修复 `.tick` 残留压 shimmer 的特异性缺陷
  (`.kpi-value.skeleton` 重声明 animation)。

### 测试

- 244→245→251→253→255,AGENTS「当前状态」逐批回写;新增用例:缓存行为断言 1(B1)、
  入口校验与错误信封 6(B2)、LRU 淘汰+低频清理 2(B3)、写路径拒绝+读路径回落 2(B4)。

### 未完成与遗留(如实)

- **真机视觉走查未做**(环境限制):本机 IAB 浏览器标签页渲染帧冻结(rAF 不触发,
  `tab.screenshot()` 报错),过渡/动画的视觉过程无法录看——F1 退场过渡播完、两端
  hover 手感、侧栏开合跳字、切页发车观感、/admin 亮色渲染目检等,只能在真实渲染
  环境人工复核;已完成的替代验证(计算样式/CSSOM 规则/状态机/canvas 像素级)逐条
  记录在同日「收尾」条目。
- **移动端三药丸 `.3s`/`.34s` 时长未归阶梯**(F3 只统一曲线不统一实现,CODE-STYLE
  动效章节 scopeNote 已记下一批;sheet/toast 时长不一致同批收)。
- F2 移动端清单曾有一个前端任务因「绝不碰 webapp 文件」边界冲突未实施(升级提问
  留档并给出落地方案),后续 F2 批(a637173)已按该方案落地——发布前 grep 复核:
  两端 `transition` 中 `.15s`/`.12s` 0 残留,`background-position` 悬停死代码
  0 残留(两端剩余 3 处为 shimmer/lineFlow keyframes 与静态纹理定位豁免)。

### 验证(发布时实跑)

- `pip install -e .` 重装;`python -c "import zhishuxing;print(zhishuxing.__version__)"`
  → `2.12.0`;
- `python -m pytest` **255 passed**(39.47s,1 warning 为 torch/pynvml 弃用提示,与本版无关);
- `python -m pyflakes src/ scripts/ tests/` 0 告警,退出码 0;
- `zhishuxing smoke` → `Web smoke test passed.`,退出码 0;
- 提交后打本地 tag `v2.12.0`(按 docs/GIT.md 与 AGENTS「版本发布」行;绝不 push,
  推送等人确认)。

## 2026-11-12 · 体检拍板快项:X2-02 前端结构回归网 + ZX2-1 移动端贴底跟随修复(未发版)

### Fixed(修复)

- **ZX2-1 移动端贴底跟随失效(P2)**:`web/mobile/mobile_app.html` `finish()` 里
  `chatNearBottom()` 原在 `appendChild(assistantMsgEl(entry))` **之后**才测——长回复
  落地后距底必 >80px,用户贴底阅读时新回复不再自动滚底。修复:测量挪到 append 之前
  (`const nearBottom = chatNearBottom()` 先测后插),滚底判定用 append 前的测量值,
  与桌面 `app.js` `appendChatMessage`(先测 `nearBottom` 再 `box.appendChild(el)`)同构。

### Added(新增)

- **`tests/test_frontend_regression.py` 7 条前端结构回归网(X2-02)**:全走 Flask client
  取产物(跟随包路径,CI/安装态成立),零新依赖。回读保护次序 2(桌面/移动:测量必须
  先于 append;移动侧另钉 append 后不得二次测量 `chatNearBottom()` 计数=1);a11y 锚点
  5(两端 aria-live、画廊键盘四锚点、画布 role=img——5 张静态在 index.html +
  chatRouteCanvas 动态注入锚点改在 app.js 源码钉、reduced-motion 兜底含 style.css
  「必须显式落到终态」哨兵注释)。负向验证各红:回退移动次序→
  `test_chat_autoscroll_measures_before_append_mobile` 红;删 aria-live→
  `test_chat_aria_live_desktop` 红。
- 手册锚点漂移两处如实修正(相对 2026-11-05 执行手册):行号随 2.12.0 批漂移(结构
  未变);chatRouteCanvas 不在 index.html 静态标记(`app.js:1404` 动态注入),该断言
  改钉 app.js 源码,手册原样照抄会红。

### 文档

- README.md「244 个测试通过」漂移修正(2.12.0 批 244→255 时漏改,本批随 262 一并
  收口;同行 11 CLI/27 路由/7 报告实测复核无误不动);AGENTS「当前状态」测试两行
  255→262;TODO「当前进度」补本批条目。

### 测试

- 255→262(+7);`python -m pytest` **262 passed**(23.57s,1 warning 为 torch/pynvml
  弃用提示,与本批无关);`python -m pytest -o addopts="" --collect-only -q` 262
  collected;`python -m pyflakes src/ scripts/ tests/` 0 告警退出码 0;`zhishuxing
  smoke` → `Web smoke test passed.`。版本号不动(测试基建+单点前端缺陷修复,未发版)。


## 2026-11-12 · SQLite 上线三件套:WAL + busy_timeout + updated_at 索引(未发版)

### Added(新增)

- **会话库连接统一上线三件套**(`llm/session_store.py`,综合路线图 §3.2-1 判定
  「上线硬前置」,不做就带 SQLITE_BUSY 风险上公网):
  - `journal_mode=WAL`:写不阻塞读(读者拿一致性快照),备份/运维工具并发读库时
    服务写路径不再互斥等待;WAL 是库文件持久属性,存量库打开时原位升级、无需迁移
    脚本;伴生 `-wal`/`-shm` 文件与库同目录;
  - `busy_timeout=5000`(`BUSY_TIMEOUT_MS` 常量):`threading.Lock` 只覆盖单实例内
    并发,这里补锁模型之外的进程级锁冲突(备份/运维工具短暂持库)的内部重试窗口,
    不再立即抛 "database is locked";
  - `updated_at` 索引(`idx_sessions_updated_at`):`purge_expired` 的
    `DELETE WHERE updated_at < ?` 由 SCAN 全表改 SEARCH 走索引(深评 §2 扣分点
    「`updated_at` 无索引,purge_expired 全表扫描」收口),TTL 清理成本随过期条数
    而非表大小增长。
- `tests/test_session_store.py` +4 条钉死三件套:新连接即 WAL/busy_timeout=5000
  (带裸连接对照组防恒真)、WAL 重开持久(等价服务重启)、索引在库且
  EXPLAIN QUERY PLAN 走 SEARCH 不 SCAN、旧格式库原位升级(旧数据可读可续写)。
  负向验证:git stash 回退实现 → 4 条新测试全红,还原后全绿。

### 文档

- AGENTS「当前状态」测试两行 262→266、「对话会话已持久化」约定行补三件套与备份
  伴生文件提示;README「262 个测试通过」→266;src/README session_store 行补
  WAL/busy_timeout/索引;docs/DEPLOY.md 卷数据段补「会话库为 WAL 模式,运行中只拷
  sessions.db 会漏最近写入,备份须连 -wal/-shm 伴生文件一起取」。
- 版本号不动(部署加固,无契约变化,未发版)。

### 测试

- 262→266(+4);`python -m pytest` **266 passed**;`python -m pyflakes src/ scripts/
  tests/` 0 告警;`zhishuxing smoke` → `Web smoke test passed.`。

## 2026-11-12 · v2.12.0 验收收尾批:F2 遗留清单核销 + 验收非阻塞项收口(未发版)

### 背景

独立验收在 v2.12.0 发布提交(d1ace0d)后留下遗留项,本批逐条清零;只动表现层与
入口校验,除 `parse_groups` 外不碰后端 .py;版本号与 pyproject 不动(未发版)。

### F2 遗留核实(先建真值再动手,如实记录)

- 验收探针所称「移动端 :576/:577/:579 死代码与 :577/:760 的 .12/.15s 仍存在」在
  本批起点 HEAD(76c6bdd)实测不成立,按清单逐项 grep 建立真值:
  - `grep -nE 'transition[^;]*\.(15|12)s'`(style.css + mobile_app.html 两文件)→
    **0 命中**(全文件仅余 animation-delay 的 .12s/.15s 三处,属本批明示豁免范围);
  - `background-size:160% 100%` / `background-position:0% 0%` / `92% 0%` 两文件
    **0 命中**,mobile `.btn-primary` 全部 9 处出现逐一核对均为 2.11.1 纯色口径
    (a637173 已清,半截死代码即 F2 注释块现位);
  - mobile theme-fading button(:764-767)transform 已是 `var(--dur-1)`,.26s 主题色
    过渡属 docs/CODE-STYLE.md 动效章节明示规范值(「主题切换规范」段已写明豁免
    理由),无需再改。
- 「全仓 transition 硬编码归零」类全称声明核查:TODO.md 全历史(git log -S)从未
  写过该表述;HISTORY 既有条目按「只追加」纪律不改写;本批起 TODO 的 F2 记述
  一律按清单核口径(见 TODO 当前进度)。

### Fixed(修复 · 验收非阻塞项)

- **parse_groups 空值防护**(本批唯一后端 .py 改动):验收探针实测四条 500 路径
  收口——坐标元素显式 null(如 `start:[null,1]`,原形状检查放过、`int(None)` 抛
  TypeError)与 `release_time`/`passengers` 显式 null、`via_landmarks` 显式 null
  (越过 `.get` 默认值,业务层迭代 None)全部前置校验回 400 错误信封,对齐
  ARCHITECTURE 关键约定「客户端可修正的输入错误一律回 400」;数值字符串等既有
  可强转输入的宽松口径不变。`tests/test_api.py` 补
  `test_dashboard_rejects_group_null_values` 一条钉五例,负向验证:实现前实跑为红
  (int(None) TypeError→500),实现后绿;测试 266→267,AGENTS「当前状态」与
  README 测试数同步(102c6e7)。
- **app.js 微调序列与回退折线画布随明暗主题取色**(F5 收尾):`ftSeriesCache` 四色
  (#f87171/#38bdf8/#34d399/#f59e0b)改 `FT_COLORS` 明暗两组(亮 600 系
  #dc2626/#0284c7/#059669/#b45309,损失红/指标蓝绿琥珀色相稳定),`drawPolyline`
  行进线/辉光/起终点 pin 收 `POLYLINE_COLORS`;主题切换沿用
  `repaintThemedCanvases` 既有路径重绘(animate:false 终态,不重放描线)。drawGrid
  的地标/路径/起终点色与 AMap 在线覆盖层色不在验收清单,维持现状(0a1b257);
  app v=6.10。

### Changed(变更 · 验收非阻塞项)

- **`.feat::after` 光泽扫过收敛**:时长 .8s 按 Rare 豁免机制登记(光沿动线行进
  母题,heroSheen/lineFlow 同族,0.3s 阶梯上限内呈现不出「扫过」感;豁免理由就地
  注释 + CODE-STYLE 动效章节 Rare 清单登记),缓动由裸 ease 归 `--ease-in-out`;
  style v=6.13(1323d54)。
- **`.card` 死 transition 行删除**:原 :221 `border-color .18s ease, box-shadow
  .18s ease` 整行被 v6.4 重定时层(border-color/box-shadow `--dur-2` +
  transform `--dur-1`)同名覆盖,层叠后从不生效;删除并留指针注释防回潮;
  style v=6.14(51fd5be)。
- **移动端三药丸时长归阶梯**:mode-pill .3s / nav-pill .34s → `var(--dur-4)`
  (对齐 seg-pill 既有做法;数值上 .3s==--dur-4,.34s→.3s 差 40ms 不可辨),曲线
  `--ease-in-out` 不变;CODE-STYLE scopeNote 清账(三药丸曲线+时长均已归位),
  sheet/toast 时长不一致仍留下一批;sw.js 对壳文档网络优先,无需 bump 缓存名
  (9a76ec7)。

### 验证(终态实跑)

- `python -m pytest` **267 passed**;`python -m pyflakes src/ scripts/ tests/`
  0 告警,退出码 0;`python -m zhishuxing.cli smoke` → `Web smoke test passed.`
  退出码 0;`node --check app.js` 过。
- 版本号与 pyproject 不动(未发版);绝不 push,推送等人确认。

## 2026-11-15 · v2.12.0 追补:概览「四步上手」连接线穿字修复(人工走查首报)

### Fixed(修复)

- **连接虚线穿过步骤标题**:概览「四步上手」的步骤连接线原画在列内
  `.step::after`(absolute `top:14px`、`left:44px→right:10px`),与标题 `.s-t`
  同一水平带必然穿字(用户人工走查实测发现;先于本批的既有形态,非 2.12.0
  各批引入)。改为列间沟槽布线:`.steps` 显式 `column-gap:24px` 承接原
  `padding-right:22px` 的间距,连接线改 `.step:not(:first-child)::before`
  负偏移 24px 只走沟槽——圆点-圆点串联,不依赖底色遮罩,明暗主题通用;
  1100px 断点改隐藏行首连接线(`:nth-child(2n+1)`),640px 单列全隐;
  style v=6.14→6.15 缓存穿透(b753014)。

### 验证(实跑)

- `python -m pytest` **267 passed**;`python -m pyflakes src/ scripts/ tests/`
  0 告警;serve 重启后首页引用 `style.css?v=6.15`,浏览器实测(IAB 1280×720)
  连接线走列间、标题无穿字。
- 版本号与 pyproject 不动(修复随 2.12.0 未推送批次);绝不 push,推送等人确认。

## 2026-12-17 · v3.0.0 「枢纽指挥台」：双端设计系统重构 + 后端运行层加固 + 接口契约统一与多枢纽接入

### 版本判定（为何是 3.0.0）

- **主题**：从通用 AI 仪表盘到枢纽指挥台——以枢纽导向标识为母语的统一双端设计系统（站厅白昼 /
  夜间调度、主舞台与站牌行程票、可解释动效与无障碍基线），配套生产化后端运行层、接口契约统一
  与多枢纽导入能力。
- **破坏契约检查**：主版本号来自设计系统与前端交互的整体升级（`--primary` 退役并拆为角色令牌、
  双端结构与布局原语重排、弹层/导航/键盘语义变更），后端 API 既有路由、字段名、`{ok:false,error}`
  错误信封与 `error` 兼容键保持不变；新增 `GET /api/hubs`、可选 `hub` 参数、`/api/settings` 的
  `restart_required: []` 均为向后兼容增量，不传 `hub` 行为与改前一致。`configs/hub_default.json`
  未被改动。
- **版本联动**：`pyproject.toml` 与 `src/zhishuxing/__init__.py` 由 2.12.0 统一升为 **3.0.0**；
  控制台侧栏 `side-ver` 同步 `v3.0.0`。测试计数 267 → 442（+175），CLI 子命令 11 → 12
  （新增 `hub-import`），HTTP 路由 27 → 28 注册（新增 `GET /api/hubs`）。
- 本版按六个批次完成，每批附批次记录与评审；发布整理阶段仅做版本号、HISTORY/TODO/AGENTS 与
  受影响文档同步，不改功能实现、不做 git commit/push。

### Added(新增)

- **后端运行层加固（批次 1）**：
  - 高德异常脱敏：`planning/amap.py` 的 `geocode` / `transit_route` 将 `requests.RequestException`
    与响应解析错误转为 `AmapRequestError`（固定文案，继承 `ValueError`，不携带 URL/query/params）；
    新增 `sanitize_error_text` 去除 query 串与 key/token/`sk-` 值；`assistant` 的 `_plan_amap`、
    `_template_reply`、`_format_route_for_prompt` 与 `payload.route_error` 统一使用固定降级文案
    `AMAP_FALLBACK_ERROR`，真实适配器失败日志同样脱敏。
  - 档案持久化：`PassengerProfile` 新增显式 `to_dict()` / `from_dict()`（含 `has_priority_hint` /
    `source` / `persona` / `hard` / `soft`，`priorities` 类型与 0..1 校验并归一到和为 1）；
    `SessionStore.save` 在锁内快照并通过 `profile.to_dict()` 显式序列化，移除
    `json.dumps(default=str)` 兜底；`assistant` 恢复统一走 `from_dict`，历史损坏/字符串档案捕获
    降级并记录后自愈写回 dict。
  - 设置热同步：`settings.save_settings` 增加 `on_saved` / `decorate_state` 可选回调（保留原有
    位置签名与五道闸）；`webapp.service.sync_llm_from_settings` 在 `SILICONFLOW_*` 变化时重建真实
    适配器、构造失败回退 Mock 并记录原因、清空密钥切回 Mock 并 `close()` 旧适配器；`GET/POST
    /api/settings` 的 `capabilities.llm_real` 反映实际挂载适配器状态；`read_state` 新增
    `restart_required: []`（加在 state 内以保持既有 POST 顶层键集合断言不变）。
  - 并发与生命周期：`settings.write_settings` 加模块级 `threading.Lock`，临时文件改用
    `tempfile.mkstemp(dir=env.parent)` 唯一路径并在替换失败时清理；`SessionStore.save` 锁内快照；
    `TransferAssistant` 会话表 `RLock` + 单会话锁分段加锁；`SessionStore.close()` 幂等并接入
    service/app 关闭钩子（`create_app` 经 `atexit` 注册 `service.close`）。
  - RL 策略加载：`service.rl_load_policy` 与 `rl.runtime.load_policy` 校验 `checkpoint_dir` 解析后
    必须位于 `cfg.paths.model_dir` 之内（拒绝绝对越界与 `..`，非法抛 `ValueError` → 路由 400），
    缺省仍用既有默认目录且不再永久改写 `model_dir`；`torch.load` 显式传 `map_location="cpu",
    weights_only=True`；加载异常只返回固定摘要，不回显异常原文。
- **接口契约统一与多枢纽接入（批次 2）**：
  - 路由层统一 400 校验：`webapp/app.py` 新增 `json_object_body()` 与字段校验助手，对非对象 JSON 体、
    非字符串 `message`/`question`、坐标缺失/非 2 元数值、`via` 非字符串、`config` 非对象或字段为
    null、`groups` 非数组、`epochs` 非数字或超出 1..500、非对象 `/api/navigation/load` 与
    `/api/llm/load` 请求体统一返回 `{ok:false,error:...}` 400；`service.simulate_finetune_metrics`
    直调同样校验 `epochs` 上界；`parse_groups` 校验 `via_landmarks` 每个元素为非空字符串。
  - 枢纽注册表与导入器：新增 `core/hubs.py`（读取 `configs/hubs.json`，校验 id/导航图相对路径
    拒绝穿越/kb_hub；默认内置 `shenzhen_north -> configs/hub_default.json`，注册表缺失时向后兼容
    回退）与 `core/hub_import.py`（纯标准库平面图/CAD 交换 JSON 校验与转换，输出与
    `hub_default.json` 同构的导航图，校验越界坐标、非法标签、重复地标、别名冲突、默认起终点
    不可达）；`navigation.py` 的标签/别名表按枢纽数据加载（`hub_default.json` 走既有默认值）；
    `config.kb_sources_dir` 按 hub 解析；`assistant` 的 KB 检索与会话记忆使用当前枢纽。
  - 接口增量：新增 `GET /api/hubs`；`POST /api/chat`、`/api/plan`、`/api/navigation/load`、
    `/api/navigation/plan` 接受可选 `hub` 字符串（未知/非字符串 400）；service 按 hub 管理导航图
    与独立 KB 缓存（切换不串图不串库）。
  - CLI：`zhishuxing hub-import --source <file> --hub <id> --name <name> --out configs/... --register
    [--preview]` 写入注册表并输出 ASCII/摘要预览；`kb-ingest --hub <id>` 与注册表 `kb_hub` 联动。
  - 夹具与测试：新增 `tests/fixtures/hubs/`（第二枢纽交换 JSON 与损坏样例）、
    `tests/test_hub_import.py` 双枢纽端到端（导入→注册→`kb-ingest`→`GET /api/hubs` 含 2 项→按
    hub 检索/规划/导航加载→不传 hub 默认仍走 `shenzhen_north`）。
- **设计系统基座（批次 3）**：新增 `docs/DESIGN.md` 作为令牌与语义色单一事实源；品牌主色按角色
  拆为 `--brand-fill` / `--brand-fill-hover` / `--brand-on` / `--brand-text` / `--brand-soft` 并
  退役 `--primary`（桌面、移动端、`admin_login` 三端同值）；状态色与灰阶统一、亮色 `--t3` 提至
  `#5b6780`、`--t4` 只留装饰描边；实色焦点环 `--focus-ring`（固定夜间场景侧栏/欢迎页局部覆盖
  `#a5b4fc`）；定义信号色语义与设施「色+纹样+字」三元编码（`FACILITY_STYLE` + `CanvasPattern`
  双端同表、图例去内联 hex）；移除数据文字渐变（仅保留 hero h1 em 品牌渐变）；`icons.svg`
  升 `v6.1` 并新增 24 网格描边 symbol，清理 emoji / `⟳` / `✓` / `✕`；两端统一字体栈、中文展示
  字重封顶 700、ID/坐标等宽、移动端英文眉题改中文微标签；定义圆角三档与 4px 间距刻度；
  `style.css` 按 tokens → base → shell/layout → components → states → motion → responsive →
  reduced 分层重排并合并重复覆盖、删除死 keyframes；`admin_login.html` 同源令牌。
- **桌面控制台主舞台（批次 4）**：新增 `.stage-grid` / `.band` 布局原语（右轨 320px、≤1180px
  下移、`.grid-4` 960–1100 2×2、≥1440 main 上限 1320px）；枢纽导航画布通栏 + 内联 OD 条；RL
  奖励曲线通栏 band；路线规划 4 KPI 置顶 + 站序时间线；概览四步上手改 localStorage 打勾清单
  （`zsx_onboarding_v1`）并新增仅组合既有接口的运行态势带；分析报告 5/7 分栏 + 原生 `<dialog>`
  灯箱替代 `window.open`（←/→/Escape、焦点归还、既有前后对比报告可拖拽分屏，按子图网格元数据
  计算裁剪比例）；`fitCanvas` DPR-aware（≤2×）覆盖 6 张画布、`drawLineChart` 补 x 轴刻度/单位、
  十字线与键盘读数、空态提示；报告图暗色下置浅色纸面卡片；折叠态 Dock 命令条、cmdk 与
  `llm-panel` dialog 语义（焦点陷阱/Escape/归还/分组/高亮）、对话路线结果改行程票摘要卡并
  跳转路线规划展开；`switchTab` 聚焦 `#page-title`、`aria-current="page"`、Alt+1..7 切换视图、
  IME Enter 守卫；工作台常驻无限动画清零、桌面 `backdrop-filter` ≤2 且全部有
  `reduced-transparency` 实色回退；路线描线与图表统一 560ms + reduced-motion 直出终态。
- **移动端站牌与行程票（批次 5）**：令牌/刻度/字重全量应用，设施三元表与图例同桌面；路线页保留
  OD 打孔票卡并新增 4/5/6 号线+高铁线路徽章、站序条（起点→安检→闸机→站台）、3 主 + 1 次 KPI、
  `bottom-nav` 上方粘性主按钮（`btnStartNav` / `btnShare`）与 safe-area 四边；导航页新增
  「下一步」大字号指令；`navCanvas` 补 `role="img"` + 中文 `aria-label` + 文本替代表与
  `aria-live`；启动屏专属光球/颗粒，`glowBreath`/`icoBreath` 删除，`.topbar`/`.composer-wrap`/
  `.toast` 去 blur、仅 `.bottom-nav` 一层 `backdrop-filter`，常驻无限动画 ≤2 且仅
  transform/opacity；底栏 4 项与设置 3 行改原生 `<button>`、`#crowdHead` 键盘可达、触控目标
  ≥44×44、`#historySheet` 补 modal 语义/焦点陷阱/Escape/归还、`switchPage` 聚焦页面标题；新增
  `--dur-theme`，散落时长归 `--dur-3`/`--dur-4`，sheet 退场比进场快约 20%，`animateNavRoute`
  reduced-motion 直出终态；`requestChat` 发送 `strategy/walk/crowd/note`（移除不生效的
  `transit`/`pace`），新增离线常驻「离线演示」徽章；`manifest.webmanifest` 主题色同步
  （`#4f46e5` / `#f5f6fa`）；`sw.js` 预缓存未增删，`CACHE_NAME` 保持 `zhishuxing-mobile-v15`。
- **文档与测试新增（批次 6）**：`docs/DESIGN.md` 建立并链接自 `docs/CODE-STYLE.md`、`README.md`、
  `docs/ARCHITECTURE.md` 与 `web/README.md`；新增 `tests/test_design_tokens.py`、
  `tests/test_hub_import.py`、`tests/test_frontend_regression.py` 双端契约/预算/无障碍断言；
  `docs/TESTING.md` 增补 `zhishuxing verify` 门禁、v3.0.0 新增测试文件与触发项；`configs/README.md`
  补注册表与导入说明；`docs/GET-START.md` 补 12 子命令、`GET /api/hubs`、`hub` 参数与设置热同步；
  `tests/README.md`、`src/README.md`、`目录说明.md` 按新文件/夹具/计数同步。

### Changed(变更)

- **`/api/plan` hub 引擎偏好对齐（批次 2）**：`service.plan_route` 的 via 分支复用/整合
  `plan_with_preferences`（软必经、硬约束不可达放宽、notes/soft_via/degraded/tags_on_path 回填），
  `「从A口经安检到地铁闸机」+ 卫生间/轮椅 prefs` 与 `/api/chat` 表现一致；无解返回 400 错误信封；
  `_via_landmarks_for()` 不再盲目回退内部 id `security`，缺失时返回明确中文 `ValueError`。
- **高德 OD 提取（批次 2）**：`call_llm_extract_od` 改走共享 LLM 客户端配置（读取
  `SILICONFLOW_TIMEOUT`、`trust_env=False`、有界重试）并显式 `close()`；LLM 返回起终点为空或非
  字符串时回退 `extract_od_locally` 并标 `_source="regex"`。
- **多枢纽不串图约定（批次 2 评审批）**：`assistant` 仅在未指定 hub 时读取激活枢纽导航图；显式/
  会话记忆 hub 直接取该 hub 导航图且不回退；指定/记忆的 hub 导航图缺失、损坏或已从注册表移除时，
  `/api/chat` 按固定 `HUB_FALLBACK_ERROR` 降级（`engine=hub`、带 `route_error`、不返回 `route`），
  `route_error` 只允许 `AMAP_FALLBACK_ERROR` / `HUB_FALLBACK_ERROR` 两个固定文案进入响应；已移除
  的记忆 hub 清除会话记忆并回退默认枢纽；`/api/plan` 与 `/api/navigation/load` 返回 400；
  `_search_kb()` 语料加载失败返回空引用而不回退其他枢纽。
- **设计系统重排与清理（批次 3）**：`style.css` 分层与最终生效声明保持等价；删除无引用
  `@keyframes` 与死动画；保留 `app.js` 依赖的全部类名/ID 与「必须显式落到终态」哨兵注释；
  缓存版本 `style.css?v=` / `app.js?v=` 已随改动递进，图标 sprite 全部引用 `?v=6.1`。
- **桌面与移动动效口径（批次 4/5）**：`docs/CODE-STYLE.md` 更新频次门、`--dur-theme`、
  `--ease-spring` 仅 sheet/气泡落定具名豁免、数据解释动效、氛围预算、手势动效与降级要求；
  离场约快进场 20%，不新增第 4 缓动或第 5 时长档；不恢复滚动耦合 reveal、主按钮保持
  纯色、hover 明度不引入 `brightness()`。
- **概览/报告/导航布局（批次 4）**：`planDetails` / `planTips` 插值统一 `esc()`（修复 DOM 注入）；
  `.chat-analysis` 不再承载整张路线卡与 620×290 画布；`window.open` 不再用于画廊；`app.js`
  不再硬编码 `"Microsoft YaHei"`，画布字体读 computed 字体栈；桌面 `.icon-btn` 28→32、
  `.theme-btn`/`.side-toggle` 26→32。
- **移动端无障碍与氛围（批次 5）**：常驻无限循环收至 ≤2 类（`pulseBar`/`tierPulse`，仅
  transform/opacity），`tierPulse` 仅 `tier-bad`、`dashFlow` 仅空态一次性；`reduced-transparency`
  覆盖 `.topbar` / `.bottom-nav` / `.composer-wrap` / `.toast` / `.splash-mark` / `.sheet-mask`
  并保留哨兵注释；`reduced-motion` 增加终态哨兵与 `transition-delay:0`。

### Fixed(修复)

- **高德上游异常经 `/api/chat` 回显密钥**：伪造含 `key=sk-SECRET123` 的上游异常时，响应 JSON、
  `route_error`、`reply` 均不含 `sk-SECRET123` 与 `key=`（`tests/test_api.py`、`tests/test_amap.py`）。
- **乘客档案重启丢失**：首轮含轮椅/老人/优先级约束的对话写入后，新建 store/assistant 恢复第二轮，
  `hard`/`soft`/`persona`/`priorities`/`has_priority_hint` 完整保留；损坏旧字符串档案降级不 500。
- **`verify` 在 `ADMIN_PASSWORD` 下管理端点 FAIL 与远程不可达抛 traceback**：本地模式先用未认证
  客户端确认管理端点 401（保留自检），再用该口令登录 `/api/admin/login` 换取 Cookie 后探测受保护
  管理 POST；远程 fetch 捕获非法 URL `ValueError` 与 `requests.RequestException`（含 Timeout），
  记录 FAIL 行并继续产出报告、返回码 1。
- **设置保存后 LLM 适配器不同步**：`POST /api/settings` 写入伪造 `SILICONFLOW_API_KEY` 后
  `service.system.llm` 切换为真实适配器且 `GET` 显示 `llm_real=true`；清空后回 Mock 且旧适配器
  `close()` 被调用；并发保存两个键后 `.env` 两个更新均存在不丢失。
- **客户端可修正非法输入返回 500**：参数化 400 用例覆盖非对象请求体、非字符串 `message`/
  `question`、坐标缺失/非 2 元数值、`via` 元素非字符串/对象、`config` 非对象或字段 null、
  `groups` 非数组、`via_landmarks` 元素非字符串、`epochs='abc'`/`1e8` 等，错误信封不含异常原文。
- **`/api/plan` hub 引擎偏好旁路**：`via` 分支与 `/api/chat` 的软必经、设施统计与
  `soft_via`/`degraded` 语义一致；无解 400 而非 500。
- **RL 任意目录加载与 `weights_only`**：越界 `checkpoint_dir` 返回 400 且 `model_dir` 不变；
  `torch.load` 调用参数含 `weights_only=True`；加载错误响应不含原始异常文本。
- **移动端偏好 `note` 丢失**：移动端同形 prefs（含「优先直梯、少走楼梯」）POST `/api/chat` 后档案
  `hard=avoid_stairs`、`soft=prefer_elevator/least_walk/avoid_crowd` 且回复体现约束。
- **前端审查低对比对归零**：暗色白字 on `#818cf8` 2.98、白 on `#6366f1` 4.47、移动暗色 primary
  文本 3.82、`--t4` on 白 2.56、侧栏标签 2.99–3.32、`badge.ok` 3.50/3.37、`admin .back`
  2.71–3.01 等由 `tests/test_design_tokens.py` 按 WCAG 相对亮度公式断言归零；焦点环 ≥3:1
  （固定夜间场景局部覆盖）；有意义 UI 图标不再使用 `--t4`。
- **灯箱分屏对比几何**：`REPORT_COMPARE` 显式记录子图网格 `grid.cols × grid.rows` 与每块 pane
  的 `col/row`，`compareAspectRatio()` 以单格裁剪比例设置舞台宽高，修复整图比例导致的拉伸。

### 测试

- 用例 267 → **442**（+175）：批次 1–2 为后端负向回归（脱敏、档案往返与损坏降级、适配器热切换/
  清空/失败回退、并发 `.env` 写与临时文件清理、会话并发与关闭、RL 白名单/`weights_only`/错误
  摘要、verify 鉴权与远程异常、400 参数化、plan 偏好对齐、amap OD 回退、双枢纽 E2E）；批次 3–6
  为设计令牌对比度、双端口径/预算/无障碍结构回归、跨端 prefs 契约与 finding 12 测试空白补齐
  （16 组临时回退实现负向验证：回退变红、恢复变绿并字节原样恢复）。
- 全部新测试离线确定性：使用临时 workspace / 临时 SQLite / monkeypatch 桩，不发起真实网络、
  不依赖真实 `.env` 密钥/Unity/torch 训练依赖；既有 `mask_value` 与五道闸测试断言未改动。

### 验证(发布时实跑)

- `python -m pip install -e . --no-deps --no-build-isolation` → `Successfully installed
  zhishuxing-3.0.0`（卸载旧 2.12.0）；`python -c "import zhishuxing, importlib.metadata as
  m;print(zhishuxing.__version__, m.version('zhishuxing'))"` → `3.0.0 3.0.0`；
- `python -m pytest` → **442 passed**, 1 warning（`tests/test_real_data.py` 的 matplotlib
  tight_layout 告警），40.44s，退出码 0；
- `python -m pytest -o addopts="" --collect-only -q` → `442 tests collected in 2.04s`；
- `python -m pyflakes src/ scripts/ tests/` → 0 告警，退出码 0；
- `zhishuxing smoke` → `Web smoke test passed.`，退出码 0；
- `zhishuxing verify` → `VERIFY PASS:部署验收全部通过。(警告 2 条:['授权状态', '管理端鉴权'])`，
  退出码 0（本机 `.env` 已配密钥、未设 `ADMIN_PASSWORD`、无 `license.lic`）；
- `zhishuxing analyze --report all` → 7 行 `OK`，退出码 0；
- `zhishuxing hub-import --help` → 退出码 0，列出 `--source/--hub/--name/--out/--register/
  --preview/--description`；
- 文档门禁（批次 6 实跑）：`Project/文档标准/` 下 `python check_docs.py zhishuxing` →
  `[OK] zhishuxing`、`阻断 无，提醒 无`、exit=0。

### 未完成与遗留(如实)

- **待人工复核（本环境未自动验证，不宣称通过）**：真实浏览器渲染走查与对比截图（1024×768 /
  1280×720 首屏可见主对象、暗色主题、报告纸面与灯箱分屏、圆角/围栏观感）；真机 PWA 走查
  （iOS/Android 添加主屏、360×780 与 390×844、safe-area 四边、软键盘弹起）；帧率/GPU 负载与
  中低端安卓 blur/颗粒/合成层开销；Windows 字体回退（Microsoft YaHei、等宽字体、
  `font-synthesis-weight`）与纹样/色弱目视辨识度；中文输入法真机组合态；真实外网/高德/硅基流动/
  Unity `train` 路径。
- Ed25519 授权升级（TODO #5）、Unity 录屏判据（TODO #3）、C 端小程序（TODO #7）不在本版范围。
- 后端 matplotlib 报告配色对齐 `--chart-*` 未纳入本版（前端已改纸面承载与灯箱）。
- `sw.js` 未增删预缓存资源，`CACHE_NAME` 维持 `zhishuxing-mobile-v15`；发布若调整预缓存清单需
  同步升版本。
- 按任务边界未修改 `.env`/密钥、未执行 git commit/push；本地 tag 与推送由发布流程人工确认。

## 2026-12-17 · v3.0.0 界面体验修复（追加）

### Fixed(修复 · 截图走查五类前端问题)

- **侧栏收起/展开后活动药丸错位与双活动指示冲突**：`setSideCollapsed()` 立即与下一帧重算
  `moveNavPill(true)`，`initNavPill()` 用 `ResizeObserver` 监听 `.nav-scroll`/`.sidebar` 跟随
  宽度过渡；移除 `.nav-item.active::before` 左侧竖条，只保留 `.nav-pill` 滑动背景作为唯一
  活动指示；收起态隐藏 `.nav-label` 分组文字并以组间 12px 间距分组，移除 9px 小字。
- **助手 Dock 头部窄宽折行与浮窗底栏拥挤**：标题/徽章/“新会话”按钮改为防折行（标题超宽
  省略号），`.dock-head-actions` 不收缩；浮窗头部收紧内边距与按钮间距，浮窗底栏隐藏重复的
  模式徽章与 `⌘K` 快捷键提示，400px 输入框保持 209px 可用宽度；≤520px 视口隐藏头部重复徽章；
  空会话消息区与示例 chips 贴底对齐，消除中间大段空白。
- **命令面板搜索框焦点环生硬矩形**：`.cmdk-head` 增 8px/12px 内边距，焦点指示改为
  `.cmdk-head:focus-within::after` 的 10px 圆角 2px 实色焦点环；输入框自身 outline 透明，
  不再出现贴边直角双线。
- **设置页密度失衡、顶栏透底与排版细节**：设置页使用 `.settings-grid` 非对称双栏
  （`minmax(0,1.55fr) minmax(320px,1fr)`、`align-items:start`），右卡粘性定位并在 1100px 以下
  恢复直排；1101–1380px 右卡降级表转纵向行避免窄列单字折行；`--topbar-bg` 不透明度提至 .94
  并加强滚动阴影；统一顶栏 chip 中文冒号、掩码全角括号与「清除」不拆词（`.nowrap`）。
- 静态资源查询版本升为 `style.css?v=6.18`、`app.js?v=6.13`。

### 测试与验证

- `tests/test_frontend_regression.py` 新增 4 条结构回归（侧栏药丸同步与单活动指示、Dock 头部
  防折行/紧凑浮窗栏、cmdk 容器焦点环、设置页布局与排版），用例 442 → **446**。
- Chrome headless 实测（1440×900 / 1280×720 / 1024×768 / 390×780）：侧栏收起与展开态
  `.nav-pill` 与当前项 dx/dy/dw/dh 均为 0；400px 浮窗头部标题/按钮单行、输入框宽 209px；
  390px 浮窗无横向溢出；设置页 1440/1280 双栏、1024 单栏且无横向溢出；页面/console 错误 0。

## 2026-12-17 · v3.0.0 侧栏图标动效（追加）

### Added(新增)

- 侧栏导航图标引入类 Muse.ai 的“到站”微交互：`.nv-ico::before` 渐变光晕在精确指针悬停与
  激活态旋入展开；悬停时图标微抬/缩放/倾转（`translateY(-2px) scale(1.14) rotate(-6deg)`），
  按压短促压缩；切换活动项时由 `switchTab()` 给新活动 `.nv-ico` 加一次性 `.nav-pop` 播放
  `navIconPop` 弹起落定（`--dur-3`/`--ease-out`，`animationend` + 300ms 兜底摘除，
  `prefers-reduced-motion` 下不触发）。
- 复用既有缓动/时长档与精确指针对焦门控，无新增无限动画；静态资源版本升为
  `style.css?v=6.19`、`app.js?v=6.14`。Chrome headless 实测：激活光晕 opacity 0.9、悬停
  0.78 且图标 transform 生效、切换时 `.nav-pop`/`navIconPop` 触发并自动摘除、收起态悬停
  同样生效、页面与 console 错误 0。
