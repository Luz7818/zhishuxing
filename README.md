# 智枢星 · 动态客流下的综合交通枢纽智慧换乘引导

> 用途：第一次打开这个仓库的人。看完知道它是什么、能不能解决你的问题、怎么立刻跑起来。
> 要真的用起来或改它，看 [上手手册](docs/GET-START.md)；被本文引用的事实以 [AGENTS.md](AGENTS.md) 为准。

<p align="center"><img src="src/zhishuxing/webapp/static/assets/logo-full.svg" alt="智枢星" width="360" /></p>

面向大型综合交通枢纽（演示场景为深圳北站）的换乘引导系统：**高峰动态客流下，乘客带着各自的
个性化需求怎么快速、舒适地完成站内换乘**。乘客用口语说需求（赶时间、优先直梯、途经卫生间、
带老人行李、轮椅无障碍），系统解析成结构化需求档案 → 偏好感知规划 → 引用站内换乘经验 →
解释「为什么这样走符合你的需求」。引导策略由 MADDPG 多智能体强化学习训练，
没有训练权重时自动回退启发式并如实标注。

**446 个测试通过 · 12 个 CLI 子命令 · 28 个路由注册（27 条不同路径）· 7 类分析报告（复核：`AGENTS.md` 的「当前状态」）**

## 30 秒跑通

不需要密钥、不需要网络、不需要 Unity。在仓库根目录：

```bash
pip install -e .
zhishuxing doctor
zhishuxing smoke
```

`doctor` 逐条报告哪些在线能力已配、当前降级成什么（密钥只回掩码）。全新 clone 的末五行：

```
  在线能力 : 真实路线规划 降级为内置枢纽引擎 / 高德底图 未配置 JS Key，回退 Canvas 折线 / 真实 LLM 降级为 Mock 确定性模板
  离线演示 : 始终可用（Mock 对话 + Canvas 折线 + 内置枢纽引擎），与是否填写密钥无关
  授权     : 试用模式(未放置授权文件,全功能可用;生产部署请向厂商索取授权文件)
             授权文件位置: <工作区>\license.lic（向厂商索取后放至此处,或 zhishuxing license --file <文件> 激活）
  结论     : 必需项缺失 3 项 → AMAP_REST_KEY, AMAP_JS_KEY, AMAP_SECURITY_CODE（离线演示不受影响，仅对应在线能力受限）
```

这一条退出码是 1，含义是"在线能力没配齐"，不是装坏了。`smoke` 在当前进程内打一遍全部核心端点：

```
Web smoke test passed.
```

再往下任选：

```bash
zhishuxing demo                   # 导航 → 客流面板 → 模拟微调 → 汇总 JSON
zhishuxing analyze --report all   # 7 类报告，全 OK 时退出码 0
zhishuxing serve --host 127.0.0.1 --port 7860   # 控制台 http://127.0.0.1:7860，PWA /mobile
```

Windows 下也可直接双击根目录 [launcher.bat](launcher.bat)：未运行则拉起 serve，就绪后自动打开浏览器。

**桌面版（不走浏览器）**：`python packaging/build_exe.py` 构建 onedir 产物 `dist/zhishuxing/`，
双击其中的 `zhishuxing.exe` 直接弹出原生应用窗口（pywebview + Edge WebView2，本地服务随
窗口启停）；`python packaging/package_zip.py` 进一步组装便携分发包
`dist/zhishuxing-<版本>-win64-portable.zip`，解压即用、删除即卸载。构建细节见
[packaging/README.md](packaging/README.md)。

缺依赖时的降级是设计好的：没装 `torch` 时 RL 运行时 10 个用例（`tests/test_rl_runtime.py` 9 个 + `tests/test_api.py` 1 个）跳过而非失败、策略回退启发式；没装
`mlagents_envs` 只有 `train` 用不了；没装 `openai` 或没配 LLM 密钥时对话走 Mock 模板并如实标注。

## 12 个子命令

| 命令 | 一句职责 |
|---|---|
| `demo` | 一键演示：加载导航图 → 渲染客流引导面板 → 跑一遍微调接口 → 写汇总 JSON（`--reports` 顺带出 7 类报告） |
| `train` | 连 Unity（`.exe` 或 Editor）跑 MADDPG / MATD3 训练，产出 npy 奖励、pth 权重、TensorBoard 日志 |
| `analyze` | 出分析报告，`--report` 取 `reward` `heatmap` `transfer` `queue` `efficiency` `finetune` `animation` 或 `all` |
| `simulate` | 在内置网格枢纽上跑多智能体引导仿真，输出到达统计与轨迹图 |
| `animate` | 生成枢纽换乘环境的行人动图（GIF） |
| `serve` | 起 Web 控制台与 PWA（`--production` 用 waitress 托管；监听非本机时默认关闭密钥写入） |
| `smoke` | 不占端口的 API 冒烟检查，改完后端最先跑它 |
| `doctor` | 配置体检：8 项托管配置的状态、当前降级行为；退出码 0 就绪 / 1 有缺失 |
| `kb-ingest` | 把 txt/md/html 换乘经验清洗入库为 JSONL 语料（`--hub` 按枢纽解析源目录，`--query` 可当场自检检索） |
| `hub-import` | 从平面图/CAD 交换 JSON 导入枢纽导航图并可选注册到 `configs/hubs.json`，`--preview` 输出 ASCII 预览 |
| `license` | 查看授权状态；`--file` 激活授权文件到 workspace（无授权 = 试用模式，全功能可用） |
| `verify` | 部署验收：本地体检（默认）或 `--url` 探测运行实例；出验收报告，退出码 0 通过 / 1 未通过 |

## 双端形态

同一套 Flask 后端（`src/zhishuxing/webapp/`），两端都是请求/响应，**没有流式推送**（无 SSE、无 WebSocket）。

- **Web 控制台** `http://127.0.0.1:7860/`：概览、路线规划、枢纽导航、客流面板、RL 智能体、
  分析报告、设置 7 个视图;智能换乘助手为页面底部对话 Dock(输入条常驻,面板可展开收起),
  侧栏可收起为图标栏。地图优先走高德 JS API 真实底图,未配 Key 或加载失败自动回退 Canvas 折线并注明原因。
- **移动端 PWA** `http://127.0.0.1:7860/mobile`：同源托管，可安装、ServiceWorker 离线缓存；对话流、
  结构化路线、站内导航 Canvas、客流提示与控制台同源设计；支持语音输入（Web Speech）、
  系统分享、触感反馈与应用内「安装到主屏」引导（个人中心）；调 `/api/chat(+reset)`、`/api/settings`、
  `/api/navigation/*`、`/api/scenarios`、`/api/dashboard/run`，后端不可用时回退演示数据。

两端的令牌、信号色语义、设施「色+纹样+字」三元编码与刻度以 [docs/DESIGN.md](docs/DESIGN.md) 为
单一事实源（「站厅白昼 / 夜间调度」双主题、WCAG AA 对比度基线）；多枢纽由 `configs/hubs.json` 注册表
驱动：`GET /api/hubs` 与 `/api/chat`、`/api/plan`、`/api/navigation/load`、`/api/navigation/plan` 接受
可选 `hub` 参数（未知 400，不传走当前激活/默认枢纽），`zhishuxing hub-import` 导入交换 JSON 并注册；
`POST /api/settings` 保存后热同步 LLM 适配器（清空切回 Mock，响应带 `restart_required: []`）。

全部 HTTP 路由（28 个注册 / 27 条不同路径）的逐条清单见[上手手册](docs/GET-START.md)第 3.3 节，
以 `src/zhishuxing/webapp/app.py` 为准。

## 商用交付

- **离线授权**：无授权文件 = 试用模式（全功能可用，界面/doctor 如实标注）；`license.lic` 载明
  客户与到期日，到期前 30 天提醒、过期后有 14 天宽限。厂商侧用 `scripts/make_license.py` 签发，
  客户侧 `zhishuxing license` 激活与查看。
- **管理端鉴权**：`.env` 设置 `ADMIN_PASSWORD` 后，管理动作端点（换导航图/微调/RL 权重/跑报告/
  改配置）需要登录（入口 `/admin/login`）；乘客对话/规划与 `/mobile` 始终公开。
- **私有化交付**：`python packaging/build_deploy.py` 出离线 Docker 交付包（目标机只需 Docker、
  免外网部署），容器内 `zhishuxing verify --url` 做部署验收。全流程见
  [docs/DEPLOY-PRIVATE.md](docs/DEPLOY-PRIVATE.md)，许可条款模板见 [docs/eula-template.md](docs/eula-template.md)。

## 目录怎么分

不知道东西在哪个路径，先看 [目录说明.md](目录说明.md)：整棵目录树、每个目录的入口都在里面，它只做导航。谁负责什么见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与各目录 README。

| 目录 | 负责 |
|---|---|
| `src/` | Python 包本体：`core` `rl` `llm` `planning` `analysis` `webapp` 六个子包 |
| `configs/` | 导航网格、演示场景、训练超参、微调样例指令 |
| `data/` | 知识库语料与入库参考产物；`outputs` `model` `runs` 是运行时目录 |
| `web/` | 移动端 PWA 静态文件 |
| `unity/` | Unity 侧智能体脚本与接入说明（不是可构建工程） |
| `tests/` | pytest 套件，按链路分 21 个测试文件（另有 conftest.py 与 `tests/fixtures/` 夹具） |
| `scripts/` | 品牌图标渲染与厂商侧授权签发（PWA 图标 / favicon / license 签发工具） |
| `packaging/` | 交付物打包一条链：Windows exe（桌面版 onedir / 兼容 onefile）+ 便携 zip + 私有化 Docker 交付包 + 构建入口与生成资产 |
| `legacy/` | 历史归档：迁移前的 Streamlit 原型（`ui/`）与行人仿真向量化基准（`code_optimization/`） |

逐目录说明见各目录的 `README.md`；产物目录见 `.docsignore`。

## 定位与边界

**这是一个演示/教学工程,正向「可部署的单用户服务」演进**:对话会话已持久化到 SQLite
(重启恢复、30 天自动清理),部署走 Docker 单容器(见 [DEPLOY.md](docs/DEPLOY.md))。仍无账号
体系、单实例设计(勿扩副本)、RL 默认启发式回退、分析图默认合成数据(`data/real/` 可接真实
CSV)。适合课程/竞赛演示、毕业设计与算法迭代实验;面向真实乘客的运营还需账号体系与多实例改造。

## 已知做不到什么

1. **RL 训练需要你自己提供 Unity 场景**：仓库里的 `unity/` 只有智能体脚本、没有工程文件也没构建过；
   `mlagents_envs` 无 PyPI 1.x 版本须从源码装，否则 `train` 报 `ModuleNotFoundError`；不训练时仿真启发式回退。
2. **分析图默认是固定种子的合成数据**,但 2.2.0 起支持真实数据:把客流 CSV 按
   [data/real/README.md](data/real/README.md) 的约定放入 `data/real/`,heatmap/transfer/efficiency
   自动改用真实数据并在输出与图题标注来源;缺文件时回退合成。换乘米数按 `cell_size_m = 30` 换算,是示意值。
3. **不配高德密钥就没有真实路线与真实底图**：`engine=amap` 返回 400 说明原因，
   规划自动改用内置枢纽引擎，地图回退 Canvas 折线。
4. **知识库的 22 篇经验是按公开攻略手工整理的演示语料**，不是站内实测数据，站内布局以现场为准。
5. 对话会话已持久化到 SQLite(重启可恢复,30 天不活跃清理),但没有账号体系 —— 换设备不带会话。
6. 移动端「AR 实景导航」素材（约 10 MB）不随仓库分发，缺失时显示占位说明。

## 环境要求

Python ≥ 3.10（CI 跑 3.11 与 3.12）。必需依赖 5 个：`numpy`、`matplotlib`、`flask`、`waitress`、
`requests`。可选：`.[train]` → torch + tensorboard，`.[llm]` → openai，`.[desktop]` → pywebview，
`.[dev]` → pytest + Pillow。密钥走环境变量或根目录 `.env`（零第三方 dotenv 依赖），配置项见 [.env.example](.env.example)。

## 许可

本软件为专有软件（Proprietary），许可证全文见根目录 [LICENSE](LICENSE)：作者本人及所在院校的
教学/科研内部使用无需另行许可，第三方引用、演示、集成需书面授权。历史遗留的密钥字面量已随 2.2.0 的 git 历史重写清除
（复核：全历史字节级检索无命中；`.git` 体积从 214 MB 降到约 18 MB）。

