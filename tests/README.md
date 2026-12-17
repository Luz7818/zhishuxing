# tests/ —— pytest 套件

> 用途：说明 446 个用例分别钉住哪条链路、哪些用例需要 torch、以及加用例时的隔离要求。
> 复核口径：`python -m pytest -o addopts="" --collect-only -q` 计数，`python -m pytest` 跑。

## 文件清单

`tests/` 下 22 个 `.py`：1 个 `conftest.py` + 21 个 `test_*.py`，合计 446 个用例（复核：
`python -m pytest -o addopts="" --collect-only -q` 末行 `446 tests collected`；
`python -m pytest` 末行 `446 passed`，耗时随负载浮动，见仓库根 `AGENTS.md`「当前状态」）。逐文件计数用
`python -m pytest -o addopts="" --collect-only -q`，把输出的 `文件::用例` 按文件归类即可。
`tests/fixtures/hubs/` 放第二枢纽交换 JSON 与损坏样例（由 `test_hub_import.py` 使用）。

| 文件 | 用例数 | 钉住什么 |
|---|---|---|
| `test_settings.py` | 105 | 配置注册表、掩码、写入校验、`.env` 合并与原子写、热重载、保存后回调热同步/清空 LLM 适配器、并发写不丢更新、临时文件失败清理、loopback 判定、`doctor` 退出码，以及“无密钥离线可演示”这条承诺 |
| `test_api.py` | 97 | 全部 HTTP 端点（含 `/api/hubs` 与 hub 参数）：导航、RL、LLM、面板、报告、`/api/plan` 两个引擎与 via 偏好对齐、`/api/chat` 偏好理解/移动端同形 prefs `note`/无 Key 降级、`/mobile` 页面、参数化 400 校验、上游异常脱敏、RL 路径白名单与错误摘要隐藏、请求预算 |
| `test_frontend_regression.py` | 44 | 前端结构回归（静态断言，不跑浏览器）：既有 7 条锚点（两端回读保护、aria-live、画廊键盘、canvas role/aria、reduced-motion 与终态哨兵）+ 令牌/无 `var(--primary)`/无 emoji/sprite 版本、设施三元表与图例、`dialog`/`aria-modal`/焦点陷阱/归还、`aria-current`/切视图聚焦标题、reduced-motion/reduced-transparency 覆盖、动画与毛玻璃预算、触控尺寸、跨端 prefs 字段集合、分层重排/无重复覆盖、侧栏药丸同步/单活动指示、Dock 头部防折行与浮窗紧凑栏、cmdk 容器焦点环、设置非对称粘性双栏与排版 |
| `test_profile.py` | 23 | 需求档案：规则解析、LLM JSON 解析、多轮合并、`to_cost_spec()` 翻译、`to_dict()`/`from_dict()` 往返与非法载荷拒绝 |
| `test_hub_import.py` | 22 | 交换 JSON 导入器 schema 与损坏样例、注册表回退/越界拒绝、`hub-import`/`kb-ingest` CLI 联动、双枢纽端到端（chat 检索·plan·navigation/load）与不串图固定文案降级 |
| `test_amap.py` | 22 | OD 正则与 LLM 提取回退、共享客户端配置/`trust_env=False`/`close()`、新旧两代高德响应结构的折线与详情解析、`resolve_strategy()`、异常脱敏、`.env` 解析器 |
| `test_session_store.py` | 20 | 会话持久化：SQLite 存取、重启恢复、过期清理、持久化失败不阻断对话、档案字典重启往返与损坏字符串降级、并发会话合并、WAL/busy_timeout/索引上线三件套与旧库原位升级、`close()` 释放 |
| `test_licensing.py` | 14 | 离线授权：HMAC 校验、状态机（missing/valid/expiring/grace/expired/invalid）、过期超宽限 `serve` 拒启（退出码 3）、CLI 激活 |
| `test_auth.py` | 13 | 管理端鉴权：`ADMIN_PASSWORD` 未设默认全开、登录签发令牌（Cookie 与 Bearer 同一枚）、5 次失败锁、乘客端点不拦 |
| `test_navigation_prefs.py` | 12 | 偏好加权 A*、设施硬约束与降级、软必经点取舍、`plan_with_preferences` via 偏好与禁用放宽、旧格式导航图兼容、按枢纽的标签别名 |
| `test_design_tokens.py` | 10 | 三端（`style.css`/`mobile_app.html`/`admin_login.html`）令牌同值与 WCAG 相对亮度公式对比度、审查点名低对比对归零、路径/设施令牌不撞色、设施 `FACILITY_STYLE` 双端一致 |
| `test_verify.py` | 9 | `zhishuxing verify` 部署验收：本地体检通过/授权过期即失败、`ADMIN_PASSWORD` 下先登录再探管理 POST 且保留未认证 401 自检、远程 `ConnectTimeout`/非法 URL 记 FAIL 不崩溃、密钥泄漏与鉴权门禁断言 |
| `test_rl_runtime.py` | 9 | 权重扫描与命名解析、加载后 `act()` 输出维度、无权重时的启发式回退、`torch.load(..., weights_only=True)`、`checkpoint_dir` 白名单拒绝、加载错误摘要不泄原文（**需要 torch**） |
| `test_navigation.py` | 8 | A* 基础正确性：可达、绕障、必经地标拼接、非法坐标报错 |
| `test_kb.py` | 8 | 入库幂等、BM25 相关性排序、`hub` 过滤、按枢纽隔离语料与源目录解析 |
| `test_synthetic.py` | 7 | 四类合成数据的形状、取值范围与同种子可复现 |
| `test_actions.py` | 7 | 动作协议：动作注册表白名单、"打开/切换板块"规则短路、LLM 动作信封解析 |
| `test_simulation.py` | 5 | 引导仿真：动作语义、到达统计、拥堵峰值、分组明细 |
| `test_cli.py` | 5 | `analyze`、`simulate`、`demo` 三个子命令的真实退出码与产物，`hub-import --help`，`kb-ingest` 非法 hub 拒绝 |
| `test_real_data.py` | 4 | `data/real/` 真实数据通路：约定目录发现、来源标注、缺失回退合成 |
| `test_packaging.py` | 2 | 打包资产：`packaging/build_exe.py` 存在且目录自包含（不真跑 PyInstaller） |
| `conftest.py` | 不产出用例 | 三个 fixture：`navigation`（session 级，读 `configs/hub_default.json`）、`service`（session 级）、`client`（每用例新建 app）。详见下面「依赖边界」 |

## 子目录

| 子目录 | 负责 |
|---|---|
| `fixtures/` | 测试夹具数据；其下 `fixtures/hubs/` 放第二枢纽交换 JSON（`second_hub_exchange.json`）与损坏样例（`broken_*.json`），由 `test_hub_import.py` 使用 |

## 依赖边界

- `test_rl_runtime.py` 第 8 行是 `torch = pytest.importorskip("torch", ...)`，
  没装 torch 时这 9 个用例跳过而不是失败。CI 里显式装了 CPU 轮子（`.github/workflows/ci.yml`），
  所以本机跑出 `skipped` 说明你少装了 torch，不是代码坏了。
- 其余用例不需要 torch、不需要 `mlagents_envs`、不需要网络与任何密钥。
- `conftest.py` 提供三个 fixture：`navigation`（session 级）、`service`（session 级）、
  `client`（每个用例新建 app）。

## 加用例时的隔离要求

`test_settings.py` 顶部注释把这套隔离写成了文档，新增涉及 `.env` 或用例内起服务的测试要照做，
三条一起用，缺一条就会污染同一次 pytest 会话：

1. **workspace 重定向**：进程内用 `monkeypatch` 改 `config.WORKSPACE_ROOT`；
   子进程用环境变量 `ZHISHUXING_WORKSPACE`。
   注意 `cfg.paths` 是 import 期算好的，仍指向真实仓库的 `configs/` 与 `data/`，
   这是故意的 —— 起服务需要它们。
2. **`os.environ` 整体快照 + 差异还原**：热重载会写进程环境，不还原会泄漏到后面的用例。
3. **不要往真实 workspace 写 `.env`**：`env_file_path()` 每次调用都读模块属性，
   所以只要第 1 条做对了就写不到仓库里。

## 已知会改动产物的用例

`test_cli.py` 的 `analyze` / `demo` 与 `test_api.py` 的报告用例会把图与 CSV 写进
`data/outputs/`（未跟踪目录）。跑完 `git status` 仍然干净是正常现象，不要为此加断言。

## 和谁打交道

- **上游**：被测对象是 `src/zhishuxing/**`；输入借用 `configs/hub_default.json`（`conftest.py`
  的 `navigation`）、`configs/scenarios.json`（`test_simulation.py` 的 `load_scenarios()`）、
  `data/samples/` 的 3 个 npy（`test_rl_runtime.py` 把 `data_dir` 指过去）与项目 `corpus.jsonl`
  （`test_kb.py` 的 `test_load_default_kb_from_project_corpus`）。
- **下游**：CI 的两个矩阵格（`.github/workflows/ci.yml` 跑 `python -m pytest`）与人工门禁；
  仓库根 `AGENTS.md` 的「测试」行以这里的收集数为口径，别在别处另写一套。
- **改这里之后要跑**：

```bash
python -m pytest
python -m pyflakes src/ scripts/ tests/
```

`pyproject.toml` 的 `addopts = "-q"` 会让 `python -m pytest -q` 变成 `-qq`，
末行统计会被吞掉；要看到 `446 passed` 就只写 `python -m pytest`。

## 别动

- `test_settings.py` 的两个 autouse 保险丝：第 121 行 `real_env_untouched`（比对真实 `.env` 与
  `.env.bak` 的 sha256）、第 130 行 `restore_environment`（整份还原 `os.environ`）。
  它们不产生用例、看着像样板代码，删掉后热重载写进进程的密钥会漏给同会话的 `test_api.py`
  降级用例。复核：`grep -n "autouse=True" tests/test_settings.py`。
- `conftest.py` 里 `navigation` 与 `service` 的 `scope="session"`：改成 function 级不会让套件变红，
  只是每个用到它们的用例都重新解析一遍 `configs/hub_default.json`、重建一次服务层。复核：
  `grep -n 'scope="session"' tests/conftest.py`。
- `test_settings.py` 第 54 行的 `FAKE_SECRET` 常量：它在 34 处里被当成"明文探针"用
  （复核：`grep -c "FAKE_SECRET" tests/test_settings.py`），`assert_no_plaintext()`（第 101 行）
  同时检查整串与 `secret[2:]` 尾段是否出现在响应里。换成真密钥会违反本仓约定，缩短它则让掩码断言变松。
- `test_navigation_prefs.py` 的 `test_legacy_schema_still_loads`：名字里的 legacy 指**旧格式导航图**，
  跟 `legacy/` 目录毫无关系，不要跟着"清理 legacy"把它删了。
- `tests/__pycache__/`：pytest 的字节码缓存，`.gitignore` 已挡，不用手工清也不要提交。
