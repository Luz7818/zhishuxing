# 智枢星 测试规范

> 用途：给写测试和跑门禁的人与 AI。测试数的事实口径在根目录 `AGENTS.md` 的「当前状态」。

## 测试分层

| 层 | 管什么 | 数量级 |
|---|---|---|
| pytest 单元/集成 | CLI、配置、导航、API、KB | 数量口径见 `AGENTS.md`「当前状态」（`test_settings.py` 一文件占大头；本文不复述会过期的死数字） |
| pyflakes | 静态检查（src/ scripts/ tests/） | 0 告警 |
| API 冒烟 | 进程内打全部核心端点 | `zhishuxing smoke` |
| 配置体检 | 在线能力与降级状态 | `zhishuxing doctor` |
| 部署验收 | 本地体检或 `--url` 远程探针；带 `ADMIN_PASSWORD` 时先登录再验收并保留未认证 401 自检；远程不可达/非法 URL 记 FAIL 不崩溃 | `zhishuxing verify`，无 FAIL 行 |
| 报告回归 | 7 类分析报告 | `zhishuxing analyze --report all`，7 行 OK |
| CI | ubuntu × Python 3.11/3.12，pyflakes → pytest（`MPLBACKEND=Agg`） | `.github/workflows/ci.yml` |

## 运行命令

```bash
python -m pytest                                # 全量单元/集成;用例数与耗时口径见 AGENTS.md「当前状态」
python -m pytest -o addopts="" --collect-only -q  # 用例收集数（口径写进 AGENTS.md）
python -m pyflakes src/ scripts/ tests/         # 0 告警
zhishuxing smoke                                # Web smoke test passed.
zhishuxing doctor                               # 本机配好密钥 → 退出码 0；全新 clone → 退出码 1
zhishuxing verify                               # 本地体检（或 --url 探测运行实例）；无 FAIL 行
zhishuxing analyze --report all                 # 7 类报告全 OK
```

`python -m pytest -q` 会变 `-qq`（`pyproject` 的 `addopts` 已含 `-q`）看不到统计行——要计数就
用不带 `-q` 的命令，或 `python -m pytest -o addopts="" --collect-only -q`。

## 用例编写规范

- 测试与 smoke 全程离线确定性：真实 `.env` 密钥不得在测试里发起网络调用（自动挂载放在 serve
  路径而非 `create_app` 就是为了这个）。
- `test_settings.py` 钉着 `.env` 写回的五道闸与 loopback 判定——放宽任何一道都是回归。
- 3.0.0 新增/补强的测试（令牌对比度、双端结构回归、400 输入校验、密钥脱敏、热同步、并发写、
  RL 路径白名单/`weights_only`、双枢纽 E2E 等）全部离线确定性：不发起真实网络、不依赖真实 `.env`
  密钥/Unity/torch 训练依赖；需要落盘时用临时 workspace / 临时 SQLite，不写仓库 `.env`。
- 新增行为必须配正向与负向用例；关键新测试须做过「临时回退实现 → 用例变红 → 恢复后变绿」的
  负向验证再留档（不要回退测试本身来迁就实现）。
- 测试会写 `data/outputs/`（未跟踪，跑完 `git status` 仍干净）；不要把某张图当基线提交进
  `samples/`，除非 README 真要引用它。
- `legacy/` 不参与测试与 pyflakes（有意，见 `docs/ARCHITECTURE.md` 关键约定）。

## 测试文件与新增覆盖（v3.0.0）

| 文件 | 管什么 |
|---|---|
| `tests/test_design_tokens.py` | 解析 `style.css` / `mobile_app.html` / `admin_login.html` 的明暗令牌，断言同名令牌同值、WCAG 相对亮度公式下的正文 ≥4.5:1 与 UI 图形 ≥3:1、审查点名低对比对归零、路径令牌不与设施令牌撞色、设施 `FACILITY_STYLE` 双端一致 |
| `tests/test_frontend_regression.py` | 结构回归网：既有 7 条锚点（两端回读保护先测后插、`aria-live`、画廊键盘、画布 `role=img`+`aria-label`、reduced-motion 块与终态哨兵）不得删改断；v3.0.0 追加令牌/无 `var(--primary)`/无 emoji 与字形符号/sprite 版本与引用完整、设施三元表与 `index.html` 图例无内联 hex、`dialog`/`aria-modal`/焦点陷阱/关闭归还、`aria-current`/切视图聚焦 `#page-title`、每处 `backdrop-filter` 的 reduced-transparency 回退、双端路线描线 reduced-motion 守卫、常驻动画与毛玻璃预算、桌面/移动触控尺寸、跨端 prefs 字段集合差异（移动端多 `note`）、分层重排无重复覆盖与文档指针、侧栏药丸同步与单活动指示、Dock 头部防折行与浮窗紧凑栏、cmdk 容器焦点环、设置页非对称双栏与排版 |
| `tests/test_hub_import.py` + `tests/fixtures/hubs/` | 交换 JSON 导入器、注册表（越界拒绝/回退）、`hub-import` 与 `kb-ingest --hub` CLI 联动、损坏样例校验、双枢纽端到端（`/api/chat` 检索、`/api/plan`、`/api/navigation/load` 与默认枢纽不变），全程临时 workspace |
| `tests/test_api.py` | 全端点契约 + 参数化 400 错误信封（非对象/非字符串/越界/`via_landmarks` 元素等）、聊天上游异常脱敏、RL 路径白名单与错误摘要隐藏、`/api/plan` via 分支偏好对齐、`/api/hubs` 与未知/非法 hub 400、移动端同形 prefs `note` 接口断言 |
| `tests/test_session_store.py` | 档案 JSON 重启往返（`hard`/`soft`/`persona`/`priorities`/`has_priority_hint`）、历史损坏字符串档案降级、会话并发合并、`close()` 释放 |
| `tests/test_verify.py` | `ADMIN_PASSWORD` 下验收客户端先登录再探管理 POST 且保留未认证 401 自检；远程 `ConnectTimeout` / 非法 URL 记录 FAIL、出报告、返回 1 且不泄密 |
| `tests/test_settings.py` | 五道闸与 loopback 不变；保存后热切换/清空重建 LLM 适配器与旧客户端关闭、构造失败回退 Mock；并发保存 `.env` 不丢更新；临时文件失败清理 |
| `tests/test_amap.py` | 高德异常脱敏；OD 提取走共享客户端（`SILICONFLOW_TIMEOUT`、`trust_env=False`、有界重试、`close()`）；LLM 空/非字符串结果回退正则并标 `_source="regex"` |
| `tests/test_rl_runtime.py` | `torch.load(..., map_location="cpu", weights_only=True)`；`checkpoint_dir` 越界拒绝且不改 `model_dir`；加载错误摘要不泄原文 |
| `tests/test_profile.py` / `tests/test_navigation_prefs.py` | `PassengerProfile.to_dict()`/`from_dict()` 往返与非法载荷拒绝；`plan_with_preferences` via 软必经/硬约束放宽及未知 via `ValueError` |

## 改动后的验证

| 你动了 | 必须跑 |
|---|---|
| `src/zhishuxing/**` | `python -m pytest` + `python -m pyflakes src/ scripts/ tests/` |
| `webapp/app.py` 的端点或返回结构 | `zhishuxing smoke` + `pytest tests/test_api.py`，并同步 `static/app.js` |
| `settings.py` / `config.py` | `pytest tests/test_settings.py tests/test_api.py` + `zhishuxing doctor` |
| `core/navigation.py` 的规划或代价 | `pytest tests/test_navigation.py tests/test_navigation_prefs.py tests/test_simulation.py` |
| `core/hubs.py` / `core/hub_import.py` / `configs/hubs.json` / `cli.py` 子命令 | `pytest tests/test_hub_import.py tests/test_api.py tests/test_cli.py` + `zhishuxing hub-import --help` + `zhishuxing smoke` |
| `llm/assistant.py` / `llm/profile.py` / `llm/session_store.py` / `planning/amap.py` | `pytest tests/test_profile.py tests/test_session_store.py tests/test_api.py tests/test_amap.py` |
| `verify.py` | `pytest tests/test_verify.py` + `zhishuxing verify` |
| `configs/hub_default.json` | `zhishuxing smoke`（真的会规划一次 `[1,2]→[28,12]`） |
| `data/transfer_kb/shenzhen_north/` | `zhishuxing kb-ingest --query "带老人 优先直梯"` 再 `pytest tests/test_kb.py` |
| `analysis/**` 或报告 | `zhishuxing analyze --report all`（7 行 OK） |
| `static/{style.css,app.js,admin_login.html,assets/icons.svg}` / `web/mobile/mobile_app.html` / `docs/DESIGN.md` | `pytest tests/test_frontend_regression.py tests/test_design_tokens.py` + `zhishuxing smoke`；改移动端另跑 `pytest tests/test_api.py -k mobile` |
| `core/animation.py` 的力场或放行窗口 | `python legacy/code_optimization/benchmark_animation.py` 并更新 `report.md`（会改写入库 JSON） |
| `unity/HubTransferAgent.cs` | 无自动化：按 `unity/README.md` 契约与 `rl/envs.py` 手工核对 |
| 任何一级目录结构 | `python check_docs.py zhishuxing`（在 `Project/文档标准/` 执行） |

改完 `pyproject.toml` 或 `config.py` 后重装一次 `pip install -e .`，否则旧 egg-info 元数据会
掩盖新增入口。
