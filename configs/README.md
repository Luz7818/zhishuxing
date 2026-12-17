# configs/ —— 静态输入配置

> 用途：说明配置文件各自被哪个模块读取、字段改了会波及哪条链路。
> 这里的东西是"数据"而不是代码：改数值不需要改 Python，但改结构会直接抛异常。

## 文件清单

| 文件 | 谁读 | 管什么 |
|---|---|---|
| `hubs.json` | `core/hubs.py` 的 `load_registry()`；service `/api/hubs` 与 hub 选择、`cli.py hub-import --register` / `kb-ingest --hub` | 多枢纽注册表（id/name/navigation_graph/kb_hub/description/default）；缺省时回退内置 `shenzhen_north -> hub_default.json` |
| `hub_default.json` | `core/navigation.py` 的 `load_navigation()`；`config.paths.navigation_config` 给出其约定路径，多枢纽由 `core/hubs.py` 注册表按条目 `navigation_graph` 解析 | 默认枢纽（深圳北站）网格与地标表，规划与仿真的唯一底图 |
| `scenarios.json` | `core/scenarios.py` 的 `load_scenarios()`；`cli.py` demo/simulate/smoke 与 `GET /api/scenarios` | 3 组演示乘客群体的起终点、必经地标、释放时间与人数 |
| `training.json` | `config.load_training_config()` → `rl/runner.py` 的 `build_train_args()` | MADDPG/MATD3 超参默认值，CLI 参数可逐项覆盖 |
| `sample_instruction_data.jsonl` | `MockLLMAdapter.fine_tune()` / `SiliconFlowLLMAdapter.fine_tune()` 的 `dataset_path` | 3 行指令样例，只用于走通"微调"这一步的接口 |

路径都由 `config.Paths` 拼出（复核：`grep -n '"configs"' src/zhishuxing/config.py`），
本目录 6 个文件全部入库（复核：`git ls-files configs`）。

## hubs.json 注册表

- 顶层 `{"hubs": [条目...]}`，每个条目：`id`、`name`、`navigation_graph`（**相对 configs/**
  的导航图路径）、`kb_hub`（可选，缺省等于 id，用于 KB 检索过滤与 `kb-ingest` 默认源目录
  `data/transfer_kb/<kb_hub>`）、`description`、`default`（可选，至多一个 true）。
- `navigation_graph` 解析后必须仍在 `configs/` 内：绝对路径、`../` 越界都会被拒绝
  （`HubRegistryError`）。`id`/`kb_hub` 只允许 1–64 位字母数字或 `-_`。
- 注册表文件不存在时向后兼容回退为内置默认项 `shenzhen_north -> hub_default.json`；
  未显式标 `default` 时优先选 `shenzhen_north`（不存在则选第一项）。
- 新增枢纽：`zhishuxing hub-import --source <交换JSON> --hub <id> --name <名称> --out configs/hub_<id>.json --register --preview`
  写入导航图并 upsert 注册表；随后 `zhishuxing kb-ingest --hub <id>` 入库语料。
  `GET /api/hubs` 返回公开字段，`/api/chat`、`/api/plan`、`/api/navigation/load`、
  `/api/navigation/plan` 接受可选 `hub` 参数（未知 400，不传走当前激活枢纽/默认项）。

## hub_default.json 字段

| 字段 | 含义 | 改了会怎样 |
|---|---|---|
| `width` / `height` | 网格尺寸，当前 `30 × 16` | 所有坐标必须仍在界内，否则 `plan_landmark_path()` 抛 `ValueError: 非法起点/终点` |
| `cell_size_m` | 一格折算多少米，当前 `30` | 直接乘进"约 N 米"的显示与 `/api/plan` 的 `meters` |
| `blocked` | 禁行格数组 | A* 绕行路径变化，引导仿真图的底色随之变 |
| `cell_tags` | 设施语义层：`stairs`、`escalator`、`elevator`、`crowd` 四类，每类一组格子 | 需求档案的罚项与禁行都按这里的标签名匹配；写错标签名不会报错，只是偏好不生效 |
| `landmarks` | 地标名到坐标，当前 13 个 | 名字要能被 `LANDMARK_LABELS` 翻成中文，否则界面显示英文原名 |

可选字段 `landmark_labels`（`{地标名: 中文标签}`）与 `landmark_aliases`（`[[中文说法, 地标名], ...]`）
用于其他枢纽按自己的数据解析中文标签/别名；`hub_default.json` 不含这两个字段，走
`src/zhishuxing/core/navigation.py` 顶部的默认表（`DEFAULT_LANDMARK_LABELS` /
`DEFAULT_HUB_LANDMARK_ALIASES`），行为与历史一致。`core/hub_import.py` 导入生成的导航图会
写出这两个可选字段。

## scenarios.json 的两点约定

- 起终点可写 `start_landmark` / `goal_landmark`（地标名）或 `start` / `goal`（`[x, y]` 坐标），
  由 `resolve_groups()` 统一解析；地标名不存在时抛 `KeyError: 未找到地标: <name>`。
- `via_landmarks` 是硬必经点列表，路径按"起点 → 途经 → 终点"分段拼接。

## training.json 的两点约定

- `matd3` 这一段只在 `--algorithm MATD3` 时生效；`build_train_args()` 会把它合并进同一命名空间。
- CLI 覆盖项只覆盖非 `None` 的值（`overrides` 里为 `None` 的参数保留文件默认），
  所以不带参数时这里就是实际生效超参。
- `env_name` 是 `integrated_hub_transfer`，它出现在产物文件名模板
  `{algorithm}_env_{env_name}_number_{number}_seed_{seed}.npy` 与 TensorBoard 目录名里。
  读取侧用的 glob 是 `*_env_*.npy`，不匹配具体环境名，所以改了它并不会让既有 npy 失效，
  只是新旧 run 之间只能靠文件名区分。`zhishuxing analyze --report reward` 先在
  `data/outputs/` 取**修改时间最新**的那个 npy，取不到才回退 `data/samples/` 的三份样本
  （复核：`sed -n '85,99p' src/zhishuxing/analysis/reports.py` 里的
  `search_dirs = [cfg.paths.outputs, cfg.paths.samples]` 与按 `st_mtime` 倒序的 `sorted`）。

## 和谁打交道

- **上游**：`hub_default.json` / `scenarios.json` / `training.json` / `sample_instruction_data.jsonl`
  由人手工编辑；`hubs.json` 与 `hub-import` 写出的 `hub_<id>.json` 可由
  `zhishuxing hub-import ... --register` 生成/更新（其余脚本不写本目录）。
- **下游**：`core/hubs.py` 读 `hubs.json`（service `/api/hubs`、hub 选择、`kb-ingest --hub`）；
  `core/navigation.py` 读当前枢纽的 `navigation_graph`（默认 `hub_default.json`）；
  `core/scenarios.py` 与 `webapp/service.py` 的 `GET /api/scenarios` 读 `scenarios.json`；
  `rl/runner.py` 的 `build_train_args()` 读 `training.json`；`cli.py` 的 demo 把
  `sample_instruction_data.jsonl` 的路径交给微调接口。
- **改这里之后要跑**：

```bash
python -m pytest -q
zhishuxing smoke
```

`zhishuxing smoke` 会真的用 `hub_default.json` 规划一次 `[1,2] → [28,12]` 并跑一遍面板与仿真，
配置写坏时它比测试更早失败。

## 别动

- **目录名 `configs/` 本身**：它是 `_find_workspace_root()` 认 workspace 根的唯一判据，
  删空或改名不报错，但产物路径会退回 `Path.cwd()`、跟着启动目录漂移。
  复核：`sed -n '81,88p' src/zhishuxing/config.py`。
- **`landmarks` 里的 `security` 与 `security_backup` 两个键名**（13 个键中的 2 个）：
  `scenarios.json` 的 `via_landmarks` 与 `zhishuxing smoke` 硬编码引用它们，改名即
  `KeyError: 未找到地标: security`。复核：`grep -n '"security' src/zhishuxing/cli.py configs/scenarios.json`。
- **`cell_tags` 的四个标签名 `stairs` / `escalator` / `elevator` / `crowd`**：偏好罚项按标签名匹配，
  写错不抛异常，只是偏好静默不生效。
- **`sample_instruction_data.jsonl`**：两个 `fine_tune()` 只把 `dataset_path` 这个字符串抄进产物
  元数据，并不读文件内容，所以它看着"没人用"却删不得 —— 删了 `mock_llm_finetune_metadata.json`
  里的路径就指向不存在的位置。复核：`sed -n '112,124p' src/zhishuxing/llm/adapters.py`。
- **`training.json` 的 `env_name`**：写进 TensorBoard 目录名与 `*.npy` 文件名模板，改了不会崩，
  但历史 run 只能靠文件名区分，等于切断可追溯性。
