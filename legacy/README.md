# legacy/ —— 历史归档（原型与性能基准）

> 用途：说明这里留着什么、为什么留着、以及为什么它不参与测试与静态检查范围之外的任何门禁。

`legacy/ui/` 是 v2 重构前的 **Streamlit 单页原型**。它的逻辑已经逐段迁进
`src/zhishuxing/planning/amap.py`（OD 提取、地理编码、换乘规划、折线解析）与
`src/zhishuxing/webapp/`（界面与交互），这里只保留原始形态用于对照"迁移前是什么样"。

`legacy/code_optimization/`（2026-10-07 并入，同类归档收拢）是行人仿真向量化的
**性能基准存档**：两个基准脚本 + 入库的 `benchmark_results.json` 与报告，测的是
`src/zhishuxing/core/animation.py` 的 `step()` 向量化收益。复测命令与判据见
[code_optimization/README.md](code_optimization/README.md)。

## 文件清单

| 文件 | 干什么 | 是否入库 |
|---|---|---|
| `ui/jiaohu.py` | 换乘引导原型主页：OD 提取、高德地理编码与公交换乘、折线渲染、偏好汇总 | ✓ |
| `ui/jiaohu_sj.py` | 第二个原型页（深色调 CSS 与状态机独立实现），曾与已删的 `config_direct` 共享配置 | ✓ |

2026-10-05 清理记录：本机独有的三个文件（`ui/config_direct.py` 早期配置模块、
`ui/mobile_app.zip` 旧移动端整包 11.9 MB、`ui/*.mp4` 参赛录屏 50.8 MB）已删除，
释放约 63 MB。`.gitignore` 的对应排除规则保留，防止同类文件再混进来。

## 子目录

| 子目录 | 负责 |
|---|---|
| `ui/` | 迁移前的 Streamlit 原型：两页 `jiaohu*.py`（其余本机遗留已于 2026-10-05 清理，见上表） |
| `code_optimization/` | 行人仿真向量化基准存档：基准脚本 ×2 + 入库结果 + 报告；细节见其 [README](code_optimization/README.md) |

`legacy/` 下有 `ui/` 与 `code_optimization/` 两个二级目录，没有第三层。复核：`find legacy -mindepth 1 -maxdepth 1 -type d`。

## 和谁打交道

- **上游**：`ui/` 没有上游——它是 2026-02 参赛时期的成品快照，之后不再接收改动，也没有脚本往里写；
  `code_optimization/` 的基准对象是 `src/zhishuxing/core/animation.py` 的 `step()`（只读对照，不改它）。
- **下游**：只被人读 —— `AGENTS.md` 的「迁移映射（旧 → 新）」表拿它当对照物。代码层面零依赖：
  `grep -rn "streamlit" src tests scripts --include="*.py"` 无输出（退出码 1），
  streamlit 也不在任何依赖组里（复核：`python -c "import importlib.metadata as m;print(m.requires('zhishuxing'))"`）。
- **改这里之后要跑**：门禁里没有这里（`pyproject.toml` 写 `testpaths = ["tests"]`，pyflakes
  参数是 `src/ scripts/ tests/`）。单独验一个文件就跑 `python -m pyflakes legacy/ui/jiaohu.py`
  （当前 0 告警）或 `python -m pyflakes legacy/ui/jiaohu_sj.py`（当前 10 条）。

## 为什么它不参与测试

1. **依赖没有声明**：这两个文件 `import streamlit`，而 streamlit 不在 `pyproject.toml`
   的任何依赖组里（复核：`python -c "import importlib.metadata as m; print(m.requires('zhishuxing'))"`）。
   给它们写测试等于要先把 streamlit 变成运行时依赖。
2. **函数与新实现重名但语义不同**：`extract_od_locally()`、`geocode()`、`transit_route()`、
   `polyline_from_transit()` 在 `planning/amap.py` 里是各自的另一份。同名函数有两份，
   一旦收集进测试就会出现"测的是哪一份"说不清的情况。
3. 它是**归档**，不是待修的实现。发现它有 bug 时的正确动作是确认新实现有没有同样的问题，
   而不是改这里。

它同样不在 `python -m pyflakes src/ scripts/ tests/` 的门禁范围内 —— 命令里没写 `legacy/`。
这是有意的：`jiaohu_sj.py` 单独就有 10 条 pyflakes 告警（7 个未使用导入、3 个无占位符的
f-string；复核：`python -m pyflakes legacy/ui/jiaohu_sj.py`），
纳入检查只会逼人为归档代码做无意义改动。

`code_optimization/` 同理不在门禁范围（归档口径一致），但它的基准脚本可以直接复跑：
`python legacy/code_optimization/benchmark_animation.py`（跑完 `git diff` 判断是否只是计时抖动）。

## 关于密钥的一件事

本目录的前身 `UI/config_direct.py` 在**重写前的**首次提交里含 3 处密钥形状的字面量。
该泄漏已在 2.2.0 处理完毕（2026-09-29）：git 全历史重写收口——剥离 `UI/`、`picture/`、
`ml-agents-release_18_branch/`、`node_modules/` 等历史路径并替换全部密钥字面量，
`.git` 体积 214 MB → 约 18 MB，全历史字节级检索密钥字面量 0 命中；泄漏密钥本身已
在平台侧作废重发。当时含密钥的提交 SHA 已随重写不复存在（复核：
`git show 93656291` 报 `unknown revision`；全历史检索
`git log -p --all | grep -cE '"[0-9a-f]{32}"|sk-[A-Za-z0-9]{20,}'` 输出 `0`）。
收口记录见 [docs/GIT.md](../docs/GIT.md) 与 `HISTORY.md` 的 v2.2.0 条目；不要为清密钥再次重写历史。

## 别动

- 不要"顺手清理"这两个 `.py`：它们是迁移映射的对照物，删掉后 `AGENTS.md` 里
  「旧 → 新」那条表就无从核对。
- 不要删 `code_optimization/benchmark_results.json` 里的入库基准数字：它是 `report.md` 与
  `src/zhishuxing/core/animation.py` 注释引用的性能证据；重跑会重写它，判读见其 README。
- 不要把这里的代码 import 回 `src/`：需要那段逻辑就照 `planning/amap.py` 的写法重写并补测试。
- 不要为了通过某个扫描工具把 `config_direct.py` 加进跟踪，它被排除正是为了断掉这条路径。
