"""平面图 / CAD 交换 JSON → 枢纽导航图导入器（纯标准库，零新依赖）。

交换 JSON schema（人工整理或由 CAD/平面图导出工具生成）::

    {
      "width": 16,                  # 必填，网格宽（正整数，≤1000）
      "height": 10,                 # 必填，网格高（正整数，≤1000）
      "cell_size_m": 20,            # 可选，每格米数（正数，默认 30）
      "blocked": [[10, 0], ...],    # 可选，禁行格 [x, y]，必须落在网格内
      "cell_tags": {                # 可选，设施语义层；标签只允许 stairs/escalator/elevator/crowd
        "stairs": [[8, 4], ...],
        "escalator": [...],
        "elevator": [...],
        "crowd": [...]
      },
      "landmarks": [                # 必填，至少一个地标
        {
          "id": "west_entry",       # 必填，字母数字/-/_，全局唯一
          "x": 1, "y": 5,           # 必填，网格内且不能落在 blocked 上
          "label": "西入口",        # 可选，中文标签（缺省用 id）
          "aliases": ["西口", "西入口"]  # 可选，中文说法 → 该地标的别名表
        }
      ],
      "default_start": "west_entry",  # 可选，默认起点（地标 id 或 [x, y]）
      "default_goal": "east_gate"     # 可选，默认终点（地标 id 或 [x, y]）
    }

``landmarks`` 亦接受 ``{id: {x, y, label, aliases}}`` / ``{id: [x, y]}`` 映射写法；
默认起终点字段亦接受 ``default_origin`` / ``default_destination`` 别名。
两者都给出时会校验可达性（4 邻接 BFS，忽略设施代价只看 blocked）。

校验失败抛 HubImportError(ValueError)，消息指明出错的字段/项；导入成功写出与
``configs/hub_default.json`` 同构的导航图 JSON（另含可选 landmark_labels /
landmark_aliases，供 core/navigation.py 按枢纽解析标签与中文别名）。
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .navigation import TAG_LABELS

MAX_GRID_SIDE = 1000
ALLOWED_TAGS: Tuple[str, ...] = tuple(TAG_LABELS.keys())
TAG_PREVIEW_CHARS: Dict[str, str] = {
    "stairs": "s",
    "escalator": "f",
    "elevator": "e",
    "crowd": "c",
}
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


class HubImportError(ValueError):
    """交换 JSON 不合法：消息面向使用者，指出具体字段与原因。"""


@dataclass
class LandmarkSpec:
    id: str
    x: int
    y: int
    label: str
    aliases: List[str] = field(default_factory=list)


@dataclass
class HubExchange:
    width: int
    height: int
    cell_size_m: float
    blocked: List[Tuple[int, int]]
    cell_tags: Dict[str, List[Tuple[int, int]]]
    landmarks: List[LandmarkSpec]
    alias_pairs: List[Tuple[str, str]]
    default_start: Optional[Tuple[int, int]] = None
    default_goal: Optional[Tuple[int, int]] = None
    default_start_ref: str = ""
    default_goal_ref: str = ""


# ------------------------------------------------------------ 基础校验工具


def _as_int(value: Any, field_name: str, *, minimum: Optional[int] = None, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HubImportError(f"{field_name} 应为整数")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise HubImportError(f"{field_name} 应为整数")
        value = int(value)
    if minimum is not None and value < minimum:
        raise HubImportError(f"{field_name} 不能小于 {minimum}")
    if maximum is not None and value > maximum:
        raise HubImportError(f"{field_name} 不能大于 {maximum}")
    return value


def _as_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HubImportError(f"{field_name} 应为正数")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise HubImportError(f"{field_name} 应为正数")
    return number


def _grid_coord(item: Any, field_name: str, width: int, height: int) -> Tuple[int, int]:
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        raise HubImportError(f"{field_name} 应为 [x, y] 两项坐标")
    x = _as_int(item[0], f"{field_name}.x")
    y = _as_int(item[1], f"{field_name}.y")
    if not (0 <= x < width and 0 <= y < height):
        raise HubImportError(f"{field_name} 坐标越界: [{x}, {y}]（网格 {width}×{height}）")
    return x, y


def _normalize_landmark_items(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        items: List[Dict[str, Any]] = []
        for landmark_id, value in raw.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", landmark_id)
            elif isinstance(value, (list, tuple)) and len(value) == 2:
                item = {"id": landmark_id, "x": value[0], "y": value[1]}
            else:
                raise HubImportError(f"landmarks.{landmark_id} 应为对象或 [x, y] 坐标")
            items.append(item)
        return items
    raise HubImportError("landmarks 应为地标对象数组")


def _normalize_aliases(raw: Any, field_name: str) -> List[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise HubImportError(f"{field_name} 应为非空字符串数组")
    aliases: List[str] = []
    seen = set()
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise HubImportError(f"{field_name}[{index}] 应为非空字符串")
        alias = item.strip()
        if alias not in seen:
            seen.add(alias)
            aliases.append(alias)
    return aliases


# ------------------------------------------------------------ 核心校验


def validate_exchange(payload: Any) -> HubExchange:
    """校验交换 JSON 并归一为 HubExchange；任何非法输入抛 HubImportError。"""
    if not isinstance(payload, dict):
        raise HubImportError("交换文件顶层应为 JSON 对象")

    width = _as_int(payload.get("width"), "width", minimum=1, maximum=MAX_GRID_SIDE)
    height = _as_int(payload.get("height"), "height", minimum=1, maximum=MAX_GRID_SIDE)
    cell_size_raw = payload.get("cell_size_m", 30.0)
    cell_size_m = _as_positive_float(cell_size_raw, "cell_size_m")

    # blocked
    raw_blocked = payload.get("blocked", [])
    if raw_blocked is None:
        raw_blocked = []
    if not isinstance(raw_blocked, list):
        raise HubImportError("blocked 应为 [x, y] 坐标数组")
    blocked: List[Tuple[int, int]] = []
    blocked_set = set()
    for index, item in enumerate(raw_blocked):
        coord = _grid_coord(item, f"blocked[{index}]", width, height)
        if coord not in blocked_set:
            blocked_set.add(coord)
            blocked.append(coord)

    # cell_tags
    raw_tags = payload.get("cell_tags", {})
    if raw_tags is None:
        raw_tags = {}
    if not isinstance(raw_tags, dict):
        raise HubImportError("cell_tags 应为 {标签: [[x, y], ...]} 对象")
    cell_tags: Dict[str, List[Tuple[int, int]]] = {}
    for tag, coords in raw_tags.items():
        if not isinstance(tag, str) or tag not in ALLOWED_TAGS:
            raise HubImportError(
                f"cell_tags 含非法标签: {tag}（允许: {', '.join(ALLOWED_TAGS)}）"
            )
        if not isinstance(coords, list):
            raise HubImportError(f"cell_tags.{tag} 应为 [x, y] 坐标数组")
        normalized_cells: List[Tuple[int, int]] = []
        seen_cells = set()
        for index, item in enumerate(coords):
            coord = _grid_coord(item, f"cell_tags.{tag}[{index}]", width, height)
            if coord not in seen_cells:
                seen_cells.add(coord)
                normalized_cells.append(coord)
        cell_tags[tag] = normalized_cells

    # landmarks
    if "landmarks" not in payload:
        raise HubImportError("缺少 landmarks（至少一个地标）")
    raw_landmarks = _normalize_landmark_items(payload.get("landmarks"))
    if not raw_landmarks:
        raise HubImportError("landmarks 不能为空（至少一个地标）")
    landmarks: List[LandmarkSpec] = []
    landmark_ids = set()
    for index, item in enumerate(raw_landmarks):
        if not isinstance(item, dict):
            raise HubImportError(f"landmarks[{index}] 应为对象")
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not _ID_RE.fullmatch(raw_id.strip()):
            raise HubImportError(f"landmarks[{index}].id 应为 1-64 位字母数字或 -_")
        landmark_id = raw_id.strip()
        if landmark_id in landmark_ids:
            raise HubImportError(f"地标 id 重复: {landmark_id}")
        landmark_ids.add(landmark_id)

        x = _as_int(item.get("x"), f"地标 {landmark_id} 的 x")
        y = _as_int(item.get("y"), f"地标 {landmark_id} 的 y")
        if not (0 <= x < width and 0 <= y < height):
            raise HubImportError(f"地标 {landmark_id} 坐标越界: [{x}, {y}]（网格 {width}×{height}）")
        if (x, y) in blocked_set:
            raise HubImportError(f"地标 {landmark_id} 位于 blocked 格 [{x}, {y}]")

        raw_label = item.get("label")
        if raw_label is None:
            raw_label = item.get("name")
        if raw_label is None:
            label = landmark_id
        elif not isinstance(raw_label, str) or not raw_label.strip():
            raise HubImportError(f"地标 {landmark_id} 的 label 应为非空字符串")
        else:
            label = raw_label.strip()
        aliases = _normalize_aliases(item.get("aliases"), f"地标 {landmark_id} 的 aliases")
        landmarks.append(LandmarkSpec(id=landmark_id, x=x, y=y, label=label, aliases=aliases))

    # 别名冲突检查（标签也作为隐式别名参与检索）
    alias_pairs: List[Tuple[str, str]] = []
    alias_owner: Dict[str, str] = {}
    for landmark in landmarks:
        candidates = [landmark.label] + list(landmark.aliases)
        for keyword in candidates:
            if not keyword or keyword == landmark.id:
                continue
            if keyword in landmark_ids and keyword != landmark.id:
                raise HubImportError(f"别名冲突:「{keyword}」与地标 id 冲突（地标 {landmark.id}）")
            owner = alias_owner.get(keyword)
            if owner is not None and owner != landmark.id:
                raise HubImportError(f"别名冲突:「{keyword}」同时指向 {owner} 与 {landmark.id}")
            if owner is None:
                alias_owner[keyword] = landmark.id
                alias_pairs.append((keyword, landmark.id))

    def resolve_default(raw_value: Any, field_name: str) -> Tuple[Optional[Tuple[int, int]], str]:
        if raw_value is None or raw_value == "":
            return None, ""
        if isinstance(raw_value, str):
            landmark_id = raw_value.strip()
            for landmark in landmarks:
                if landmark.id == landmark_id:
                    return (landmark.x, landmark.y), landmark_id
            raise HubImportError(f"{field_name} 指向未知地标: {landmark_id}")
        if isinstance(raw_value, (list, tuple)):
            coord = _grid_coord(raw_value, field_name, width, height)
            if coord in blocked_set:
                raise HubImportError(f"{field_name} 位于 blocked 格 {list(coord)}")
            return coord, f"[{coord[0]},{coord[1]}]"
        raise HubImportError(f"{field_name} 应为地标 id 或 [x, y] 坐标")

    raw_start = payload.get("default_start")
    if raw_start is None:
        raw_start = payload.get("default_origin")
    if raw_start is None:
        raw_start = payload.get("start")
    raw_goal = payload.get("default_goal")
    if raw_goal is None:
        raw_goal = payload.get("default_destination")
    if raw_goal is None:
        raw_goal = payload.get("goal")
    default_start, start_ref = resolve_default(raw_start, "default_start")
    default_goal, goal_ref = resolve_default(raw_goal, "default_goal")
    if default_start is not None and default_goal is not None and default_start != default_goal:
        if _shortest_steps(default_start, default_goal, width, height, blocked_set) is None:
            raise HubImportError("默认起终点之间不可达（被 blocked 格阻断）")

    return HubExchange(
        width=width,
        height=height,
        cell_size_m=cell_size_m,
        blocked=blocked,
        cell_tags=cell_tags,
        landmarks=landmarks,
        alias_pairs=alias_pairs,
        default_start=default_start,
        default_goal=default_goal,
        default_start_ref=start_ref,
        default_goal_ref=goal_ref,
    )


def _shortest_steps(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    width: int,
    height: int,
    blocked: set,
) -> Optional[int]:
    """4 邻接 BFS 最短步数（只用于默认起终点可达性校验与摘要）。"""
    if start in blocked or goal in blocked:
        return None
    if start == goal:
        return 0
    queue: deque = deque([(start, 0)])
    visited = {start}
    while queue:
        (x, y), steps = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            node = (nx, ny)
            if node in visited or node in blocked:
                continue
            if node == goal:
                return steps + 1
            visited.add(node)
            queue.append((node, steps + 1))
    return None


# ------------------------------------------------------------ 输出与预览


def exchange_to_navigation_graph(payload: Any) -> Dict[str, Any]:
    """把交换 JSON 转成与 configs/hub_default.json 同构的导航图字典。"""
    exchange = validate_exchange(payload)
    return {
        "width": exchange.width,
        "height": exchange.height,
        "cell_size_m": exchange.cell_size_m,
        "blocked": [list(coord) for coord in exchange.blocked],
        "cell_tags": {
            tag: [list(coord) for coord in coords] for tag, coords in exchange.cell_tags.items()
        },
        "landmarks": {landmark.id: [landmark.x, landmark.y] for landmark in exchange.landmarks},
        "landmark_labels": {landmark.id: landmark.label for landmark in exchange.landmarks},
        "landmark_aliases": [[keyword, target] for keyword, target in exchange.alias_pairs],
    }


def render_ascii_preview(payload: Any) -> str:
    """生成 ASCII 平面图与图例摘要（--preview 用）。"""
    exchange = validate_exchange(payload)
    grid = [["." for _ in range(exchange.width)] for _ in range(exchange.height)]
    for x, y in exchange.blocked:
        grid[y][x] = "#"
    for tag, coords in exchange.cell_tags.items():
        char = TAG_PREVIEW_CHARS.get(tag, "?")
        for x, y in coords:
            if grid[y][x] == ".":
                grid[y][x] = char
    for landmark in exchange.landmarks:
        grid[landmark.y][landmark.x] = "*"

    lines = [
        f"枢纽平面预览（{exchange.width}×{exchange.height} 格，每格 {exchange.cell_size_m:g} 米）",
        "    " + "".join(str(x % 10) for x in range(exchange.width)),
    ]
    for y, row in enumerate(grid):
        lines.append(f"{y:>3} " + "".join(row))
    legend = "# 禁行  . 可通行  * 地标  " + "  ".join(
        f"{TAG_PREVIEW_CHARS.get(tag, '?')} {TAG_LABELS.get(tag, tag)}" for tag in ALLOWED_TAGS
    )
    lines.append("图例: " + legend)
    lines.append("地标:")
    for landmark in exchange.landmarks:
        alias_text = f"  别名: {'、'.join(landmark.aliases)}" if landmark.aliases else ""
        lines.append(f"  * {landmark.id}  {landmark.label}  ({landmark.x},{landmark.y}){alias_text}")
    if exchange.default_start is not None and exchange.default_goal is not None:
        steps = _shortest_steps(
            exchange.default_start,
            exchange.default_goal,
            exchange.width,
            exchange.height,
            set(exchange.blocked),
        )
        if steps is not None:
            meters = int(round(steps * exchange.cell_size_m))
            lines.append(
                f"默认起终点: {exchange.default_start_ref} -> {exchange.default_goal_ref}"
                f"（最短 {steps} 步 / 约 {meters} 米）"
            )
    return "\n".join(lines)


def import_exchange(source: Path, out: Path) -> Dict[str, Any]:
    """读取交换 JSON → 校验 → 写出导航图 JSON；返回摘要（含 preview 文本）。"""
    source_path = Path(source)
    out_path = Path(out)
    try:
        text = source_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HubImportError(f"无法读取交换文件: {source_path}（{type(exc).__name__}）") from None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HubImportError(
            f"交换文件不是合法 JSON（第 {exc.lineno} 行第 {exc.colno} 列）"
        ) from None
    exchange = validate_exchange(payload)
    graph = exchange_to_navigation_graph(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    preview = render_ascii_preview(payload)
    steps = None
    if exchange.default_start is not None and exchange.default_goal is not None:
        steps = _shortest_steps(
            exchange.default_start,
            exchange.default_goal,
            exchange.width,
            exchange.height,
            set(exchange.blocked),
        )
    return {
        "source": str(source_path),
        "out": str(out_path),
        "width": exchange.width,
        "height": exchange.height,
        "cell_size_m": exchange.cell_size_m,
        "blocked_count": len(exchange.blocked),
        "landmarks": [
            {"id": landmark.id, "label": landmark.label, "x": landmark.x, "y": landmark.y}
            for landmark in exchange.landmarks
        ],
        "cell_tags": {tag: len(coords) for tag, coords in exchange.cell_tags.items()},
        "default_start": exchange.default_start_ref or None,
        "default_goal": exchange.default_goal_ref or None,
        "default_steps": steps,
        "preview": preview,
    }
