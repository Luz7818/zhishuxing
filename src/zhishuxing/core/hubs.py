"""多枢纽注册表：configs/hubs.json 的唯一读取入口与默认枢纽回退。

schema（configs/hubs.json）::

    {
      "hubs": [
        {
          "id": "shenzhen_north",
          "name": "深圳北站",
          "navigation_graph": "hub_default.json",
          "kb_hub": "shenzhen_north",
          "description": "……",
          "default": true
        }
      ]
    }

约定：
- id / kb_hub 只允许 ``[A-Za-z0-9_-]{1,64}``（同时用作 KB 过滤键与目录名，防路径注入）；
- ``navigation_graph`` 是相对 ``configs/`` 的路径，解析后必须仍在 configs 目录内
  （拒绝绝对路径与 ``..`` 穿越）；``kb_hub`` 缺省等于 id；
- 文件不存在时向后兼容回退到内置默认枢纽 ``shenzhen_north -> hub_default.json``；
- 未显式标记 ``default`` 时优先选 ``shenzhen_north``（存在则选它），否则选第一项；
  旧客户端/单枢纽部署不需要任何改动。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .. import config as cfg

DEFAULT_HUB_ID = "shenzhen_north"
DEFAULT_NAVIGATION_GRAPH = "hub_default.json"
HUB_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


class HubRegistryError(ValueError):
    """枢纽注册表损坏或越界：调用方按 400 / 非零退出码处理，不落 500。"""


@dataclass(frozen=True)
class Hub:
    id: str
    name: str
    navigation_graph: str
    kb_hub: str
    description: str = ""
    default: bool = False

    def to_public_dict(self) -> Dict[str, Any]:
        """公开字段（GET /api/hubs 与注册表文件共用，不暴露绝对路径）。"""
        return {
            "id": self.id,
            "name": self.name,
            "navigation_graph": self.navigation_graph,
            "kb_hub": self.kb_hub,
            "description": self.description,
            "default": self.default,
        }


def validate_hub_id(value: Any) -> str:
    """校验枢纽标识（1-64 位字母数字/-/_）；非法抛 ValueError。"""
    if not isinstance(value, str):
        raise ValueError("hub 标识应为字符串")
    hub_id = value.strip()
    if not HUB_ID_RE.fullmatch(hub_id):
        raise ValueError("hub 标识格式非法（1-64 位字母数字或 -_）")
    return hub_id


def builtin_default_hub() -> Hub:
    return Hub(
        id=DEFAULT_HUB_ID,
        name="深圳北站",
        navigation_graph=DEFAULT_NAVIGATION_GRAPH,
        kb_hub=DEFAULT_HUB_ID,
        description="演示默认枢纽：深圳北站站内换乘网格与换乘经验语料",
        default=True,
    )


def _resolve_graph_path(configs: Path, raw: str, hub_id: str = "") -> Path:
    """把相对 configs 的 navigation_graph 解析为绝对路径，越界一律拒绝。"""
    owner = hub_id or "?"
    if not isinstance(raw, str) or not raw.strip():
        raise HubRegistryError(f"枢纽 {owner} 缺少 navigation_graph")
    relative = raw.strip()
    relative_path = Path(relative)
    if relative_path.is_absolute():
        raise HubRegistryError(f"枢纽 {owner} 的 navigation_graph 必须为相对 configs/ 的路径")
    root = Path(configs).resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HubRegistryError(f"枢纽 {owner} 的 navigation_graph 越出 configs/ 目录") from None
    if candidate == root:
        raise HubRegistryError(f"枢纽 {owner} 的 navigation_graph 不能指向 configs/ 目录本身")
    return candidate


class HubRegistry:
    """只读注册表视图；由 load_registry() 构建。"""

    def __init__(self, hubs: Iterable[Hub], default_id: str, configs_dir: Path) -> None:
        self.hubs: List[Hub] = list(hubs)
        self.default_id = default_id
        self.configs_dir = Path(configs_dir)
        self._by_id = {hub.id: hub for hub in self.hubs}

    @property
    def default_hub(self) -> Hub:
        return self._by_id[self.default_id]

    def all(self) -> List[Hub]:
        return list(self.hubs)

    def get(self, hub_id: Any) -> Optional[Hub]:
        if not isinstance(hub_id, str):
            return None
        return self._by_id.get(hub_id.strip())

    def require(self, hub_id: Any) -> Hub:
        entry = self.get(hub_id)
        if entry is None:
            available = ", ".join(hub.id for hub in self.hubs)
            label = hub_id.strip() if isinstance(hub_id, str) else str(hub_id)
            raise ValueError(f"未知枢纽: {label}（可用: {available}）")
        return entry

    def graph_path(self, hub_or_id: Any) -> Path:
        entry = hub_or_id if isinstance(hub_or_id, Hub) else self.require(hub_or_id)
        return _resolve_graph_path(self.configs_dir, entry.navigation_graph, entry.id)

    def find_by_graph_path(self, file_path: Any) -> Optional[Hub]:
        """按解析后的路径反查注册条目（用于 /api/navigation/load 切回既有枢纽）。"""
        try:
            candidate = Path(file_path).resolve()
        except (OSError, TypeError, ValueError):
            return None
        for hub in self.hubs:
            try:
                if self.graph_path(hub) == candidate:
                    return hub
            except HubRegistryError:
                continue
        return None

    def public_hubs(self) -> List[Dict[str, Any]]:
        return [hub.to_public_dict() for hub in self.hubs]


def registry_file_path(configs_dir: Optional[Path] = None) -> Path:
    base = Path(configs_dir) if configs_dir is not None else cfg.paths.configs
    return base / "hubs.json"


def load_registry(configs_dir: Optional[Path] = None) -> HubRegistry:
    """读取并校验注册表；文件不存在时返回内置单枢纽注册表（向后兼容）。"""
    configs = Path(configs_dir) if configs_dir is not None else cfg.paths.configs
    path = registry_file_path(configs)
    if not path.exists():
        default = builtin_default_hub()
        return HubRegistry([default], default.id, configs)

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise HubRegistryError(f"枢纽注册表读取失败:{type(exc).__name__}") from None
    except json.JSONDecodeError:
        raise HubRegistryError("枢纽注册表 hubs.json 不是合法 JSON") from None

    items = raw.get("hubs") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise HubRegistryError("枢纽注册表缺少非空的 hubs 数组")

    hubs: List[Hub] = []
    seen_ids: set = set()
    default_candidates: List[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise HubRegistryError(f"hubs[{index}] 应为 JSON 对象")
        try:
            hub_id = validate_hub_id(item.get("id"))
        except ValueError as exc:
            raise HubRegistryError(f"hubs[{index}]: {exc}") from None
        if hub_id in seen_ids:
            raise HubRegistryError(f"枢纽 id 重复: {hub_id}")
        seen_ids.add(hub_id)

        raw_name = item.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else hub_id
        graph_raw = item.get("navigation_graph")
        if not isinstance(graph_raw, str) or not graph_raw.strip():
            raise HubRegistryError(f"枢纽 {hub_id} 缺少 navigation_graph")
        _resolve_graph_path(configs, graph_raw, hub_id)

        kb_raw = item.get("kb_hub")
        if kb_raw is None or kb_raw == "":
            kb_hub = hub_id
        else:
            try:
                kb_hub = validate_hub_id(kb_raw)
            except ValueError as exc:
                raise HubRegistryError(f"枢纽 {hub_id} 的 kb_hub 非法: {exc}") from None

        description = item.get("description", "")
        if description is None:
            description = ""
        if not isinstance(description, str):
            raise HubRegistryError(f"枢纽 {hub_id} 的 description 应为字符串")

        is_default = bool(item.get("default", False))
        if is_default:
            default_candidates.append(hub_id)
        hubs.append(
            Hub(
                id=hub_id,
                name=name,
                navigation_graph=graph_raw.strip(),
                kb_hub=kb_hub,
                description=description,
                default=is_default,
            )
        )

    if len(default_candidates) > 1:
        raise HubRegistryError("枢纽注册表只能有一个 default=true 条目")
    if default_candidates:
        default_id = default_candidates[0]
    elif DEFAULT_HUB_ID in seen_ids:
        default_id = DEFAULT_HUB_ID
    else:
        default_id = hubs[0].id
    hubs = [replace(hub, default=(hub.id == default_id)) for hub in hubs]
    return HubRegistry(hubs, default_id, configs)


def register_hub(hub: Hub, configs_dir: Optional[Path] = None) -> Path:
    """写入/更新 configs/hubs.json（按 id 幂等 upsert），保留既有条目与默认项。"""
    configs = Path(configs_dir) if configs_dir is not None else cfg.paths.configs
    configs.mkdir(parents=True, exist_ok=True)
    hub_id = validate_hub_id(hub.id)
    name = (hub.name or "").strip() if isinstance(hub.name, str) else ""
    if not name:
        raise ValueError("枢纽名称不能为空")
    if not isinstance(hub.navigation_graph, str) or not hub.navigation_graph.strip():
        raise ValueError("navigation_graph 不能为空")
    resolved = _resolve_graph_path(configs, hub.navigation_graph, hub_id)
    relative = resolved.relative_to(configs.resolve()).as_posix()
    kb_hub = validate_hub_id(hub.kb_hub or hub_id)
    description = hub.description if isinstance(hub.description, str) else ""

    registry = load_registry(configs)
    entries: List[Hub] = registry.all()
    new_entry = Hub(
        id=hub_id,
        name=name,
        navigation_graph=relative,
        kb_hub=kb_hub,
        description=description,
        default=bool(hub.default),
    )
    replaced = False
    merged: List[Hub] = []
    for entry in entries:
        if entry.id == hub_id:
            merged.append(replace(new_entry, default=entry.default or new_entry.default))
            replaced = True
        else:
            merged.append(entry)
    if not replaced:
        merged.append(new_entry)
    if new_entry.default:
        merged = [replace(entry, default=(entry.id == hub_id)) for entry in merged]

    path = registry_file_path(configs)
    payload = {"hubs": [entry.to_public_dict() for entry in merged]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def list_public_hubs(configs_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """GET /api/hubs 的数据面：公开字段列表（含默认枢纽标记）。"""
    return load_registry(configs_dir).public_hubs()


def hub_kb_key(hub_id: Any, configs_dir: Optional[Path] = None) -> Tuple[str, str]:
    """(规范化 hub id, 对应 KB 语料 hub 键)；未知 hub 抛 ValueError。"""
    normalized = validate_hub_id(hub_id)
    entry = load_registry(configs_dir).get(normalized)
    if entry is None:
        raise ValueError(f"未知枢纽: {normalized}")
    return entry.id, entry.kb_hub
