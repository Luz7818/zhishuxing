"""Web 服务层：编排 智枢星系统 + MADDPG 运行时 + 真实规划 + 对话式换乘助手。"""

from __future__ import annotations

import math
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .. import config as cfg
from ..analysis import reports
from ..core.hubs import HubRegistry, load_registry
from ..core.navigation import (
    NavigationAdapter,
    NavigationMap,
    TAG_LABELS,
    resolve_hub_landmark,
)
from ..core.scenarios import PassengerGroup, load_scenarios, resolve_groups
from ..core.system import ZhiShuXingSystem
from ..llm.adapters import MockLLMAdapter, SiliconFlowLLMAdapter
from ..llm.assistant import TransferAssistant
from ..llm.kb import TransferKB
from ..llm.profile import profile_from_api_prefs
from ..planning.amap import plan_route as amap_plan_route, sanitize_error_text
from ..rl.runtime import MADDPGRuntime

# 触发 LLM 适配器热重建的配置键（保存后立即生效）
LLM_SETTING_KEYS = frozenset(
    {
        "SILICONFLOW_API_KEY",
        "SILICONFLOW_BASE_URL",
        "SILICONFLOW_MODEL",
        "SILICONFLOW_TIMEOUT",
    }
)

EPOCHS_MIN = 1
EPOCHS_MAX = 500
SEED_MAX = 2**32 - 1


def _ensure_config_object(config: Any, *, key: str = "config") -> Dict[str, Any]:
    """config 必须是 JSON 对象且字段不能显式 null（非法抛 ValueError → 路由 400）。

    非 HTTP 直调 service 方法时同样生效：不把类型错误漏成 500/内部异常。
    """
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"{key} 应为 JSON 对象")
    for field_name, value in config.items():
        if value is None:
            raise ValueError(f"{key}.{field_name} 不能为 null")
    return config


def _config_int(
    config: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if key not in config:
        return default
    value = config[key]
    if value is None:
        raise ValueError(f"config.{key} 不能为 null")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config.{key} 应为 {minimum}..{maximum} 之间的整数")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"config.{key} 应为 {minimum}..{maximum} 之间的整数")
        value = int(value)
    if not (minimum <= value <= maximum):
        raise ValueError(f"config.{key} 应为 {minimum}..{maximum} 之间的整数")
    return value


def validate_finetune_metrics_config(config: Any) -> Dict[str, int]:
    """校验并归一 /api/llm/simulate_metrics 的 config：epochs 1..500、seed 合法整数。"""
    params = _ensure_config_object(config)
    return {
        "epochs": _config_int(params, "epochs", 30, minimum=EPOCHS_MIN, maximum=EPOCHS_MAX),
        "seed": _config_int(params, "seed", 42, minimum=0, maximum=SEED_MAX),
    }


def validate_simulate_config(config: Any) -> Dict[str, Any]:
    """校验并归一 /api/rl/simulate 的 config（字段非 null、数值有界）。"""
    params = _ensure_config_object(config)
    title = params.get("title", "智枢星 MADDPG 引导仿真")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("config.title 应为非空字符串")
    title = title.strip()
    if len(title) > 120:
        raise ValueError("config.title 超过 120 字符上限")
    return {
        "title": title,
        "seed": _config_int(params, "seed", 42, minimum=0, maximum=SEED_MAX),
        "max_steps": _config_int(params, "max_steps", 240, minimum=1, maximum=10000),
        "agents_per_group": _config_int(params, "agents_per_group", 6, minimum=1, maximum=100),
    }


def parse_groups(groups_payload: List[Dict[str, Any]]) -> List[PassengerGroup]:
    """把 API payload（[x,y] 坐标）解析为 PassengerGroup。

    缺必需字段 / 坐标形状不对 / 坐标元素与可选字段显式 null / via_landmarks
    含非字符串（对象、数组、空串）一律抛 ValueError（路由层既有 ValueError→400 通道），
    不让 KeyError/IndexError/TypeError/hash 错误落进 500 —— 客户端可修正的输入错误
    不该按服务端故障上报（如 [null,1] 的 int(None)、via_landmarks=[{}] 的 unhashable）。"""
    if not isinstance(groups_payload, list):
        raise ValueError("groups 应为场景组数组")
    groups: List[PassengerGroup] = []
    for item in groups_payload:
        if not isinstance(item, dict):
            raise ValueError("场景组应为 JSON 对象（{name, start, goal}）")
        missing = [key for key in ("name", "start", "goal") if item.get(key) is None]
        if missing:
            raise ValueError(f"场景组缺少必需字段: {'/'.join(missing)}")
        if not isinstance(item["name"], str) or not item["name"].strip():
            raise ValueError("场景组 name 应为非空字符串")
        for key in ("start", "goal"):
            coord = item[key]
            if not isinstance(coord, (list, tuple)) or len(coord) != 2:
                raise ValueError(f"场景组 {key} 应为 [x, y] 两项坐标")
            if any(
                el is None
                or isinstance(el, (dict, list, tuple, bool))
                or not isinstance(el, (int, float))
                or not math.isfinite(float(el))
                for el in coord
            ):
                raise ValueError(f"场景组 {key} 坐标两项都应为数值,不能为 null 或数组/对象")
        for key, default in (("release_time", 0), ("passengers", 10)):
            raw = item.get(key, default)
            if (
                raw is None
                or isinstance(raw, (dict, list, tuple, bool))
                or not isinstance(raw, (int, float))
                or not math.isfinite(float(raw))
            ):
                raise ValueError(f"场景组 {key} 应为数值,不能为 null 或数组/对象")
        via = item.get("via_landmarks", [])
        if not isinstance(via, (list, tuple)):
            raise ValueError("场景组 via_landmarks 应为地标名数组,不能为 null 或字符串")
        normalized_via: List[str] = []
        for element in via:
            if not isinstance(element, str) or not element.strip():
                raise ValueError("场景组 via_landmarks 元素应为非空字符串")
            normalized_via.append(element.strip())
        groups.append(
            PassengerGroup(
                name=item["name"].strip(),
                start=(int(item["start"][0]), int(item["start"][1])),
                goal=(int(item["goal"][0]), int(item["goal"][1])),
                via_landmarks=normalized_via,
                release_time=int(item.get("release_time", 0)),
                passengers=int(item.get("passengers", 10)),
            )
        )
    return groups


class ZhiShuXingWebService:
    def __init__(self) -> None:
        cfg.paths.ensure_runtime_dirs()
        self.output_dir = cfg.paths.outputs
        self.system = ZhiShuXingSystem()
        self.rl = MADDPGRuntime()
        self.default_nav = cfg.paths.navigation_config
        self.default_dataset = cfg.paths.configs / "sample_instruction_data.jsonl"
        self.loaded_navigation = ""
        # 多枢纽:当前激活枢纽 / 每枢纽导航图与 KB 缓存(切换不得串图/串库)
        self.active_hub = ""
        self.loaded_hub = ""
        self._hub_lock = threading.RLock()
        self._nav_cache: Dict[str, Tuple[str, NavigationAdapter]] = {}
        self._kb_cache: Dict[Tuple[str, Tuple[int, int]], TransferKB] = {}
        # /api/rl/rewards 渲染记忆化(ZX-09):指纹 -> 上次响应,只留最新一份
        self._rewards_cache: Dict[tuple, Dict[str, Any]] = {}
        # LLM 适配器生命周期:热同步/手动加载串行化;同步过之后 capabilities 以实际适配器为准
        self._llm_sync_lock = threading.RLock()
        self._llm_status_synced = False
        self._closed = False

        self._ensure_ready()
        self.kb = self.kb_for_hub(None)
        self.assistant = TransferAssistant(self, kb=self.kb)
        # 真实适配器的自动挂载由 cmd_serve 在真正起服务时调用(_autoload_real_llm);
        # 放在 __init__ 会让测试/脚本里 create_app 就读到真实密钥并发起网络调用,
        # 破坏「测试与 smoke 全程离线确定性」的约定。

    def _autoload_real_llm(self) -> None:
        """LLM 密钥已配置时自动挂载真实适配器 —— 不再要求每次重启后手动
        到对话面板点「加载模型」(此前密钥明明在、聊天却一直 Mock)。
        挂载失败(openai 未装/配置不完整)保持 Mock 并打印原因,降级可见。"""
        try:
            conf = cfg.siliconflow_config()
            if not conf["api_key"]:
                self._llm_status_synced = True
                print("[llm] 未配置 SILICONFLOW_API_KEY,对话走 Mock 模板(配置密钥后重启即自动启用真实模型)")
                return
            result = self.load_llm(model_id="", prefer_real=True)  # 空模型 ID → 回退 SILICONFLOW_MODEL
            if result.get("real_adapter_error"):
                print(f"[llm] 真实适配器自动挂载失败,保持 Mock:{result['real_adapter_error']}")
            else:
                print(f"[llm] 已自动挂载真实适配器:{result.get('model_id')} @ {result.get('base_url')}")
        except Exception as exc:  # 自动挂载绝不阻断服务启动
            self._llm_status_synced = True
            print(f"[llm] 真实适配器自动挂载异常,保持 Mock:{type(exc).__name__}: {exc}")

    def _registry(self) -> HubRegistry:
        """每次读取 configs/hubs.json（文件很小且可能被 hub-import --register 更新）。"""
        return load_registry()

    def _ensure_ready(self) -> None:
        if not self.loaded_navigation:
            registry = self._registry()
            self._activate_hub(registry.default_id, registry=registry)
            self.system.attach_llm(model_id="Qwen2.5-7B-Instruct")
            # 启动时即尝试加载 MADDPG 策略权重；无权重时自动回退启发式并在状态中注明
            self.rl.load_policy()

    # ------------------------------------------------------------ 多枢纽解析

    def resolve_hub(self, hub: Optional[str]) -> Optional[str]:
        """可选 hub 参数：None/空串=未指定；非字符串或未知枢纽抛 ValueError（路由 400）。"""
        if hub is None:
            return None
        if not isinstance(hub, str):
            raise ValueError("hub 应为字符串")
        if not hub.strip():
            return None
        return self._registry().require(hub.strip()).id

    def list_hubs(self) -> List[Dict[str, Any]]:
        """GET /api/hubs 的公开注册表字段列表（含 default 标记）。"""
        return self._registry().public_hubs()

    def _hub_adapter_locked(
        self,
        hub_id: str,
        registry: HubRegistry,
    ) -> Tuple[NavigationAdapter, Path, Any]:
        entry = registry.require(hub_id)
        path = registry.graph_path(entry)
        cached = self._nav_cache.get(entry.id)
        if cached is not None and cached[0] == str(path):
            return cached[1], path, entry
        adapter = NavigationAdapter()
        try:
            adapter.load_navigation(str(path))
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError(f"枢纽 {entry.id} 的导航图无法读取或格式非法") from None
        self._nav_cache[entry.id] = (str(path), adapter)
        return adapter, path, entry

    def _activate_hub(self, hub_id: str, registry: Optional[HubRegistry] = None) -> Tuple[NavigationAdapter, Path]:
        registry = registry or self._registry()
        with self._hub_lock:
            adapter, path, entry = self._hub_adapter_locked(hub_id, registry)
            self.system.navigation = adapter
            self.system.nav_map = adapter.map
            self.active_hub = entry.id
            self.loaded_hub = entry.id
            self.loaded_navigation = str(path)
            return adapter, path

    def navigation_for_hub(self, hub: Optional[str] = None) -> NavigationAdapter:
        """指定枢纽的独立 NavigationAdapter（请求级，不改变当前激活枢纽）。"""
        if hub is None:
            return self.system.navigation
        resolved = self.resolve_hub(hub)
        if resolved is None:
            return self.system.navigation
        registry = self._registry()
        with self._hub_lock:
            adapter, _, _ = self._hub_adapter_locked(resolved, registry)
            return adapter

    def nav_map_for_hub(self, hub: Optional[str] = None) -> Optional[NavigationMap]:
        if hub is None:
            return getattr(self.system, "nav_map", None)
        return self.navigation_for_hub(hub).map

    def kb_hub_for(self, hub: Optional[str] = None) -> str:
        """解析 hub → 语料 hub 键；未指定时跟随当前激活枢纽，自定义图回退默认枢纽。"""
        resolved: Optional[str]
        if hub is not None and isinstance(hub, str) and hub.strip():
            resolved = self.resolve_hub(hub)
        else:
            resolved = self.active_hub or None
        registry = self._registry()
        if resolved:
            entry = registry.get(resolved)
            if entry is not None:
                return entry.kb_hub
            return resolved
        return registry.default_hub.kb_hub

    @staticmethod
    def _corpus_signature() -> Tuple[int, int]:
        try:
            stat = cfg.paths.kb_corpus.stat()
            return (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return (0, 0)

    def kb_for_hub(self, hub: Optional[str] = None) -> TransferKB:
        """按枢纽缓存 KB 视图（语料更新自动失效）；各枢纽检索互不串库。"""
        kb_hub = self.kb_hub_for(hub)
        signature = self._corpus_signature()
        key = (kb_hub, signature)
        with self._hub_lock:
            kb = self._kb_cache.get(key)
            if kb is None:
                kb = TransferKB.load_for_hub(kb_hub, cfg.paths.kb_corpus)
                # 该 hub 只保留最新语料指纹的一份缓存
                self._kb_cache = {
                    cache_key: cached
                    for cache_key, cached in self._kb_cache.items()
                    if cache_key[0] != kb_hub
                }
                self._kb_cache[key] = kb
            self.kb = kb
            return kb

    # ------------------------------------------------------------ 导航

    @staticmethod
    def _navigation_payload(adapter: NavigationAdapter, file_path: str, hub_id: str) -> Dict[str, Any]:
        nav = adapter.map
        if nav is None:
            raise RuntimeError("请先加载导航图。")
        return {
            "width": nav.width,
            "height": nav.height,
            "blocked_count": len(nav.blocked),
            "landmarks": {k: list(v) for k, v in nav.landmarks.items()},
            "landmark_labels": {k: nav.landmark_label(k) for k in nav.landmarks},
            "cell_size_m": nav.cell_size_m,
            "hub": hub_id,
            "file": file_path,
        }

    def load_navigation(self, file_path: str, hub: Optional[str] = None) -> Dict[str, Any]:
        registry = self._registry()
        hub_id = self.resolve_hub(hub)
        if hub_id is not None:
            adapter, path = self._activate_hub(hub_id, registry=registry)
            return self._navigation_payload(adapter, str(path), hub_id)
        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("缺少 file_path")
        resolved_path = Path(file_path).resolve()
        matched = registry.find_by_graph_path(resolved_path)
        if matched is not None:
            adapter, path = self._activate_hub(matched.id, registry=registry)
            return self._navigation_payload(adapter, str(path), matched.id)
        # 自定义导航图:独立适配器,不污染各枢纽缓存
        adapter = NavigationAdapter()
        try:
            adapter.load_navigation(str(resolved_path))
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError("导航图文件无法读取或格式非法") from None
        with self._hub_lock:
            self.system.navigation = adapter
            self.system.nav_map = adapter.map
            self.active_hub = ""
            self.loaded_hub = ""
            self.loaded_navigation = str(resolved_path)
        return self._navigation_payload(adapter, str(resolved_path), "")

    def plan_path(
        self,
        start: List[int],
        goal: List[int],
        via: Optional[List[str]] = None,
        hub: Optional[str] = None,
    ) -> Dict[str, Any]:
        hub_id = self.resolve_hub(hub)
        navigation = self.navigation_for_hub(hub_id)
        if navigation.map is None:
            raise RuntimeError("请先加载导航图。")
        try:
            route = navigation.plan_landmark_path(
                start=(int(start[0]), int(start[1])),
                via=list(via or []),
                goal=(int(goal[0]), int(goal[1])),
            )
        except RuntimeError as exc:
            print(f"[navigation] 路径规划无解:{type(exc).__name__}")
            raise ValueError("枢纽内无可行路径，请检查起终点与途经点。") from None
        return {"length": len(route), "route": [list(p) for p in route], "hub": hub_id or self.active_hub}

    def grid(self) -> Dict[str, Any]:
        """完整导航网格（供前端 Canvas 渲染），含设施语义层与当前枢纽标签。"""
        nav_map = self.system.nav_map
        if nav_map is None:
            raise RuntimeError("请先加载导航图。")
        return {
            "width": nav_map.width,
            "height": nav_map.height,
            "blocked": [list(p) for p in nav_map.blocked],
            "landmarks": {k: list(v) for k, v in nav_map.landmarks.items()},
            "landmark_labels": {k: nav_map.landmark_label(k) for k in nav_map.landmarks},
            "cell_tags": {tag: [list(p) for p in cells] for tag, cells in nav_map.cell_tags.items()},
            "cell_size_m": nav_map.cell_size_m,
            "file": self.loaded_navigation,
            "hub": self.active_hub,
        }

    # ------------------------------------------------------------ LLM

    @staticmethod
    def _close_adapter(adapter: Any) -> None:
        close = getattr(adapter, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                print(f"[llm] 关闭旧适配器失败:{type(exc).__name__}")

    def load_llm(self, model_id: str, model_path: Optional[str] = None, prefer_real: bool = False) -> Dict[str, Any]:
        with self._llm_sync_lock:
            if prefer_real:
                adapter = SiliconFlowLLMAdapter()
                try:
                    result = adapter.load_model(model_id=model_id, model_path=model_path)
                except Exception as exc:
                    # 构造失败（无密钥/未装 openai/配置不可用）：旧适配器也一并释放，回退 Mock 并注明原因
                    self._close_adapter(adapter)
                    old = getattr(self.system, "llm", None)
                    self.system.llm = MockLLMAdapter()
                    self._close_adapter(old)
                    result = self.system.attach_llm(model_id=model_id, model_path=model_path)
                    result["real_adapter_error"] = sanitize_error_text(exc)
                    self._llm_status_synced = True
                    return result
                old = getattr(self.system, "llm", None)
                self.system.llm = adapter
                self._close_adapter(old)
                self._llm_status_synced = True
                return result
            result = self.system.attach_llm(model_id=model_id, model_path=model_path)
            self._llm_status_synced = True
            return result

    def sync_llm_from_settings(self, updates: Mapping[str, Any]) -> None:
        """POST /api/settings 保存后回调:SILICONFLOW_* 变化即重建/卸载真实 LLM 适配器。

        - 配了新密钥(或端点/模型/超时):重建真实适配器并 close 旧适配器释放 httpx client;
        - 构造失败:回退 Mock 并打印原因(降级可见),旧适配器同样释放,不保留旧密钥;
        - 清空密钥:切回 Mock 并 close 旧适配器。
        """
        if not any(key in LLM_SETTING_KEYS for key in updates):
            return
        with self._llm_sync_lock:
            conf = cfg.siliconflow_config()
            if not conf["api_key"]:
                old = getattr(self.system, "llm", None)
                self.system.llm = MockLLMAdapter()
                self._close_adapter(old)
                self._llm_status_synced = True
                print("[llm] SILICONFLOW_API_KEY 已清空,LLM 适配器切回 Mock 模板")
                return
            adapter = SiliconFlowLLMAdapter()
            try:
                adapter.load_model(model_id="", model_path=None)  # 空模型 ID → 回退 SILICONFLOW_MODEL
            except Exception as exc:
                self._close_adapter(adapter)
                old = getattr(self.system, "llm", None)
                self.system.llm = MockLLMAdapter()
                self._close_adapter(old)
                self._llm_status_synced = True
                print(f"[llm] 保存配置后重建真实适配器失败,回退 Mock:{type(exc).__name__}: {sanitize_error_text(exc)}")
                return
            old = getattr(self.system, "llm", None)
            self.system.llm = adapter
            self._close_adapter(old)
            self._llm_status_synced = True
            print(f"[llm] 配置已热同步:真实适配器 {adapter.model_id} @ {adapter.base_url}")

    def decorate_settings_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """让 /api/settings 的 capabilities 反映实际挂载的适配器状态(同步过才覆盖)."""
        if not self._llm_status_synced:
            return state
        adapter = getattr(getattr(self, "system", None), "llm", None)
        result = dict(state)
        caps = dict(state.get("capabilities") or {})
        caps["llm_real"] = adapter is not None and not bool(getattr(adapter, "mock", True))
        result["capabilities"] = caps
        return result

    def close(self) -> None:
        """关闭钩子:释放会话 SQLite 句柄与 LLM httpx 连接;幂等。"""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        assistant = getattr(self, "assistant", None)
        close_assistant = getattr(assistant, "close", None)
        if callable(close_assistant):
            try:
                close_assistant()
            except Exception as exc:
                print(f"[session] 关闭会话库失败:{type(exc).__name__}")
        adapter = getattr(getattr(self, "system", None), "llm", None)
        self._close_adapter(adapter)

    def shutdown(self) -> None:
        """close 的语义别名(应用/CLI 关闭钩子统一入口)。"""
        self.close()

    def fine_tune(self, dataset_path: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        validated_config = _ensure_config_object(config)
        if dataset_path is not None and not isinstance(dataset_path, str):
            raise ValueError("dataset_path 应为字符串")
        dataset = dataset_path or str(self.default_dataset)
        return self.system.fine_tune_llm(
            dataset_path=dataset, output_dir=str(self.output_dir), config=dict(validated_config)
        )

    def simulate_finetune_metrics(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = validate_finetune_metrics_config(config)
        epochs = params["epochs"]
        seed = params["seed"]
        result = reports.run_finetune_metrics_report(
            epochs=max(5, epochs),
            seed=seed,
        )
        data = reports.generate_finetune_metrics(
            epochs=max(5, epochs),
            seed=seed,
            monotonic=True,
        )
        return {
            # 模拟实验不冒充真实型号(ZX-11):型号名如实标注演示模拟
            "model_id": "demo-mock",
            "dataset": "爬取的小红书换乘语料（模拟）",
            "epochs": epochs,
            "seed": seed,
            "final": result["final"],
            "csv_url": f"/outputs/{Path(result['files'][1]).name}",
            "image_url": f"/outputs/{Path(result['files'][0]).name}",
            "series": {k: [round(float(v), 4) for v in data[k]] for k in ("epoch", "loss", "bleu4", "rouge1", "rougeL")},
        }

    # ------------------------------------------------------------ 可视化

    _OUTPUT_STEMS = ("zhishuxing_web_dashboard", "rl_guided_simulation", "rl_reward_curve_web")
    _OUTPUT_KEEP = 30  # 每个前缀保留的最近产物数

    def _request_output(self, stem: str) -> Path:
        """按请求生成不重名的产物路径(PERF-03):并发请求不再共用固定 PNG 互相覆盖。"""
        return self.output_dir / f"{stem}_{uuid.uuid4().hex[:8]}.png"

    def _sweep_outputs(self) -> None:
        """同前缀产物只留最近 N 张:UUID 化后防止 output_dir 无限增长;固定名历史产物不受影响。"""
        try:
            for stem in self._OUTPUT_STEMS:
                files = sorted(
                    self.output_dir.glob(f"{stem}*.png"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for stale in files[self._OUTPUT_KEEP:]:
                    stale.unlink(missing_ok=True)
        except OSError as exc:
            print(f"[outputs] 产物清扫失败(不影响本次响应):{type(exc).__name__}: {exc}")

    def run_dashboard(self, groups_payload: List[Dict[str, Any]], title: Optional[str] = None) -> Dict[str, Any]:
        groups = parse_groups(groups_payload)
        self._sweep_outputs()
        image_file = self._request_output("zhishuxing_web_dashboard")
        result = self.system.render_dashboard(groups=groups, output_png=str(image_file), title=title or "智枢星网页控制台")
        return {
            **result,
            "image_url": f"/outputs/{image_file.name}",
        }

    def run_existing_features(self) -> Dict[str, Any]:
        results = self.system.run_reports()
        files: List[str] = []
        for name, item in results.items():
            if item.get("ok"):
                files.extend(item.get("files", []))
        return {"count": len(files), "files": files, "reports": results}

    # ------------------------------------------------------------ MADDPG RL

    def rl_status(self) -> Dict[str, Any]:
        return self.rl.get_status()

    def rl_load_policy(self, checkpoint_dir: Optional[str] = None) -> Dict[str, Any]:
        """加载策略权重:checkpoint_dir 解析后必须位于 cfg.paths.model_dir 之内。

        越界(绝对路径逃逸、.. 穿越)抛 ValueError → 路由 400;缺省仍用默认模型目录。
        """
        if checkpoint_dir is not None and not isinstance(checkpoint_dir, str):
            raise ValueError("checkpoint_dir 应为字符串路径")
        target: Optional[str] = None
        if checkpoint_dir and checkpoint_dir.strip():
            base = cfg.paths.model_dir.resolve()
            raw = Path(checkpoint_dir.strip())
            candidate = (raw if raw.is_absolute() else base / raw).resolve()
            if candidate != base and base not in candidate.parents:
                raise ValueError("checkpoint_dir 必须位于模型目录 data/model 之内")
            target = str(candidate)
        return self.rl.load_policy(target)

    def rl_act(self, observations: List[List[float]]) -> Dict[str, Any]:
        if not observations:
            raise ValueError("缺少 observations")
        return self.rl.act(observations)

    def rl_rewards(self) -> Dict[str, Any]:
        # 数据指纹未变即复用上次响应(ZX-09):公开 GET 不再每次读全部 NPY 并重绘 PNG
        fingerprint = self.rl.reward_fingerprint()
        cached = self._rewards_cache.get(fingerprint)
        if cached is not None:
            return cached
        # 全量序列只加载一次:reward_series 的结果同时喂给渲染与响应体
        payload = self.rl.reward_series()
        rendered = self.rl.render_reward_curve(series_payload=payload)
        result: Dict[str, Any] = {
            "series_count": rendered["series_count"],
            "series": payload["series"],
        }
        if rendered.get("error"):
            result["error"] = rendered["error"]
        if rendered.get("image"):
            result["image_url"] = f"/outputs/{Path(rendered['image']).name}"
        self._rewards_cache = {fingerprint: result}   # 只留最新指纹,旧产物随训练推进自然淘汰
        return result

    def rl_simulate(
        self,
        groups_payload: Optional[List[Dict[str, Any]]] = None,
        config: Optional[Dict[str, Any]] = None,
        navigation: Optional[NavigationAdapter] = None,
    ) -> Dict[str, Any]:
        if groups_payload is not None and not isinstance(groups_payload, list):
            raise ValueError("groups 应为场景组数组")
        payload = groups_payload if groups_payload else self.default_groups()
        groups = parse_groups(payload)
        params = validate_simulate_config(config)
        active_navigation = navigation or self.system.navigation

        self._sweep_outputs()
        image_file = self._request_output("rl_guided_simulation")
        result = self.rl.run_guided_simulation(
            navigation=active_navigation,
            groups=groups,
            output_png=str(image_file),
            title=params["title"],
            seed=params["seed"],
            max_steps=params["max_steps"],
            agents_per_group=params["agents_per_group"],
        )
        return {
            **result,
            "image_url": f"/outputs/{image_file.name}",
        }

    # ------------------------------------------------------------ 真实路线规划

    @staticmethod
    def _via_landmarks_for(question: str, nav_map: NavigationMap) -> List[str]:
        """明确提及安检 → 硬必经地标（按当前枢纽别名表解析,缺省回退历史地标名）。"""
        if "备用安检" in question:
            resolved = nav_map.resolve_landmark_name("备用安检")
            if resolved is None and "security_backup" in nav_map.landmarks:
                resolved = "security_backup"
            if resolved is None:
                raise ValueError("当前枢纽导航图未配置「备用安检」地标，无法规划经备用安检路线")
            return [resolved]
        if "安检" in question:
            resolved = nav_map.resolve_landmark_name("安检")
            if resolved is None and "security" in nav_map.landmarks:
                resolved = "security"
            if resolved is None:
                raise ValueError("当前枢纽导航图未配置「安检」地标，无法规划经安检路线")
            return [resolved]
        return []

    def plan_route(
        self,
        question: str,
        engine: str = "amap",
        prefs: Optional[Dict[str, Any]] = None,
        hub: Optional[str] = None,
    ) -> Dict[str, Any]:
        """engine=amap：高德真实路线；engine=hub：枢纽内偏好感知 A* + RL 引导仿真。

        两引擎都会解析需求档案(prefs.note 自由文本 + 结构化开关),档案随结果返回供前端展示。
        hub 可选：不传时用当前激活导航图（与改前单枢纽行为一致）；传则只对本次请求生效。
        """
        hub_id = self.resolve_hub(hub)
        profile = profile_from_api_prefs(prefs, self.system.llm)
        if engine == "amap":
            result = amap_plan_route(question, prefs=prefs)
            result["profile"] = profile.to_payload()
            if not profile.is_empty():
                result.setdefault("tips", []).append(
                    f"已按需求「{profile.summary()}」优化建议;市内段以高德策略为准,站内设施请跟随站内指引。"
                )
            return result

        # hub 引擎:解析"从X到Y"中的地标并做偏好感知规划
        from ..planning.amap import extract_od_locally

        od = extract_od_locally(question)
        navigation = self.navigation_for_hub(hub_id)
        nav_map: Optional[NavigationMap] = navigation.map
        if nav_map is None:
            raise RuntimeError("请先加载导航图。")

        start = resolve_hub_landmark(od.get("origin_text", ""), nav_map)
        goal = resolve_hub_landmark(od.get("destination_text", ""), nav_map)
        if start is None or goal is None:
            raise ValueError("无法在枢纽导航图中识别起终点地标,可用地标: " + ", ".join(nav_map.landmarks))

        # 明确提及安检 → 硬必经;与软必经/硬约束放宽统一走 plan_with_preferences,
        # notes / soft_via / degraded / tags_on_path 对 via 分支同样回填（不再绕过偏好规划）
        via = self._via_landmarks_for(question, nav_map)
        cost_spec = profile.to_cost_spec()
        try:
            plan = navigation.plan_with_preferences(start, goal, cost_spec, via=via)
        except ValueError:
            raise
        except RuntimeError as exc:
            print(f"[plan] 枢纽内无可行路径:{type(exc).__name__}")
            raise ValueError("枢纽内无可行路径，请调整起终点或偏好约束后重试。") from None

        sim = self.rl_simulate(
            groups_payload=[
                {
                    "name": f"{od.get('origin_text', '')}->{od.get('destination_text', '')}",
                    "start": list(start),
                    "goal": list(goal),
                    "via_landmarks": via,
                    "release_time": 0,
                    "passengers": 10,
                }
            ],
            config={"agents_per_group": 4, "max_steps": 200},
            navigation=navigation,
        )

        details = [f"枢纽内路径:约 {plan['meters']} 米({plan['length']} 格)"]
        if not profile.is_empty():
            details.append(f"需求理解:{profile.summary()}")
        details.extend(plan.get("notes", []))
        facility_bits = [
            f"{TAG_LABELS.get(tag, tag)}×{count}" for tag, count in plan.get("tags_on_path", {}).items()
        ]
        if facility_bits:
            details.append("路径经过设施:" + "、".join(facility_bits))
        via_label = "、".join(nav_map.landmark_label(v) for v in via) if via else "无"
        details.append(f"途经点:{via_label}")
        details.append(f"RL 策略:{sim.get('policy_source')}")

        tips = ["请跟随站内引导标识与电子屏指引前往目标检票口。"]
        if plan.get("degraded"):
            tips.append("您的通行约束较严格,已自动放宽规划,请注意脚下设施类型。")

        return {
            "engine": "hub",
            "hub": hub_id or self.active_hub,
            "od_source": "landmark",
            "origin_text": od.get("origin_text", ""),
            "destination_text": od.get("destination_text", ""),
            "route": plan["route"],
            "length": plan["length"],
            "meters": plan["meters"],
            "tags_on_path": plan.get("tags_on_path", {}),
            "soft_via": plan.get("soft_via", {}),
            "degraded": bool(plan.get("degraded")),
            "notes": list(plan.get("notes", [])),
            "simulation": sim,
            "profile": profile.to_payload(),
            "details": details,
            "tips": tips,
        }

    # ------------------------------------------------------------ 对话式换乘助手

    def chat(
        self,
        message: str,
        session_id: Optional[str] = None,
        prefs: Optional[Dict[str, Any]] = None,
        hub: Optional[str] = None,
    ) -> Dict[str, Any]:
        hub_id = self.resolve_hub(hub)
        return self.assistant.handle(message, session_id=session_id, prefs=prefs, hub=hub_id)

    def chat_reset(self, session_id: str) -> Dict[str, Any]:
        return self.assistant.reset(session_id)

    # ------------------------------------------------------------ 场景

    def default_groups(self) -> List[Dict[str, Any]]:
        """configs/scenarios.json 的三组演示场景（坐标已解析）。"""
        nav_map = self.system.nav_map
        resolved = resolve_groups(load_scenarios(), nav_map)
        return [group.to_payload() for group in resolved]
