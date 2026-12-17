"""对话式换乘助手:需求档案 → 偏好规划 → 站内经验检索 → 个性化引导合成。

编排流程(Mock 与真实 LLM 均可完整运行):
1. parse_preferences 解析本轮消息(与会话档案增量合并);
2. 起终点命中枢纽地标 → 枢纽内偏好规划(加权 A* + 软必经点);否则走高德引擎
   (委托 service.plan_route,内部含 LLM/正则 OD 提取);
3. TransferKB 检索 top-k 站内换乘经验;
4. 真实 LLM 用 chat 合成个性化回答(为什么这样走符合需求);Mock 模式用确定性
   模板拼接,保证无密钥时离线演示闭环。

会话状态(历史/需求档案)内存为第一层,SQLite 写穿持久化:进程重启后按
session_id 主键恢复单条会话;超过 30 天未活跃的会话在服务启动时清理一次,
长驻期间由写入路径低频机会式再清(见 session_store.PURGE_EVERY_N_SAVES);
内存侧会话按 LRU 容量上限(SESSION_CAPACITY)淘汰,不再无界增长。
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.hubs import DEFAULT_HUB_ID
from ..core.navigation import NavigationMap, TAG_LABELS, resolve_hub_landmark
from ..planning.amap import extract_od_locally, sanitize_error_text
from .kb import TransferKB
from .actions import action_envelope_instructions, match_tab_intent, parse_action_envelope
from .profile import PassengerProfile, profile_from_api_prefs

HISTORY_LIMIT = 12  # 会话保留的最近消息条数(一问一答各算一条)
# 内存会话容量上限(LRU):命中即常驻的 _sessions 不能随新 session_id 无界增长直到重启;
# 超限按最近活跃淘汰,被淘汰会话已写穿 SQLite,再次到访按主键恢复,行为不变
SESSION_CAPACITY = 512
# 单会话锁分段数:同一 session_id 始终命中同一把锁,会话读写串行;会话锁数量有界
_SESSION_LOCK_STRIPES = 64
# 高德链路降级固定文案:绝不拼接上游异常原文(原文可能带 URL query / 密钥参数)
AMAP_FALLBACK_ERROR = "实时路线获取失败（未配置高德密钥或网络暂不可用），请稍后重试或按站内指引前行。"
# 枢纽内链路降级固定文案:导航图缺失/损坏或约束下无可行路径时使用(绝不回退到其他枢纽的图)
HUB_FALLBACK_ERROR = "枢纽内路线暂时无法规划（导航图不可用或当前约束下无可达路径），请稍后重试或按站内指引前行。"
_FALLBACK_ERRORS = (AMAP_FALLBACK_ERROR, HUB_FALLBACK_ERROR)


def _safe_fallback_error(error: Any) -> str:
    """只允许白名单里的固定降级文案进入 route_error/reply,杜绝异常原文透传。"""
    return error if error in _FALLBACK_ERRORS else AMAP_FALLBACK_ERROR

SYNTHESIS_SYSTEM_PROMPT = (
    "你是大型综合交通枢纽的智慧换乘引导助手「智枢星」,真正懂乘客。"
    "根据乘客需求档案、已规划路线与站内换乘经验,用简明中文回答:"
    "1)先用一句话回应乘客的核心需求;"
    "2)分步说明怎么走,内容与给定路线详情一致,不要编造路线外设施;"
    "3)点明为什么这样走符合 TA 的需求(优先直梯/途经卫生间/少走路/避开拥挤等);"
    "4)引用站内经验时注明来源标题;"
    "5)没有可用路线时,说明缺什么信息并给出可行建议。"
)


class TransferAssistant:
    """无状态服务类:依赖 service 提供导航适配器、LLM 适配器与高德规划。"""

    def __init__(self, service: Any, kb: Optional[TransferKB] = None,
                 db_path: Optional[Path] = None) -> None:
        self._service = service
        self._kb = kb or TransferKB.empty()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        # LRU 记账:session_id -> 最近活跃时刻(monotonic),容量淘汰只看它,不污染会话本体
        self._touched: Dict[str, float] = {}
        # 会话表锁 + 单会话读写锁分段(waitress 多线程下保护 map/LRU 与同会话合并/落库)
        self._lock = threading.RLock()
        self._session_locks = [threading.RLock() for _ in range(_SESSION_LOCK_STRIPES)]
        self._closed = False
        # 会话持久化:内存仍是第一读写层;SQLite 写穿,重启后按主键恢复(见 session_store)
        from .. import config as _cfg
        from .session_store import SessionStore

        self._store = SessionStore(db_path or _cfg.paths.runs_dir / "sessions.db")
        # 服务启动即清理一次过期会话(30 天 TTL):兑现 session_store docstring 的承诺,
        # 防长驻进程里过期会话只增不减(PERF-01)
        try:
            removed = self._store.purge_expired()
            if removed:
                print(f"[session] 启动清理过期会话 {removed} 条")
        except Exception as exc:
            print(f"[session] 过期会话清理失败(不影响服务启动):{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ 对外接口

    def _lock_for(self, session_key: str) -> threading.RLock:
        return self._session_locks[hash(session_key) % len(self._session_locks)]

    def close(self) -> None:
        """关闭会话库句柄(接入 service/app 关闭钩子);幂等。"""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self._store.close()
        except Exception as exc:
            print(f"[session] 关闭会话库失败:{type(exc).__name__}: {exc}")

    def reset(self, session_id: str) -> Dict[str, Any]:
        sid = session_id or ""
        with self._lock_for(sid):
            with self._lock:
                self._sessions.pop(sid, None)
                self._touched.pop(sid, None)
            try:
                self._store.delete(sid)
            except Exception as exc:
                print(f"[session] 会话删除失败:{type(exc).__name__}: {exc}")
        return {"session_id": session_id, "reset": True}

    def _get_or_restore_session(self, session_key: str, can_restore: bool) -> Dict[str, Any]:
        """调用方持有单会话锁;会话表读写由 self._lock 保护。"""
        with self._lock:
            session = self._sessions.get(session_key)
            if session is not None:
                self._touch_session(session_key)
                return session
        if can_restore:
            try:
                # 重启恢复:按主键只取这一条会话(PERF-01——不再整表 load_missing 回填)
                restored = self._store.load(session_key)
            except Exception as exc:
                print(f"[session] 会话恢复失败(仅影响重启恢复):{type(exc).__name__}: {exc}")
                restored = None
            if isinstance(restored, dict):
                with self._lock:
                    session = self._sessions.get(session_key)
                    if session is None:
                        self._sessions[session_key] = restored
                        session = restored
                    self._touch_session(session_key)
                    return session
        with self._lock:
            session = self._sessions.get(session_key)
            if session is None:
                session = {"history": [], "profile": None}
                self._sessions[session_key] = session
            self._touch_session(session_key)
            return session

    def handle(
        self,
        message: str,
        session_id: Optional[str] = None,
        prefs: Optional[Dict[str, Any]] = None,
        hub: Optional[str] = None,
    ) -> Dict[str, Any]:
        message = (message or "").strip()
        if not message:
            raise ValueError("缺少 message")
        if hub is not None and not isinstance(hub, str):
            raise ValueError("hub 应为字符串")
        hub_id = hub.strip() if isinstance(hub, str) and hub.strip() else None

        session_key = session_id or uuid.uuid4().hex[:12]
        with self._lock_for(session_key):
            return self._handle_locked(session_key, message, prefs, can_restore=bool(session_id), hub=hub_id)

    def _handle_locked(
        self,
        session_key: str,
        message: str,
        prefs: Optional[Dict[str, Any]],
        can_restore: bool,
        hub: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self._get_or_restore_session(session_key, can_restore)

        # 会话级 hub 记忆:显式 hub 写入会话;后续同会话不传 hub 时沿用记忆。
        # 记忆中的 hub 若已从注册表移除,清掉记忆并回退当前激活/默认枢纽(不把旧请求错配到新图)。
        effective_hub: Optional[str] = None
        if hub is not None:
            effective_hub = hub
            session["hub"] = hub
        else:
            remembered = session.get("hub")
            if isinstance(remembered, str) and remembered.strip():
                remembered = remembered.strip()
                validator = getattr(self._service, "resolve_hub", None)
                if callable(validator):
                    try:
                        resolved = validator(remembered)
                    except ValueError as exc:
                        print(
                            f"[hub] 会话记忆枢纽已失效,清除记忆并回退默认:{remembered}"
                            f"({type(exc).__name__})"
                        )
                        session.pop("hub", None)
                        resolved = None
                    if resolved:
                        effective_hub = resolved
                    elif "hub" in session:
                        session.pop("hub", None)
                else:
                    effective_hub = remembered
        display_hub = self._display_hub(effective_hub)

        # 动作短路:"打开/切换 XX 板块"这类明确指令不经 LLM 直接下发动作
        # (离线确定性,与「LLM 只有增强、必须可降级」口径一致)
        intent = match_tab_intent(message)
        if intent:
            tab, label = intent
            return {
                "session_id": session_key,
                "reply": f"已为你打开「{label}」。",
                "profile": None,
                "engine": None,
                "hub": display_hub,
                "kb_refs": [],
                "action": {"type": "switch_tab", "tab": tab},
            }

        adapter = self._llm_adapter()
        profile = profile_from_api_prefs(prefs, adapter, extra_text=message)
        stored_profile = session.get("profile")
        if isinstance(stored_profile, PassengerProfile):
            profile = stored_profile.merge(profile)
        elif stored_profile is not None:
            # 从 SQLite 恢复的档案是序列化 dict:统一走 from_dict;历史损坏/旧 repr 字符串
            # 解析失败按无档案处理并留痕,不阻断本轮对话
            try:
                stored = PassengerProfile.from_dict(stored_profile)
                profile = stored.merge(profile)
            except (TypeError, ValueError) as exc:
                print(f"[profile] 存量乘客档案恢复失败,按无档案处理:{type(exc).__name__}: {exc}")
        session["profile"] = profile

        route_payload: Dict[str, Any] = {}
        engine: Optional[str] = None
        nav_map: Optional[NavigationMap] = None
        navigation: Any = None
        hub_unavailable = False
        if effective_hub is not None:
            try:
                nav_map = self._nav_map(effective_hub)
                navigation = self._navigation_for(effective_hub)
                if nav_map is None or navigation is None:
                    raise RuntimeError("导航图未加载")
            except Exception as exc:
                # 显式/会话指定的枢纽导航图不可用(缺失/损坏/已移除):绝不吞异常回退到
                # 当前激活枢纽的图,否则会把别的枢纽路线冒充成本枢纽结果;固定文案降级
                print(
                    f"[hub] 枢纽导航图不可用:{effective_hub}:"
                    f"{type(exc).__name__}: {sanitize_error_text(exc)}"
                )
                hub_unavailable = True
                nav_map = None
                navigation = None
        else:
            nav_map = self._nav_map(None)
            navigation = self._navigation_for(None)

        if hub_unavailable:
            engine = "hub"
            route_payload = {"error": HUB_FALLBACK_ERROR, "engine": "hub", "hub": display_hub}
        else:
            od = extract_od_locally(message)
            origin_point = resolve_hub_landmark(od.get("origin_text", ""), nav_map) if nav_map else None
            goal_point = resolve_hub_landmark(od.get("destination_text", ""), nav_map) if nav_map else None
            od_ready = od.get("origin_text") not in ("当前位置",) and od.get("destination_text") not in ("目的地",)

            if origin_point and goal_point:
                engine = "hub"
                route_payload = self._plan_hub(
                    nav_map,
                    profile,
                    origin_point,
                    goal_point,
                    od,
                    effective_hub,
                    navigation=navigation,
                )
            elif od_ready:
                engine = "amap"
                route_payload = self._plan_amap(message, prefs)
            else:
                # 起终点不完整(如"我有点赶时间"):本轮只更新需求档案,引导乘客补充 OD
                engine = None
                route_payload = {
                    "incomplete_od": True,
                    "origin_text": od.get("origin_text", ""),
                    "destination_text": od.get("destination_text", ""),
                }

        kb_refs = self._search_kb(message, effective_hub)
        reply = self._synthesize(message, profile, route_payload, kb_refs, session)

        session["history"].append({"role": "user", "content": message})
        session["history"].append({"role": "assistant", "content": reply})
        session["history"] = session["history"][-HISTORY_LIMIT:]

        payload: Dict[str, Any] = {
            "session_id": session_key,
            "reply": reply,
            "profile": profile.to_payload(),
            "engine": engine,
            "hub": display_hub,
            "kb_refs": kb_refs,
        }
        if route_payload.get("error"):
            # 对外只暴露白名单固定降级文案,上游异常原文绝不进入 route_error / reply
            payload["route_error"] = _safe_fallback_error(route_payload.get("error"))
        elif route_payload.get("incomplete_od"):
            payload["od_incomplete"] = True
        elif route_payload:
            payload["route"] = route_payload
        if session.get("real_adapter_error"):
            # 与 load_llm 的 real_adapter_error 同口径:降级可用,但失败原因必须可见
            payload["real_adapter_error"] = session["real_adapter_error"]
        pending = session.pop("pending_action", None)
        if pending:
            payload["action"] = pending   # MCP 式工具调用:前端按 type 执行(如 switch_tab)
        try:
            self._store.save(session_key, session)   # 写穿:重启后可恢复
        except Exception as exc:                      # 持久化失败不阻断对话
            print(f"[session] 会话落库失败(仅影响重启恢复):{type(exc).__name__}: {exc}")
        return payload

    # ------------------------------------------------------------ 会话容量(LRU)

    def _touch_session(self, session_key: str) -> None:
        """记录活跃时刻;超 SESSION_CAPACITY 时按最近活跃淘汰最久不动者。

        被淘汰会话此前已写穿 SQLite,再次到访走 handle 的主键 load 恢复,合法会话行为不变。
        由 self._lock(RLock)保护,可重入调用。
        """
        with self._lock:
            self._touched[session_key] = time.monotonic()
            overflow = len(self._sessions) - SESSION_CAPACITY
            if overflow <= 0:
                return
            for sid in sorted(self._touched, key=self._touched.__getitem__)[:overflow]:
                self._sessions.pop(sid, None)
                self._touched.pop(sid, None)

    # ------------------------------------------------------------ 各环节实现

    def _llm_adapter(self) -> Any:
        system = getattr(self._service, "system", None)
        return getattr(system, "llm", None)

    def _display_hub(self, hub: Optional[str]) -> str:
        """响应里展示的当前枢纽：显式/会话 hub → 服务当前激活枢纽 → 默认枢纽。"""
        if hub:
            return hub
        active = getattr(self._service, "active_hub", None)
        if isinstance(active, str) and active:
            return active
        return DEFAULT_HUB_ID

    def _nav_map(self, hub: Optional[str] = None) -> Optional[NavigationMap]:
        """hub 为 None 时取当前激活枢纽图;hub 非空时只查该枢纽,异常直接上抛不回退。"""
        if hub is None:
            system = getattr(self._service, "system", None)
            return getattr(system, "nav_map", None)
        getter = getattr(self._service, "nav_map_for_hub", None)
        if callable(getter):
            return getter(hub)
        return None

    def _navigation_for(self, hub: Optional[str] = None) -> Any:
        """hub 为 None 时取当前激活导航适配器;hub 非空时只查该枢纽,异常直接上抛不回退。"""
        if hub is None:
            system = getattr(self._service, "system", None)
            return getattr(system, "navigation", None)
        getter = getattr(self._service, "navigation_for_hub", None)
        if callable(getter):
            return getter(hub)
        return None

    def _plan_hub(
        self,
        nav_map: NavigationMap,
        profile: PassengerProfile,
        origin_point,
        goal_point,
        od: Dict[str, str],
        hub: Optional[str] = None,
        navigation: Any = None,
    ) -> Dict[str, Any]:
        if navigation is None:
            navigation = self._navigation_for(hub)
        if navigation is None:
            return {"error": HUB_FALLBACK_ERROR, "engine": "hub", "hub": self._display_hub(hub)}
        try:
            plan = navigation.plan_with_preferences(origin_point, goal_point, profile.to_cost_spec())
        except (RuntimeError, ValueError) as exc:
            # 无可行路径/导航图异常:对话不 500,固定文案降级(原文只进脱敏日志)
            print(f"[hub] 枢纽内路线规划失败:{type(exc).__name__}: {sanitize_error_text(exc)}")
            return {"error": HUB_FALLBACK_ERROR, "engine": "hub", "hub": self._display_hub(hub)}
        details = [f"枢纽内步行约 {plan['meters']} 米({plan['length']} 格)"]
        details.extend(plan["notes"])
        facility_bits = [
            f"{TAG_LABELS.get(tag, tag)}×{count}"
            for tag, count in plan["tags_on_path"].items()
        ]
        if facility_bits:
            details.append("路径经过设施:" + "、".join(facility_bits))
        if plan["soft_via"].get("landmark"):
            status = "已纳入" if plan["soft_via"].get("accepted") else "未纳入"
            details.append(
                f"{nav_map.landmark_label(plan['soft_via']['landmark'])}:{status}路线"
            )

        tips = ["请跟随站内引导标识与电子屏指引前往目标检票口。"]
        if plan.get("degraded"):
            tips.append("您的通行约束较严格,已自动放宽规划,请注意脚下设施类型。")
        return {
            "engine": "hub",
            "hub": self._display_hub(hub),
            "od_source": "landmark",
            "origin_text": od.get("origin_text", ""),
            "destination_text": od.get("destination_text", ""),
            "route": plan["route"],
            "length": plan["length"],
            "meters": plan["meters"],
            "details": details,
            "tips": tips,
            "tags_on_path": plan["tags_on_path"],
            "soft_via": plan["soft_via"],
            "degraded": bool(plan.get("degraded")),
            "notes": list(plan.get("notes", [])),
        }

    def _plan_amap(self, message: str, prefs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            return dict(self._service.plan_route(question=message, engine="amap", prefs=prefs or {}))
        except Exception as exc:  # 无高德 Key/网络失败时仍要给出可用的对话回答
            # 上游异常原文可能含 URL query / key 参数:脱敏后只进服务端日志,对外固定文案
            print(f"[amap] 实时路线获取失败:{type(exc).__name__}: {sanitize_error_text(exc)}")
            return {"error": AMAP_FALLBACK_ERROR}

    def _search_kb(self, message: str, hub: Optional[str] = None) -> List[Dict[str, Any]]:
        refs: List[Dict[str, Any]] = []
        kb = self._kb
        getter = getattr(self._service, "kb_for_hub", None)
        if callable(getter):
            try:
                candidate = getter(hub)
            except Exception as exc:
                # 显式/会话 hub 的语料加载失败时不回退到其他枢纽/初始 KB,直接不给引用
                if hub is not None:
                    print(f"[kb] 枢纽语料不可用:{hub}:{type(exc).__name__}")
                    return refs
                candidate = None
            if candidate is not None:
                kb = candidate
        if len(kb) == 0:
            return refs
        kb_hub: Optional[str] = None
        hub_getter = getattr(self._service, "kb_hub_for", None)
        if callable(hub_getter):
            try:
                kb_hub = hub_getter(hub)
            except Exception:
                kb_hub = None
        if not kb_hub:
            kb_hub = hub or self._display_hub(hub)
        try:
            for hit in kb.search(message, hub=kb_hub, top_k=3):
                refs.append(
                    {
                        "title": hit["doc"].get("title", ""),
                        "source": hit["doc"].get("source", ""),
                        "score": round(float(hit["score"]), 3),
                    }
                )
        except Exception:
            return []
        return refs

    def _synthesize(
        self,
        message: str,
        profile: PassengerProfile,
        route_payload: Dict[str, Any],
        kb_refs: List[Dict[str, Any]],
        session: Dict[str, Any],
    ) -> str:
        adapter = self._llm_adapter()
        if adapter is not None and not getattr(adapter, "mock", False):
            try:
                user_prompt = (
                    f"乘客需求档案:{profile.summary()}\n"
                    f"已规划路线:{self._format_route_for_prompt(route_payload)}\n"
                    f"站内经验参考:{self._format_kb_for_prompt(kb_refs)}\n"
                    f"最近对话:{self._format_history(session.get('history', []))}\n"
                    f"乘客最新消息:{message}"
                )
                reply = adapter.chat(
                    [
                        {"role": "system",
                         "content": SYNTHESIS_SYSTEM_PROMPT + "\n" + action_envelope_instructions()},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.5,
                    max_tokens=600,
                )
                if reply and reply.strip():
                    session.pop("real_adapter_error", None)  # 本轮成功,清掉上一轮的失败记录
                    say, action = parse_action_envelope(reply.strip())
                    if action:
                        session["pending_action"] = action   # 交给 handle 组装 payload
                    return say.strip() or reply.strip()
            except Exception as exc:  # 真实 LLM 失败:降级模板保证对话不中断,但失败必须可见
                session["real_adapter_error"] = sanitize_error_text(f"{type(exc).__name__}: {exc}")
        return self._template_reply(profile, route_payload, kb_refs)

    def _format_route_for_prompt(self, route_payload: Dict[str, Any]) -> str:
        if not route_payload:
            return "无"
        if route_payload.get("incomplete_od"):
            return "乘客未给出完整起终点,请先确认需求并引导补充(如'从A口到地铁闸机')"
        if route_payload.get("error"):
            return f"获取失败:{_safe_fallback_error(route_payload.get('error'))}"
        lines = [f"引擎={route_payload.get('engine', '')}"]
        lines.extend(str(item) for item in route_payload.get("details", [])[:8])
        tips = route_payload.get("tips") or []
        lines.extend(f"提示:{tip}" for tip in tips[:4])
        return " | ".join(lines)

    @staticmethod
    def _format_kb_for_prompt(kb_refs: List[Dict[str, Any]]) -> str:
        if not kb_refs:
            return "无"
        return " ;".join(f"《{ref['title']}》(来源:{ref['source']})" for ref in kb_refs)

    @staticmethod
    def _format_history(history: List[Dict[str, Any]]) -> str:
        if not history:
            return "无"
        parts = []
        for item in history[-6:]:
            role = "乘客" if item["role"] == "user" else "助手"
            content = str(item["content"])[:80]
            parts.append(f"{role}:{content}")
        return " / ".join(parts)

    def _template_reply(
        self,
        profile: PassengerProfile,
        route_payload: Dict[str, Any],
        kb_refs: List[Dict[str, Any]],
    ) -> str:
        """Mock/降级模板:确定性输出,完整演示"理解需求 → 路线 → 经验引用"闭环。"""
        lines: List[str] = []
        if profile.is_empty():
            lines.append("好的,我来帮您规划换乘。")
        else:
            lines.append(f"已理解您的需求:{profile.summary()}。")

        if route_payload.get("incomplete_od"):
            lines.append("还差一点信息:请告诉我从哪儿出发、要到哪儿(比如「从A口到地铁闸机」),我就能给出完整路线。")
        elif route_payload.get("error"):
            fallback = _safe_fallback_error(route_payload.get("error"))
            lines.append(f"暂时拿不到实时路线（{fallback}）；建议先在站内引导屏确认目标方向。")
        elif route_payload:
            for detail in route_payload.get("details", [])[:6]:
                lines.append(str(detail))
            for tip in route_payload.get("tips", [])[:3]:
                lines.append(f"提示:{tip}")

        if kb_refs:
            titles = "、".join(f"《{ref['title']}》" for ref in kb_refs)
            lines.append(f"参考站内经验:{titles}。")
        lines.append("(当前为本地模板模式:未配置密钥,或真实模型本轮调用失败 —— 原因见对话引擎面板/响应 real_adapter_error。)")
        return "\n".join(lines)
