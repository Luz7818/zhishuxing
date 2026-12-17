"""Flask 应用工厂与全部 API 路由。

端点契约与历史版本一致（含 RL 端点），新增：
- POST /api/plan：真实路线规划（engine=amap 高德 / engine=hub 枢纽内 A*+RL）
- GET  /mobile 与 /mobile/<path>：同源服务移动端 PWA（免 CORS、便于 SW 注册）
- GET/POST /api/settings：查看与保存本地 .env 密钥配置（写接口仅限本机）
- GET  /admin/login、POST /api/admin/login|logout：管理端会话（设置 ADMIN_PASSWORD 后启用，
  只锁管理动作端点；乘客端点与 /mobile 不受影响）
"""

from __future__ import annotations

import atexit
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, current_app, jsonify, make_response, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from .. import config as cfg
from .. import settings as settings_store
from . import auth as admin_auth
from .service import ZhiShuXingWebService

# 管理动作端点（全部为 POST）：启用鉴权后需要管理员会话。其余端点属公开域
# （乘客对话/规划、/mobile PWA、演示只读），保持历史行为不变。
ADMIN_POST_PATHS = frozenset(
    {
        "/api/navigation/load",
        "/api/llm/load",
        "/api/llm/fine_tune",
        "/api/llm/simulate_metrics",
        "/api/rl/load_policy",
        "/api/rl/simulate",
        "/api/dashboard/run",
        "/api/features/run_existing",
        "/api/settings",  # 叠加在既有 loopback / settings_writable 双闸之上
    }
)


# ------------------------------------------------------------ 请求体统一校验助手(3.0.0)
# 客户端可修正的非法输入一律在路由层抛 ValueError → {ok:false,error} 400，
# 不让 AttributeError/TypeError/IndexError 落进 fail() 的 500 分支。


def json_object_body() -> Dict[str, Any]:
    """读取 JSON 请求体并校验为对象。

    空请求体按 ``{}`` 处理（兼容无 body 的 POST，由各端点报缺字段）；
    非对象 JSON（数组/字符串/数字/null）或无法解析的文本一律 ValueError。
    """
    raw_text = request.get_data(cache=True, as_text=True)
    if not raw_text or not raw_text.strip():
        return {}
    payload = request.get_json(force=True, silent=True)
    if not isinstance(payload, dict):
        raise ValueError("请求体应为 JSON 对象")
    return payload


def string_field(
    payload: Dict[str, Any],
    key: str,
    *,
    required: bool = False,
    default: str = "",
    max_len: Optional[int] = None,
) -> str:
    raw = payload.get(key)
    if raw is None:
        if required:
            raise ValueError(f"缺少 {key}")
        return default
    if not isinstance(raw, str):
        raise ValueError(f"{key} 应为字符串")
    text = raw.strip()
    if required and not text:
        raise ValueError(f"缺少 {key}")
    if max_len is not None and len(text) > max_len:
        raise ValueError(f"{key} 超过 {max_len} 字符上限")
    return text


def optional_string_field(
    payload: Dict[str, Any],
    key: str,
    *,
    max_len: Optional[int] = None,
) -> Optional[str]:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} 应为字符串")
    if max_len is not None and len(value) > max_len:
        raise ValueError(f"{key} 超过 {max_len} 字符上限")
    return value


def optional_prefs(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    prefs = payload.get("prefs")
    if prefs is None:
        return None  # 显式 null 视同未携带(历史行为不变)
    if not isinstance(prefs, dict):
        raise ValueError('prefs 应为 JSON 对象（如 {"note": "行李多"}）')
    return prefs


def optional_hub(payload: Dict[str, Any]) -> Optional[str]:
    if "hub" not in payload or payload["hub"] is None:
        return None
    hub = payload["hub"]
    if not isinstance(hub, str):
        raise ValueError("hub 应为字符串")
    hub = hub.strip()
    return hub or None


def parse_coord_field(value: Any, field_name: str) -> List[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} 应为 [x, y] 两项坐标")
    parsed: List[int] = []
    for axis in value:
        if isinstance(axis, bool) or not isinstance(axis, (int, float)):
            raise ValueError(f"{field_name} 坐标两项都应为数值")
        if not math.isfinite(float(axis)):
            raise ValueError(f"{field_name} 坐标两项都应为有限数值")
        parsed.append(int(axis))
    return parsed


def parse_via_field(value: Any) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError("via 应为字符串数组")
    via: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("via 元素应为非空字符串")
        via.append(item.strip())
    return via


def config_object(payload: Dict[str, Any], *, allow_top_level_epochs: bool = False) -> Dict[str, Any]:
    """config 字段：必须是 JSON 对象且不能有显式 null 字段。

    allow_top_level_epochs=True 兼容旧脚本直接传 {epochs, seed}（缺 config 时读取顶层两键）。
    """
    if "config" in payload:
        config = payload["config"]
    elif allow_top_level_epochs:
        config = {key: payload[key] for key in ("epochs", "seed") if key in payload}
    else:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("config 应为 JSON 对象")
    for key, value in config.items():
        if value is None:
            raise ValueError(f"config.{key} 不能为 null")
    return config


def create_app(
    service: ZhiShuXingWebService | None = None,
    settings_writable: bool = True,
) -> Flask:
    """settings_writable=False 用于「生产模式且监听非 loopback」：禁用写接口，只留只读状态。"""
    service = service or ZhiShuXingWebService()
    webapp_dir = Path(__file__).resolve().parent

    app = Flask(
        __name__,
        template_folder=str(webapp_dir / "templates"),
        static_folder=str(webapp_dir / "static"),
    )
    app.extensions["service"] = service   # 供 cmd_serve 做 LLM 自动挂载等启动后置步骤使用
    # 关闭钩子:进程退出时释放会话 SQLite 句柄与 LLM 连接(service.close 幂等)
    service_close = getattr(service, "close", None)
    if callable(service_close):
        app.extensions["service_close"] = service_close
        atexit.register(service_close)
    # 公开端点请求体预算(SEC-02):超限 Flask 直接回 413,单请求 JSON 无法再无界吃内存;
    # 字段级预算见下方 budget()/check_session_id(),生产反代限流样例见 docs/DEPLOY.md
    app.config["MAX_CONTENT_LENGTH"] = 256 * 1024

    def ok(data):
        return jsonify({"ok": True, "data": data})

    def fail(exc: Exception, status: int = 500):
        # HTTPException(如请求体超限的 413)按原状态码透传,其余异常落 500;
        # 堆栈与异常原文只进服务端日志(logger.exception)：响应体回 str(exc)/traceback
        # 会泄露源码路径与依赖版本,客户端一律给固定文案
        if isinstance(exc, HTTPException):
            return jsonify({"ok": False, "error": exc.name}), exc.code
        current_app.logger.exception("接口处理失败")
        return jsonify({"ok": False, "error": "服务器内部错误,请稍后重试;详情见服务端日志。"}), status

    def deny(message: str, detail: str, status: int = 403):
        return jsonify({"ok": False, "error": message, "detail": detail}), status

    def budget(value, *, what: str, max_len: int) -> None:
        """公开端点字段预算:字符串按原样、其余按 JSON 序列化计量,超限抛 ValueError(路由层 400)。"""
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if len(text) > max_len:
            raise ValueError(f"{what} 超过 {max_len} 字符上限")

    _SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

    def check_session_id(sid) -> None:
        """会话主键格式预算:1-64 位字母数字/横线/下划线,防任意长串灌库(SEC-02/PERF-01 配套)。"""
        if not isinstance(sid, str) or not _SESSION_ID_RE.fullmatch(sid):
            raise ValueError("session_id 格式非法（1-64 位字母数字或 -_）")

    # ------------------------------------------------------------ 管理端鉴权（ADMIN_PASSWORD 设置后启用）

    admin_guard = admin_auth.new_guard()
    app.extensions["admin_auth"] = admin_guard   # None = 未设置口令,鉴权关闭(历史行为)

    @app.before_request
    def admin_gate():
        """只拦管理动作端点;公开域(乘客/演示/移动端)与未启用鉴权时一律直通。"""
        if admin_guard is None or request.method != "POST":
            return None
        if request.path not in ADMIN_POST_PATHS:
            return None
        header = request.headers.get("Authorization", "")
        token = header[7:].strip() if header.startswith("Bearer ") else request.cookies.get(admin_auth.COOKIE_NAME, "")
        if admin_auth.parse_token(admin_guard, token):
            return None
        return deny(
            "管理操作需要登录",
            "该接口属于管理端点：请先在 /admin/login 页面登录，或携带登录返回的 "
            "Authorization: Bearer <令牌>。乘客端点不受影响。",
            401,
        )

    # ------------------------------------------------------------ 页面

    @app.get("/")
    def home():
        amap_conf = cfg.amap_config()
        resp = make_response(
            render_template(
                "index.html",
                amap_js_key=amap_conf["js_key"] or "",
                amap_security_code=amap_conf["security_code"] or "",
                settings_writable=settings_writable,
            )
        )
        # 首页禁用启发式缓存:静态资源带版本号,页面本身必须每次取最新
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "navigation": service.loaded_navigation})

    @app.get("/outputs/<path:filename>")
    def outputs(filename: str):
        return send_from_directory(str(service.output_dir), filename)

    @app.get("/mobile")
    def mobile():
        return send_from_directory(str(cfg.paths.mobile_dir), "mobile_app.html")

    @app.get("/mobile/<path:filename>")
    def mobile_static(filename: str):
        # sw.js / manifest / 图标 等资源与页面同前缀，保证 ServiceWorker scope 覆盖 /mobile/
        return send_from_directory(str(cfg.paths.mobile_dir), filename)

    # ------------------------------------------------------------ 导航

    @app.post("/api/navigation/load")
    def api_load_navigation():
        try:
            payload = json_object_body()
            hub = optional_hub(payload)
            file_path = payload.get("file_path", "")
            if hub is None:
                if file_path in (None, ""):
                    return jsonify({"ok": False, "error": "缺少 file_path"}), 400
                if not isinstance(file_path, str):
                    raise ValueError("file_path 应为字符串")
                # 路径白名单(ZX-12):只接受 configs/ 目录下的枢纽文件,防换 token 后探测盘上任意路径
                allowed_root = cfg.paths.configs.resolve()
                candidate = Path(file_path).resolve()
                if allowed_root not in candidate.parents:
                    return jsonify({"ok": False, "error": "file_path 必须位于 configs/ 目录"}), 400
                return ok(service.load_navigation(str(candidate)))
            if file_path not in (None, "") and not isinstance(file_path, str):
                raise ValueError("file_path 应为字符串")
            return ok(service.load_navigation(file_path or "", hub=hub))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.post("/api/navigation/plan")
    def api_plan_navigation():
        try:
            payload = json_object_body()
            hub = optional_hub(payload)
            raw_via = payload.get("via")
            if raw_via is not None:
                budget(raw_via, what="via", max_len=4_000)
            start = parse_coord_field(payload.get("start"), "start")
            goal = parse_coord_field(payload.get("goal"), "goal")
            via = parse_via_field(raw_via)
            data = service.plan_path(start=start, goal=goal, via=via, hub=hub)
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.get("/api/navigation/grid")
    def api_navigation_grid():
        try:
            return ok(service.grid())
        except Exception as exc:
            return fail(exc)

    @app.get("/api/hubs")
    def api_hubs():
        """公开枢纽注册表（id/名称/相对导航图/KB hub/描述/default 标记）。"""
        try:
            return ok(service.list_hubs())
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.get("/api/scenarios")
    def api_scenarios():
        try:
            return ok(service.default_groups())
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ LLM

    @app.post("/api/llm/load")
    def api_load_llm():
        try:
            payload = json_object_body()
            model_id = payload.get("model_id", "")
            if model_id is None or model_id == "":
                return jsonify({"ok": False, "error": "缺少 model_id"}), 400
            if not isinstance(model_id, str):
                raise ValueError("model_id 应为字符串")
            model_id = model_id.strip()
            if not model_id:
                return jsonify({"ok": False, "error": "缺少 model_id"}), 400
            model_path = optional_string_field(payload, "model_path")
            data = service.load_llm(
                model_id=model_id,
                model_path=model_path,
                prefer_real=bool(payload.get("prefer_real", False)),
            )
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.post("/api/llm/fine_tune")
    def api_fine_tune():
        try:
            payload = json_object_body()
            dataset_path = optional_string_field(payload, "dataset_path")
            config = config_object(payload)
            budget(config, what="config", max_len=4_000)
            data = service.fine_tune(dataset_path=dataset_path, config=config)
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.post("/api/llm/simulate_metrics")
    def api_simulate_metrics():
        try:
            payload = json_object_body()
            config = config_object(payload, allow_top_level_epochs=True)
            budget(config, what="config", max_len=4_000)
            data = service.simulate_finetune_metrics(config=config)
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ MADDPG RL

    @app.get("/api/rl/status")
    def api_rl_status():
        try:
            return ok(service.rl_status())
        except Exception as exc:
            return fail(exc)

    @app.post("/api/rl/load_policy")
    def api_rl_load_policy():
        try:
            payload = json_object_body()
            return ok(service.rl_load_policy(payload.get("checkpoint_dir")))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.post("/api/rl/act")
    def api_rl_act():
        try:
            payload = json_object_body()
            observations = payload.get("observations")
            if not isinstance(observations, list):
                return jsonify({"ok": False, "error": "缺少 observations（二维数值数组）"}), 400
            if len(observations) > 64:
                return jsonify({"ok": False, "error": "observations 最多 64 个智能体"}), 400
            if any(not isinstance(row, list) or len(row) > 128 for row in observations):
                return jsonify({"ok": False, "error": "每行观测应为数组且最多 128 维"}), 400
            for row in observations:
                for value in row:
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                    ):
                        return jsonify({"ok": False, "error": "observations 每行应为有限数值数组"}), 400
            return ok(service.rl_act(observations))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.get("/api/rl/rewards")
    def api_rl_rewards():
        try:
            return ok(service.rl_rewards())
        except Exception as exc:
            return fail(exc)

    @app.post("/api/rl/simulate")
    def api_rl_simulate():
        try:
            payload = json_object_body()
            groups = payload.get("groups")
            if groups is not None and not isinstance(groups, list):
                raise ValueError("groups 应为数组")
            if groups is not None:
                budget(groups, what="groups", max_len=60_000)
            config = config_object(payload)
            budget(config, what="config", max_len=4_000)
            data = service.rl_simulate(groups_payload=groups, config=config)
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ 面板与报告

    @app.post("/api/dashboard/run")
    def api_run_dashboard():
        try:
            payload = json_object_body()
            groups = payload.get("groups")
            if groups is None or (isinstance(groups, list) and not groups):
                return jsonify({"ok": False, "error": "缺少 groups"}), 400
            if not isinstance(groups, list):
                raise ValueError("groups 应为数组")
            budget(groups, what="groups", max_len=60_000)
            title = optional_string_field(payload, "title", max_len=120)
            data = service.run_dashboard(groups_payload=groups, title=title)
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.post("/api/features/run_existing")
    def api_run_existing():
        try:
            json_object_body()
            return ok(service.run_existing_features())
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ 真实路线规划

    @app.post("/api/plan")
    def api_plan():
        try:
            payload = json_object_body()
            question = payload.get("question", "")
            if question is None:
                question = ""
            if not isinstance(question, str):
                raise ValueError("question 应为字符串")
            budget(question, what="question", max_len=2_000)
            prefs = optional_prefs(payload)
            if prefs is not None:
                budget(prefs, what="prefs", max_len=4_000)
            engine = payload.get("engine", "amap")
            if engine not in ("amap", "hub"):
                raise ValueError("engine 仅支持 amap 或 hub")
            hub = optional_hub(payload)
            data = service.plan_route(
                question=question,
                engine=engine,
                prefs=prefs,
                hub=hub,
            )
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ 对话式换乘助手

    @app.post("/api/chat")
    def api_chat():
        try:
            payload = json_object_body()
            raw_message = payload.get("message")
            if raw_message is None:
                return jsonify({"ok": False, "error": "缺少 message"}), 400
            if not isinstance(raw_message, str):
                raise ValueError("message 应为字符串")
            message = raw_message.strip()
            if not message:
                return jsonify({"ok": False, "error": "缺少 message"}), 400
            budget(message, what="message", max_len=2_000)
            session_id = payload.get("session_id")
            if session_id not in (None, ""):
                check_session_id(session_id)
            prefs = optional_prefs(payload)
            if prefs is not None:
                budget(prefs, what="prefs", max_len=4_000)
            hub = optional_hub(payload)
            data = service.chat(
                message=message,
                session_id=session_id or None,
                prefs=prefs,
                hub=hub,
            )
            return ok(data)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    @app.post("/api/chat/reset")
    def api_chat_reset():
        try:
            payload = json_object_body()
            session_id = payload.get("session_id", "")
            if session_id in (None, ""):
                return jsonify({"ok": False, "error": "缺少 session_id"}), 400
            check_session_id(session_id)
            return ok(service.chat_reset(session_id))
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ 密钥配置（本地 .env）

    def settings_state() -> dict:
        """状态视图 + 服务层装饰（capabilities 反映实际挂载的 LLM 适配器）。"""
        state = settings_store.read_state()
        decorator = getattr(service, "decorate_settings_state", None)
        return decorator(state) if callable(decorator) else state

    @app.get("/api/settings")
    def api_get_settings():
        """只读状态：所有值一律掩码，故对局域网内的移动端 PWA 也开放。"""
        try:
            return ok(settings_state())
        except Exception as exc:
            return fail(exc)

    @app.post("/api/settings")
    def api_save_settings():
        """写入 workspace 根 .env 并热重载；仅接受本机（loopback）请求。"""
        if not settings_store.is_loopback(request.remote_addr):
            return deny(
                "密钥配置仅允许本机修改",
                f"请求来源 {request.remote_addr or '未知'} 不是 loopback；"
                "请在本机浏览器操作，或直接在 .env 中填写后重启服务。",
            )
        if not settings_writable:
            return deny(
                "生产模式下已禁用密钥写入",
                "服务以 waitress + 非 loopback 地址监听，写入接口默认关闭；"
                "请改用环境变量或 workspace 根目录 .env 配置后重启服务。",
            )
        payload = request.get_json(force=True, silent=True)
        if not isinstance(payload, dict):
            return jsonify({"ok": False, "error": "请求体应为 {配置项: 值} 形式的 JSON 对象"}), 400
        try:
            sync_llm = getattr(service, "sync_llm_from_settings", None)
            decorator = getattr(service, "decorate_settings_state", None)
            return ok(
                settings_store.save_settings(
                    payload,
                    on_saved=sync_llm if callable(sync_llm) else None,
                    decorate_state=decorator if callable(decorator) else None,
                )
            )
        except settings_store.SettingError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return fail(exc)

    # ------------------------------------------------------------ 管理端会话

    @app.post("/api/admin/login")
    def api_admin_login():
        if admin_guard is None:
            return ok({"enabled": False, "message": "未设置 ADMIN_PASSWORD，管理端鉴权未启用，无需登录。"})
        try:
            payload = json_object_body()
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        try:
            token = admin_auth.authenticate(admin_guard, str(payload.get("password") or ""))
        except admin_auth.AuthError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 401
        resp = jsonify(
            {"ok": True, "data": {"token": token, "expires_at": admin_auth.token_expires_at(token)}}
        )
        # Cookie 与 body 里的 token 是同一枚:浏览器用 Cookie,脚本/CI 用 Bearer
        resp.set_cookie(
            admin_auth.COOKIE_NAME,
            token,
            max_age=admin_auth.SESSION_TTL,
            httponly=True,
            samesite="Lax",
            path="/",
        )
        return resp

    @app.post("/api/admin/logout")
    def api_admin_logout():
        resp = jsonify({"ok": True, "data": {"logged_out": True}})
        resp.delete_cookie(admin_auth.COOKIE_NAME, path="/")
        return resp

    @app.get("/admin/login")
    def admin_login_page():
        resp = send_from_directory(str(webapp_dir / "static"), "admin_login.html")
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    return app


_APP_SINGLETON: "Flask | None" = None


def __getattr__(name: str) -> "Flask":
    """PEP 562 惰性模块属性:`webapp.app` 的 `app` 在首次访问时才构建。

    构建应用要加载导航图、扫描模型目录、建 BM25 索引 —— 模块级直接
    `app = create_app()` 会让任何 `import zhishuxing.webapp.app`(哪怕只为
    拿一个工具函数)都付出全系统加载代价。现在只有真正以 `webapp.app:app`
    作 WSGI 入口或显式访问 `app` 属性时才构建一次并缓存;`create_app()` /
    `cmd_smoke` 等工厂用法不受影响,各自拿到独立实例。
    """
    global _APP_SINGLETON
    if name == "app":
        if _APP_SINGLETON is None:
            _APP_SINGLETON = create_app()
        return _APP_SINGLETON
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
