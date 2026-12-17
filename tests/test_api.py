from __future__ import annotations

import pytest

from zhishuxing import config as cfg


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["status"] == "ok"
    assert payload["navigation"]


def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    # 欢迎页 + 应用壳 + 各功能分区(harness 式布局:tab-* 分区 / AI 面板 / 命令面板)
    for key in (
        "view-welcome",
        "tab-overview",
        "tab-navigation",
        "tab-rl",
        "tab-flow",
        "tab-plan",
        "tab-reports",
        "chatDock",
        "chatDockBody",
        "dockResizer",
        "chatInput",
        "cmdk-mask",
        "theme-toggle",
        "navCanvas",
        "rewardCanvas",
        "btnRLSim",
        "btnRealPlan",
        "btnPanel",
        "btnReportsAll",
        "app.js",
    ):
        assert key in html
    # 高德底图配置注入与双通道容器
    assert "ZSX_CONFIG" in html
    assert "amapContainer" in html


def test_index_page_injects_amap_js_key(client, monkeypatch):
    monkeypatch.setenv("AMAP_JS_KEY", "test-js-key-123")
    html = client.get("/").data.decode("utf-8")
    assert "test-js-key-123" in html

    monkeypatch.delenv("AMAP_JS_KEY", raising=False)
    monkeypatch.delenv("AMAP_REST_KEY", raising=False)
    html = client.get("/").data.decode("utf-8")
    assert 'amapJsKey: ""' in html


def test_navigation_grid_endpoint(client):
    resp = client.get("/api/navigation/grid")
    assert resp.status_code == 200
    grid = resp.get_json()["data"]
    assert grid["width"] == 30 and grid["height"] == 16
    assert len(grid["blocked"]) == 25  # 含换乘通道竖墙(直梯/扶梯/楼梯门洞之外)
    assert "entry_a" in grid["landmarks"]
    # 设施语义层与地标中文标签(schema v2)
    assert set(grid["cell_tags"]) >= {"stairs", "escalator", "elevator", "crowd"}
    assert grid["cell_size_m"] == 30
    assert grid["landmark_labels"]["restroom_a"] == "卫生间A"


def test_scenarios_endpoint(client):
    resp = client.get("/api/scenarios")
    assert resp.status_code == 200
    groups = resp.get_json()["data"]
    assert len(groups) == 3
    for group in groups:
        assert isinstance(group["start"], list) and len(group["start"]) == 2
        assert group["passengers"] > 0


def test_navigation_load_and_plan(client):
    load = client.post("/api/navigation/load", json={"file_path": str(cfg.paths.navigation_config)})
    assert load.status_code == 200
    data = load.get_json()["data"]
    assert data["width"] == 30 and data["blocked_count"] > 0

    plan = client.post("/api/navigation/plan", json={"start": [1, 2], "goal": [28, 12], "via": ["security"]})
    assert plan.status_code == 200
    route = plan.get_json()["data"]["route"]
    assert route[0] == [1, 2] and route[-1] == [28, 12]

    bad = client.post("/api/navigation/load", json={})
    assert bad.status_code == 400


def test_navigation_load_whitelist_rejects_paths_outside_configs(client):
    """ZX-12:file_path 只接受 configs/ 目录,防换 token 后探测盘上任意路径。"""
    outside = client.post("/api/navigation/load", json={"file_path": "README.md"})
    assert outside.status_code == 400
    assert "configs" in outside.get_json()["error"]

    traversal = client.post(
        "/api/navigation/load",
        json={"file_path": str(cfg.paths.configs.parent / "README.md")},
    )
    assert traversal.status_code == 400


def test_rl_endpoints(client):
    status = client.get("/api/rl/status")
    assert status.status_code == 200
    assert "policy_source" in status.get_json()["data"]

    act = client.post("/api/rl/act", json={"observations": [[0.5, 0.25, 1.0, 0.0, 0.2, 0.1, -0.3, 0.4, 0.0, -0.2]]})
    assert act.status_code == 200
    assert len(act.get_json()["data"]["actions"][0]) == 2

    act_empty = client.post("/api/rl/act")
    assert act_empty.status_code == 400

    simulate = client.post("/api/rl/simulate", json={"config": {"max_steps": 120, "agents_per_group": 3}})
    assert simulate.status_code == 200
    data = simulate.get_json()["data"]
    assert data["agents_total"] > 0 and data["agents_arrived"] > 0
    image_url = data["image_url"]
    assert client.get(image_url).status_code == 200


def test_rewards_endpoint(client):
    resp = client.get("/api/rl/rewards")
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert "series_count" in data


def test_rewards_endpoint_memoizes_until_fingerprint_changes(service, monkeypatch):
    """ZX-09:数据指纹未变即复用上次响应,不再每次读 NPY 重绘 PNG。"""
    first = service.rl_rewards()

    calls = {"n": 0}
    real_series = service.rl.reward_series

    def counting_series(*args, **kwargs):
        calls["n"] += 1
        return real_series(*args, **kwargs)

    monkeypatch.setattr(service.rl, "reward_series", counting_series)
    assert service.rl_rewards() == first          # 指纹未变:命中缓存,未读 NPY
    assert calls["n"] == 0

    monkeypatch.setattr(service.rl, "reward_fingerprint", lambda: ("changed",))
    service.rl_rewards()
    assert calls["n"] == 1                        # 指纹变化:重新加载并重绘


def test_dashboard_endpoint(client, service):
    groups = service.default_groups()
    resp = client.post("/api/dashboard/run", json={"groups": groups, "title": "pytest"})
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["image_url"].startswith("/outputs/")
    assert client.get(data["image_url"]).status_code == 200

    missing = client.post("/api/dashboard/run", json={"groups": []})
    assert missing.status_code == 400


def test_llm_endpoints(client):
    load = client.post("/api/llm/load", json={"model_id": "test-model"})
    assert load.status_code == 200

    tune = client.post("/api/llm/fine_tune", json={"config": {"method": "LoRA", "epochs": 1}})
    assert tune.status_code == 200
    assert tune.get_json()["data"]["status"] in ("fine_tuned", "metadata_recorded")

    metrics = client.post("/api/llm/simulate_metrics", json={"config": {"epochs": 12, "seed": 7}})
    assert metrics.status_code == 200
    data = metrics.get_json()["data"]
    assert client.get(data["image_url"]).status_code == 200
    assert client.get(data["csv_url"]).status_code == 200
    # ZX-11:模拟实验不冒充真实型号
    assert data["model_id"] == "demo-mock"


def test_plan_hub_engine(client):
    resp = client.post("/api/plan", json={"question": "从A口经主安检到地铁闸机", "engine": "hub"})
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["engine"] == "hub"
    assert data["route"][0] == [1, 2]  # entry_a
    assert data["simulation"]["agents_total"] > 0

    bad = client.post("/api/plan", json={"question": "从火星到月球", "engine": "hub"})
    assert bad.status_code == 400


def test_plan_hub_engine_consumes_preferences(client):
    # 自由文本偏好(note)必须被解析生效:路径避开楼梯、途经卫生间
    resp = client.post(
        "/api/plan",
        json={
            "question": "从A口到地铁闸机",
            "engine": "hub",
            "prefs": {"note": "优先直梯,先上趟卫生间"},
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    profile = data["profile"]
    assert "prefer_elevator" in profile["soft"]
    assert "need_restroom" in profile["hard"]
    details_text = " ".join(data["details"])
    assert "需求理解" in details_text
    assert any("直梯" in d or "卫生间" in d for d in data["details"])

    # 无偏好时也返回档案字段(空档案),前端渲染保持一致
    plain = client.post("/api/plan", json={"question": "从A口到地铁闸机", "engine": "hub"})
    assert plain.status_code == 200
    assert "profile" in plain.get_json()["data"]


def test_chat_endpoint_understands_preferences_and_plans(client):
    resp = client.post(
        "/api/chat",
        json={"message": "带老人行李多,优先直梯,去地铁前先上趟卫生间,从A口出发"},
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["session_id"]
    assert data["engine"] == "hub"  # 起终点命中枢纽地标 → 枢纽内偏好规划
    assert "need_restroom" in data["profile"]["hard"]
    assert "prefer_elevator" in data["profile"]["soft"]
    assert "elderly" in data["profile"]["persona"]
    assert data["route"]["route"][0] == [1, 2]
    assert data["kb_refs"], "站内经验引用不应为空"
    assert "已理解您的需求" in data["reply"]

    # 第二轮:增量合并需求档案(会话状态)
    second = client.post(
        "/api/chat",
        json={"message": "我现在有点赶时间", "session_id": data["session_id"]},
    )
    assert second.status_code == 200
    second_data = second.get_json()["data"]
    assert second_data["profile"]["source"] == "merged"
    assert "rushed" in second_data["profile"]["persona"]
    assert second_data.get("od_incomplete") is True  # 无完整 OD 时引导补充


def test_chat_endpoint_resets_session(client):
    first = client.post("/api/chat", json={"message": "从A口到地铁闸机"}).get_json()["data"]
    reset = client.post("/api/chat/reset", json={"session_id": first["session_id"]})
    assert reset.status_code == 200
    assert reset.get_json()["data"]["reset"] is True

    # 重置后同 session_id 重新开始:档案不再累积
    fresh = client.post(
        "/api/chat", json={"message": "从A口到地铁闸机", "session_id": first["session_id"]}
    ).get_json()["data"]
    assert fresh["profile"]["source"] != "merged"


def test_chat_endpoint_requires_message(client):
    bad = client.post("/api/chat", json={})
    assert bad.status_code == 400


def test_chat_endpoint_amap_fallback_without_key(client, monkeypatch):
    # 市际 OD(未命中枢纽地标)走高德引擎;无 Key 时应答话术而非 500
    monkeypatch.delenv("AMAP_REST_KEY", raising=False)
    resp = client.post("/api/chat", json={"message": "从深圳北站到宝安机场,赶时间"})
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["engine"] == "amap"
    assert data.get("route_error")  # 无 Key 明确报错但对话不中断
    assert data["reply"]


def test_plan_amap_without_key(client, monkeypatch):
    monkeypatch.delenv("AMAP_REST_KEY", raising=False)
    resp = client.post("/api/plan", json={"question": "从深圳北站到宝安机场", "engine": "amap"})
    assert resp.status_code == 400
    assert "AMAP_REST_KEY" in resp.get_json()["error"]


def test_mobile_pages(client):
    page = client.get("/mobile")
    assert page.status_code == 200
    html = page.data.decode("utf-8")
    assert "serviceWorker" in html and "/api/chat" in html

    sw = client.get("/mobile/sw.js")
    assert sw.status_code == 200
    # 预缓存清单应包含必需资源,且不再包含已移出仓库的无引用大图
    sw_text = sw.data.decode("utf-8")
    assert "mobile_app.html" in sw_text and "icon-192.png" in sw_text
    assert "VR.png" not in sw_text

    manifest = client.get("/mobile/manifest.webmanifest")
    assert manifest.status_code == 200


def test_run_existing_reports(client):
    resp = client.post("/api/features/run_existing")
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["count"] > 0
    reports = data["reports"]
    # 安检排队报告（含历史标签互换 bug 修复）应成功
    assert reports["security_queue_comparison"]["ok"] is True
    assert reports["congestion_heatmap"]["ok"] is True


def test_chat_action_short_circuit(client):
    """规则短路:「打开设置」不经 LLM 直接下发 switch_tab 动作,profile 为空。"""
    resp = client.post("/api/chat", json={"message": "打开设置", "session_id": "act-1"})
    assert resp.status_code == 200
    body = resp.json["data"]
    assert body["action"] == {"type": "switch_tab", "tab": "settings"}
    assert "设置" in body["reply"]
    assert body["profile"] is None


def test_chat_normal_request_has_no_action(client):
    """普通换乘诉求不触发动作。"""
    resp = client.post("/api/chat", json={"message": "从A口到地铁闸机怎么走", "session_id": "act-2"})
    assert resp.status_code == 200
    assert "action" not in resp.json["data"]


# ---------------- 请求预算（SEC-02） ----------------


def test_max_content_length_budget(client):
    """应用级请求体预算:256 KiB 上限写进 Flask 配置,超限请求被 Werkzeug 以 413 拒收。"""
    assert client.application.config["MAX_CONTENT_LENGTH"] == 256 * 1024
    resp = client.post("/api/chat", json={"message": "x" * (300 * 1024)})
    assert resp.status_code == 413


def test_chat_message_budget(client):
    """字段级预算:message 超过 2000 字符按 400 拒收,且不进业务层。"""
    resp = client.post("/api/chat", json={"message": "问" * 3000})
    assert resp.status_code == 400
    assert "message" in resp.json["error"]


def test_chat_session_id_budget(client):
    """字段级预算:session_id 超长/非法格式按 400 拒收(防任意长串灌库)。"""
    resp = client.post("/api/chat", json={"message": "你好", "session_id": "x" * 100})
    assert resp.status_code == 400
    assert "session_id" in resp.json["error"]
    resp = client.post("/api/chat/reset", json={"session_id": "../etc/passwd"})
    assert resp.status_code == 400


# ---------------- 输入校验前置与错误信封统一(2.11.x 后端健壮性批) ----------------


def test_plan_rejects_non_dict_prefs(client):
    """prefs 只收 JSON 对象:字符串如「行李多」按 400 拒收,不再落业务层。"""
    resp = client.post("/api/plan", json={"question": "从A口到地铁闸机", "engine": "hub", "prefs": "行李多"})
    assert resp.status_code == 400
    assert resp.json["ok"] is False
    assert "prefs" in resp.json["error"]

    null_prefs = client.post("/api/plan", json={"question": "从A口到地铁闸机", "engine": "hub", "prefs": None})
    assert null_prefs.status_code == 200  # 显式 null 视同未携带,历史行为不变


def test_plan_rejects_unknown_engine(client):
    """engine 非 amap/hub 按 400 拒收,不再静默落 hub。"""
    resp = client.post("/api/plan", json={"question": "从A口到地铁闸机", "engine": "baidu"})
    assert resp.status_code == 400
    assert resp.json["ok"] is False
    assert "engine" in resp.json["error"]


def test_chat_rejects_non_dict_prefs(client):
    resp = client.post("/api/chat", json={"message": "从A口到地铁闸机", "prefs": "行李多"})
    assert resp.status_code == 400
    assert resp.json["ok"] is False
    assert "prefs" in resp.json["error"]


def test_navigation_plan_unknown_via_returns_400(client):
    """未知 via 由 KeyError(500)改为 ValueError(400):客户端可修正的输入错误。"""
    resp = client.post(
        "/api/navigation/plan", json={"start": [1, 2], "goal": [28, 12], "via": ["不存在的地标"]}
    )
    assert resp.status_code == 400
    assert resp.json["ok"] is False
    assert "不存在的地标" in resp.json["error"]


def test_dashboard_rejects_group_missing_fields(client):
    """场景组缺必需字段按 400 拒收(原 KeyError→500)。"""
    resp = client.post("/api/dashboard/run", json={"groups": [{"name": "只有名字"}]})
    assert resp.status_code == 400
    assert resp.json["ok"] is False
    assert "start/goal" in resp.json["error"]

    bad_shape = client.post("/api/dashboard/run", json={"groups": [{"name": "g", "start": [1], "goal": [2, 2]}]})
    assert bad_shape.status_code == 400
    assert "start" in bad_shape.json["error"]


def test_dashboard_rejects_group_null_values(client):
    """场景组坐标元素与可选字段显式 null 按 400 拒收(原 int(None) TypeError→500)。"""
    base = {"name": "g", "start": [1, 2], "goal": [28, 12]}
    cases = [
        {**base, "start": [None, 1]},      # 坐标元素 null:int(None) → TypeError(500)
        {**base, "goal": [28, None]},
        {**base, "release_time": None},    # 可选字段显式 null:int(None) → TypeError(500)
        {**base, "passengers": None},
        {**base, "via_landmarks": None},   # null 越过 .get 默认值,业务层迭代 None → 500
    ]
    for payload in cases:
        resp = client.post("/api/dashboard/run", json={"groups": [payload]})
        assert resp.status_code == 400, payload
        assert resp.json["ok"] is False


def test_internal_error_returns_fixed_envelope_without_exc_text(client, monkeypatch):
    """fail() 非 HTTPException 分支回固定文案,异常原文只进服务端日志不回传客户端。"""
    svc = client.application.extensions["service"]

    def boom():
        raise RuntimeError("内部机密细节 secret-internal-detail")

    monkeypatch.setattr(svc, "grid", boom)
    resp = client.get("/api/navigation/grid")
    assert resp.status_code == 500
    assert resp.json["ok"] is False
    assert "secret-internal-detail" not in resp.json["error"]
    assert "服务器内部错误" in resp.json["error"]


# ---------------- 密钥脱敏 / RL 路径白名单 / 关闭钩子(3.0.0 后端加固) ----------------


def test_chat_sanitizes_upstream_amap_exception(client, monkeypatch, capsys):
    """伪造含 key=sk-SECRET123 的上游异常:响应 JSON/route_error/reply/日志均不含密钥。"""
    import requests

    svc = client.application.extensions["service"]

    def boom(question, engine="amap", prefs=None):
        raise requests.exceptions.ConnectionError(
            "HTTPConnectionPool(host='127.0.0.1', port=1): Max retries exceeded with url: "
            "/v3/geocode/geo?address=x&key=sk-SECRET123"
        )

    monkeypatch.setattr(svc, "plan_route", boom)
    resp = client.post("/api/chat", json={"message": "从深圳北站到宝安机场,赶时间"})
    assert resp.status_code == 200
    raw = resp.get_data(as_text=True)
    data = resp.get_json()["data"]
    assert data["engine"] == "amap"
    assert data["route_error"]
    for text in (raw, data["route_error"], data["reply"]):
        assert "sk-SECRET123" not in text
        assert "key=" not in text
    captured = capsys.readouterr()
    assert "sk-SECRET123" not in captured.out
    assert "sk-SECRET123" not in captured.err


def test_rl_load_policy_rejects_checkpoint_dir_outside_model_dir(client, tmp_path):
    svc = client.application.extensions["service"]
    before = svc.rl.get_status()["model_dir"]
    outside = tmp_path / "outside-model"
    outside.mkdir()
    (outside / "MADDPG_actor_number_1_step_1k_agent_0.pth").write_bytes(b"not-torch")

    resp = client.post("/api/rl/load_policy", json={"checkpoint_dir": str(outside)})
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["ok"] is False
    assert "模型目录" in body["error"]
    assert str(outside) not in body["error"]
    assert svc.rl.get_status()["model_dir"] == before

    traversal = client.post("/api/rl/load_policy", json={"checkpoint_dir": "../outside-model"})
    assert traversal.status_code == 400
    bad_type = client.post("/api/rl/load_policy", json={"checkpoint_dir": ["x"]})
    assert bad_type.status_code == 400


def test_rl_load_policy_api_hides_raw_load_exception(client, monkeypatch):
    pytest.importorskip("torch", reason="RL 运行时测试需要 torch")
    from zhishuxing.rl.runtime import CheckpointInfo

    svc = client.application.extensions["service"]
    ckpt_path = svc.rl.model_dir / "integrated_hub_transfer" / "MADDPG_actor_number_1_step_1k_agent_0.pth"
    monkeypatch.setattr(
        svc.rl,
        "_scan_checkpoints",
        lambda model_dir: [
            CheckpointInfo(path=str(ckpt_path), algorithm="MADDPG", number=1, step_k=1, agent_id=0)
        ],
    )

    def boom(*args, **kwargs):
        raise RuntimeError("RAW-TORCH-SECRET-detail")

    monkeypatch.setattr("torch.load", boom)
    resp = client.post("/api/rl/load_policy", json={"checkpoint_dir": str(svc.rl.model_dir)})
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["policy_loaded"] is False
    assert data["policy_source"] == "启发式回退"
    assert data["load_error"]
    assert "RAW-TORCH-SECRET-detail" not in data["load_error"]
    assert "RAW-TORCH-SECRET-detail" not in resp.get_data(as_text=True)


def test_create_app_registers_service_close_hook(monkeypatch):
    from zhishuxing.webapp import app as app_module

    registered = []

    class FakeService:
        loaded_navigation = ""

        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    monkeypatch.setattr(app_module.atexit, "register", lambda fn, *a, **k: registered.append(fn))
    svc = FakeService()
    app = app_module.create_app(service=svc)
    assert app.extensions["service_close"] == svc.close
    assert svc.close in registered
    registered[0]()
    assert svc.closed == 1


# ---------------- 3.0.0 统一 400 校验 / 多枢纽 / 偏好对齐 ----------------

_VALIDATION_ERROR_MARKERS = (
    "Traceback",
    "TypeError",
    "AttributeError",
    "KeyError",
    "IndexError",
    "NoneType",
    "object has no attribute",
    "unhashable",
    "int() argument",
)


def _assert_400_envelope(resp, label=""):
    assert resp.status_code == 400, f"{label}: {resp.status_code} {resp.data[:200]!r}"
    body = resp.get_json()
    assert body["ok"] is False and isinstance(body["error"], str) and body["error"]
    for marker in _VALIDATION_ERROR_MARKERS:
        assert marker not in body["error"], f"{label}: 错误信封泄露异常原文 {body['error']!r}"


@pytest.mark.parametrize(
    "path, payload",
    [
        # /api/navigation/plan:缺坐标 / 非 2 元数值 / via 非字符串
        ("/api/navigation/plan", {"goal": [28, 12]}),
        ("/api/navigation/plan", {"start": [1, 2]}),
        ("/api/navigation/plan", {"start": [1], "goal": [28, 12]}),
        ("/api/navigation/plan", {"start": [1, 2], "goal": [28, "x"]}),
        ("/api/navigation/plan", {"start": [1, 2], "goal": [28, 12], "via": [{"a": 1}]}),
        ("/api/navigation/plan", {"start": [1, 2], "goal": [28, 12], "via": [["security"]]}),
        ("/api/navigation/plan", {"start": [1, 2], "goal": [28, 12], "via": "security"}),
        ("/api/navigation/plan", {"start": [1, 2], "goal": [28, 12], "via": [""]}),
        # /api/chat:非对象请求体 / message 非字符串
        ("/api/chat", [1, 2]),
        ("/api/chat", "hello"),
        ("/api/chat", 123),
        ("/api/chat", {"message": 123}),
        ("/api/chat", {"message": ["hi"]}),
        ("/api/chat", {"message": {"text": "hi"}}),
        # /api/plan:question 非字符串 / 非对象请求体
        ("/api/plan", {"question": 123, "engine": "hub"}),
        ("/api/plan", {"question": 123, "engine": "amap"}),
        ("/api/plan", {"question": ["从A口到地铁闸机"], "engine": "hub"}),
        ("/api/plan", [1]),
        # /api/rl/simulate:config 非对象或字段 null / groups 非数组
        ("/api/rl/simulate", {"config": [1]}),
        ("/api/rl/simulate", {"config": "x"}),
        ("/api/rl/simulate", {"config": {"seed": None}}),
        ("/api/rl/simulate", {"config": {"max_steps": "abc"}}),
        ("/api/rl/simulate", {"groups": 5}),
        # /api/dashboard/run:groups 非数组 / via_landmarks 元素非字符串
        ("/api/dashboard/run", {"groups": 5}),
        ("/api/dashboard/run", {"groups": [{"name": "g", "start": [1, 2], "goal": [28, 12], "via_landmarks": [{"a": 1}]}]}),
        ("/api/dashboard/run", {"groups": [{"name": "g", "start": [1, 2], "goal": [28, 12], "via_landmarks": [["security"]]}]}),
        ("/api/dashboard/run", {"groups": [{"name": "g", "start": [1, 2], "goal": [28, 12], "via_landmarks": [None]}]}),
        ("/api/dashboard/run", {"groups": [{"name": "g", "start": [1, 2], "goal": [28, 12], "via_landmarks": [""]}]}),
        # /api/rl/simulate:同一 parse_groups 通道,via_landmarks 元素为对象/数组同样 400
        ("/api/rl/simulate", {"groups": [{"name": "g", "start": [1, 2], "goal": [28, 12], "via_landmarks": [{"a": 1}]}]}),
        ("/api/rl/simulate", {"groups": [{"name": "g", "start": [1, 2], "goal": [28, 12], "via_landmarks": [["security"]]}]}),
        # /api/navigation/load 与 /api/llm/load 非对象请求体
        ("/api/navigation/load", [1]),
        ("/api/navigation/load", "hub_default.json"),
        ("/api/llm/load", [1]),
        ("/api/llm/load", "model"),
        ("/api/rl/load_policy", [1]),
        ("/api/chat/reset", [1]),
        # /api/llm/simulate_metrics:非对象 / epochs 非数字或越界
        ("/api/llm/simulate_metrics", [1]),
        ("/api/llm/simulate_metrics", {"config": [1]}),
        ("/api/llm/simulate_metrics", {"config": "x"}),
        ("/api/llm/simulate_metrics", {"config": {"epochs": "abc"}}),
        ("/api/llm/simulate_metrics", {"config": {"epochs": 1e8}}),
        ("/api/llm/simulate_metrics", {"config": {"epochs": None}}),
        ("/api/llm/simulate_metrics", {"config": {"epochs": 0}}),
        ("/api/llm/simulate_metrics", {"config": {"epochs": 501}}),
        ("/api/llm/simulate_metrics", {"epochs": 1e8}),
        # /api/llm/fine_tune:config 非对象或字段 null
        ("/api/llm/fine_tune", {"config": [1]}),
        ("/api/llm/fine_tune", {"config": {"method": None}}),
    ],
)
def test_client_input_errors_return_400_envelope(client, path, payload):
    resp = client.post(path, json=payload)
    _assert_400_envelope(resp, f"{path} {payload!r}")


def test_plain_text_body_returns_400_envelope(client):
    resp = client.post("/api/chat", data="not json at all", content_type="text/plain")
    _assert_400_envelope(resp, "plain text")


def test_service_simulate_metrics_rejects_out_of_range_epochs(service):
    for bad_config in (
        {"epochs": 1e8},
        {"epochs": 501},
        {"epochs": 0},
        {"epochs": "abc"},
        {"epochs": None},
        {"seed": None},
        [1],
        "bad",
    ):
        with pytest.raises(ValueError):
            service.simulate_finetune_metrics(config=bad_config)


def test_service_rl_simulate_rejects_null_config_fields(service):
    with pytest.raises(ValueError):
        service.rl_simulate(config={"seed": None})
    with pytest.raises(ValueError):
        service.rl_simulate(config={"max_steps": "abc"})


def test_plan_hub_via_branch_aligns_with_chat_preferences(client):
    """「经安检」走 via 分支时仍执行偏好规划:卫生间软必经/设施统计/放宽语义与对话一致。"""
    prefs = {"note": "想上卫生间，轮椅，不走楼梯"}
    question = "从A口经安检到地铁闸机"
    resp = client.post(
        "/api/plan", json={"question": question, "engine": "hub", "prefs": prefs}
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    details_text = " ".join(data["details"])
    assert "需求理解" in details_text
    assert "卫生间" in details_text
    assert "路径经过设施" in details_text and "直梯" in details_text
    assert "途经点:主安检" in data["details"]
    assert data["soft_via"].get("accepted") is True
    assert data["soft_via"].get("landmark") in ("restroom_a", "restroom_b")
    assert data["degraded"] is False
    assert data["tags_on_path"].get("elevator", 0) >= 1

    chat = client.post("/api/chat", json={"message": question, "prefs": prefs})
    assert chat.status_code == 200
    chat_data = chat.get_json()["data"]
    chat_route = chat_data["route"]
    chat_text = " ".join(chat_route["details"])
    assert "卫生间" in chat_text
    assert "路径经过设施" in chat_text and "直梯" in chat_text
    # 双方软必经/降级语义一致(均纳入卫生间且未降级)
    assert chat_route["soft_via"].get("accepted") is True
    assert chat_route.get("degraded") is False
    assert data["soft_via"]["accepted"] == chat_route["soft_via"]["accepted"]
    assert data["degraded"] == chat_route.get("degraded")


def test_plan_hub_no_solution_returns_400_not_500(client, monkeypatch):
    """构造无可行路径场景:navigation 抛 RuntimeError 时返回 400 错误信封而非 500。"""
    svc = client.application.extensions["service"]

    def no_route(*args, **kwargs):
        raise RuntimeError("无法规划路径: internal-detail-secret")

    monkeypatch.setattr(svc.system.navigation, "plan_with_preferences", no_route)
    resp = client.post(
        "/api/plan", json={"question": "从A口到地铁闸机", "engine": "hub"}
    )
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["ok"] is False
    assert "internal-detail-secret" not in body["error"]
    assert "无可行路径" in body["error"]


def test_hubs_endpoint_lists_default_registry(client):
    resp = client.get("/api/hubs")
    assert resp.status_code == 200
    hubs = resp.get_json()["data"]
    assert isinstance(hubs, list) and len(hubs) >= 1
    default_hub = next(item for item in hubs if item["id"] == "shenzhen_north")
    assert default_hub["default"] is True
    assert default_hub["navigation_graph"] == "hub_default.json"
    assert default_hub["kb_hub"] == "shenzhen_north"


@pytest.mark.parametrize(
    "path, payload",
    [
        ("/api/chat", {"message": "你好", "hub": "unknown_hub"}),
        ("/api/plan", {"question": "从A口到地铁闸机", "engine": "hub", "hub": "unknown_hub"}),
        ("/api/navigation/load", {"hub": "unknown_hub"}),
        ("/api/navigation/plan", {"start": [1, 2], "goal": [28, 12], "hub": "unknown_hub"}),
        ("/api/chat", {"message": "你好", "hub": 5}),
        ("/api/plan", {"question": "从A口到地铁闸机", "engine": "hub", "hub": ["x"]}),
    ],
)
def test_unknown_or_invalid_hub_returns_400(client, path, payload):
    resp = client.post(path, json=payload)
    _assert_400_envelope(resp, f"{path} {payload!r}")


# ---------------- 3.0.0 第 6 批：跨端偏好契约（移动端 note 与桌面字段集合差异） ----------------


def test_chat_mobile_shaped_prefs_with_note_reflects_constraints(client):
    """移动端 requestChat 同形 prefs(strategy/walk/crowd/note)必须驱动档案与回复。

    移动端没有「少走楼梯」等结构化控件,靠 note 自由文本表达;桌面 /api/chat 只发
    strategy/walk/crowd 三项。两端的字段集合差异由结构测试断言,这里钉住后端行为。
    """
    mobile_prefs = {
        "strategy": "balanced",
        "walk": "short",
        "crowd": "avoid",
        "note": "优先直梯、少走楼梯",
    }
    resp = client.post(
        "/api/chat",
        json={"message": "从A口到地铁闸机", "prefs": mobile_prefs},
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    profile = data["profile"]
    assert "avoid_stairs" in profile["hard"]
    assert {"prefer_elevator", "least_walk", "avoid_crowd"} <= set(profile["soft"])
    assert "少走楼梯" in data["reply"]
    assert "优先直梯" in data["reply"]
    assert "避开拥挤" in data["reply"]
    assert "路径经过设施" in data["reply"] and "直梯" in data["reply"]
    assert data["route"] and data["route"]["route"][0] == [1, 2]

    # 对照:桌面 /api/chat 当前只发 strategy/walk/crowd(均为中性值)时档案为空——
    # 证明移动端的约束确实由 note 带入,而不是后端凭空猜测。
    desktop = client.post(
        "/api/chat",
        json={
            "message": "从A口到地铁闸机",
            "prefs": {"strategy": "balanced", "walk": "normal", "crowd": "normal"},
        },
    )
    assert desktop.status_code == 200
    desktop_profile = desktop.get_json()["data"]["profile"]
    assert desktop_profile["hard"] == []
    assert desktop_profile["soft"] == []
    assert desktop_profile["persona"] == []
