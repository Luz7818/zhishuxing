"""多枢纽链路：交换 JSON 导入器 / 注册表 / CLI / 双枢纽端到端(检索·规划·导航加载)。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from zhishuxing import config as cfg
from zhishuxing.cli import main as cli_main
from zhishuxing.core.hub_import import (
    HubImportError,
    exchange_to_navigation_graph,
    import_exchange,
    render_ascii_preview,
    validate_exchange,
)
from zhishuxing.core.hubs import HubRegistryError, load_registry
from zhishuxing.core.navigation import NavigationAdapter

FIXTURES = Path(__file__).parent / "fixtures" / "hubs"
VALID_FIXTURE = FIXTURES / "second_hub_exchange.json"
REAL_CONFIGS = cfg.paths.configs
REAL_CORPUS = cfg.paths.kb_corpus


# ------------------------------------------------------------ 导入器单元测试


def test_exchange_converts_to_navigation_graph_schema():
    payload = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
    graph = exchange_to_navigation_graph(payload)
    assert graph["width"] == 16 and graph["height"] == 10 and graph["cell_size_m"] == 20.0
    assert graph["landmarks"]["west_entry"] == [1, 5]
    assert graph["landmark_labels"]["east_gate"] == "东闸机"
    assert ["西口", "west_entry"] in graph["landmark_aliases"]
    assert "安检" in [alias for alias, target in graph["landmark_aliases"] if target == "east_security"]
    assert set(graph["cell_tags"]) == {"stairs", "escalator", "elevator", "crowd"}
    assert graph["blocked"] == [[4, 4], [4, 5], [10, 0], [10, 1], [10, 2], [10, 3], [10, 6], [10, 7], [10, 8], [10, 9]]


def test_import_exchange_writes_loadable_graph_with_hub_labels(tmp_path):
    out = tmp_path / "hub_second.json"
    result = import_exchange(VALID_FIXTURE, out)
    assert result["width"] == 16 and result["height"] == 10
    assert result["default_start"] == "west_entry" and result["default_goal"] == "east_gate"
    assert result["default_steps"] is not None
    assert "枢纽平面预览" in result["preview"]
    assert "东闸机" in result["preview"]

    adapter = NavigationAdapter()
    nav = adapter.load_navigation(str(out))
    assert nav.landmarks["west_entry"] == (1, 5)
    assert nav.landmark_label("west_entry") == "西入口"
    assert nav.resolve_landmark_name("从西口出发") == "west_entry"
    assert nav.resolve_landmark_name("经安检") == "east_security"
    # 未提供自定义标签的未知地标仍回退默认表/原名
    assert nav.landmark_label("security") == "主安检"
    assert nav.landmark_label("unknown_id") == "unknown_id"
    # 导入后的图可规划(带偏好与硬必经)
    plan = adapter.plan_with_preferences((1, 5), (14, 5))
    assert plan["route"][0] == [1, 5] and plan["route"][-1] == [14, 5]


def test_landmarks_mapping_form_is_supported():
    payload = {
        "width": 4,
        "height": 3,
        "landmarks": {
            "a": {"x": 0, "y": 0, "label": "甲"},
            "b": [3, 2],
        },
        "default_start": [0, 0],
        "default_goal": [3, 2],
    }
    graph = exchange_to_navigation_graph(payload)
    assert graph["landmarks"] == {"a": [0, 0], "b": [3, 2]}
    labels = graph["landmark_labels"]
    assert labels == {"a": "甲", "b": "b"}


def test_preview_is_ascii_and_contains_legend_and_landmarks():
    payload = json.loads(VALID_FIXTURE.read_text(encoding="utf-8"))
    preview = render_ascii_preview(payload)
    assert "枢纽平面预览" in preview
    assert "# 禁行" in preview and "东直梯" in preview and "west_entry" in preview
    # 网格行只含 ASCII 字符（列号 + 行号 + 地图符号）
    map_lines = [line for line in preview.splitlines() if line[:4].strip().isdigit()]
    assert len(map_lines) == payload["height"]
    assert all(ord(char) < 128 for line in map_lines for char in line)


@pytest.mark.parametrize(
    "fixture, expected",
    [
        ("broken_out_of_bounds.json", "越界"),
        ("broken_unknown_tag.json", "非法标签"),
        ("broken_duplicate_alias.json", "别名冲突"),
        ("broken_duplicate_landmark.json", "地标 id 重复"),
        ("broken_unreachable.json", "不可达"),
    ],
)
def test_exchange_validation_rejects_damaged_samples(fixture, expected):
    payload = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    with pytest.raises(HubImportError) as excinfo:
        validate_exchange(payload)
    assert expected in str(excinfo.value)


def test_exchange_validation_rejects_bad_shapes(tmp_path):
    with pytest.raises(HubImportError):
        validate_exchange([1, 2])
    with pytest.raises(HubImportError):
        validate_exchange({"width": 0, "height": 2, "landmarks": [{"id": "a", "x": 0, "y": 0}]})
    with pytest.raises(HubImportError):
        validate_exchange(
            {
                "width": 3,
                "height": 3,
                "landmarks": [{"id": "a", "x": 2, "y": 2, "aliases": "A口"}],
            }
        )
    with pytest.raises(HubImportError):
        import_exchange(FIXTURES / "broken_malformed.json", tmp_path / "out.json")


# ------------------------------------------------------------ 注册表


def test_registry_fallback_without_file_and_traversal_rejection(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    registry = load_registry(configs)
    assert registry.default_id == "shenzhen_north"
    assert [hub.id for hub in registry.all()] == ["shenzhen_north"]
    assert registry.default_hub.navigation_graph == "hub_default.json"

    (configs / "hubs.json").write_text(
        json.dumps(
            {
                "hubs": [
                    {
                        "id": "evil",
                        "name": "越界",
                        "navigation_graph": "../outside.json",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(HubRegistryError) as excinfo:
        load_registry(configs)
    assert "越出 configs" in str(excinfo.value)


# ------------------------------------------------------------ 双枢纽 E2E


@pytest.fixture()
def hub_workspace(tmp_path, monkeypatch):
    """临时 workspace：复制默认配置与深圳北语料，重定向 cfg.paths，隔离真实 data/。"""
    configs = tmp_path / "configs"
    configs.mkdir()
    for name in ("hub_default.json", "hubs.json", "scenarios.json"):
        shutil.copyfile(REAL_CONFIGS / name, configs / name)
    corpus = tmp_path / "data" / "transfer_kb" / "corpus.jsonl"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REAL_CORPUS, corpus)
    east_src = tmp_path / "data" / "transfer_kb" / "east_hub"
    east_src.mkdir(parents=True)
    (east_src / "guide.md").write_text(
        "# 东广场星云连廊指引\n\n从西口进站后沿星云连廊前往东闸机，星云电梯位于东侧连廊，轮椅与行李乘客优先乘星云电梯。\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cfg, "paths", cfg.Paths(root=tmp_path))
    monkeypatch.setattr(cfg, "WORKSPACE_ROOT", tmp_path)
    return tmp_path


def _run_cli(argv, capsys):
    code = cli_main([str(item) for item in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_hub_import_register_and_kb_ingest_roundtrip(hub_workspace, capsys):
    out_file = hub_workspace / "configs" / "hub_east.json"
    code, out, err = _run_cli(
        [
            "hub-import",
            "--source", VALID_FIXTURE,
            "--hub", "east_hub",
            "--name", "东广场站",
            "--out", out_file,
            "--register",
            "--preview",
        ],
        capsys,
    )
    assert code == 0, err
    assert out_file.exists()
    assert "枢纽平面预览" in out and "东闸机" in out
    assert "registered" in out
    graph = json.loads(out_file.read_text(encoding="utf-8"))
    assert graph["landmarks"]["east_gate"] == [14, 5]

    registry = json.loads((hub_workspace / "configs" / "hubs.json").read_text(encoding="utf-8"))
    ids = [item["id"] for item in registry["hubs"]]
    assert ids == ["shenzhen_north", "east_hub"]
    east = registry["hubs"][1]
    assert east["navigation_graph"] == "hub_east.json"
    assert east["kb_hub"] == "east_hub" and east["name"] == "东广场站"
    assert east["default"] is False

    code, out, err = _run_cli(["kb-ingest", "--hub", "east_hub"], capsys)
    assert code == 0, err
    result = json.loads(out)
    assert result["files"] == 1 and result["docs"] >= 1
    assert str(hub_workspace / "data" / "transfer_kb" / "east_hub") in result["out"] or result["out"].endswith("corpus.jsonl")
    docs = [
        json.loads(line)
        for line in (hub_workspace / "data" / "transfer_kb" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hubs_in_corpus = {doc["hub"] for doc in docs}
    assert {"shenzhen_north", "east_hub"} <= hubs_in_corpus
    assert any("星云" in doc["content"] for doc in docs if doc["hub"] == "east_hub")


@pytest.mark.parametrize(
    "fixture, expected",
    [
        ("broken_out_of_bounds.json", "越界"),
        ("broken_unknown_tag.json", "非法标签"),
        ("broken_duplicate_alias.json", "别名冲突"),
        ("broken_unreachable.json", "不可达"),
        ("broken_malformed.json", "不是合法 JSON"),
    ],
)
def test_cli_hub_import_damaged_source_returns_nonzero_with_clear_error(
    hub_workspace, capsys, fixture, expected
):
    registry_before = (hub_workspace / "configs" / "hubs.json").read_text(encoding="utf-8")
    out_file = hub_workspace / "configs" / "broken_out.json"
    code, _, err = _run_cli(
        [
            "hub-import",
            "--source", FIXTURES / fixture,
            "--hub", "broken_hub",
            "--name", "损坏样例",
            "--out", out_file,
            "--register",
        ],
        capsys,
    )
    assert code != 0
    assert expected in err
    assert not out_file.exists()
    assert (hub_workspace / "configs" / "hubs.json").read_text(encoding="utf-8") == registry_before


def test_two_hub_end_to_end_chat_plan_and_navigation(hub_workspace, capsys):
    from zhishuxing.webapp.app import create_app

    out_file = hub_workspace / "configs" / "hub_east.json"
    code, _, err = _run_cli(
        [
            "hub-import",
            "--source", VALID_FIXTURE,
            "--hub", "east_hub",
            "--name", "东广场站",
            "--out", out_file,
            "--register",
        ],
        capsys,
    )
    assert code == 0, err
    code, _, err = _run_cli(["kb-ingest", "--hub", "east_hub"], capsys)
    assert code == 0, err

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    svc = app.extensions["service"]
    try:
        # 1) 公开注册表含两项，默认项仍是 shenzhen_north
        hubs_resp = client.get("/api/hubs")
        assert hubs_resp.status_code == 200
        hubs = hubs_resp.get_json()["data"]
        assert len(hubs) == 2
        by_id = {item["id"]: item for item in hubs}
        assert set(by_id) == {"shenzhen_north", "east_hub"}
        assert by_id["shenzhen_north"]["default"] is True
        assert by_id["east_hub"]["default"] is False
        assert by_id["east_hub"]["navigation_graph"] == "hub_east.json"

        # 2) 不传 hub 的默认行为仍是深圳北站(导航图与 KB 都走默认枢纽)
        default_chat = client.post(
            "/api/chat", json={"message": "带老人行李多,优先直梯,去地铁前先上趟卫生间,从A口出发"}
        )
        assert default_chat.status_code == 200
        default_data = default_chat.get_json()["data"]
        assert default_data["hub"] == "shenzhen_north"
        assert default_data["route"]["route"][0] == [1, 2]
        assert default_data["kb_refs"]
        assert all("星云" not in ref["title"] for ref in default_data["kb_refs"])
        default_plan = client.post(
            "/api/plan", json={"question": "从A口到地铁闸机", "engine": "hub"}
        )
        assert default_plan.status_code == 200
        assert default_plan.get_json()["data"]["hub"] == "shenzhen_north"
        assert default_plan.get_json()["data"]["route"][0] == [1, 2]

        # 3) 指定 hub 的对话命中第二枢纽导航图与 KB(不串深圳北语料)
        east_chat = client.post(
            "/api/chat",
            json={
                "message": "从西口到东闸机，星云电梯怎么走",
                "session_id": "east-e2e-1",
                "hub": "east_hub",
            },
        )
        assert east_chat.status_code == 200
        east_data = east_chat.get_json()["data"]
        assert east_data["hub"] == "east_hub"
        assert east_data["engine"] == "hub"
        assert east_data["route"]["route"][0] == [1, 5]
        assert east_data["route"]["route"][-1] == [14, 5]
        east_titles = [ref["title"] for ref in east_data["kb_refs"]]
        assert any("东广场" in title for title in east_titles)
        assert all("高铁到地铁" not in title for title in east_titles)

        # 同会话不传 hub:会话级 hub 记忆继续命中第二枢纽语料
        remembered = client.post(
            "/api/chat",
            json={"message": "星云电梯在哪里", "session_id": "east-e2e-1"},
        )
        assert remembered.status_code == 200
        remembered_data = remembered.get_json()["data"]
        assert remembered_data["hub"] == "east_hub"
        assert any("东广场" in ref["title"] for ref in remembered_data["kb_refs"])
        assert all("高铁到地铁" not in ref["title"] for ref in remembered_data["kb_refs"])

        # 新会话不传 hub 仍走默认深圳北 KB
        fresh_default = client.post("/api/chat", json={"message": "星云电梯在哪里"})
        assert fresh_default.status_code == 200
        fresh_data = fresh_default.get_json()["data"]
        assert fresh_data["hub"] == "shenzhen_north"
        assert all("东广场" not in ref["title"] for ref in fresh_data["kb_refs"])

        # 4) 指定 hub 的 /api/plan 用第二枢纽导航图(含硬必经安检 + 别名解析)
        east_plan = client.post(
            "/api/plan",
            json={
                "question": "从西口经安检到东闸机，优先直梯",
                "engine": "hub",
                "hub": "east_hub",
                "prefs": {"note": "优先直梯，不走楼梯"},
            },
        )
        assert east_plan.status_code == 200
        east_plan_data = east_plan.get_json()["data"]
        assert east_plan_data["hub"] == "east_hub"
        assert east_plan_data["route"][0] == [1, 5]
        assert east_plan_data["route"][-1] == [14, 5]
        assert [6, 5] in east_plan_data["route"]  # 硬必经 east_security(别名「安检」)
        assert any("东安检" in detail for detail in east_plan_data["details"])
        assert "soft_via" in east_plan_data and "degraded" in east_plan_data

        # 请求级 hub 不改变默认激活枢纽
        still_default = client.post(
            "/api/plan", json={"question": "从A口到地铁闸机", "engine": "hub"}
        )
        assert still_default.status_code == 200
        assert still_default.get_json()["data"]["route"][0] == [1, 2]

        # 5) /api/navigation/load 按 hub 加载第二枢纽导航图并切换当前网格
        grid_before = client.get("/api/navigation/grid").get_json()["data"]
        assert grid_before["width"] == 30 and grid_before["hub"] == "shenzhen_north"
        loaded = client.post("/api/navigation/load", json={"hub": "east_hub"})
        assert loaded.status_code == 200
        load_data = loaded.get_json()["data"]
        assert load_data["width"] == 16 and load_data["height"] == 10
        assert load_data["hub"] == "east_hub"
        assert load_data["landmarks"]["west_entry"] == [1, 5]
        assert load_data["landmark_labels"]["west_entry"] == "西入口"

        grid_after = client.get("/api/navigation/grid").get_json()["data"]
        assert grid_after["width"] == 16 and grid_after["hub"] == "east_hub"
        assert grid_after["landmark_labels"]["east_gate"] == "东闸机"
        # 切换后不传 hub 的导航规划也走当前第二枢纽图
        nav_plan = client.post("/api/navigation/plan", json={"start": [1, 5], "goal": [14, 5]})
        assert nav_plan.status_code == 200
        route = nav_plan.get_json()["data"]["route"]
        assert route[0] == [1, 5] and route[-1] == [14, 5]
        assert all(0 <= x < 16 and 0 <= y < 10 for x, y in route)

        # 用 file_path 加载注册表中的图也能反查回对应枢纽;加载默认图切回默认枢纽
        by_file = client.post("/api/navigation/load", json={"file_path": str(out_file)})
        assert by_file.status_code == 200 and by_file.get_json()["data"]["hub"] == "east_hub"
        back = client.post(
            "/api/navigation/load", json={"file_path": str(hub_workspace / "configs" / "hub_default.json")}
        )
        assert back.status_code == 200
        assert back.get_json()["data"]["width"] == 30
        assert back.get_json()["data"]["hub"] == "shenzhen_north"

        # 6) 未知 hub 一律 400 错误信封
        for path, payload in (
            ("/api/chat", {"message": "你好", "hub": "no_such_hub"}),
            ("/api/plan", {"question": "从A口到地铁闸机", "engine": "hub", "hub": "no_such_hub"}),
            ("/api/navigation/load", {"hub": "no_such_hub"}),
            ("/api/navigation/plan", {"start": [1, 2], "goal": [28, 12], "hub": "no_such_hub"}),
            ("/api/chat", {"message": "你好", "hub": 123}),
        ):
            resp = client.post(path, json=payload)
            assert resp.status_code == 400, (path, payload)
            body = resp.get_json()
            assert body["ok"] is False and body["error"]
        assert svc.active_hub == "shenzhen_north"
    finally:
        svc.close()


# ------------------------------------------------------------ 多枢纽不串图(评审回归)


def test_chat_with_broken_hub_graph_returns_fixed_error_not_other_hub_route(hub_workspace, capsys):
    """已注册但导航图缺失/损坏的 hub:对话固定文案降级,不得返回激活枢纽(深圳北)的路线。"""
    from zhishuxing.webapp.app import create_app

    configs = hub_workspace / "configs"
    (configs / "damaged_graph.json").write_text("{not valid json", encoding="utf-8")
    registry_path = configs / "hubs.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry["hubs"].extend(
        [
            {
                "id": "missing_hub",
                "name": "缺图枢纽",
                "navigation_graph": "missing_graph.json",
                "kb_hub": "missing_hub",
                "description": "导航图文件不存在",
                "default": False,
            },
            {
                "id": "damaged_hub",
                "name": "坏图枢纽",
                "navigation_graph": "damaged_graph.json",
                "kb_hub": "damaged_hub",
                "description": "导航图 JSON 损坏",
                "default": False,
            },
        ]
    )
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    svc = app.extensions["service"]
    try:
        for hub in ("missing_hub", "damaged_hub"):
            resp = client.post(
                "/api/chat", json={"message": "从A口到地铁闸机", "hub": hub}
            )
            assert resp.status_code == 200
            raw = resp.get_data(as_text=True)
            data = resp.get_json()["data"]
            assert data["hub"] == hub
            assert data["route_error"], "导航图不可用应给固定降级文案"
            assert "route" not in data, "不得返回激活枢纽(深圳北)或其他枢纽的路线"
            assert "1110" not in raw and "38 格" not in raw
            assert "missing_graph.json" not in raw and "damaged_graph.json" not in raw
            assert "枢纽内步行" not in data["reply"]
            # 同一 hub 的 /api/plan 与 /api/navigation/load 保持 400
            plan = client.post(
                "/api/plan",
                json={"question": "从A口到地铁闸机", "engine": "hub", "hub": hub},
            )
            assert plan.status_code == 400
            load = client.post("/api/navigation/load", json={"hub": hub})
            assert load.status_code == 400
        # 默认(不传 hub)仍可正常规划深圳北路线
        default_resp = client.post("/api/chat", json={"message": "从A口到地铁闸机"})
        assert default_resp.status_code == 200
        assert "route" in default_resp.get_json()["data"]
    finally:
        svc.close()


def test_remembered_hub_removed_from_registry_falls_back_without_cross_map(hub_workspace, capsys):
    """会话记忆的 hub 被从注册表移除后:清掉记忆并回退默认枢纽,不把请求串到旧 hub 图。"""
    from zhishuxing.webapp.app import create_app

    out_file = hub_workspace / "configs" / "hub_east.json"
    code, _, err = _run_cli(
        [
            "hub-import",
            "--source", VALID_FIXTURE,
            "--hub", "east_hub",
            "--name", "东广场站",
            "--out", out_file,
            "--register",
        ],
        capsys,
    )
    assert code == 0, err

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    svc = app.extensions["service"]
    try:
        first = client.post(
            "/api/chat",
            json={
                "message": "从西口到东闸机",
                "session_id": "sess-remove-1",
                "hub": "east_hub",
            },
        )
        assert first.status_code == 200
        first_data = first.get_json()["data"]
        assert first_data["hub"] == "east_hub"
        assert first_data["route"]["route"][0] == [1, 5]

        # 从注册表移除 east_hub(模拟枢纽下线/配置调整)
        registry_path = hub_workspace / "configs" / "hubs.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        registry["hubs"] = [entry for entry in registry["hubs"] if entry["id"] != "east_hub"]
        registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        second = client.post(
            "/api/chat",
            json={"message": "从A口到地铁闸机", "session_id": "sess-remove-1"},
        )
        assert second.status_code == 200
        data = second.get_json()["data"]
        assert data["hub"] == "shenzhen_north"
        assert "route" in data
        assert data["route"]["route"][0] == [1, 2]  # 默认枢纽网格上的路线
        assert data["route"]["route"][-1] == [28, 12]
        assert "hub" not in svc.assistant._sessions["sess-remove-1"]
    finally:
        svc.close()


def test_remembered_hub_with_missing_graph_returns_fixed_error_not_other_map(hub_workspace, capsys):
    """会话记忆 hub 仍注册但导航图在重启后缺失:固定文案降级,不串用默认枢纽图。"""
    from zhishuxing.webapp.app import create_app

    out_file = hub_workspace / "configs" / "hub_east.json"
    code, _, err = _run_cli(
        [
            "hub-import",
            "--source", VALID_FIXTURE,
            "--hub", "east_hub",
            "--name", "东广场站",
            "--out", out_file,
            "--register",
        ],
        capsys,
    )
    assert code == 0, err

    app1 = create_app()
    app1.config["TESTING"] = True
    client1 = app1.test_client()
    try:
        first = client1.post(
            "/api/chat",
            json={"message": "从西口到东闸机", "session_id": "sess-missing-1", "hub": "east_hub"},
        )
        assert first.status_code == 200
        assert first.get_json()["data"]["hub"] == "east_hub"
    finally:
        app1.extensions["service"].close()

    out_file.unlink()  # 注册表仍指向 east_hub,但导航图文件消失(等价部署漏文件/被删)

    app2 = create_app()
    app2.config["TESTING"] = True
    client2 = app2.test_client()
    svc2 = app2.extensions["service"]
    try:
        # 新服务进程(缓存为空)按 SQLite 恢复会话记忆 east_hub
        second = client2.post(
            "/api/chat",
            json={"message": "从西口到东闸机", "session_id": "sess-missing-1"},
        )
        assert second.status_code == 200
        raw = second.get_data(as_text=True)
        data = second.get_json()["data"]
        assert data["hub"] == "east_hub"
        assert data["route_error"]
        assert "route" not in data
        assert "1110" not in raw and "38 格" not in raw
        assert "hub_east.json" not in raw
    finally:
        svc2.close()


def test_chat_hub_without_reachable_path_degrades_without_500(hub_workspace, capsys):
    """无解枢纽:对话固定文案降级不 500;缺安检别名时 /api/plan 给明确 400 而非内部地标名。"""
    from zhishuxing.webapp.app import create_app

    payload = {
        "width": 5,
        "height": 3,
        "cell_size_m": 10,
        "blocked": [[2, 0], [2, 1], [2, 2]],
        "cell_tags": {},
        "landmarks": [
            {"id": "west", "x": 0, "y": 1, "label": "西侧", "aliases": ["西口"]},
            {"id": "east", "x": 4, "y": 1, "label": "东侧", "aliases": ["闸机"]},
        ],
    }
    source = hub_workspace / "isolated_exchange.json"
    source.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    out_file = hub_workspace / "configs" / "hub_isolated.json"
    code, _, err = _run_cli(
        [
            "hub-import",
            "--source", source,
            "--hub", "isolated_hub",
            "--name", "隔离枢纽",
            "--out", out_file,
            "--register",
        ],
        capsys,
    )
    assert code == 0, err

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()
    svc = app.extensions["service"]
    try:
        no_security = client.post(
            "/api/plan",
            json={"question": "从西口经安检到闸机", "engine": "hub", "hub": "isolated_hub"},
        )
        assert no_security.status_code == 400
        error_text = no_security.get_json()["error"]
        assert "安检" in error_text and "security" not in error_text

        plan = client.post(
            "/api/plan",
            json={"question": "从西口到闸机", "engine": "hub", "hub": "isolated_hub"},
        )
        assert plan.status_code == 400
        assert "无可行路径" in plan.get_json()["error"]

        chat = client.post(
            "/api/chat", json={"message": "从西口到闸机", "hub": "isolated_hub"}
        )
        assert chat.status_code == 200
        raw = chat.get_data(as_text=True)
        data = chat.get_json()["data"]
        assert data["hub"] == "isolated_hub"
        assert data["route_error"]
        assert "route" not in data
        assert "RuntimeError" not in raw and "(0, 1)" not in raw
        assert "枢纽内步行" not in data["reply"]
    finally:
        svc.close()
