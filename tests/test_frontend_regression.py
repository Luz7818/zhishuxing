"""前端结构回归网（X2-02）：回读保护次序 + a11y 锚点。

出处：核查报告/_体检-2026-11-05/研究三轮-拍板项执行手册.md 第六节（X2-02）。
前置修复：ZX2-1——mobile_app.html finish() 的贴底测量已挪到 append 之前（与桌面
app.js appendChatMessage 同构），本文件把修复后的正确次序钉进门禁。
原则：只断言「结构存在与次序正确」，不断言样式细节——防脆断。
全部走 Flask client 取产物（跟随包路径，CI/安装态都成立），零新依赖。
"""
from __future__ import annotations

import re


def _static(client, path: str) -> str:
    return client.get(path).data.decode("utf-8")


def _fn_body(src: str, header: str, stop: str) -> str:
    """截取 header 起到 stop 首次出现之间的源码段，用于次序断言。"""
    i = src.index(header)
    return src[i : src.index(stop, i)]


# ---- 回读保护（X2-02 核心：测量必须先于 append） ----


def test_chat_autoscroll_measures_before_append_desktop(client):
    src = _static(client, "/static/app.js")
    body = _fn_body(src, "function appendChatMessage", "\nfunction renderProfileChips")
    assert body.index("const nearBottom") < body.index("box.appendChild(el)")
    assert 'nearBottom || role === "user"' in body  # 用户发送始终滚底


def test_chat_autoscroll_measures_before_append_mobile(client):
    """ZX2-1 修复的钉子：finish() 里 chatNearBottom() 测量必须先于 appendChild，
    且 append 之后不得再测（chatNearBottom() 在函数体内只允许出现这一次）——
    长回复落地后距底必 >80px，append 后再测会误判用户已翻阅、贴底跟随失效。"""
    src = _static(client, "/mobile")
    body = _fn_body(src, "const finish = (data) => {", "state.isPlanning = false;")
    assert body.index("chatNearBottom()") < body.index("appendChild(assistantMsgEl(entry))")
    assert body.count("chatNearBottom()") == 1  # 防止 append 后的二次测量回潮
    assert "if (nearBottom) scrollChatBottom();" in body  # 滚底判定用的是 append 前的测量值


# ---- a11y 锚点（2.11.0 实现的结构钉） ----


def test_chat_aria_live_desktop(client):
    html = client.get("/").data.decode("utf-8")
    assert re.search(r'id="chatMessages"[^>]*aria-live="polite"', html)
    assert 'id="toastHost" aria-live="polite"' in html


def test_chat_aria_live_mobile(client):
    html = _static(client, "/mobile")
    assert re.search(r'id="chatLog"[^>]*aria-live="polite"', html)


def test_gallery_keyboard_template(client):
    src = _static(client, "/static/app.js")
    for anchor in (
        'tabindex="0"',
        'role="button"',
        'aria-label="放大查看',
        '"Enter" || e.key === " "',
    ):
        assert anchor in src, f"画廊键盘可达性锚点缺失: {anchor}"


def test_canvas_role_img_labels(client):
    """桌面 5 张画布在 index.html 静态标记里；chatRouteCanvas 由 app.js:1404
    动态注入（模板里无此节点），其 role/aria 锚点在 app.js 源码里钉。"""
    html = client.get("/").data.decode("utf-8")
    for cid in (
        "navCanvas",
        "rewardCanvas",
        "planCanvas",
        "ftLossCanvas",
        "ftMetricCanvas",
    ):
        assert re.search(rf'id="{cid}"[^>]*role="img"[^>]*aria-label=', html), cid
    src = _static(client, "/static/app.js")
    assert re.search(
        r'id="chatRouteCanvas"[^>]*role="img"[^>]*aria-label="[^"]*"',
        src,
    ), "chatRouteCanvas"


def test_reduced_motion_fallbacks_present(client):
    css = _static(client, "/static/style.css")
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert "必须显式落到终态" in css  # 空态插画 reduced 直出终态的哨兵注释(style.css:1371 区)
    assert "@media (prefers-reduced-motion: reduce)" in _static(client, "/mobile")


# ---- v3.0.0 第 3 批：设计系统基座结构断言（方向 1/2 共享令牌与导向语法） ----

_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u27F0-\u27FF\u2B00-\u2BFF\uFE0F]")


def test_sprite_version_and_new_symbols(client):
    html = client.get("/").data.decode("utf-8")
    app_js = _static(client, "/static/app.js")
    icons = _static(client, "/static/assets/icons.svg")
    assert "icons.svg?v=6.0" not in html and "icons.svg?v=6.0" not in app_js
    assert "icons.svg?v=6.1" in html and "icons.svg?v=6.1" in app_js
    for sid in (
        "i-walk", "i-crowd-off", "i-restroom", "i-luggage", "i-clock",
        "i-wheelchair", "i-train", "i-refresh", "i-check", "i-close",
    ):
        assert f'id="{sid}"' in icons, f"icons.svg 缺少 symbol {sid}"
    for sid in ("i-walk", "i-crowd-off", "i-restroom", "i-luggage", "i-clock", "i-wheelchair", "i-train", "i-refresh"):
        block = re.search(rf'<symbol id="{sid}"[^>]*>(.*?)</symbol>', icons, re.S)
        assert block, sid
        assert 'viewBox="0 0 24 24"' in icons[icons.index(f'<symbol id="{sid}"'):icons.index(f'<symbol id="{sid}"') + 120]
        assert 'stroke-width="1.8"' in block.group(1), f"{sid} 未使用 24 网格 1.8px 描边"


def test_preference_chips_and_examples_no_emoji(client):
    html = client.get("/").data.decode("utf-8")
    for cid in ("chipWalk", "chipCrowd", "chipElevator", "chipRestroom"):
        m = re.search(rf'<button class="chip" id="{cid}"[^>]*>(.*?)</button>', html, re.S)
        assert m, cid
        body = m.group(1)
        assert not _EMOJI_RE.search(body), f"{cid} 仍含 emoji: {body!r}"
        assert 'icons.svg?v=6.1#i-' in body, f"{cid} 未使用 sprite 图标"
    examples = re.search(r'<div class="chips" id="chatExamples">(.*?)</div>', html, re.S)
    assert examples
    for chunk in re.findall(r"<button[^>]*>(.*?)</button>", examples.group(1), re.S):
        assert not _EMOJI_RE.search(chunk), f"对话示例仍含 emoji: {chunk!r}"
        assert 'icons.svg?v=6.1#i-' in chunk
    assert "⟳" not in html
    assert "✓" not in _static(client, "/static/style.css")
    assert "✕" not in _static(client, "/static/style.css")


def test_facility_legend_class_driven_and_shared(client):
    html = client.get("/").data.decode("utf-8")
    css = _static(client, "/static/style.css")
    mobile = _static(client, "/mobile")
    app_js = _static(client, "/static/app.js")
    for cls in ("sw-origin", "sw-dest", "sw-elevator", "sw-escalator", "sw-stairs", "sw-crowd", "sw-route", "sw-blocked", "sw-landmark"):
        assert cls in html, f"index.html 图例缺少 {cls}"
        assert f".{cls}" in css, f"style.css 缺少 .{cls}"
    assert "sw-elevator" in mobile and "sw-escalator" in mobile and "sw-stairs" in mobile and "sw-crowd" in mobile
    # 地图与微调图例不再内联 hex/rgba 背景色
    assert not re.search(r'class="swatch"[^>]*style="background', html)
    assert "#22d3ee" not in html and "#38bdf8" not in html
    # 设施说明与三元编码一致(不再是旧的「橙/黄/绿/红格」楼梯/扶梯/直梯/拥挤描述)
    assert "橙/黄/绿/红" not in html
    assert "琥珀实心" in html and "琥珀斜纹" in html and "深琥珀横纹" in html and "红点阵" in html
    assert not re.search(r"color:\s*var\(--t4\)", css)
    assert not re.search(r"color:\s*var\(--t4\)", mobile)
    # 双端设施表统一并实际走 CanvasPattern 纹样
    assert "FACILITY_STYLE" in app_js and "FACILITY_STYLE" in mobile
    assert "createPattern" in app_js and "facilityFill" in app_js
    assert "createPattern" in mobile and "facilityFill" in mobile
    # 移动端图例无内联背景色
    nav_legend = re.search(r'<div class="legend" aria-label="设施图例[^>]*>(.*?)</div>', mobile, re.S)
    assert nav_legend and "style=" not in nav_legend.group(1)


def test_only_hero_gradient_text(client):
    css = _static(client, "/static/style.css")
    mobile = _static(client, "/mobile")
    hits = [line.strip() for line in css.splitlines() if "background-clip: text" in line]
    assert len(hits) == 1, f"style.css 仅 hero h1 em 允许 background-clip:text: {hits}"
    assert ".hero h1 em" in hits[0]
    assert "background-clip: text" not in mobile
    assert ".kpi.accent .kpi-value" in css
    kpi = re.search(r"\.kpi\.accent \.kpi-value\s*\{([^}]*)\}", css)
    assert kpi and "color: var(--t1)" in kpi.group(1) and "tabular-nums" in kpi.group(1)
    assert "linear-gradient" not in kpi.group(1)
    hstat = re.search(r"\.hstat b\s*\{([^}]*)\}", css)
    assert hstat and "color: var(--t1)" in hstat.group(1) and "tabular-nums" in hstat.group(1)
    assert "linear-gradient" not in hstat.group(1)


def test_css_layered_no_duplicate_overrides_and_live_keyframes(client):
    css = _static(client, "/static/style.css")
    layers = ["01 TOKENS", "02 BASE", "03 SHELL/LAYOUT", "04 COMPONENTS", "05 STATES", "06 MOTION", "07 RESPONSIVE", "08 REDUCED"]
    positions = [re.search(r"/\* =+ " + re.escape(layer) + r" ", css).start() for layer in layers]
    assert positions == sorted(positions), "style.css 分层顺序错误"
    base = css[: positions[-2]]  # 07 RESPONSIVE 之前 = 基础/组件/状态/动效层
    assert len(re.findall(r"(?m)^\.main\s*\{", base)) == 1, ".main 底色只允许一处主声明"
    assert base.count(".card:hover {") == 1, ".card:hover 重复覆盖"
    assert len(re.findall(r"\.kpi-value\s*\{[^}]*font-size", base)) == 1, ".kpi-value 字号只允许一处主声明"
    assert len(re.findall(r"(?m)^\.btn\s*\{", base)) == 1, ".btn 基础声明重复"
    assert base.count(".btn:not(.ghost):not(.subtle) {") == 1, ".btn 主色覆盖重复"
    names = set(re.findall(r"@keyframes\s+([\w-]+)", css))
    assert "fadeUp" not in names, "无引用 keyframes fadeUp 未清除"
    for name in names:
        assert re.search(rf"animation\s*:[^;{{}}]*\b{re.escape(name)}\b", css), f"未引用的 @keyframes {name}"
    assert "必须显式落到终态" in css


def test_typography_unified_and_mobile_chinese_overlines(client):
    css = _static(client, "/static/style.css")
    mobile = _static(client, "/mobile")
    admin = _static(client, "/static/admin_login.html")
    app_js = _static(client, "/static/app.js")
    for text, label in ((css, "style.css"), (mobile, "mobile_app.html"), (admin, "admin_login.html")):
        assert "font-synthesis-weight: none" in text, f"{label} 缺少 font-synthesis-weight: none"
    stack = re.search(r"--font-sans:\s*([^;]+);", css)
    assert stack
    order = ['"SF Pro Text"', '"Segoe UI"', "system-ui", '"PingFang SC"', '"HarmonyOS Sans SC"', '"MiSans"', '"Microsoft YaHei"', "sans-serif"]
    pos = [stack.group(1).index(part) for part in order]
    assert pos == sorted(pos), "字体栈顺序不是 拉丁→中文→sans-serif"
    assert 'ui-monospace, "Cascadia Mono", Consolas, monospace' in css
    assert not re.search(r"font-weight:\s*(800|900)", css)
    assert not re.search(r"font-weight:\s*(800|900)", mobile)
    assert "Microsoft YaHei" not in app_js, "app.js 仍硬编码字体名"
    assert "getComputedStyle(document.body).fontFamily" in app_js
    assert "getComputedStyle(document.body).fontFamily" in mobile
    assert not re.search(r'class="ph-over">[A-Za-z]', mobile), "移动端英文眉题未改中文微标签"
    overlines = re.findall(r'class="ph-over">([^<]+)', mobile)
    assert overlines == ["行程票", "站内导向", "我的", "偏好", "系统"]


def test_focus_ring_and_no_legacy_outline_none(client):
    css = _static(client, "/static/style.css")
    mobile = _static(client, "/mobile")
    admin = _static(client, "/static/admin_login.html")
    for text, label in ((css, "style.css"), (mobile, "mobile_app.html"), (admin, "admin_login.html")):
        assert "--focus-ring:" in text, f"{label} 缺少 --focus-ring"
        assert "outline: 2px solid var(--focus-ring)" in text, f"{label} 未用实色焦点环"
        assert "outline: none" not in text, f"{label} 仍有 outline: none 抵消焦点可见性"
        assert "box-shadow: var(--ring)" not in text
    mobile_dark = mobile[mobile.index('html[data-theme="dark"] {'):]
    mobile_dark = mobile_dark[: mobile_dark.index("}")]
    assert "--focus-ring: #a5b4fc" in mobile_dark, "移动端暗色块缺少焦点令牌"
    # 固定夜间场景(深色侧栏 / 欢迎页)必须局部覆盖亮色焦点环,否则 #4338ca 在深底 <3:1
    assert re.search(r"\.sidebar\s*,\s*#view-welcome\s*\{\s*--focus-ring:\s*#a5b4fc\s*;?\s*\}", css), (
        ".sidebar / #view-welcome 缺少 --focus-ring: #a5b4fc 局部覆盖"
    )


def test_signal_palette_purple_exited_flow(client):
    css = _static(client, "/static/style.css")
    mobile = _static(client, "/mobile")
    for text, label in ((css, "style.css"), (mobile, "mobile_app.html")):
        assert not re.search(r"rgba\(\s*124\s*,\s*58\s*,\s*237", text), f"{label} 仍含紫色动线 rgba(124,58,237,…)"
        assert not re.search(r"rgba\(\s*139\s*,\s*92\s*,\s*246", text), f"{label} 仍含紫色动线 rgba(139,92,246,…)"
    assert ".sw-origin { background: var(--path-origin); }" in css
    assert ".sw-dest { background: var(--path-dest); }" in css


def test_radius_and_spacing_scale_normalized(client):
    import re as _re

    for text, label in (
        (_static(client, "/static/style.css"), "style.css"),
        (_static(client, "/static/admin_login.html"), "admin_login.html"),
    ):
        style = _re.search(r"<style>(.*?)</style>", text, _re.S)
        body = _re.sub(r"/\*.*?\*/", "", style.group(1) if style else text, flags=_re.S)
        for m in _re.finditer(r"border-radius:\s*([^;{}]+)", body):
            for v in _re.findall(r"([0-9.]+)px", m.group(1)):
                assert v in {"0", "4", "10", "14", "16", "999"}, f"{label} 非法圆角 {m.group(0)!r}"
        for m in _re.finditer(
            r"(?<![\w-])(padding|margin|gap|row-gap|column-gap|padding-\w+|margin-\w+)\s*:\s*([^;{}]+)", body
        ):
            for v in _re.findall(r"(-?[0-9.]+)px", m.group(2)):
                assert float(v) % 4 == 0, f"{label} 间距未落 4px 刻度: {m.group(0)!r}"
    mobile = _static(client, "/mobile")
    for tok in ("--r-panel: 16px", "--r-panel-sm: 14px", "--r-ctl: 10px", "--r-pill: 999px", "--space-1: 4px", "--space-6: 24px"):
        assert tok in mobile, f"移动端 :root 缺少令牌 {tok}"
    assert "设计令牌" in _static(client, "/static/style.css")


def test_design_doc_exists_and_code_style_points_to_it():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    design = root / "docs" / "DESIGN.md"
    assert design.exists(), "docs/DESIGN.md 未建立"
    text = design.read_text(encoding="utf-8")
    for key in ("站厅白昼", "夜间调度", "--brand-fill", "设施", "纹样", "圆角", "间距", "图标规范", "固定夜间场景", "2.56:1"):
        assert key in text, f"docs/DESIGN.md 缺少 {key}"
    code_style = (root / "docs" / "CODE-STYLE.md").read_text(encoding="utf-8")
    assert "docs/DESIGN.md" in code_style


# ---- v3.0.0 第 4 批：桌面控制台主舞台结构断言（布局层级/高清图表/弹层语义/动效预算） ----

def _section_html(html: str, section_id: str) -> str:
    i = html.index(f'id="{section_id}"')
    j = html.find("<section", i)
    if j < 0:
        j = html.find("</main>", i)
    return html[i:j]


def test_desktop_dialogs_have_modal_semantics(client):
    html = client.get("/").data.decode("utf-8")
    app_js = _static(client, "/static/app.js")
    assert 'id="cmdk-dialog" role="dialog" aria-modal="true" aria-label="命令面板"' in html
    assert 'id="llmPanelDialog" role="dialog" aria-modal="true" aria-label="对话引擎面板"' in html
    assert '<dialog class="lightbox" id="reportLightbox" role="dialog" aria-modal="true"' in html
    assert 'role="listbox"' in html and 'role="option"' in app_js
    assert "aria-activedescendant" in html and "aria-activedescendant" in app_js
    assert 'id="btnCmdkClose"' in html and 'id="btnLLMPanelClose"' in html
    assert "function openModal" in app_js and "function closeModal" in app_js
    assert 'if (event.key !== "Tab") return;' in app_js
    assert "event.shiftKey" in app_js
    assert "trigger.focus()" in app_js
    # 命令面板分组 / 高亮 / 快捷键提示
    assert "cmdk-group-label" in app_js and "<mark>" in app_js
    assert 'hint: "Alt+' in app_js or "Alt+${i + 1}" in app_js
    # 模型微调实验区已移入 RL 视图折叠区,引擎面板只留状态与切换
    rl = _section_html(html, "tab-rl")
    assert "llmExperiment" in rl and "btnFT" in rl and "ftLossCanvas" in rl
    panel = html[html.index('id="llm-panel-mask"'):html.index('id="reportLightbox"')]
    assert "btnFT" not in panel and "btnLLMLoad" in panel


def test_nav_aria_current_switchtab_focus_and_alt_shortcuts(client):
    html = client.get("/").data.decode("utf-8")
    app_js = _static(client, "/static/app.js")
    assert 'data-tab="overview" aria-current="page"' in html
    body = _fn_body(app_js, "function switchTab(tab)", "/* ---------------- 侧栏滑动高亮")
    assert "aria-current" in body
    assert '$("page-title").focus(' in body
    enter = _fn_body(app_js, "function enterApp()", "/* ---------------- 主题")
    assert "page-title" in enter and "focus" in enter
    assert "TAB_ORDER" in app_js and "Alt+1..7" in html
    assert "function isEditableTarget" in app_js
    assert 'event.isComposing || event.keyCode === 229' in app_js


def test_chat_input_ime_composition_guard(client):
    app_js = _static(client, "/static/app.js")
    body = _fn_body(app_js, "function initChat()", "/* ---------------- 统一弹层语义")
    assert "event.isComposing || event.keyCode === 229" in body
    assert 'event.key !== "Enter"' in body


def test_plan_details_and_tips_escaped(client):
    app_js = _static(client, "/static/app.js")
    body = _fn_body(app_js, "function renderPlanResult", "/* 对话路线摘要卡")
    assert "${esc(d)}" in body and "${esc(t)}" in body
    assert "<li>${d}</li>" not in app_js
    assert "<li>${t}</li>" not in app_js
    # 站序时间线使用动线 + 站点圆点,不再用普通 ol.list 详情
    assert 'class="stop-item"' in body and "stop-dot" in body


def test_canvas_dpr_and_chart_readout(client):
    app_js = _static(client, "/static/app.js")
    assert "function fitCanvas" in app_js
    assert "devicePixelRatio" in app_js
    assert "Math.min(window.devicePixelRatio || 1, 2)" in app_js
    assert "setTransform(dpr, 0, 0, dpr, 0, 0)" in app_js
    assert "ResizeObserver" in app_js
    chart = _fn_body(app_js, "function drawLineChart", "function ctxClear")
    for anchor in ("xUnit", "pointermove", "touchmove", "keydown", '"ArrowLeft"', '"ArrowRight"', "drawChartEmpty", "CHART_DRAW_MS"):
        assert anchor in chart, f"drawLineChart 缺少 {anchor}"
    route = _fn_body(app_js, "function animateRoute", "/* 任意网格画布的描线动画")
    assert "reduceMotion()" in route
    assert "560" in route
    assert "const CHART_DRAW_MS = 560;" in app_js
    assert "playArrivalRing" in route


def test_reduced_transparency_covers_all_backdrop_filters(client):
    css = _static(client, "/static/style.css")
    cut = css.index("@media (prefers-reduced-transparency: reduce)")
    rt = css[cut:]
    rt = rt[:rt.index("/* 减弱动效")]
    for sel in (".topbar", ".chat-dock-bar", ".hero-nav", ".hstat", ".feat", ".cmdk-mask", ".llm-panel-mask", ".lightbox::backdrop"):
        assert sel in rt, f"reduced-transparency 缺少 {sel}"
    base = css[:cut]
    active = re.findall(r"(?<![-\w])backdrop-filter:\s*(?!none)([^;]+);", base)
    assert len(active) <= 2, f"桌面同时生效 backdrop-filter 超过预算 2: {active}"
    assert "backdrop-filter: blur(16px) saturate(165%)" in base
    assert "backdrop-filter: blur(16px) saturate(155%)" in base
    assert "哨兵" in rt


def test_stage_grid_layout_primitives_and_chat_summary_card(client):
    html = client.get("/").data.decode("utf-8")
    css = _static(client, "/static/style.css")
    app_js = _static(client, "/static/app.js")
    m = re.search(r"\.stage-grid\s*\{([^}]*)\}", css)
    assert m and "minmax(0,1fr) 320px" in m.group(1)
    assert re.search(r"\.band\s*\{", css)
    assert "@media (max-width: 1180px)" in css
    block_1100 = css[css.index("@media (max-width: 1100px)"):css.index("@media (min-width: 1440px)")]
    assert ".grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }" in block_1100
    block_640 = css[css.index("@media (max-width: 640px)"):]
    assert ".grid-2, .grid-4 { grid-template-columns: 1fr; }" in block_640
    assert re.search(r"@media \(min-width: 1440px\)\s*\{\s*main\s*\{\s*max-width: 1320px;", css)
    assert re.search(r"\.reports-layout\s*\{[^}]*5fr[^}]*7fr", css)
    for sid in ("tab-navigation", "tab-rl", "tab-plan", "tab-reports"):
        sec = _section_html(html, sid)
        assert ("stage-grid" in sec or "band" in sec), f"{sid} 仍是等权卡片流"
    # 规划参数模态已收为地图上方内联 OD 条,保留原控件 id
    nav = _section_html(html, "tab-navigation")
    for cid in ("navStart", "navGoal", "viaChips", "btnNavPlan"):
        assert f'id="{cid}"' in nav, cid
    assert "plan-params-mask" not in nav and "plan-params-mask" not in app_js
    # 对话路线结果改为行程票摘要卡,不再塞整张路线卡与画布
    chat = _fn_body(app_js, "function renderChatAnalysis", "async function sendChat")
    assert "chatRouteCanvas" not in chat and "grid-2" not in chat
    assert "ticket-card" in chat and "ticket-expand" in chat and "applySwitchTabAction" in chat
    assert "chatRouteSlot" in html and "ticket-card" in css
    # 概览:运行态势带 + localStorage 打勾清单(前缀固定)
    overview = _section_html(html, "tab-overview")
    assert "opsBand" in overview and "onboardingSteps" in overview
    assert "zsx_onboarding_v1" in app_js and "ONBOARD_KEY" in app_js
    assert "REPORT_META" in app_js and "reportLightbox" in html


def test_workbench_animation_budget(client):
    css = _static(client, "/static/style.css")
    html = client.get("/").data.decode("utf-8")
    assert "lineFlow" not in css and "heroSheen" not in css and "shimmer" not in css
    assert "background-attachment: fixed" not in css
    assert ".main-col::after" not in css and ".sidebar::after" not in css
    # 工作台不再渲染 hub-lines:只剩欢迎页内 1 处,且 CSS 只作用域 #view-welcome
    assert html.count('class="hub-lines') == 1
    assert "#view-welcome .hub-lines" in css
    for m in re.finditer(r"animation:\s*([^;{}]+)\b(infinite)\b", css):
        name = m.group(1).split()[0]
        assert name in {"hubTravel", "spin", "skeletonPulse"}, f"工作台出现常驻无限动画: {m.group(0)}"
    hub_rule = re.search(r"([^{}]+)\{([^{}]*animation:\s*hubTravel[^{}]*)\}", css)
    assert hub_rule and "#view-welcome .hub-lines" in hub_rule.group(1)
    kpi = re.search(r"\.kpi::before\s*\{([^}]*)\}", css)
    assert kpi and "infinite" not in kpi.group(1)
    dot = re.search(r"\.dot\s*\{([^}]*)\}", css)
    assert dot and "infinite" not in dot.group(1)
    for name in ("kpiArrive", "arrivalRing", "dotFlip", "badgeIn", "stateIn"):
        assert f"@keyframes {name}" in css
        assert re.search(rf"animation\s*:[^;{{}}]*\b{re.escape(name)}\b", css), f"{name} 未被任何动画引用"


def test_motion_rules_cmdk_zero_ms_and_doc(client):
    from pathlib import Path

    css = _static(client, "/static/style.css")
    doc = (Path(__file__).resolve().parents[1] / "docs" / "CODE-STYLE.md").read_text(encoding="utf-8")
    cmdk = re.search(r"(?m)^\.cmdk\s*\{([^}]*)\}", css)
    assert cmdk and "animation:" not in cmdk.group(1), "命令面板打开必须 0ms(不得有入场动画)"
    mask = re.search(r"(?m)^\.cmdk-mask\s*\{([^}]*)\}", css)
    assert mask and "animation:" not in mask.group(1)
    assert "--dur-theme:" in css and "var(--dur-theme)" in css
    assert not re.search(r"(?<![-\w])ease-in(?![-\w])", css), "不得新增/使用 ease-in"
    assert "scale(0)" not in css
    for anchor in ("频次门", "--dur-theme", "--ease-spring", "560ms", "氛围预算", "prefers-reduced-transparency"):
        assert anchor in doc, f"docs/CODE-STYLE.md 缺少 {anchor}"
    assert "scopeNote" not in doc


def test_gallery_lightbox_and_paper_frames(client):
    html = client.get("/").data.decode("utf-8")
    app_js = _static(client, "/static/app.js")
    css = _static(client, "/static/style.css")
    assert '<dialog class="lightbox" id="reportLightbox"' in html
    assert 'id="lightboxCompare"' in html and 'id="lightboxCompareDivider"' in html
    assert 'role="slider"' in html
    assert "REPORT_COMPARE" in app_js and "showModal" in app_js
    assert "pointerdown" in app_js and 'if (compareDragging) setSplitFromClientX' in app_js
    reports = _fn_body(app_js, "function initReports", "/* ---------------- 设置：")
    assert "window.open" not in reports
    assert "window.open(img.src" not in app_js
    assert 'loading="lazy"' in reports and "openLightbox" in reports
    assert "REPORT_META" in reports and "figcaption" in reports
    assert ".output-frame.paper-frame" in css and "aspect-ratio: 4 / 3" in css
    # 暗色主题下纸面仍是固定浅底
    paper = re.search(r"\.output-frame\.paper-frame[^{]*\{([^}]*)\}", css)
    assert paper and "#f7f8fb" in paper.group(1)


def test_lightbox_compare_geometry_matches_report_subplot_layout(client):
    """分屏对比几何:舞台比例必须等于单格裁剪比例,背景等比渲染不被拉伸。

    报告实际子图布局:拥堵热力图 1×3 三联图(4320×1620,取前两格),
    安检排队对比 2×1 两行图(2430×1530,取上下两行)。
    """
    app_js = _static(client, "/static/app.js")
    expected = {
        "congestion_heatmap": {"cols": 3, "rows": 1, "a_col": 0, "b_col": 1},
        "security_queue_comparison": {"cols": 1, "rows": 2, "a_row": 0, "b_row": 1},
    }
    for name, exp in expected.items():
        m = re.search(
            rf"{name}:\s*\{{\s*grid:\s*\{{\s*cols:\s*(\d+),\s*rows:\s*(\d+)\s*\}},\s*"
            rf"a:\s*\{{[^}}]*col:\s*(\d+),\s*row:\s*(\d+),\s*size:\s*\"([^\"]+)\",\s*pos:\s*\"([^\"]+)\"\s*\}},\s*"
            rf"b:\s*\{{[^}}]*col:\s*(\d+),\s*row:\s*(\d+),\s*size:\s*\"([^\"]+)\",\s*pos:\s*\"([^\"]+)\"\s*\}}",
            app_js,
            re.S,
        )
        assert m, f"REPORT_COMPARE 缺少 {name} 元数据"
        cols, rows = int(m.group(1)), int(m.group(2))
        a_col, a_row, a_size, a_pos = int(m.group(3)), int(m.group(4)), m.group(5), m.group(6)
        b_col, b_row, b_size, b_pos = int(m.group(7)), int(m.group(8)), m.group(9), m.group(10)
        assert (cols, rows) == (exp["cols"], exp["rows"])
        if "a_col" in exp:
            assert (a_col, b_col) == (exp["a_col"], exp["b_col"])
        if "a_row" in exp:
            assert (a_row, b_row) == (exp["a_row"], exp["b_row"])

        def pos_pct(idx: int, count: int) -> str:
            return "50%" if count <= 1 else f"{round(idx / (count - 1) * 100)}%"

        for col, row, size, pos in ((a_col, a_row, a_size, a_pos), (b_col, b_row, b_size, b_pos)):
            assert size == f"{cols * 100}% {rows * 100}%", f"{name} background-size 与子图网格不一致"
            assert pos == f"{pos_pct(col, cols)} {pos_pct(row, rows)}", f"{name} background-position 与格位不一致"
        # 单格裁剪比例 → 舞台比例;背景渲染宽高比 = 原图宽高比(宽松缩放因子 1,无拉伸)
        w, h = {"congestion_heatmap": (4320, 1620), "security_queue_comparison": (2430, 1530)}[name]
        stage_ratio = (w * rows) / (h * cols)
        rendered_ratio = (stage_ratio * cols) / rows
        assert abs(rendered_ratio - w / h) < 1e-9, "分屏背景未保持原图等比(会被拉伸)"
        assert abs(stage_ratio - (w / cols) / (h / rows)) < 1e-9, "舞台比例应等于单格裁剪比例"

    # 实现侧:舞台比例由 grid 推导(不再直接用整图 naturalWidth/naturalHeight),并显式设置宽高
    ratio_fn = re.search(r"function compareAspectRatio\(cfg, img\)\s*\{(.*?)\n\}", app_js, re.S)
    assert ratio_fn and "(w * cfg.grid.rows) / (h * cfg.grid.cols)" in ratio_fn.group(1)
    layout_fn = re.search(r"function applyCompareLayout\(cfg\)\s*\{(.*?)\n\}", app_js, re.S)
    assert layout_fn and "stage.style.aspectRatio = String(ratio)" in layout_fn.group(1)
    assert "stage.style.width" in layout_fn.group(1) and "stage.style.height" in layout_fn.group(1)
    toggle_fn = _fn_body(app_js, "function toggleLightboxCompare()", "function renderLightbox()")
    assert "applyCompareLayout(cfg)" in toggle_fn
    assert "stage.style.aspectRatio = img && img.naturalWidth" not in toggle_fn
    assert 'stage.style.aspectRatio = img && img.naturalWidth' not in app_js


# ---- v3.0.0 第 5 批：移动端站牌与行程票（站序条/粘性主按钮/氛围减法/无障碍/离线诚实化） ----

def _mobile_style(mobile: str) -> str:
    m = re.search(r"<style>(.*?)</style>", mobile, re.S)
    assert m, "mobile_app.html 缺少内联 style"
    return m.group(1)


def _keyframe_blocks(css: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in re.finditer(r"@keyframes\s+([\w-]+)\s*\{", css):
        i, depth = m.end(), 1
        while i < len(css) and depth:
            if css[i] == "{":
                depth += 1
            elif css[i] == "}":
                depth -= 1
            i += 1
        out[m.group(1)] = css[m.end(): i - 1]
    return out


def _infinite_decls(css: str, names: list[str]) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    for m in re.finditer(r"animation\s*:\s*([^;{}]*)", css):
        decl = m.group(1)
        if "infinite" not in decl:
            continue
        open_idx = css.rfind("{", 0, m.start())
        seg_start = css.rfind("}", 0, open_idx)
        sel = css[seg_start + 1: open_idx]
        if "{" in sel:
            sel = sel.rsplit("{", 1)[-1]
        used = [n for n in names if re.search(rf"\b{re.escape(n)}\b", decl)]
        out.append((sel.strip(), used))
    return out


def test_mobile_dialogs_focus_native_buttons_and_aria_current(client):
    mobile = _static(client, "/mobile")
    assert re.search(r'id="historySheet"[^>]*role="dialog"[^>]*aria-modal="true"', mobile)
    assert 'id="closeHistoryBtn"' in mobile
    open_body = _fn_body(mobile, "function openHistory(trigger)", "function closeHistory(restoreFocus")
    assert ".focus(" in open_body and "Escape" in open_body and "e.key !== 'Tab'" in open_body
    assert "historyKeyHandler" in open_body and "shiftKey" in open_body
    close_body = _fn_body(mobile, "function closeHistory(restoreFocus", "/* ---------------- 定位")
    assert "historyTrigger.focus(" in close_body
    # 底栏 / 设置可点行改原生 <button>;活动项 aria-current + 切页聚焦页面标题
    assert '<div class="nav-item' not in mobile
    assert mobile.count('<button type="button" class="nav-item') == 4
    assert 'aria-current="page"' in mobile
    sw = _fn_body(mobile, "function switchPage(pageId)", "function moveNavPill")
    assert "aria-current" in sw and "heading.focus" in sw
    assert 'next.querySelector(\'h2[tabindex="-1"]\')' in sw
    assert mobile.count('<h2 tabindex="-1">') >= 5
    assert 'id="chatPage"' in mobile and 'id="chatTitle" tabindex="-1"' in mobile
    for bid in ("btnOpenPref", "btnInstall", "btnOpenSettings"):
        assert re.search(rf'<button type="button" class="setting-row setting-btn" id="{bid}"', mobile), bid
    assert 'class="setting-row" role="button"' not in mobile
    # #crowdHead 键盘可达(Enter/Space + preventDefault,同步 aria-expanded)
    assert 'id="crowdHead" role="button" tabindex="0" aria-expanded="false"' in mobile
    crowd_js = _fn_body(mobile, "const toggleCrowd = () => {", "$('btnSwapNav')")
    assert "aria-expanded" in crowd_js
    assert "e.key === 'Enter' || e.key === ' '" in crowd_js and "e.preventDefault()" in crowd_js


def test_mobile_touch_targets_and_ticket_wayfinding(client):
    mobile = _static(client, "/mobile")
    css = re.sub(r"/\*.*?\*/", "", _mobile_style(mobile), flags=re.S)
    # 触控目标:关键控件 ≥44px
    for sel, anchor in (
        ("icon-btn", "width: 44px; height: 44px"),
        ("tiny-btn", "min-height: 44px"),
        ("nav-swap", "width: 44px; height: 44px"),
        ("quick-chip", "min-height: 44px"),
        ("seg button", "min-height: 44px"),
        ("mode-tab", "min-height: 44px"),
        ("nav-item", "min-height: 44px"),
        ("nextStep summary", "min-height: 44px"),
    ):
        key = ".nav-data summary" if sel == "nextStep summary" else f".{sel}"
        m = re.search(rf"(?<![\w-]){re.escape(key)}\s*\{{([^}}]*)\}}", css)
        assert m, f"缺少 {key} 规则"
        assert anchor in m.group(1), f"{key} 触控目标未达 44px: {m.group(1)[:120]}"
    assert ".switch::before" in css and "inset: -8px" in css
    assert "button.chip" in css and "min-height: 44px" in css
    # 路线页 → 行程票:保留 OD 打孔票卡与线路徽章,新增站序条与 3 主 1 次 KPI
    route = _section_html(mobile, "routePage")
    assert "od-ticket" in route and "od-perf" in route and 'class="perf-ico"' in route
    assert 'class="line-badges ticket-lines"' in route and "lb-rail" in route
    assert 'id="stopStrip"' in route and route.count('class="seq-node"') == 4
    for label in ("起点", "安检", "闸机", "站台"):
        assert f'<span class="seq-label">{label}</span>' in route, label
    assert 'class="seq-dot"' in route and 'class="seq-link"' in route
    assert 'class="card kpi minor" id="kpiCard4"' in route
    assert "grid-template-columns: repeat(3, 1fr)" in css
    # 粘性主按钮:btnShare 从页底移入 #routeActions(滚动页之外,bottom-nav 上方 + safe-area)
    assert 'id="routeActions"' in mobile and 'id="btnStartNav"' in mobile and 'id="btnShare"' in mobile
    assert mobile.index('id="routeActions"') > mobile.index("</main>")
    assert mobile.index('id="routeActions"') < mobile.index('id="btnShare"')
    actions = re.search(r"\.route-actions\s*\{([^}]*)\}", css, re.S)
    assert actions and actions.group(1).strip().startswith("position: fixed")
    assert "bottom: calc(82px + env(safe-area-inset-bottom))" in actions.group(1)
    assert "width: min(600px, calc(100% - 32px))" in actions.group(1)
    assert re.search(r"#routePage\s*\{\s*padding-bottom:\s*calc\(160px \+ env\(safe-area-inset-bottom\)\)", css)
    assert "env(safe-area-inset-left)" in css and "env(safe-area-inset-right)" in css
    sw_body = _fn_body(mobile, "function switchPage(pageId)", "function moveNavPill")
    assert "syncRouteActions()" in sw_body
    assert "function syncRouteActions()" in mobile
    assert "syncRouteActions()" in _fn_body(mobile, "function renderRoutePage(data)", "function shareRoute")
    # 站内导航页:下一步大字号指令 + canvas role/aria + 文本替代表
    nav = _section_html(mobile, "navPage")
    assert 'id="nextStep"' in nav and 'id="nextStepText"' in nav and "下一步" in nav
    assert re.search(r'id="nextStep"[^>]*aria-live="polite"', nav)
    assert re.search(r'id="navCanvas"[^>]*role="img"[^>]*aria-label="站内导航网格图', nav)
    assert 'aria-describedby="navResultText nextStepText"' in nav
    assert re.search(r'id="navResultBar"[^>]*aria-live="polite"', nav)
    assert 'id="navData"' in nav and 'id="navDataBody"' in nav
    plan = _fn_body(mobile, "async function planNav()", "async function loadScenarios")
    assert "setTextTick($('nextStepText')" in plan
    assert "$('navCanvas').setAttribute('aria-label'" in plan
    assert "renderNavData" in plan and "directionLabel" in plan


def test_mobile_nav_route_reduced_motion(client):
    mobile = _static(client, "/mobile")
    body = _fn_body(mobile, "function animateNavRoute()", "async function planNav()")
    assert "matchMedia('(prefers-reduced-motion: reduce)')" in body
    assert "drawGrid(1)" in body and "return" in body


def test_mobile_prefs_note_offline_badge_ime_and_contract(client):
    mobile = _static(client, "/mobile")
    req = _fn_body(mobile, "async function requestChat(message)", "async function sendChat(text)")
    for key in ("strategy:", "walk:", "crowd:", "note:"):
        assert key in req, f"requestChat prefs 缺少 {key}"
    assert "state.prefs.note" in req
    assert "transit:" not in req and "pace:" not in req
    assert 'data-pref-type="transit"' not in mobile and 'data-pref-type="pace"' not in mobile
    assert "PREF_LABELS.transit" not in mobile and "PREF_LABELS.pace" not in mobile
    # 离线常驻徽章 + 在线/离线同步 + 本地演示回退保留
    assert 'id="offlineBadge"' in mobile and "离线演示" in mobile
    assert "$('offlineBadge').hidden = online" in mobile
    assert "window.addEventListener('online'" in mobile and "window.addEventListener('offline'" in mobile
    assert "function mockChat(" in mobile and "renderDegradeBanner" in mobile
    # 输入法组合态不误发;Shift+Enter 换行保留;先测后插次序锚点在既有用例
    key_handler = _fn_body(mobile, "$('chatInput').addEventListener('keydown'", "document.querySelectorAll('#quickRow")
    assert "e.isComposing || e.keyCode === 229" in key_handler
    assert "!e.shiftKey" in key_handler and "e.preventDefault()" in key_handler
    assert re.search(r'id="chatLog"[^>]*aria-live="polite"', mobile)
    # 既有 6 类接口路径保持
    for ep in (
        "/api/chat'", "/api/chat/reset", "/api/settings", "/api/navigation/grid",
        "/api/navigation/plan", "/api/scenarios", "/api/dashboard/run",
    ):
        assert ep in mobile, f"移动端接口契约缺失: {ep}"


def test_mobile_design_scale_radius_spacing_typography(client):
    mobile = _static(client, "/mobile")
    style = _mobile_style(mobile)
    body = re.sub(r"/\*.*?\*/", "", style, flags=re.S)
    for m in re.finditer(r"border-radius:\s*([^;{}]+)", body):
        for value, unit in re.findall(r"([0-9.]+)(px|%)", m.group(1)):
            if unit == "%":
                assert value == "50", f"移动端圆形半径应为 50%: {m.group(0)}"
            else:
                assert value in {"0", "4", "10", "14", "16", "999"}, f"移动端非法圆角 {m.group(0)!r}"
    for m in re.finditer(
        r"(?<![\w-])(padding|margin|gap|row-gap|column-gap|padding-\w+|margin-\w+)\s*:\s*([^;{}]+)", body
    ):
        for value in re.findall(r"(-?[0-9.]+)px", m.group(2)):
            assert float(value) % 4 == 0, f"移动端间距未落 4px 刻度: {m.group(0)!r}"
    for m in re.finditer(r'style="([^"]*)"', mobile):
        inline = m.group(1)
        assert "radius" not in inline
        for d in re.finditer(
            r"(?<![\w-])(padding|margin|gap|row-gap|column-gap|padding-\w+|margin-\w+)\s*:\s*([^;]+)", inline
        ):
            for value in re.findall(r"(-?[0-9.]+)px", d.group(2)):
                assert float(value) % 4 == 0, f"移动端内联间距未落 4px 刻度: {inline!r}"
    assert not re.search(r"font-weight:\s*(800|900)", mobile)
    assert "var(--primary" not in mobile
    assert "font-synthesis-weight: none" in mobile
    assert "--font-mono" in mobile and "getComputedStyle(document.body).fontFamily" in mobile
    # 英文眉题 0 处(既有用例同时钉具体中文标签)
    assert not re.search(r'class="ph-over">[A-Za-z]', mobile)


def test_mobile_motion_budget_backdrop_and_reduced_blocks(client):
    mobile = _static(client, "/mobile")
    style = _mobile_style(mobile)
    css = re.sub(r"/\*.*?\*/", "", style, flags=re.S)
    assert "glowBreath" not in mobile and "icoBreath" not in mobile
    assert not re.search(r"dashFlow[^;{}]*infinite", css)
    kf = _keyframe_blocks(css)
    assert kf, "未解析到移动端关键帧"
    inf = _infinite_decls(css, list(kf))
    splash_only = {"orbBreath", "hubTravel", "hintBreath"}
    for sel, names in inf:
        if any(n in splash_only for n in names):
            assert ".splash" in sel, f"氛围循环 {names} 越出启动屏: {sel}"
    nonsplash = [(sel, [n for n in names if n not in splash_only]) for sel, names in inf if ".splash" not in sel]
    ns_names: set[str] = set()
    persistent: list[str] = []
    for sel, names in nonsplash:
        ns_names.update(names)
        if not any(k in sel for k in (".loading", ".skeleton", ".bubble-typing", ".listening")):
            persistent.extend(names)
    assert ns_names <= {"pulseBar", "tierPulse", "spin", "shimmer", "dotBlink", "listenPulse"}, ns_names
    # 常驻无限循环 ≤2 类:仅客流脉冲与高拥挤态呼吸(均为 transform/opacity)
    assert set(persistent) == {"pulseBar", "tierPulse"}, persistent
    for name in ns_names:
        props = set(re.findall(r"([a-z-]+)\s*:", kf[name]))
        allowed = {"transform", "opacity"}
        if name == "shimmer":
            allowed.add("background-position")
            assert "按需保留" in mobile, "shimmer 例外必须就地注明按需保留"
        assert props <= allowed, f"{name} 无限动画使用非合成属性: {props}"
    for name in kf:
        assert re.search(rf"animation\s*:[^;{{}}]*\b{re.escape(name)}\b", css), f"未引用关键帧 {name}"
    # backdrop-filter:静态壳只保留 bottom-nav 一层;顶栏/输入条/toast 已改实色
    cut_rt = css.index("@media (prefers-reduced-transparency: reduce)")
    base = css[:cut_rt]
    base_backdrop: dict[str, str] = {}
    for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", base):
        sel, decl = m.group(1).strip(), m.group(2)
        if re.search(r"(?<![-\w])backdrop-filter\s*:\s*(?!none)\S", decl):
            base_backdrop[sel] = decl
    shell = {s for s in base_backdrop if s not in {".splash-mark", ".sheet-mask"}}
    assert shell == {".bottom-nav"}, f"静态壳仅允许 bottom-nav 一层 backdrop-filter: {shell}"
    assert set(base_backdrop) == {".splash-mark", ".sheet-mask", ".bottom-nav"}, set(base_backdrop)
    for sel in (".topbar", ".composer-wrap", ".toast"):
        assert re.search(rf"{re.escape(sel)}\s*\{{[^}}]*background:\s*var\(--surface\)", base), f"{sel} 应改实色"
    # reduced-transparency 覆盖所有 backdrop-filter 选择器(含 splash-mark / sheet-mask)
    rt = css[cut_rt:]
    rt = rt[: rt.index("@media (min-width: 700px)")]
    for sel in (".topbar", ".bottom-nav", ".composer-wrap", ".toast", ".splash-mark", ".sheet-mask"):
        assert sel in rt, f"reduced-transparency 缺少 {sel}"
    for sel in base_backdrop:
        assert sel in rt, f"reduced-transparency 未覆盖 {sel}"
    assert "哨兵" in mobile and "backdrop-filter: none" in rt
    assert "background: #0b1020" in rt  # sheet-mask 回退实色
    # reduced-motion 哨兵与终态
    rm = css[css.index("@media (prefers-reduced-motion: reduce)"): cut_rt]
    assert "必须显式落到终态" in mobile and "必须显式落到终态" in style
    assert ".flow" in rm and "stroke-dashoffset: 0" in rm
    assert ".seq-dot" in rm and "animation-duration: .01ms !important" in rm
    # 时长/缓动纪律
    assert "--dur-theme: .26s" in css and "var(--dur-theme)" in css
    assert css.count("var(--ease-spring)") == 2
    assert "transform var(--dur-3) var(--ease-spring)" in css
    assert "transform var(--dur-4) var(--ease-spring)" in css
    assert not re.search(r"(?<![-\w])ease-in(?![-\w])", css)
    assert "scale(0)" not in css


def test_mobile_manifest_and_sw_contract(client):
    manifest = client.get("/mobile/manifest.webmanifest").data.decode("utf-8")
    mobile = _static(client, "/mobile")
    sw_text = client.get("/mobile/sw.js").data.decode("utf-8")
    assert '"theme_color": "#4f46e5"' in manifest
    assert '"background_color": "#f5f6fa"' in manifest
    assert '<meta name="theme-color" content="#4f46e5" />' in mobile
    assert "'#0b101e' : '#4f46e5'" in mobile
    # 预缓存资源清单未增删,不升 CACHE_NAME;map.png 三处引用不改名
    assert 'CACHE_NAME = "zhishuxing-mobile-v15"' in sw_text
    assert sw_text.count('"./map.png"') == 1
    assert mobile.count("./map.png") == 2
    assert "AR.gif 放入 web/mobile/ 即可启用" in mobile
    assert "VR.png" not in sw_text


# ---- v3.0.0 第 6 批：联调收口（跨端偏好契约 / 设施三元表 / 动效与无障碍兜底断言） ----

def _prefs_keys(body: str) -> set[str]:
    m = re.search(r"prefs:\s*\{([^}]*)\}", body, re.S)
    assert m, "未找到 prefs 对象字面量"
    return set(re.findall(r"(?m)^\s*(\w+)\s*:", m.group(1)))


def test_cross_end_prefs_field_sets_desktop_vs_mobile(client):
    """移动端 requestChat 发 strategy/walk/crowd/note;桌面 sendChat 只发 strategy/walk/crowd。

    差异集合必须恰好是 {"note"}:移动端备注靠 note 进入 profile_from_api_prefs,
    不生效键(transit/pace)不得出现在移动端请求体。
    """
    app_js = _static(client, "/static/app.js")
    mobile = _static(client, "/mobile")
    desktop_body = _fn_body(app_js, "async function sendChat", "function initChat()")
    mobile_body = _fn_body(mobile, "async function requestChat(message)", "async function sendChat(text)")
    desktop_keys = _prefs_keys(desktop_body)
    mobile_keys = _prefs_keys(mobile_body)
    assert desktop_keys == {"strategy", "walk", "crowd"}
    assert mobile_keys == {"strategy", "walk", "crowd", "note"}
    assert mobile_keys - desktop_keys == {"note"}
    assert desktop_keys - mobile_keys == set()
    assert not ({"transit", "pace"} & mobile_keys)
    assert "state.prefs.note" in mobile_body
    assert 'id="prefNote"' in mobile


def test_facility_triple_encoding_shared_and_legend_token_driven(client):
    """设施「色+纹样+字」:双端表逐项一致,图例无内联 hex,色块由 .sw-* 令牌驱动。"""
    html = client.get("/").data.decode("utf-8")
    css = _static(client, "/static/style.css")
    app_js = _static(client, "/static/app.js")
    mobile = _static(client, "/mobile")
    pattern = re.compile(
        r"(\w+)\s*:\s*\{\s*label:\s*\"([^\"]+)\",\s*color:\s*\"(#[0-9a-fA-F]{6})\",\s*"
        r"pattern:\s*\"([^\"]+)\",\s*patternLabel:\s*\"([^\"]+)\"\s*\}"
    )

    def table(src: str) -> dict[str, tuple[str, str, str, str]]:
        m = re.search(r"FACILITY_STYLE\s*=\s*\{(.*?)\n\s*\};", src, re.S)
        assert m, "缺少 FACILITY_STYLE 设施表"
        return {
            row.group(1): (row.group(2), row.group(3).lower(), row.group(4), row.group(5))
            for row in pattern.finditer(m.group(1))
        }

    desktop = table(app_js)
    mobile_table = table(mobile)
    assert desktop == mobile_table, "桌面与移动端设施表不一致"
    expected = {
        "elevator": ("直梯", "solid", "实心"),
        "escalator": ("扶梯", "diagonal", "斜纹"),
        "stairs": ("楼梯", "horizontal", "横纹"),
        "crowd": ("拥挤区", "dots", "点阵"),
    }
    assert set(desktop) == set(expected)
    for tag, (label, pattern_key, pattern_label) in expected.items():
        assert desktop[tag][0] == label, f"{tag} 中文标签不一致"
        assert desktop[tag][2] == pattern_key, f"{tag} 纹样键不一致"
        assert desktop[tag][3] == pattern_label, f"{tag} 纹样中文名不一致"
    # 图例色块全部由 .sw-* 类驱动:index.html 的 legend 内不写内联 style/hex
    legends = re.findall(r'<div class="legend[^"]*"[^>]*>(.*?)</div>', html, re.S)
    assert len(legends) >= 2
    for block in legends:
        assert "style=" not in block and "#" not in block, f"图例仍含内联颜色: {block[:120]}"
    for cls, token in (
        ("sw-origin", "--path-origin"),
        ("sw-dest", "--path-dest"),
        ("sw-route", "--path-route"),
        ("sw-elevator", "--fac-elevator"),
        ("sw-escalator", "--fac-escalator"),
        ("sw-stairs", "--fac-stairs"),
        ("sw-crowd", "--fac-crowd"),
    ):
        m = re.search(rf"(?m)^\.{cls}\s*\{{([^}}]*)\}}", css, re.S)
        assert m and f"var({token})" in m.group(1), f".{cls} 未引用 {token}"


def test_desktop_touch_targets_and_reduced_transparency_selector_coverage(client):
    css = _static(client, "/static/style.css")
    for sel in (".icon-btn", ".theme-btn", ".side-toggle"):
        m = re.search(rf"(?m)^{re.escape(sel)}\s*\{{([^}}]*)\}}", css)
        assert m, f"缺少 {sel} 规则"
        assert "width: 32px" in m.group(1) and "height: 32px" in m.group(1), f"{sel} 触控目标不足 32px"
    cut = css.index("@media (prefers-reduced-transparency: reduce)")
    rt = css[cut : cut + css[cut:].index("/* 减弱动效")]
    base = re.sub(r"/\*.*?\*/", "", css[:cut], flags=re.S)
    selectors: set[str] = set()
    for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", base):
        if re.search(r"(?<![-\w])backdrop-filter\s*:\s*(?!none)\S", m.group(2)):
            for sel in m.group(1).split(","):
                sel = sel.strip()
                if sel:
                    selectors.add(sel)
    assert selectors == {".topbar", ".chat-dock-bar"}, f"桌面 backdrop-filter 预算/选择器变化: {selectors}"
    for sel in selectors:
        assert sel in rt, f"reduced-transparency 缺少 {sel} 的实色回退"
    assert "backdrop-filter: none" in rt and "哨兵" in rt


def test_no_emoji_glyphs_and_sprite_references_consistent(client):
    surfaces = {
        "index.html": client.get("/").data.decode("utf-8"),
        "app.js": _static(client, "/static/app.js"),
        "style.css": _static(client, "/static/style.css"),
        "admin_login.html": _static(client, "/static/admin_login.html"),
        "mobile_app.html": _static(client, "/mobile"),
    }
    for label, text in surfaces.items():
        assert not _EMOJI_RE.search(text), f"{label} 仍含 emoji"
        for glyph in ("⟳", "✓", "✕"):
            assert glyph not in text, f"{label} 仍含字形符号 {glyph}"
    icons = _static(client, "/static/assets/icons.svg")
    refs = re.findall(r"icons\.svg\?v=([\w.]+)#([\w-]+)", surfaces["index.html"] + surfaces["app.js"])
    assert refs, "未找到 sprite 引用"
    assert {ver for ver, _ in refs} == {"6.1"}, "sprite 引用版本不一致"
    symbols = set(re.findall(r'<symbol id="([^"]+)"', icons))
    missing = {sid for _, sid in refs} - symbols
    assert not missing, f"引用了不存在的 symbol: {sorted(missing)}"


def test_desktop_modal_wiring_and_route_motion_guards(client):
    app_js = _static(client, "/static/app.js")
    mobile = _static(client, "/mobile")
    # cmdk / llm-panel 共用 openModal,打开即初始聚焦;document 级 Escape 关闭并归还触发器
    assert 'openModal($("llm-panel-mask"), $("llmPanelDialog"), trigger || $("btnDockTools"), $("btnLLMPanelClose"))' in app_js
    assert 'openModal($("cmdk-mask"), $("cmdk-dialog"), cmdkTrigger, $("cmdk-input"))' in app_js
    modal_js = _fn_body(
        app_js,
        'document.addEventListener("keydown", (event) => {\n  if (!modalState.mask) return;',
        "/* ---------------- 对话引擎面板",
    )
    assert 'event.key === "Escape"' in modal_js and "closeModal();" in modal_js
    assert 'event.key !== "Tab"' in modal_js and "event.shiftKey" in modal_js
    close_js = _fn_body(app_js, "function closeModal", "/* document 级 Escape")
    assert "trigger.focus()" in close_js
    # 两端路线描线函数入口均先判 reduced-motion 并直出终态
    desktop_route = _fn_body(app_js, "function animateRoute", "/* 任意网格画布的描线动画")
    assert "reduceMotion()" in desktop_route
    mobile_route = _fn_body(mobile, "function animateNavRoute()", "async function planNav()")
    assert "matchMedia('(prefers-reduced-motion: reduce)')" in mobile_route
    assert "drawGrid(1)" in mobile_route and "return" in mobile_route


def test_sidebar_nav_pill_sync_and_single_active_indicator(client):
    css = _static(client, "/static/style.css")
    app_js = _static(client, "/static/app.js")
    init_fn = _fn_body(app_js, "function initNavPill()", "function moveNavPill(instant)")
    assert "ResizeObserver" in init_fn and "ro.observe(sidebar)" in init_fn
    toggle_fn = _fn_body(app_js, "function setSideCollapsed(collapsed)", "function initSideToggle")
    assert "moveNavPill(true)" in toggle_fn and "requestAnimationFrame" in toggle_fn
    # 单活动指示:药丸承载背景,不再叠加左侧竖条造成切换瞬间双当前项
    assert ".nav-item.active::before" not in css
    assert ".nav-item.active .nv-ico { color: #a5f3fc; }" in css
    # 81 收起态隐藏分组文字,用组间间距替代 9px 小字;不再占位
    assert "#app.side-collapsed .nav-label { display: none; }" in css
    assert "#app.side-collapsed .nav-label + .nav-item { margin-top: 12px; }" in css
    # 侧栏图标动效:光晕 ::before + 精确指针悬停微抬 + 切换活动项一次性弹起
    assert ".nav-item .nv-ico::before" in css
    assert ".nav-item.active .nv-ico::before" in css
    assert "@keyframes navIconPop" in css and ".nav-item .nv-ico.nav-pop" in css
    hover_block = css[css.index("@media (hover: hover) and (pointer: fine)"):]
    assert ".nav-item:hover .nv-ico .ic { transform: translateY(-2px) scale(1.14) rotate(-6deg); }" in hover_block
    switch_fn = _fn_body(app_js, "function switchTab(tab)", "/* ---------------- 侧栏滑动高亮")
    assert 'activeIco.classList.add("nav-pop")' in switch_fn
    assert "reduceMotion()" in switch_fn and "NAV_ICON_POP_MS" in app_js


def test_dock_head_prevents_wrap_and_compacts_float_panel(client):
    css = _static(client, "/static/style.css")
    title = re.search(r"(?m)^\.dock-head b\s*\{([^}]*)\}", css)
    assert title and "white-space: nowrap" in title.group(1) and "text-overflow: ellipsis" in title.group(1)
    actions = re.search(r"(?m)^\.dock-head-actions\s*\{([^}]*)\}", css)
    assert actions and "flex: none" in actions.group(1)
    action_btn = re.search(r"(?m)^\.dock-head-actions \.btn\s*\{([^}]*)\}", css)
    assert action_btn and "white-space: nowrap" in action_btn.group(1)
    float_head = re.search(r"(?m)^\.chat-dock\.float \.dock-head\s*\{([^}]*)\}", css)
    assert float_head and "padding: 12px" in float_head.group(1)
    assert ".chat-dock.float .chat-dock-bar .dock-cmdk-hint" in css
    assert ".chat-dock.float .chat-dock-bar .dock-mode-badge { display: none; }" in css
    assert "@media (max-width: 520px)" in css and ".chat-dock.float .dock-head .badge { display: none; }" in css
    inner = re.search(r"(?m)^\.dock-body-inner\s*\{([^}]*)\}", css, re.S)
    assert inner and "justify-content: flex-end" in inner.group(1)
    chat_box = re.search(r"(?m)^\.dock-body-inner \.chat-box\s*\{([^}]*)\}", css)
    assert chat_box and "flex: 0 1 auto" in chat_box.group(1)


def test_cmdk_focus_ring_is_container_level(client):
    css = _static(client, "/static/style.css")
    head = re.search(r"(?m)^\.cmdk-head\s*\{([^}]*)\}", css)
    assert head and "padding: 8px 12px" in head.group(1) and "position: relative" in head.group(1)
    assert ".cmdk-head::after" in css and ".cmdk-head:focus-within::after" in css
    assert "border-color: var(--focus-ring)" in _fn_body(
        css, ".cmdk-head:focus-within::after", "\n.cmdk-head > .ic"
    )
    focus = re.search(r"(?m)^\.cmdk input:focus\s*\{([^}]*)\}", css)
    assert focus and "outline: 2px solid var(--focus-ring)" not in focus.group(1)
    assert "outline: 2px solid transparent" in focus.group(1)


def test_settings_layout_sticky_topbar_and_typography(client):
    html = client.get("/").data.decode("utf-8")
    css = _static(client, "/static/style.css")
    app_js = _static(client, "/static/app.js")
    assert '<div class="grid-2 settings-grid">' in html
    assert 'class="table settings-fallback-table"' in html
    assert '<span class="nowrap">「清除」按钮</span>' in html
    grid = re.search(r"(?m)^\.settings-grid\s*\{([^}]*)\}", css)
    assert grid and "minmax(0, 1.55fr)" in grid.group(1) and "align-items: start" in grid.group(1)
    sticky = re.search(r"(?m)^\.settings-grid > \.card:last-child\s*\{([^}]*)\}", css)
    assert sticky and "position: sticky" in sticky.group(1)
    block_1100 = css[css.index("@media (max-width: 1100px)"):css.index("@media (min-width: 1440px)")]
    assert ".settings-grid > .card:last-child { position: static; }" in block_1100
    first_col = re.search(r"\.settings-fallback-table td:first-child\s*\{([^}]*)\}", css)
    assert first_col and "white-space: nowrap" in first_col.group(1)
    assert "@media (min-width: 1101px) and (max-width: 1380px)" in css
    assert ".settings-fallback-table tr { display: block; padding: 12px 0;" in css
    assert "--topbar-bg: rgba(255,255,255,.94)" in css
    assert "--topbar-bg: rgba(11,16,30,.94)" in css
    assert ".nowrap { white-space: nowrap; }" in css
    assert "function formatMaskedValue" in app_js and "***（长度 $1）" in app_js
    assert "策略：" in html and "策略:" not in html
