"""设计令牌对比度与同值测试（v3.0.0 第 3 批 · 方向 1/2 共享基座）。

按 WCAG 2.x 相对亮度公式直接计算对比度（不依赖浏览器/渲染工具）：
- 正文与小字 ≥ 4.5:1；大字与 UI 图形（焦点环/路径令牌）≥ 3:1。
- 解析 style.css、web/mobile/mobile_app.html、static/admin_login.html 的明暗令牌块，
  断言双端 + admin_login 同名令牌同值、设施/路径令牌不撞色、审查点名的低对比对归零。
"""
from __future__ import annotations

import re


# ---------------------------------------------------------------- 颜色与对比度

def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    h = color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 6:
        return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    raise AssertionError(f"不是十六进制颜色: {color!r}")


def _rgba(color: str) -> tuple[float, float, float, float]:
    color = color.strip().lower()
    if color.startswith("#"):
        r, g, b = _hex_to_rgb(color)
        return r, g, b, 1.0
    m = re.fullmatch(r"rgba?\(([^)]+)\)", color)
    if not m:
        raise AssertionError(f"无法解析颜色: {color!r}")
    parts = [p.strip() for p in m.group(1).split(",")]
    r, g, b = (float(p) for p in parts[:3])
    a = float(parts[3]) if len(parts) > 3 else 1.0
    return r, g, b, a


def _luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast(fg: str, bg: str) -> float:
    """WCAG 相对亮度对比度（fg 支持 rgba，按 bg 作为不透明底合成）。"""
    r, g, b, a = _rgba(fg)
    br, bg_, bb = _hex_to_rgb(bg) if bg.strip().startswith("#") else _rgba(bg)[:3]
    if a < 1.0:
        r = r * a + br * (1 - a)
        g = g * a + bg_ * (1 - a)
        b = b * a + bb * (1 - a)
    lf = _luminance((r, g, b))
    lb = _luminance((br, bg_, bb))
    hi, lo = max(lf, lb), min(lf, lb)
    return (hi + 0.05) / (lo + 0.05)


# ---------------------------------------------------------------- CSS 令牌解析

_TOKEN_LINE = re.compile(r"(--[a-z0-9-]+)\s*:\s*([^;]+);")


def _strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def _decls(body: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in _TOKEN_LINE.finditer(_strip_comments(body)):
        value = " ".join(m.group(2).split()).lower()
        out[m.group(1)] = value
    return out


def _desktop_tokens(css: str) -> tuple[dict[str, str], dict[str, str]]:
    css = _strip_comments(css)
    light = re.search(r"(?<![\w\]-]):root\s*\{([^}]*)\}", css)
    dark = re.search(r'html\[data-theme="dark"\]\s*\{([^}]*)\}', css)
    assert light and dark, "style.css 缺少 :root / html[data-theme=dark] 令牌块"
    return _decls(light.group(1)), _decls(dark.group(1))


def _mobile_tokens(html: str) -> tuple[dict[str, str], dict[str, str]]:
    style = re.search(r"<style>(.*?)</style>", html, re.S)
    assert style, "mobile_app.html 缺少内联 style"
    css = _strip_comments(style.group(1))
    light = re.search(r"(?<![\w\]-]):root\s*\{([^}]*)\}", css)
    dark = re.search(r'html\[data-theme="dark"\]\s*\{([^}]*)\}', css)
    assert light and dark, "mobile_app.html 缺少明/暗令牌块"
    return _decls(light.group(1)), _decls(dark.group(1))


def _admin_tokens(html: str) -> tuple[dict[str, str], dict[str, str]]:
    style = re.search(r"<style>(.*?)</style>", html, re.S)
    assert style, "admin_login.html 缺少内联 style"
    blocks = re.findall(r"(?<![\w\]-]):root\s*\{([^}]*)\}", _strip_comments(style.group(1)))
    assert len(blocks) >= 2, "admin_login.html 需要亮色 :root 与 prefers-color-scheme 暗色 :root"
    return _decls(blocks[0]), _decls(blocks[1])


def _load_all(client):
    css = client.get("/static/style.css").data.decode("utf-8")
    mobile = client.get("/mobile").data.decode("utf-8")
    admin = client.get("/static/admin_login.html").data.decode("utf-8")
    return css, mobile, admin


# 双端必须同值的同名色彩令牌（明/暗两套各定义一次）
SHARED_COLOR_TOKENS = [
    "--bg", "--surface", "--surface-2", "--line", "--line-2",
    "--t1", "--t2", "--t3", "--t4",
    "--brand-fill", "--brand-fill-hover", "--brand-on", "--brand-text", "--brand-soft",
    "--accent", "--ok", "--ok-soft", "--warn", "--warn-soft", "--bad", "--bad-soft",
    "--focus-ring", "--path-route", "--path-origin", "--path-dest",
    "--fac-elevator", "--fac-escalator", "--fac-stairs", "--fac-crowd",
    "--chart-1", "--chart-2", "--chart-3", "--chart-4", "--chart-5",
    "--canvas-bg", "--canvas-line", "--canvas-blocked", "--canvas-landmark",
    "--canvas-text", "--canvas-text-dim",
]
# 刻度/排印/动效令牌只在 :root 定义一次（暗色块继承）
SHARED_SCALE_TOKENS = [
    "--r-panel", "--r-panel-sm", "--r-ctl", "--r-pill",
    "--space-1", "--space-2", "--space-3", "--space-4", "--space-5", "--space-6",
    "--font-sans", "--font-mono", "--ease-out", "--ease-in-out", "--ease-drawer",
    "--dur-1", "--dur-2", "--dur-3", "--dur-4",
]

ADMIN_SHARED_LIGHT = [
    "--brand-fill", "--brand-fill-hover", "--brand-on", "--brand-text", "--brand-soft",
    "--focus-ring", "--t1", "--t3",
]

ADMIN_SHARED_DARK = [
    "--brand-fill", "--brand-fill-hover", "--brand-on", "--brand-text", "--brand-soft",
    "--focus-ring", "--t1", "--t3",
]


def test_shared_tokens_identical_desktop_mobile_admin(client):
    css, mobile, admin = _load_all(client)
    d_light, d_dark = _desktop_tokens(css)
    m_light, m_dark = _mobile_tokens(mobile)
    a_light, a_dark = _admin_tokens(admin)
    for name in SHARED_COLOR_TOKENS:
        assert name in d_light, f"style.css 缺令牌 {name}"
        assert name in m_light, f"mobile_app.html 缺令牌 {name}"
        assert m_light[name] == d_light[name], f"亮色令牌不同值 {name}: {d_light[name]} vs {m_light[name]}"
        assert name in d_dark, f"style.css 暗色块缺令牌 {name}"
        assert name in m_dark, f"mobile_app.html 暗色块缺令牌 {name}"
        assert m_dark[name] == d_dark[name], f"暗色令牌不同值 {name}: {d_dark[name]} vs {m_dark[name]}"
    for name in SHARED_SCALE_TOKENS:
        assert name in d_light, f"style.css 缺令牌 {name}"
        assert name in m_light, f"mobile_app.html 缺令牌 {name}"
        assert m_light[name] == d_light[name], f"令牌不同值 {name}: {d_light[name]} vs {m_light[name]}"
    for name in ADMIN_SHARED_LIGHT:
        assert a_light[name] == d_light[name], f"admin_login 亮色 {name} 不同值"
    for name in ADMIN_SHARED_DARK:
        assert a_dark[name] == d_dark[name], f"admin_login 暗色 {name} 不同值"


def test_primary_token_retired_across_surfaces(client):
    css, mobile, admin = _load_all(client)
    for name, text in (("style.css", css), ("mobile_app.html", mobile), ("admin_login.html", admin)):
        assert "var(--primary" not in text, f"{name} 仍引用 var(--primary)"
        assert not re.search(r"--primary(-h|-soft)?\s*:", text), f"{name} 仍定义 --primary* 令牌"
        assert "var(--ring)" not in text, f"{name} 仍用低透明 --ring 作为焦点"
        assert not re.search(r"--ring\s*:", text), f"{name} 仍定义 --ring"


def test_light_contrast_pairs(client):
    css, _, _ = _load_all(client)
    light, _ = _desktop_tokens(css)
    for fg, bg in [
        ("--brand-on", "--brand-fill"),
        ("--brand-on", "--brand-fill-hover"),
        ("--brand-text", "--surface"),
        ("--brand-text", "--brand-soft"),
        ("--brand-text", "--bg"),
        ("--ok", "--surface"),
        ("--ok", "--ok-soft"),
        ("--warn", "--warn-soft"),
        ("--bad", "--bad-soft"),
        ("--t1", "--surface"),
        ("--t2", "--surface"),
        ("--t3", "--surface"),
        ("--t3", "--bg"),
        ("--t3", "--surface-2"),
    ]:
        ratio = contrast(light[fg], light[bg])
        assert ratio >= 4.5, f"亮色正文对比不足 {fg} on {bg} = {ratio:.2f}:1"
    for fg, bg in [
        ("--focus-ring", "--surface"),
        ("--focus-ring", "--bg"),
        ("--focus-ring", "--surface-2"),
        ("--path-route", "--canvas-bg"),
        ("--path-origin", "--canvas-bg"),
        ("--path-dest", "--canvas-bg"),
    ]:
        ratio = contrast(light[fg], light[bg])
        assert ratio >= 3.0, f"亮色 UI 图形对比不足 {fg} on {bg} = {ratio:.2f}:1"


def test_dark_contrast_pairs(client):
    css, _, _ = _load_all(client)
    _, dark = _desktop_tokens(css)
    for fg, bg in [
        ("--brand-on", "--brand-fill"),
        ("--brand-on", "--brand-fill-hover"),
        ("--brand-text", "--surface"),
        ("--brand-text", "--surface-2"),
        ("--brand-text", "--bg"),
        ("--brand-text", "--brand-soft"),
        ("--ok", "--surface"),
        ("--ok", "--ok-soft"),
        ("--warn", "--surface"),
        ("--warn", "--warn-soft"),
        ("--bad", "--surface"),
        ("--bad", "--bad-soft"),
        ("--t1", "--surface"),
        ("--t2", "--surface"),
        ("--t3", "--surface"),
        ("--t3", "--bg"),
        ("--t3", "--surface-2"),
    ]:
        ratio = contrast(dark[fg], dark[bg])
        assert ratio >= 4.5, f"暗色正文对比不足 {fg} on {bg} = {ratio:.2f}:1"
    for fg, bg in [
        ("--focus-ring", "--surface"),
        ("--focus-ring", "--bg"),
        ("--focus-ring", "--surface-2"),
        ("--path-route", "--canvas-bg"),
        ("--path-origin", "--canvas-bg"),
        ("--path-dest", "--canvas-bg"),
    ]:
        ratio = contrast(dark[fg], dark[bg])
        assert ratio >= 3.0, f"暗色 UI 图形对比不足 {fg} on {bg} = {ratio:.2f}:1"


def test_fixed_dark_surfaces_override_focus_ring(client):
    """侧栏与欢迎页恒为深色场景:亮色主题下必须局部覆盖 --focus-ring,否则环对比 <3:1。"""
    css, _, _ = _load_all(client)
    light, _ = _desktop_tokens(css)
    override = re.search(
        r"\.sidebar\s*,\s*#view-welcome\s*\{\s*--focus-ring:\s*(#[0-9a-fA-F]{6})\s*;?\s*\}",
        css,
    )
    assert override, "style.css 缺少 .sidebar / #view-welcome 的 --focus-ring 局部覆盖"
    ring = override.group(1).lower()
    assert ring == "#a5b4fc"
    for bg in (light["--side-1"], light["--side-2"], "#070b17", "#0d1424"):
        ratio = contrast(ring, bg)
        assert ratio >= 3.0, f"固定深色区焦点环对比不足: {ring} on {bg} = {ratio:.2f}:1"
    # 证明亮色基准环在固定深色背景上确实不达标(局部覆盖缺失时该测试会失败)
    assert contrast(light["--focus-ring"], light["--side-1"]) < 3.0
    assert contrast(light["--focus-ring"], light["--side-2"]) < 3.0
    assert contrast(light["--focus-ring"], "#070b17") < 3.0


def test_meaningful_icons_use_t3_not_low_contrast_t4(client):
    css, mobile, admin = _load_all(client)
    for text, label in ((css, "style.css"), (mobile, "mobile_app.html"), (admin, "admin_login.html")):
        assert not re.search(r"color:\s*var\(--t4\)", text), f"{label} 仍把 --t4(非文本低对比)用于图标/文本"
    icon_btn = re.search(r"\.icon-btn\s*\{([^}]*)\}", css)
    assert icon_btn and "color: var(--t3)" in icon_btn.group(1), "桌面 .icon-btn 应使用 --t3"
    for sel in (r"\.crowd-head \.crowd-chev\s*\{[^}]*color:\s*var\(--t3\)", r"\.kb-item \.ic\s*\{[^}]*color:\s*var\(--t3\)"):
        assert re.search(sel, mobile), "移动端有意义图标应使用 --t3"


def test_audit_named_failing_pairs_are_gone(client):
    css, mobile, admin = _load_all(client)
    d_light, d_dark = _desktop_tokens(css)
    m_light, m_dark = _mobile_tokens(mobile)
    # 审查点名:白字 on #818cf8 (2.98) / on #6366f1 (4.47) / 移动暗 primary 文本 (3.82)
    for tokens in (d_light, d_dark, m_light, m_dark):
        for name in ("--brand-fill", "--brand-fill-hover", "--brand-text", "--brand-soft"):
            assert tokens[name] not in {"#818cf8", "#6366f1", "#6d78f0"}, f"旧低对比品牌色回潮: {name}"
    # 审查点名:t4 on 白 2.56、nav-label 2.99–3.32、badge.ok 3.50/3.37、admin .back 2.71–3.01
    assert contrast(d_light["--t3"], "#ffffff") >= 4.5
    assert contrast(d_light["--ok"], d_light["--ok-soft"]) >= 4.5
    assert contrast(m_light["--ok"], m_light["--ok-soft"]) >= 4.5
    # 深色侧栏标签与欢迎页页脚（固定夜间场景的文本色）
    nav_label = re.search(r"\.nav-label\s*\{[^}]*color:\s*(#[0-9a-fA-F]{6})", css)
    hero_foot = re.search(r"\.hero-foot\s*\{[^}]*color:\s*(#[0-9a-fA-F]{6})", css)
    assert nav_label and hero_foot, "缺少 .nav-label / .hero-foot 取色"
    assert contrast(nav_label.group(1), d_light["--side-1"]) >= 4.5
    assert contrast(nav_label.group(1), d_light["--side-2"]) >= 4.5
    assert contrast(hero_foot.group(1), "#070b17") >= 4.5
    # admin_login 返回链接固定浅品牌字 on 深色页背板
    back = re.search(r"\.back\s*\{[^}]*color:\s*(#[0-9a-fA-F]{6})", admin)
    assert back, "admin_login .back 缺少固定浅品牌字"
    assert back.group(1).lower() == "#a5b4fc"
    assert contrast(back.group(1), "#0b1020") >= 4.5
    assert contrast(back.group(1), "#141b33") >= 4.5


def test_admin_login_contrast_pairs(client):
    _, _, admin = _load_all(client)
    light, dark = _admin_tokens(admin)
    for prefix, t in (("亮色", light), ("暗色", dark)):
        card = t["--card-bg"]
        assert contrast(t["--t1"], card) >= 4.5, f"admin {prefix} --t1 on card"
        assert contrast(t["--t3"], card) >= 4.5, f"admin {prefix} --t3 on card"
        assert contrast(t["--label"], card) >= 4.5, f"admin {prefix} --label on card"
        assert contrast(t["--brand-on"], t["--brand-fill"]) >= 4.5, f"admin {prefix} 主按钮"
        assert contrast(t["--brand-on"], t["--brand-fill-hover"]) >= 4.5, f"admin {prefix} 主按钮 hover"
        assert contrast(t["--brand-text"], t["--brand-soft"]) >= 4.5, f"admin {prefix} brand-text on soft"
        assert contrast(t["--err"], card) >= 4.5, f"admin {prefix} 错误提示"
        assert contrast(t["--ok"], card) >= 4.5, f"admin {prefix} 成功提示"
        assert contrast(t["--focus-ring"], card) >= 3.0, f"admin {prefix} 焦点环"


def test_path_tokens_do_not_collide_with_facility_tokens(client):
    css, mobile, _ = _load_all(client)
    d_light, d_dark = _desktop_tokens(css)
    m_light, m_dark = _mobile_tokens(mobile)
    for label, tokens in (
        ("desktop-light", d_light),
        ("desktop-dark", d_dark),
        ("mobile-light", m_light),
        ("mobile-dark", m_dark),
    ):
        path_colors = {tokens["--path-route"], tokens["--path-origin"], tokens["--path-dest"]}
        facility_colors = {
            tokens["--fac-elevator"], tokens["--fac-escalator"],
            tokens["--fac-stairs"], tokens["--fac-crowd"],
        }
        assert len(facility_colors) == 4, f"{label} 四类设施色互相重复: {facility_colors}"
        assert not (path_colors & facility_colors), f"{label} 路径令牌与设施令牌撞色: {path_colors & facility_colors}"


def test_facility_table_matches_css_tokens_and_is_shared(client):
    css, mobile, _ = _load_all(client)
    d_light, _ = _desktop_tokens(css)
    app_js = client.get("/static/app.js").data.decode("utf-8")

    def table(src: str) -> dict[str, tuple[str, str, str, str]]:
        m = re.search(r"FACILITY_STYLE\s*=\s*\{(.*?)\n\s*\};", src, re.S)
        assert m, "缺少 FACILITY_STYLE 设施表"
        rows = {}
        for row in re.finditer(
            r"(\w+)\s*:\s*\{\s*label:\s*\"([^\"]+)\",\s*color:\s*\"(#[0-9a-fA-F]{6})\",\s*"
            r"pattern:\s*\"([^\"]+)\",\s*patternLabel:\s*\"([^\"]+)\"\s*\}",
            m.group(1),
        ):
            rows[row.group(1)] = (row.group(2), row.group(3).lower(), row.group(4), row.group(5))
        return rows

    desktop = table(app_js)
    mobile_table = table(mobile)
    assert desktop == mobile_table, "桌面与移动端 FACILITY_STYLE 表不一致"
    assert set(desktop) == {"elevator", "escalator", "stairs", "crowd"}
    expected_patterns = {"elevator": "solid", "escalator": "diagonal", "stairs": "horizontal", "crowd": "dots"}
    expected_pattern_labels = {"solid": "实心", "diagonal": "斜纹", "horizontal": "横纹", "dots": "点阵"}
    expected_labels_cn = {"elevator": "直梯", "escalator": "扶梯", "stairs": "楼梯", "crowd": "拥挤区"}
    for tag, (label, color, pattern, pattern_label) in desktop.items():
        assert pattern == expected_patterns[tag]
        assert pattern_label == expected_pattern_labels[pattern], f"{tag} 纹样中文名与纹样键不配对"
        assert label == expected_labels_cn[tag]
        assert color == d_light[f"--fac-{tag}"], f"设施表色值与 --fac-{tag} 令牌不一致"
