/* ============================================================
   智枢星 Web 控制台交互 v2
   视图路由 / API 客户端 / Canvas 网格与图表 / 全流程反馈

   章节索引(单文件 PWA 有意取舍,不引打包器;按标记检索):
   ① API 客户端 → ② 反馈组件 → ③ 视图与主题/侧栏药丸 → ④ Canvas 工具
   → ⑤ 高德底图 → ⑥ 全局状态/顶栏健康 → ⑦ 概览/枢纽导航/RL/客流/路线规划
   → ⑧ 智能换乘助手(发送/档案/分析/悬浮模式) → ⑨ 引擎与微调面板
   → ⑩ 分析报告/设置 → ⑪ Dock 开合/侧栏收起 → ⑫ 命令面板 → ⑬ 启动
   ============================================================ */

"use strict";

/* 桌面壳适配(?desktop=1,由 packaging/desktop_entry.py 注入):
   关闭浏览器专属行为,让 WebView2 窗口表现得像原生应用 */
const IS_DESKTOP = new URLSearchParams(location.search).get("desktop") === "1";
if (IS_DESKTOP) {
  document.addEventListener("contextmenu", (e) => e.preventDefault());
  document.addEventListener(
    "wheel",
    (e) => {
      if (e.ctrlKey) e.preventDefault(); // 阻止 Ctrl+滚轮页面缩放破坏布局
    },
    { passive: false },
  );
  document.addEventListener("keydown", (e) => {
    // 阻止 Ctrl +/-/0 缩放快捷键;F12 留给排障
    if (e.ctrlKey && ["+", "-", "=", "0"].includes(e.key)) e.preventDefault();
  });
}

const $ = (id) => document.getElementById(id);

/* 视图顺序与快捷键(Alt+1..7)、动效/存储具名常量 */
const TAB_ORDER = ["overview", "plan", "navigation", "flow", "rl", "reports", "settings"];
const TAB_ICONS = {
  overview: "i-overview", plan: "i-plan", navigation: "i-hub", flow: "i-flow",
  rl: "i-rl", reports: "i-reports", settings: "i-sliders",
};
const THEME_FADE_MS = 260;
const SWITCH_LEAVE_MS = 200;
const ONBOARD_KEY = "zsx_onboarding_v1";
const RECENT_KEY = "zsx_cmdk_recent";
const CHART_DRAW_MS = 560;
const NAV_ICON_POP_MS = 300;
const TOAST_LIFE_MS = 2800;
/* 手势编排与悬浮体/抽屉成组(.24~.34s),优先 animationend,setTimeout 仅作降级兜底 */
const FLOAT_MS = { spawn: 300, morph: 360, collapse: 250, settle: 300, gliding: 250, redock: 340, dockOut: 240, toastOut: 320 };

/* ---------------- API 客户端 ---------------- */

async function request(url, opts) {
  const response = await fetch(url, opts);
  let payload = null;
  try {
    payload = await response.json();
  } catch (_) {
    payload = null;
  }
  if (!response.ok || (payload && payload.ok === false)) {
    const message = (payload && payload.error) || `请求失败: ${response.status}`;
    // 403 等拒绝响应会带 detail 说明原因与替代做法，一并抛出便于用户理解
    throw new Error(payload && payload.detail ? `${message}（${payload.detail}）` : message);
  }
  return payload ? payload.data : null;
}

const api = {
  get: (url) => request(url),
  /* /health 不走 {ok,data} 信封,单独读原始 JSON(其余端点一律 api.get/post) */
  getRaw: async (url) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`请求失败: ${response.status}`);
    return response.json();
  },
  post: (url, body) =>
    request(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
};

/* ---------------- 反馈组件 ---------------- */

function toast(message, type = "ok") {
  const host = $("toastHost");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  const icon = type === "err" ? "i-alert" : "i-check";
  el.innerHTML = `<span class="t-ico ${type === "err" ? "err" : "ok"}"><svg class="ic" aria-hidden="true"><use href="/static/assets/icons.svg?v=6.1#${icon}"/></svg></span><span></span>`;
  el.lastElementChild.textContent = message;
  host.appendChild(el);
  setTimeout(() => {
    el.classList.add("out");
    setTimeout(() => el.remove(), FLOAT_MS.toastOut);
  }, TOAST_LIFE_MS);
}

/* 手势/悬浮动画收口:优先 animationend,setTimeout 仅作 reduced-motion/无动画环境兜底 */
function onceAnimationEnd(el, name, fallbackMs, fn) {
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    el.removeEventListener("animationend", onEnd);
    clearTimeout(timer);
    fn();
  };
  const onEnd = (event) => {
    if (event.target === el && (!name || event.animationName === name)) finish();
  };
  el.addEventListener("animationend", onEnd);
  const timer = setTimeout(finish, fallbackMs);
}

function onceTransitionEnd(el, prop, fallbackMs, fn) {
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    el.removeEventListener("transitionend", onEnd);
    clearTimeout(timer);
    fn();
  };
  const onEnd = (event) => {
    if (event.target === el && (!prop || event.propertyName === prop)) finish();
  };
  el.addEventListener("transitionend", onEnd);
  const timer = setTimeout(finish, fallbackMs);
}

/* KPI 数据到站:一次性 scaleX 0→1(移除类后强制重排再挂,同值不重播由 setTick 把关) */
function arriveKpi(kpi) {
  if (!kpi) return;
  kpi.classList.remove("arrive");
  void kpi.offsetWidth;
  kpi.classList.add("arrive");
  kpi.addEventListener("animationend", () => kpi.classList.remove("arrive"), { once: true });
}

async function withBusy(btn, runningText, fn) {
  const original = btn.innerHTML;
  btn.disabled = true;
  /* 等宽换装(F7):spinner 期间锁 min-width,按钮不跳宽,还原后解除 */
  btn.style.minWidth = `${btn.offsetWidth}px`;
  btn.innerHTML = `<span class="spinner"></span>${runningText}`;
  try {
    return await fn();
  } finally {
    btn.disabled = false;
    btn.innerHTML = original;
    btn.style.minWidth = "";
  }
}

/* 数值换位:文本变化时轻上浮淡入一次(与顶栏标题 swap 同语言);KPI 顶部信号条数据到站一次性展开 */
function setTick(el, text) {
  if (!el || el.textContent === String(text)) return;
  el.textContent = text;
  el.classList.remove("tick");
  void el.offsetWidth;
  el.classList.add("tick");
  const kpi = el.closest && el.closest(".kpi");
  if (kpi) arriveKpi(kpi);
}

function showRaw(preId, data) {
  $(preId).textContent = JSON.stringify(data, null, 2);
}

function setImage(imgId, frameId, url) {
  const img = $(imgId);
  img.src = `${url}?t=${Date.now()}`;
  $(frameId).classList.add("show");
  bindImgFade(img);
}

/* 输出图加载淡入:缓存命中直接显示,网络加载时避免破图/半图突兀;
   加载失败给等高框线占位(F7),不再裸破图(alt 文案保留可读) */
function bindImgFade(img) {
  if (img.complete && img.naturalWidth) { img.classList.remove("img-fade", "img-in", "img-error"); return; }
  img.classList.add("img-fade");
  img.classList.remove("img-in", "img-error");
  img.addEventListener("load", () => img.classList.add("img-in"), { once: true });
  img.addEventListener("error", () => {
    img.classList.remove("img-fade");
    img.classList.add("img-error");
  }, { once: true });
}

/* ---------------- 视图与主题(仿 harness:欢迎页 → 应用壳,tab 切换) ---------------- */

const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const TITLES = {
  overview: ["概览", "系统状态总览与快捷入口"],
  navigation: ["枢纽导航", "网格可视化 · 点击选取起终点 · 偏好感知 A* 路径规划"],
  rl: ["RL 智能体", "MADDPG 策略权重 · 推理 · 多智能体引导仿真"],
  flow: ["客流面板", "乘客分组 · 动态客流热力与引导路径"],
  plan: ["路线规划", "自然语言诉求 + 个性化偏好 → 真实换乘方案"],
  reports: ["分析报告", "七类可视化报告一键生成"],
  settings: ["设置", "本地 .env 密钥配置 · 状态掩码 · 降级链路说明"],
};

function showView(name) {
  const swap = () => {
    $("view-welcome").classList.toggle("hidden", name !== "welcome");
    $("app").classList.toggle("hidden", name !== "app");
    if (name === "app") {
      const title = $("page-title");
      if (title) title.focus({ preventScroll: true });
    }
  };
  if (name === "app" && document.startViewTransition && !reduceMotion()) {
    /* 进入工作台:新视图自下方上浮淡入(View Transition 快照栈)。
       initAppOnce 在交换前同步执行,交换完成后立即补定位(getBoundingClientRect 强制同步布局) */
    const root = document.documentElement;
    root.classList.add("vt-enter");
    const transition = document.startViewTransition(() => {
      swap();
      moveNavPill(true);
    });
    transition.finished.then(() => {
      root.classList.remove("vt-enter");
      /* 快照期间 getBoundingClientRect 可能读到过渡态布局(如窄屏断点宽度),
         按交换完成后的真实布局再定位一次,覆盖任何失真值 */
      moveNavPill(true);
    }, () => root.classList.remove("vt-enter"));
  } else {
    swap();
    /* 无 View Transition 的浏览器:给工作台一次轻入场作为回退(reduced-motion 下保持瞬时) */
    if (name === "app" && !reduceMotion()) document.documentElement.classList.add("no-vt");
  }
}

/* 上手清单(localStorage 打勾清单,前缀固定 zsx_onboarding_v1) */
function readOnboarding() {
  try {
    const raw = localStorage.getItem(ONBOARD_KEY);
    const obj = raw ? JSON.parse(raw) : {};
    return obj && typeof obj === "object" ? obj : {};
  } catch (_) { return {}; }
}

function renderOnboarding() {
  const steps = $$("#onboardingSteps .onboarding-step");
  if (!steps.length) return;
  const done = readOnboarding();
  let count = 0;
  steps.forEach((el) => {
    const ok = !!done[el.dataset.step];
    el.classList.toggle("done", ok);
    if (ok) count += 1;
  });
  const badge = $("onboardingBadge");
  if (badge) badge.textContent = `${count}/${steps.length}`;
}

function markOnboarding(step) {
  if (!step) return;
  const done = readOnboarding();
  if (done[step]) return;
  done[step] = true;
  try { localStorage.setItem(ONBOARD_KEY, JSON.stringify(done)); } catch (_) { /* 忽略 */ }
  renderOnboarding();
}

/* 最近访问(命令面板「最近」分组) */
function loadRecent() {
  try {
    const list = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
    return Array.isArray(list) ? list.slice(0, 4) : [];
  } catch (_) { return []; }
}

function pushRecent(entry) {
  if (!entry || !entry.key) return;
  const list = loadRecent().filter((x) => x.key !== entry.key);
  list.unshift(entry);
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 4))); } catch (_) { /* 忽略 */ }
}

function isEditableTarget(target) {
  if (!target) return false;
  const tag = (target.tagName || "").toLowerCase();
  return tag === "input" || tag === "textarea" || tag === "select" || !!target.isContentEditable;
}

function switchTab(tab) {
  $$(".nav-item[data-tab]").forEach((b) => {
    const active = b.dataset.tab === tab;
    b.classList.toggle("active", active);
    if (active) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  });
  /* 旧页「发车」:淡出 + 轻微上行(--dur-2,比新页 pageIn --dur-3 快约 20%),
     期间 absolute + pointer-events:none 豁免布局回流,过渡结束后摘类落 display:none。
     定时摘类不依赖 transitionend;reduceMotion 或应用壳未显示(首次进入)时不加
     退场类,保持瞬时切换;快速连切先把上一退场页立即落定,避免两页同时离站 */
  const prev = document.querySelector("main section.page.active");
  if (prev && prev.id !== "tab-" + tab && !$("app").classList.contains("hidden") && !reduceMotion()) {
    clearTimeout(switchTab._leaving);
    $$("main section.leaving").forEach((s) => s.classList.remove("leaving"));
    prev.classList.add("leaving");
    switchTab._leaving = setTimeout(() => prev.classList.remove("leaving"), SWITCH_LEAVE_MS);   /* --dur-2 + 余量 */
  }
  $$("main section").forEach((s) => s.classList.toggle("active", s.id === "tab-" + tab));
  const [t, sub] = TITLES[tab] || [tab, ""];
  const pageTitle = $("page-title");
  pageTitle.textContent = t;
  $("page-sub").textContent = sub;
  /* 标题随页面轻换位 + 侧栏高亮药丸滑动,给出空间连续性 */
  const head = document.querySelector(".topbar-left > div");
  if (head) { head.classList.remove("swap"); void head.offsetWidth; head.classList.add("swap"); }
  moveNavPill();
  /* 侧栏图标到站弹起:仅给新活动项加一次性 .nav-pop,animationend/兜底计时摘除 */
  const activeIco = document.querySelector(`.nav-item[data-tab="${tab}"] .nv-ico`);
  if (activeIco && !reduceMotion()) {
    activeIco.classList.remove("nav-pop");
    void activeIco.offsetWidth;
    activeIco.classList.add("nav-pop");
    onceAnimationEnd(activeIco, "navIconPop", NAV_ICON_POP_MS, () => activeIco.classList.remove("nav-pop"));
  }
  $("scroll-area").scrollTo({ top: 0 });
  /* 视图切换后焦点移主区标题(tabindex="-1"):键盘/读屏用户立即知道已到站 */
  $("page-title").focus({ preventScroll: true });
  if (tab === "plan") markOnboarding("plan");
  if (tab === "navigation" && state.nav.grid) repaintNav();
  if (tab === "rl" && rewardSeriesCache.length) renderRewardChart(false);
  pushRecent({ key: `tab:${tab}`, type: "tab", tab, label: t, iconId: TAB_ICONS[tab] || "i-overview" });
  try { localStorage.setItem("zsx_tab", tab); } catch (_) { /* 隐私模式忽略 */ }
}

/* ---------------- 侧栏滑动高亮:激活背景由独立药丸承载,随切换滑动 ---------------- */

let navPill = null;

function initNavPill() {
  const nav = document.querySelector(".nav-scroll");
  if (!nav || navPill) return;
  navPill = document.createElement("span");
  navPill.className = "nav-pill";
  navPill.setAttribute("aria-hidden", "true");
  nav.appendChild(navPill);
  moveNavPill(true);
  window.addEventListener("resize", () => moveNavPill(true));
  /* 侧栏收起/展开会改宽度并隐藏分组标签，过渡期间 ResizeObserver 持续重算药丸几何 */
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => moveNavPill(true));
    ro.observe(nav);
    const sidebar = document.querySelector(".sidebar");
    if (sidebar) ro.observe(sidebar);
  }
}

function moveNavPill(instant) {
  if (!navPill) return;
  const nav = document.querySelector(".nav-scroll");
  const item = document.querySelector(".nav-item[data-tab].active");
  if (!nav || !item) {
    navPill.style.opacity = "0";
    return;
  }
  const ir = item.getBoundingClientRect();
  if (!ir.width) {
    /* 应用壳尚未显示(View Transition 交换前)不定位,showView 在交换完成后会补一次 */
    navPill.style.opacity = "0";
    return;
  }
  const nr = nav.getBoundingClientRect();
  if (instant) navPill.style.transition = "none";
  navPill.style.opacity = "1";
  navPill.style.width = `${ir.width}px`;
  navPill.style.height = `${ir.height}px`;
  navPill.style.transform =
    `translate(${ir.left - nr.left + nav.scrollLeft}px, ${ir.top - nr.top + nav.scrollTop}px)`;
  /* 同步落地 instant 定位:强制重排后立即恢复过渡,不依赖 rAF(部分环境不触发帧回调) */
  if (instant) { void navPill.offsetWidth; navPill.style.transition = ""; }
}

function lastTab() {
  try { return localStorage.getItem("zsx_tab"); } catch (_) { return null; }
}

function enterApp() {
  showView("app");
  initAppOnce();
  const pageTitle = $("page-title");
  if (pageTitle) pageTitle.focus({ preventScroll: true });
}

/* ---------------- 主题(明/暗,记忆偏好) ---------------- */

function reduceMotion() {
  return !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function applyTheme(theme) {
/* 主题切换:无页面级动画(GitHub/Linear 同款)。
   切换瞬间挂 theme-fading 类,让全站颜色以 --dur-theme 统一滑入新配色,260ms 后移除;
   reduced-motion 下全局规则会抑制过渡,表现为瞬时切换 */
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("zsx_theme", theme); } catch (_) { /* 隐私模式忽略 */ }
  if (!reduceMotion()) {
    const root = document.documentElement;
    root.classList.add("theme-fading");
    clearTimeout(applyTheme._t);
    applyTheme._t = setTimeout(() => root.classList.remove("theme-fading"), THEME_FADE_MS);
  }
  /* 画布取色随主题变(F5):可见画布立即按新令牌重绘(瞬时路径,不重放描线动画) */
  repaintThemedCanvases();
  /* 日/月图标由 CSS 依 data-theme 切换,无需改按钮内容 */
}

/* 主题切换后按新令牌重绘可见画布:全部走既有瞬时路径(drawLineChart 传
   opts.animate=false、drawGrid/drawPolyline 直接画终态),绝不重放 560ms 描线;
   canvas 像素不参与 theme-fading 颜色过渡,重绘即终态。工作台未初始化时跳过
   (画布由 initAppOnce 首绘);对话/微调/折线画布的数据在各自渲染处留有缓存 */
function repaintThemedCanvases() {
  if (!appInited) return;
  if (state.nav.grid) repaintNav();
  if (rewardSeriesCache.length) {
    const colors = chartColors();
    rewardSeriesCache = rewardSeriesCache.map((s, i) => ({ ...s, color: colors[i % colors.length] }));
    renderRewardChart(false);
    $$("#rewardLegend .swatch").forEach((sw, i) => { sw.style.background = colors[i % colors.length]; });
  } else if ($("rewardCanvas")) {
    drawChartEmpty($("rewardCanvas"), "暂无 *_env_*.npy 奖励数据（训练后自动出现）");
  }
  if (ftSeriesCache) {
    const fc = ftColors();
    ftSeriesCache.loss[0] = { ...ftSeriesCache.loss[0], color: fc[0] };
    ftSeriesCache.metric = ftSeriesCache.metric.map((s, i) => ({ ...s, color: fc[i + 1] }));
    renderFtCharts(false);
  }
  if (chatRouteView && $("chatRouteCanvas") && state.nav.grid) {
    drawGrid($("chatRouteCanvas"), state.nav.grid, chatRouteView);
  }
  if (polylineCache) drawPolyline($("planCanvas"), polylineCache.coords, polylineCache.labels);
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("zsx_theme"); } catch (_) { /* 忽略 */ }
  /* 首访(无记忆偏好)跟随系统明暗,与移动端三态「auto」同口径;已有偏好则尊重记忆 */
  const system = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  applyTheme(saved || system);
  $("theme-toggle").addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
}

/* ---------------- Canvas 工具 ---------------- */

const LANDMARK_ALIAS = {
  entry_a: "A口进站",
  entry_b: "B口进站",
  security: "主安检",
  security_backup: "备用安检",
  metro_gate: "地铁闸机",
  rail_gate: "高铁闸机",
  bus_gate: "公交闸机",
  restroom_a: "卫生间A",
  restroom_b: "卫生间B",
  elevator_a: "无障碍直梯",
  stairs_passage: "楼梯通道",
  escalator_passage: "扶梯通道",
  nursing_room: "母婴室",
};

const lmName = (key) => {
  const labels = state.nav.grid && state.nav.grid.landmark_labels;
  return (labels && labels[key]) || LANDMARK_ALIAS[key] || key;
};

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/* 画布主题取色(F5):网格/图表底色与文字从 CSS 令牌读取,随明暗主题重绘
   (移动端 mobile_app.html drawGrid 为同款先例);令牌组见 style.css --canvas-* */
const cvar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/* 高清画布:backing store = CSS 尺寸 × min(devicePixelRatio, 2),逻辑坐标仍为 CSS px。
   CSS 侧画布均设 aspect-ratio(见 style.css),改 backing store 不会改变布局尺寸;
   隐藏态(width=0)退回原始属性尺寸,展示后 ResizeObserver 防抖重绘。 */
const CANVAS_BASE = new WeakMap();
function fitCanvas(canvas) {
  if (!canvas) return { w: 0, h: 0, dpr: 1 };
  if (!CANVAS_BASE.has(canvas)) {
    CANVAS_BASE.set(canvas, { w: canvas.width || 640, h: canvas.height || 320 });
  }
  const base = CANVAS_BASE.get(canvas);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width || base.w));
  const h = Math.max(1, Math.round(rect.height || base.h));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw) canvas.width = bw;
  if (canvas.height !== bh) canvas.height = bh;
  const ctx = canvas.getContext("2d");
  if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { w, h, dpr };
}

/* 画布重绘注册表 + ResizeObserver 防抖:窗口/容器变化或 DPR 变化后按新尺寸重绘终态 */
const canvasPainters = new WeakMap();
let canvasResizeObserver = null;
let canvasResizeTimer = 0;
function registerCanvas(canvas, repaint) {
  if (!canvas || !repaint) return;
  canvasPainters.set(canvas, repaint);
  if (!canvasResizeObserver && typeof ResizeObserver !== "undefined") {
    canvasResizeObserver = new ResizeObserver(() => {
      clearTimeout(canvasResizeTimer);
      canvasResizeTimer = setTimeout(() => {
        $$("canvas").forEach((c) => {
          const fn = canvasPainters.get(c);
          if (fn && c.isConnected) fn();
        });
      }, 120);
    });
  }
  if (canvasResizeObserver) {
    try { canvasResizeObserver.observe(canvas); } catch (_) { /* 环境不支持时静默 */ }
  }
}

/* 设施三元编码(色 + 纹样 + 字):与 web/mobile/mobile_app.html 的 FACILITY_STYLE 同表;
   直梯=琥珀实心 / 扶梯=琥珀斜纹 / 楼梯=深琥珀横纹 / 拥挤区=红点阵
   图例(.sw-*)与 CSS 令牌 --fac-* 同值(docs/DESIGN.md「设施三元编码」) */
const FACILITY_STYLE = {
  elevator: { label: "直梯", color: "#f59e0b", pattern: "solid", patternLabel: "实心" },
  escalator: { label: "扶梯", color: "#fbbf24", pattern: "diagonal", patternLabel: "斜纹" },
  stairs: { label: "楼梯", color: "#b45309", pattern: "horizontal", patternLabel: "横纹" },
  crowd: { label: "拥挤区", color: "#ef4444", pattern: "dots", patternLabel: "点阵" },
};

/* 画布字体:读 body 的 computed font-family,不硬编码字体名(与控制台字栈统一) */
const canvasFont = (px, weight) => `${weight ? `${weight} ` : ""}${px}px ${getComputedStyle(document.body).fontFamily}`;

/* 设施纹样 CanvasPattern(tile 8px):缓存挂在各自 2D 上下文上,互不串用 */
const facilityPatterns = new WeakMap();
function facilityFill(ctx, style) {
  if (!style || style.pattern === "solid") return style ? style.color : null;
  let cache = facilityPatterns.get(ctx);
  if (!cache) { cache = new Map(); facilityPatterns.set(ctx, cache); }
  const key = `${style.pattern}|${style.color}`;
  if (cache.has(key)) return cache.get(key);
  const tile = document.createElement("canvas");
  tile.width = tile.height = 8;
  const t = tile.getContext("2d");
  t.fillStyle = style.color;
  t.strokeStyle = style.color;
  t.lineWidth = 2;
  if (style.pattern === "diagonal") {
    t.globalAlpha = 0.22; t.fillRect(0, 0, 8, 8); t.globalAlpha = 1;
    for (let i = -8; i < 12; i += 5) { t.beginPath(); t.moveTo(i, 8); t.lineTo(i + 8, 0); t.stroke(); }
  } else if (style.pattern === "horizontal") {
    t.globalAlpha = 0.22; t.fillRect(0, 0, 8, 8); t.globalAlpha = 1;
    for (let y = 2; y < 8; y += 4) { t.beginPath(); t.moveTo(0, y); t.lineTo(8, y); t.stroke(); }
  } else {
    t.globalAlpha = 0.18; t.fillRect(0, 0, 8, 8); t.globalAlpha = 1;
    for (let y = 0; y < 8; y += 4) for (let x = 0; x < 8; x += 4) {
      t.beginPath(); t.arc(x + 2, y + 2, 1.4, 0, Math.PI * 2); t.fill();
    }
  }
  const pat = ctx.createPattern(tile, "repeat") || style.color;
  cache.set(key, pat);
  return pat;
}

function drawGrid(canvas, grid, view) {
  const { w: W, h: H } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  const cell = Math.min((W - 30) / grid.width, (H - 30) / grid.height);
  const ox = (W - cell * grid.width) / 2;
  const oy = (H - cell * grid.height) / 2;

  // 底色网格(令牌取色,随明暗主题)
  ctx.fillStyle = cvar("--canvas-bg");
  ctx.fillRect(ox, oy, cell * grid.width, cell * grid.height);
  ctx.strokeStyle = cvar("--canvas-line");
  ctx.lineWidth = 1;
  for (let x = 0; x <= grid.width; x++) {
    ctx.beginPath();
    ctx.moveTo(ox + x * cell, oy);
    ctx.lineTo(ox + x * cell, oy + cell * grid.height);
    ctx.stroke();
  }
  for (let y = 0; y <= grid.height; y++) {
    ctx.beginPath();
    ctx.moveTo(ox, oy + y * cell);
    ctx.lineTo(ox + cell * grid.width, oy + y * cell);
    ctx.stroke();
  }

  // 阻挡区域
  ctx.fillStyle = cvar("--canvas-blocked");
  grid.blocked.forEach(([bx, by]) => {
    roundRect(ctx, ox + bx * cell + 1, oy + by * cell + 1, cell - 2, cell - 2, 3);
    ctx.fill();
  });

  // 设施语义层（色+纹样+字三元编码; 与图例/mobile_app.html 同一张 FACILITY_STYLE 表）
  Object.entries(grid.cell_tags || {}).forEach(([tag, cells]) => {
    const style = FACILITY_STYLE[tag];
    if (!style || !Array.isArray(cells)) return;
    const fill = facilityFill(ctx, style);
    cells.forEach(([tx, ty]) => {
      ctx.fillStyle = fill;
      ctx.globalAlpha = style.pattern === "solid" ? 0.88 : 0.95;
      roundRect(ctx, ox + tx * cell + 2, oy + ty * cell + 2, cell - 4, cell - 4, 4);
      ctx.fill();
      ctx.globalAlpha = 1;
    });
  });

  // 悬停准星格:拾取起终点的瞄准提示(鼠标悬停时由 repaintNav 重绘)
  if (view && view.hover) {
    const [hx, hy] = view.hover;
    if (hx >= 0 && hy >= 0 && hx < grid.width && hy < grid.height) {
      ctx.fillStyle = cvar("--path-route");
      ctx.globalAlpha = 0.13;
      roundRect(ctx, ox + hx * cell + 1.5, oy + hy * cell + 1.5, cell - 3, cell - 3, 4);
      ctx.fill();
      ctx.strokeStyle = cvar("--path-route");
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  // 地标
  Object.entries(grid.landmarks).forEach(([key, [lx, ly]]) => {
    const cx = ox + lx * cell + cell / 2;
    const cy = oy + ly * cell + cell / 2;
    ctx.fillStyle = cvar("--canvas-landmark");
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(4, cell * 0.22), 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = cvar("--canvas-text");
    ctx.font = canvasFont(Math.max(10, cell * 0.52));
    ctx.textAlign = "center";
    ctx.fillText(lmName(key), cx, cy - cell * 0.55);
  });

  // 路径（支持动画进度）: 路径信号青
  const route = (view && view.route) || [];
  const routeColor = cvar("--path-route");
  if (route.length > 1) {
    const progress = view && view.progress !== undefined ? view.progress : 1;
    ctx.strokeStyle = routeColor;
    ctx.lineWidth = Math.max(3, cell * 0.28);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.shadowColor = routeColor;
    ctx.shadowBlur = 8;
    ctx.beginPath();
    const upto = 1 + Math.floor((route.length - 1) * progress);
    for (let i = 0; i < upto; i++) {
      const [px, py] = route[i];
      const x = ox + px * cell + cell / 2;
      const y = oy + py * cell + cell / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;
  }

  // 起点 / 终点: 路径起终点信号令牌(青=起点 / 绿=终点),标签取画布底色保证对比
  const marker = (point, color, label) => {
    if (!point) return;
    const cx = ox + point[0] * cell + cell / 2;
    const cy = oy + point[1] * cell + cell / 2;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(6, cell * 0.34), 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = cvar("--canvas-bg");
    ctx.font = canvasFont(Math.max(10, cell * 0.5), "bold");
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, cx, cy + 0.5);
    ctx.textBaseline = "alphabetic";
  };
  marker(view && view.start, cvar("--path-origin"), "起");
  marker(view && view.goal, cvar("--path-dest"), "终");
}

/* 图表序列色(F3 令牌化):从 CSS 令牌 --chart-1..5 取色(明暗取值见 style.css / docs/DESIGN.md) */
const chartColors = () => [1, 2, 3, 4, 5].map((i) => cvar(`--chart-${i}`));

/* 微调序列色:[损失, BLEU-4, ROUGE-1, ROUGE-L] 固定映射图表令牌(红/青/绿/琥珀),
   色相稳定不随调色板序号漂移;重绘走 repaintThemedCanvases 既有路径 */
const ftColors = () => {
  const c = chartColors();
  return [c[4], c[0], c[2], c[1]];
};

/* 回退折线色:行进线/起终点取路径信号令牌(青=起点 / 绿=终点),随明暗主题解析 */
const polylineColors = () => ({
  route: cvar("--path-route"),
  origin: cvar("--path-origin"),
  dest: cvar("--path-dest"),
});

/* 同一画布的描线动画互斥:新数据到达即取消旧帧,不叠加 */
const chartAnims = new WeakMap();

const chartStates = new WeakMap();
const chartBound = new WeakSet();
const CHART_TIP = "悬停或聚焦画布后按 ←/→ 查看读数";

const fmtTick = (v, span) => {
  if (!Number.isFinite(v)) return "—";
  if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v));
  return span <= 5 ? v.toFixed(1) : String(Math.round(v));
};
const fmtNum = (v, decimals = 3) => (Number.isFinite(v) ? Number(v).toFixed(decimals) : "—");

function setChartReadout(opts, text) {
  if (!opts || !opts.readoutId) return;
  const el = $(opts.readoutId);
  if (el) el.textContent = text;
}

function drawChartHover(ctx, st) {
  const { pad, W, H, toPx, series, opts } = st;
  const hx = st.hoverX;
  if (hx === null || hx === undefined) return;
  const [px] = toPx(hx, st.yMin);
  if (px < pad.l || px > W - pad.r) return;
  ctx.save();
  ctx.strokeStyle = cvar("--canvas-text-dim");
  ctx.globalAlpha = 0.7;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(px, pad.t);
  ctx.lineTo(px, H - pad.b);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;

  const colors = chartColors();
  const rows = [];
  series.forEach((s, si) => {
    const color = s.color || colors[si % colors.length];
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < s.x.length; i++) {
      const d = Math.abs(s.x[i] - hx);
      if (d < bestDist) { bestDist = d; best = i; }
    }
    const [qx, qy] = toPx(s.x[best], s.y[best]);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(qx, qy, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = cvar("--canvas-bg");
    ctx.lineWidth = 1.5;
    ctx.stroke();
    rows.push({ name: s.name || `序列 ${si + 1}`, value: fmtNum(s.y[best], opts.tipDecimals !== undefined ? opts.tipDecimals : 3), color });
  });

  const title = `${fmtTick(hx, st.xMax - st.xMin)}${opts.xUnit ? " " + opts.xUnit : ""}`;
  ctx.font = canvasFont(11);
  const lineH = 16;
  let boxW = ctx.measureText(title).width;
  rows.forEach((r) => { boxW = Math.max(boxW, ctx.measureText(`${r.name}: ${r.value}`).width + 14); });
  boxW += 16;
  const boxH = 12 + lineH * (rows.length + 1);
  let bx = px + 12;
  if (bx + boxW > W - pad.r) bx = px - boxW - 12;
  if (bx < 4) bx = 4;
  const by = pad.t + 4;
  ctx.fillStyle = cvar("--surface");
  ctx.globalAlpha = 0.96;
  roundRect(ctx, bx, by, boxW, boxH, 4);
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = cvar("--line-2");
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = cvar("--t1");
  ctx.fillText(title, bx + 8, by + 14);
  rows.forEach((r, i) => {
    ctx.fillStyle = r.color;
    ctx.beginPath();
    ctx.arc(bx + 12, by + 14 + lineH * (i + 1), 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = cvar("--t2");
    ctx.fillText(`${r.name}: ${r.value}`, bx + 20, by + 14 + lineH * (i + 1));
  });
  ctx.restore();
  setChartReadout(opts, `${title} · ${rows.map((r) => `${r.name}=${r.value}`).join(" · ")}`);
}

function setChartHover(canvas, x) {
  const st = chartStates.get(canvas);
  if (!st) return;
  st.hoverX = x;
  const prev = chartAnims.get(canvas);
  if (prev) { cancelAnimationFrame(prev); chartAnims.delete(canvas); }
  st.paint(1);
}

function clearChartHover(canvas) {
  const st = chartStates.get(canvas);
  if (!st || st.hoverX === null || st.hoverX === undefined) return;
  st.hoverX = null;
  st.paint(1);
  setChartReadout(st.opts, CHART_TIP);
}

function drawLineChart(canvas, series, opts = {}) {
  if (!canvas) return;
  const prevAnim = chartAnims.get(canvas);
  if (prevAnim) { cancelAnimationFrame(prevAnim); chartAnims.delete(canvas); }
  const { w: W, h: H } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);

  /* 清洗序列:空/单点/全部非法 → drawChartEmpty 并给下一步提示 */
  const clean = [];
  (series || []).forEach((s, si) => {
    if (!s || !Array.isArray(s.y)) return;
    const xs = [];
    const ys = [];
    s.y.forEach((yv, j) => {
      const num = Number(yv);
      const xv = s.x && Number.isFinite(Number(s.x[j])) ? Number(s.x[j]) : j;
      if (Number.isFinite(num)) { xs.push(xv); ys.push(num); }
    });
    if (ys.length) clean.push({ ...s, name: s.name || `序列 ${si + 1}`, x: xs, y: ys });
  });
  const maxLen = clean.reduce((m, s) => Math.max(m, s.y.length), 0);
  if (!clean.length || maxLen < 2) {
    const text = !clean.length
      ? (opts.emptyText || "暂无数据 · 运行后在此查看曲线\n下一步：完成训练/微调后刷新")
      : (opts.singleText || "数据点不足(仅 1 个点) · 继续训练后刷新");
    drawChartEmpty(canvas, text);
    chartStates.delete(canvas);
    setChartReadout(opts, !clean.length ? "暂无数据" : "数据点不足");
    return;
  }

  const pad = { l: 52, r: 16, t: 16, b: 40 };
  const allY = clean.flatMap((s) => s.y);
  let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...allY);
  let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...allY);
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    drawChartEmpty(canvas, "数据异常 · 请检查数据源后刷新");
    chartStates.delete(canvas);
    return;
  }
  if (yMax - yMin < 1e-9) yMax = yMin + 1;
  const xMaxRaw = Math.max(...clean.map((s) => s.x[s.x.length - 1]));
  const xMin = 0;
  const xMax = xMaxRaw > xMin ? xMaxRaw : xMin + 1;

  const toPx = (xi, yi) => [
    pad.l + ((xi - xMin) / Math.max(xMax - xMin, 1e-9)) * (W - pad.l - pad.r),
    H - pad.b - ((yi - yMin) / (yMax - yMin)) * (H - pad.t - pad.b),
  ];

  const st = { canvas, series: clean, opts, W, H, pad, xMin, xMax, yMin, yMax, toPx, hoverX: null, paint: null };

  const render = (progress) => {
    ctx.clearRect(0, 0, W, H);
    ctx.lineWidth = 1;
    ctx.strokeStyle = cvar("--canvas-line");
    ctx.fillStyle = cvar("--canvas-text-dim");
    ctx.font = canvasFont(11);
    /* y 轴网格与刻度 */
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + ((yMax - yMin) * i) / 4;
      const [, py] = toPx(xMin, yv);
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(W - pad.r, py);
      ctx.stroke();
      ctx.fillText(yv.toFixed(opts.yDecimals !== undefined ? opts.yDecimals : 1), pad.l - 8, py);
    }
    /* x 轴刻度、单位 */
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const xv = xMin + ((xMax - xMin) * i) / 4;
      const [px] = toPx(xv, yMin);
      ctx.beginPath();
      ctx.strokeStyle = cvar("--canvas-line");
      ctx.moveTo(px, H - pad.b);
      ctx.lineTo(px, H - pad.b + 4);
      ctx.stroke();
      ctx.fillText(fmtTick(xv, xMax - xMin), px, H - pad.b + 18);
    }
    if (opts.xUnit) {
      ctx.textAlign = "right";
      ctx.fillText(opts.xUnit, W - pad.r, H - 4);
    }
    /* 折线(描线进度) */
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t - 4, W - pad.l - pad.r, H - pad.t - pad.b + 8);
    ctx.clip();
    const colors = chartColors();
    clean.forEach((s, si) => {
      const color = s.color || colors[si % colors.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = s.width || 2;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      const n = s.y.length;
      const upto = Math.max(2, Math.ceil(n * progress));
      for (let i = 0; i < Math.min(n, upto); i++) {
        const [px, py] = toPx(s.x[i], s.y[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      if (progress >= 1) {
        const [lx, ly] = toPx(s.x[n - 1], s.y[n - 1]);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(lx, ly, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    ctx.restore();
    if (st.hoverX !== null && st.hoverX !== undefined && progress >= 1) drawChartHover(ctx, st);
  };
  st.paint = render;
  chartStates.set(canvas, st);

  /* 图表读数交互(同一画布只绑定一次):pointermove / 触摸十字线 + 最近点读数、键盘 ←/→ 读数 */
  if (!chartBound.has(canvas)) {
    chartBound.add(canvas);
    canvas.setAttribute("tabindex", "0");
    const xFromClient = (clientX) => {
      const cur = chartStates.get(canvas);
      if (!cur) return null;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width) return null;
      const px = ((clientX - rect.left) * cur.W) / rect.width;
      const clamped = Math.max(cur.pad.l, Math.min(cur.W - cur.pad.r, px));
      return cur.xMin + ((clamped - cur.pad.l) / Math.max(cur.W - cur.pad.l - cur.pad.r, 1)) * (cur.xMax - cur.xMin);
    };
    canvas.addEventListener("pointermove", (event) => {
      const x = xFromClient(event.clientX);
      if (x !== null) setChartHover(canvas, x);
    });
    canvas.addEventListener("pointerleave", () => clearChartHover(canvas));
    const onTouch = (event) => {
      if (!event.touches || !event.touches.length) return;
      const x = xFromClient(event.touches[0].clientX);
      if (x !== null) setChartHover(canvas, x);
    };
    canvas.addEventListener("touchstart", onTouch, { passive: true });
    canvas.addEventListener("touchmove", onTouch, { passive: true });
    canvas.addEventListener("keydown", (event) => {
      const cur = chartStates.get(canvas);
      if (!cur) return;
      if (event.key === "Escape") { clearChartHover(canvas); return; }
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const xs = [...new Set(cur.series.flatMap((s) => s.x))].sort((a, b) => a - b);
      if (!xs.length) return;
      let idx = -1;
      if (cur.hoverX !== null && cur.hoverX !== undefined) {
        idx = xs.findIndex((v) => Math.abs(v - cur.hoverX) < 1e-9);
        if (idx < 0) {
          let bestDist = Infinity;
          xs.forEach((v, i) => {
            const d = Math.abs(v - cur.hoverX);
            if (d < bestDist) { bestDist = d; idx = i; }
          });
        }
      } else {
        idx = xs.length - 1;
      }
      if (event.key === "ArrowRight") idx = Math.min(xs.length - 1, idx + 1);
      else idx = Math.max(0, idx - 1);
      setChartHover(canvas, xs[idx]);
    });
    canvas.addEventListener("blur", () => clearChartHover(canvas));
  }

  /* 描线入场:0.56s ease-out,坐标轴常驻、折线自左向右落笔;
     reduced-motion 或显式 animate:false 时直接画终态 */
  if (opts.animate === false || reduceMotion()) {
    render(1);
    if (!opts.keepHover) setChartReadout(opts, CHART_TIP);
    return;
  }
  const t0 = performance.now();
  const dur = CHART_DRAW_MS;
  const frame = (now) => {
    const t = Math.min(1, (now - t0) / dur);
    render(1 - Math.pow(1 - t, 3));
    if (t < 1) chartAnims.set(canvas, requestAnimationFrame(frame));
    else {
      chartAnims.delete(canvas);
      render(1);
      setChartReadout(opts, CHART_TIP);
    }
  };
  setChartReadout(opts, CHART_TIP);
  chartAnims.set(canvas, requestAnimationFrame(frame));
}

function ctxClear(canvas) {
  const { w: W, h: H } = fitCanvas(canvas);
  canvas.getContext("2d").clearRect(0, 0, W, H);
}

function drawChartEmpty(canvas, text) {
  const { w: W, h: H } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = cvar("--canvas-text-dim");
  ctx.font = canvasFont(13);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const maxW = Math.max(120, W - 48);
  const out = [];
  String(text || "").split("\n").forEach((line) => {
    let cur = "";
    for (const ch of line) {
      if (cur && ctx.measureText(cur + ch).width > maxW) { out.push(cur); cur = ch; }
      else cur += ch;
    }
    out.push(cur);
  });
  const lh = 20;
  const startY = H / 2 - ((out.length - 1) * lh) / 2;
  out.forEach((line, i) => ctx.fillText(line, W / 2, startY + i * lh));
  ctx.textBaseline = "alphabetic";
}

function drawPolyline(canvas, coords, labels = {}, progress = 1) {
  const { w: W, h: H } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, W, H);
  if (!coords || coords.length < 2) return;

  const lons = coords.map((c) => c[0]);
  const lats = coords.map((c) => c[1]);
  const pad = 36;
  const lonMin = Math.min(...lons);
  const lonMax = Math.max(...lons);
  const latMin = Math.min(...lats);
  const latMax = Math.max(...lats);
  const scale = Math.min(
    (W - pad * 2) / Math.max(lonMax - lonMin, 1e-9),
    (H - pad * 2) / Math.max(latMax - latMin, 1e-9)
  );
  const toXY = ([lon, lat]) => [
    pad + (lon - lonMin) * scale + (W - pad * 2 - (lonMax - lonMin) * scale) / 2,
    H - pad - (lat - latMin) * scale - (H - pad * 2 - (latMax - latMin) * scale) / 2,
  ];

  ctx.fillStyle = cvar("--canvas-bg");
  ctx.fillRect(0, 0, W, H);

  const pc = polylineColors();
  ctx.strokeStyle = pc.route;
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.shadowColor = pc.route;
  ctx.shadowBlur = 8;
  ctx.beginPath();
  const upto = Math.max(2, Math.ceil(coords.length * progress));
  coords.slice(0, upto).forEach(([lon, lat], i) => {
    const [x, y] = toXY([lon, lat]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.shadowBlur = 0;

  const pin = (point, color, label) => {
    const [x, y] = toXY(point);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.stroke();
    if (label) {
      ctx.fillStyle = cvar("--canvas-text");
      ctx.font = canvasFont(12);
      ctx.textAlign = "center";
      ctx.fillText(label, x, y - 13);
    }
  };
  pin(coords[0], pc.origin, labels.origin || "起点");
  pin(coords[coords.length - 1], pc.dest, labels.destination || "终点");
}

/* 回退折线的描线入场:与 drawLineChart 同一语言(0.56s ease-out,新请求取消旧帧) */
const polylineAnims = new WeakMap();
let polylineCache = null;   // 最近一次折线数据,供主题切换重绘终态

function animatePolyline(canvas, coords, labels) {
  polylineCache = { coords, labels };
  const prev = polylineAnims.get(canvas);
  if (prev) cancelAnimationFrame(prev);
  if (reduceMotion()) { drawPolyline(canvas, coords, labels, 1); return; }
  const t0 = performance.now();
  const dur = CHART_DRAW_MS;
  const frame = (now) => {
    const t = Math.min(1, (now - t0) / dur);
    drawPolyline(canvas, coords, labels, 1 - Math.pow(1 - t, 3));
    if (t < 1) polylineAnims.set(canvas, requestAnimationFrame(frame));
    else polylineAnims.delete(canvas);
  };
  polylineAnims.set(canvas, requestAnimationFrame(frame));
}

/* ---------------- 高德 JS API 底图 ---------------- */

const amapState = { scriptLoading: false, loaded: false, map: null, overlays: [] };

function loadAmapScript() {
  return new Promise((resolve, reject) => {
    if (amapState.loaded) return resolve();
    const key = window.ZSX_CONFIG && window.ZSX_CONFIG.amapJsKey;
    if (!key) return reject(new Error("未配置 AMAP_JS_KEY"));

    if (amapState.scriptLoading) {
      const started = Date.now();
      const timer = setInterval(() => {
        if (amapState.loaded) {
          clearInterval(timer);
          resolve();
        } else if (Date.now() - started > 8000) {
          clearInterval(timer);
          reject(new Error("高德地图脚本加载超时"));
        }
      }, 120);
      return;
    }
    amapState.scriptLoading = true;

    // 2021-12 之后申请的 Key 需要配合安全密钥使用
    if (window.ZSX_CONFIG.amapSecurityCode) {
      window._AMapSecurityConfig = { securityJsCode: window.ZSX_CONFIG.amapSecurityCode };
    }
    const script = document.createElement("script");
    script.src = `https://webapi.amap.com/maps?v=2.0&key=${encodeURIComponent(key)}&plugin=AMap.ToolBar,AMap.Scale`;
    script.onload = () => {
      // v2.0 脚本加载成功不代表初始化完成：Key 无效时 AMap 全局可能缺失
      const started = Date.now();
      const timer = setInterval(() => {
        if (window.AMap) {
          clearInterval(timer);
          amapState.loaded = true;
          resolve();
        } else if (Date.now() - started > 2500) {
          clearInterval(timer);
          amapState.scriptLoading = false;
          reject(new Error("高德地图初始化失败（Key 无效或缺少 AMAP_SECURITY_CODE 安全密钥）"));
        }
      }, 100);
    };
    script.onerror = () => {
      amapState.scriptLoading = false;
      reject(new Error("高德地图脚本加载失败（网络不可用）"));
    };
    document.head.appendChild(script);
  });
}

async function renderAmapMap(polyline, labels) {
  await loadAmapScript();
  const container = $("amapContainer");
  // 必须先让容器可见（有尺寸）再创建地图，否则瓦片按 0×0 初始化后一片空白
  container.style.display = "block";
  if (!amapState.map) {
    const mid = polyline[Math.floor(polyline.length / 2)];
    amapState.map = new AMap.Map(container, {
      zoom: 12,
      center: mid,
      resizeEnable: true,
      mapStyle: "amap://styles/dark",
    });
    amapState.map.addControl(new AMap.ToolBar());
    amapState.map.addControl(new AMap.Scale());
  } else {
    amapState.map.resize();
  }

  amapState.overlays.forEach((o) => amapState.map.remove(o));
  amapState.overlays = [];

  const path = polyline.map(([lng, lat]) => new AMap.LngLat(lng, lat));
  const line = new AMap.Polyline({
    path,
    strokeColor: cvar("--path-route"),
    strokeWeight: 6,
    strokeOpacity: 0.92,
    showDir: true,
    lineJoin: "round",
  });
  amapState.map.add(line);
  amapState.overlays.push(line);

  const marker = (position, label) => {
    const m = new AMap.Marker({
      position,
      label: { content: `<span class="amap-label">${label}</span>`, direction: "top" },
    });
    amapState.map.add(m);
    amapState.overlays.push(m);
  };
  marker(path[0], labels.origin || "起点");
  marker(path[path.length - 1], labels.destination || "终点");

  amapState.map.setFitView(amapState.overlays, false, [42, 42, 42, 42]);
}

/* ---------------- 全局状态 ---------------- */

const state = {
  nav: { grid: null, start: null, goal: null, via: new Set(), route: null, progress: 1 },
  plan: { strategy: "balanced", walkShort: false, crowdAvoid: false, preferElevator: false, needRestroom: false },
  llm: { preferReal: false },
  chat: { sessionId: null, busy: false },
  ops: { health: null, rl: null, rewards: null },
};

/* AI 模式徽章同源:对话头部 ai-mode-chip 与 Dock 收起态 dock-mode-badge 同步 */
function setAiModeBadge(real) {
  const label = real ? "真实端点" : "离线 Mock";
  const cls = `badge${real ? " ok" : ""}`;
  const chip = $("ai-mode-chip");
  if (chip) { chip.className = cls; chip.textContent = label; }
  const dockBadge = $("dockModeBadge");
  if (dockBadge) { dockBadge.className = `${cls} dock-mode-badge`; dockBadge.textContent = label; }
  const engineState = $("llmEngineState");
  if (engineState) engineState.textContent = `当前适配器：${real ? "真实 OpenAI 兼容端点" : "离线 Mock 模板（确定性降级）"}`;
}

/* 概览「运行态势带」:仅组合既有 /health、/api/rl/status、/api/rl/rewards 字段,失败降级占位 */
function renderOpsBand() {
  const { health, rl, rewards } = state.ops;
  const set = (id, text) => { const el = $(id); if (el) el.textContent = text; };
  if (health) {
    set("opsHealth", health.online ? "在线" : "离线");
    set("opsNav", health.online ? (health.navFile || "已加载") : "—");
  } else {
    set("opsHealth", "连接中…");
    set("opsNav", "—");
  }
  if (rl) {
    set("opsPolicy", rl.policy_source || "—");
    set("opsStep", rl.latest_step_k ? `${rl.latest_step_k}k` : "—");
  } else {
    set("opsPolicy", "—");
    set("opsStep", "—");
  }
  if (rewards) {
    set("opsReward", `最新 ${rewards.latest} / 最佳 ${rewards.best}`);
  } else {
    set("opsReward", "—");
  }
}

/* ---------------- 顶栏 / 健康检查 ---------------- */

async function refreshTopbar() {
  try {
    const health = await api.getRaw("/health");
    const wasOnline = state.ops.health ? state.ops.health.online : null;
    $("health-dot").classList.remove("off");
    $("health-text").textContent = "服务在线";
    $("health-chip").classList.remove("off");
    const navFile = (health && health.navigation ? health.navigation : "").split(/[\\/]/).pop();
    $("health-chip").textContent = `导航图：${navFile || "已加载"}`;
    state.ops.health = { online: true, navFile: navFile || "已加载" };
    /* 健康点静态环;仅状态翻转时播一次 dotFlip */
    if (wasOnline === false) {
      const dot = $("health-dot");
      dot.classList.remove("flip");
      void dot.offsetWidth;
      dot.classList.add("flip");
      dot.addEventListener("animationend", () => dot.classList.remove("flip"), { once: true });
    }
    renderOpsBand();
    const ws = $("welcome-stats");
    if (ws && !ws.dataset.loaded) {
      ws.dataset.loaded = "1";
      ws.innerHTML = `
        <div class="hstat"><span class="hs-ico"><svg class="ic" aria-hidden="true"><use href="/static/assets/icons.svg?v=6.1#i-idcard"/></svg></span><div class="hs-txt"><b class="num">4 维</b><span>优先级 · 硬约束 · 软偏好 · 画像</span></div></div>
        <div class="hstat"><span class="hs-ico"><svg class="ic" aria-hidden="true"><use href="/static/assets/icons.svg?v=6.1#i-elevator"/></svg></span><div class="hs-txt"><b class="num">4 类</b><span>直梯/扶梯/楼梯/拥挤设施建模</span></div></div>
        <div class="hstat"><span class="hs-ico"><svg class="ic" aria-hidden="true"><use href="/static/assets/icons.svg?v=6.1#i-book"/></svg></span><div class="hs-txt"><b class="num">22 篇</b><span>站内换乘经验语料</span></div></div>
        <div class="hstat"><span class="hs-ico"><svg class="ic" aria-hidden="true"><use href="/static/assets/icons.svg?v=6.1#i-hub"/></svg></span><div class="hs-txt"><b class="num">2 引擎</b><span>枢纽偏好规划 + 高德真实路线</span></div></div>`;
    }
  } catch (_) {
    const wasOnline = state.ops.health ? state.ops.health.online : null;
    $("health-dot").classList.add("off");
    $("health-text").textContent = "服务离线";
    $("health-chip").textContent = "服务离线";
    $("health-chip").classList.add("off");
    state.ops.health = { online: false, navFile: "" };
    if (wasOnline === true) {
      const dot = $("health-dot");
      dot.classList.remove("flip");
      void dot.offsetWidth;
      dot.classList.add("flip");
      dot.addEventListener("animationend", () => dot.classList.remove("flip"), { once: true });
    }
    renderOpsBand();
  }

  const status = await api.get("/api/rl/status").catch(() => null);
  if (status) {
    state.ops.rl = status;
    updatePolicyUI(status);
  }
  renderOpsBand();

  // 授权状态 chip:试用/临期/宽限/授权信息如实展示(取自 /api/settings 的只读状态)
  const settingsState = await api.get("/api/settings").catch(() => null);
  if (settingsState && settingsState.capabilities) {
    const real = !!settingsState.capabilities.llm_real;
    setAiModeBadge(real);
    $("side-llm").textContent = `LLM:${real ? "真实适配器" : "Mock"}`;
  } else {
    $("side-llm").textContent = `LLM:${state.llm.preferReal ? "真实适配器" : "Mock"}`;
  }
  const licChip = $("lic-chip");
  if (licChip && settingsState && settingsState.license) {
    const lic = settingsState.license;
    licChip.hidden = false;
    licChip.title = lic.message || "";
    if (lic.status === "missing" || lic.status === "invalid") {
      licChip.textContent = "授权：试用版";
      licChip.classList.add("off");
    } else if (lic.status === "grace") {
      licChip.textContent = `授权：宽限 ${-lic.days_left} 天`;
      licChip.classList.remove("off");
    } else if (lic.status === "expiring") {
      licChip.textContent = `授权：剩 ${lic.days_left} 天`;
      licChip.classList.remove("off");
    } else {
      licChip.textContent =
        lic.expires_at && lic.expires_at !== "永久"
          ? `授权：${lic.customer} · ${lic.expires_at}`
          : `授权：${lic.customer} · 永久`;
      licChip.classList.remove("off");
    }
  }
}

function updatePolicyUI(status) {
  $("policyChip").textContent = `策略：${status.policy_source}`;

  setTick($("kpiPolicy"), status.policy_source);
  setTick($("kpiSteps"), status.latest_step_k ? `${status.latest_step_k}k` : "—");
  $("kpiStepsFoot").textContent = status.latest_step_k ? `检查点 step_${status.latest_step_k}k` : "检查点加载后显示";
  setTick($("kpiCheckpoints"), status.checkpoint_count);
  setTick($("kpiRewards"), status.reward_files.length);
  $("stTorch").textContent = status.torch_available ? `可用 · ${status.torch_version}` : "未安装（启发式回退）";

  const table = $("rlCkptTable");
  const empty = $("rlCkptEmpty");
  if (status.checkpoints.length) {
    table.style.display = "";
    empty.style.display = "none";
    $("rlCkptBody").innerHTML = status.checkpoints
      .map(
        (c) =>
          `<tr><td class="strong">agent_${esc(c.agent_id)}</td><td>${esc(c.algorithm)}</td><td>step_${esc(c.step_k)}k</td><td>${esc(c.path.split(/[\\/]/).pop())}</td></tr>`
      )
      .join("");
  } else {
    table.style.display = "none";
    empty.style.display = "";
  }

  const rlBadge = $("rlSourceBadge");
  if (rlBadge) {
    rlBadge.className = `badge ${status.policy_loaded ? "ok" : "warn"}`;
    rlBadge.textContent = status.policy_source;
  }
  state.ops.rl = status;
  renderOpsBand();
}

/* ---------------- 概览 ---------------- */

function initOverview() {
  renderOnboarding();
  renderOpsBand();
  $("btnQuickSim").addEventListener("click", () => {
    switchTab("rl");
    $("btnRLSim").click();
  });
  $("btnQuickPanel").addEventListener("click", () => {
    switchTab("flow");
    $("btnPanel").click();
  });
  $("btnQuickPolicy").addEventListener("click", () =>
    withBusy($("btnQuickPolicy"), " 加载中", async () => {
      await loadLatestPolicy();
      toast("策略权重已刷新");
    })
  );
  $("btnQuickReports").addEventListener("click", () => {
    switchTab("reports");
    $("btnReportsAll").click();
  });
}

/* ---------------- 枢纽导航 ---------------- */

function landmarkLabelAt(grid, point) {
  if (!grid || !point) return "";
  const hit = Object.entries(grid.landmarks || {}).find(([, [x, y]]) => x === point[0] && y === point[1]);
  return hit ? lmName(hit[0]) : `网格 (${point[0]},${point[1]})`;
}

/* 右轨站序:起点 → 途经 → 终点(原始坐标折叠在 details.raw) */
function renderNavStops() {
  const host = $("navStops");
  if (!host) return;
  const grid = state.nav.grid;
  const items = [];
  if (state.nav.start) {
    items.push({ cls: "is-origin", badge: "起点", name: landmarkLabelAt(grid, state.nav.start), coord: state.nav.start });
  }
  [...state.nav.via].forEach((key) => {
    const coord = grid && grid.landmarks ? grid.landmarks[key] : null;
    items.push({ cls: "is-via", badge: "途经", name: lmName(key), coord });
  });
  if (state.nav.goal) {
    items.push({ cls: "is-dest", badge: "终点", name: landmarkLabelAt(grid, state.nav.goal), coord: state.nav.goal });
  }
  host.innerHTML = items
    .map(
      (it) => `<li class="stop-item ${it.cls}">
        <span class="stop-dot" aria-hidden="true"></span>
        <span class="stop-txt"><b>${esc(it.badge)} · ${esc(it.name)}</b>${it.coord ? `<small>(${it.coord[0]}, ${it.coord[1]})</small>` : ""}</span>
      </li>`
    )
    .join("");
}

function updateNavStopsIfVisible() {
  const panel = $("navResult");
  if (panel && panel.style.display !== "none") renderNavStops();
}

async function loadGrid() {
  state.nav.grid = await api.get("/api/navigation/grid");
  buildNavControls();
  repaintNav();
  const navName = state.nav.grid.file ? state.nav.grid.file.split(/[\\/]/).pop() : "已加载";
  $("stNav").textContent = navName;
  if (state.ops.health) { state.ops.health.navFile = navName; renderOpsBand(); }
  updateNavStopsIfVisible();
}

function buildNavControls() {
  const grid = state.nav.grid;
  const options = Object.entries(grid.landmarks)
    .map(([key, [x, y]]) => `<option value="${x},${y}">${esc(lmName(key))} (${x},${y})</option>`)
    .join("");
  $("navStart").innerHTML = `<option value="">— 点击网格选取 —</option>${options}`;
  $("navGoal").innerHTML = `<option value="">— 点击网格选取 —</option>${options}`;

  $("navStart").onchange = () => {
    const v = $("navStart").value;
    state.nav.start = v ? v.split(",").map(Number) : null;
    repaintNav();
    updateNavStopsIfVisible();
  };
  $("navGoal").onchange = () => {
    const v = $("navGoal").value;
    state.nav.goal = v ? v.split(",").map(Number) : null;
    repaintNav();
    updateNavStopsIfVisible();
  };

  const viaKeys = Object.keys(grid.landmarks).filter((k) => k.includes("security"));
  $("viaChips").innerHTML = viaKeys.map((k) => `<button class="chip" data-lm="${esc(k)}" type="button">${esc(lmName(k))}</button>`).join("");
  $("viaChips")
    .querySelectorAll(".chip")
    .forEach((chip) =>
      chip.addEventListener("click", () => {
        const key = chip.dataset.lm;
        if (state.nav.via.has(key)) state.nav.via.delete(key);
        else state.nav.via.add(key);
        chip.classList.toggle("active");
        updateNavStopsIfVisible();
      })
    );
}

function repaintNav() {
  if (!state.nav.grid) return;
  drawGrid($("navCanvas"), state.nav.grid, state.nav);
}

let routeRaf = 0;

/* 到站环:路线描线抵达终点后播一次(scale .9→1, --dur-3),不常驻 */
function playArrivalRing(point) {
  const canvas = $("navCanvas");
  const grid = state.nav.grid;
  if (!canvas || !grid || !point || reduceMotion()) return;
  const rect = canvas.getBoundingClientRect();
  const host = canvas.parentElement;
  if (!rect.width || !rect.height || !host) return;
  const cell = Math.min((rect.width - 30) / grid.width, (rect.height - 30) / grid.height);
  const ox = (rect.width - cell * grid.width) / 2;
  const oy = (rect.height - cell * grid.height) / 2;
  const old = host.querySelector(".arrival-ring");
  if (old) old.remove();
  const ring = document.createElement("span");
  ring.className = "arrival-ring";
  ring.setAttribute("aria-hidden", "true");
  const size = Math.max(16, cell * 0.85);
  ring.style.left = `${canvas.offsetLeft + ox + point[0] * cell + cell / 2}px`;
  ring.style.top = `${canvas.offsetTop + oy + point[1] * cell + cell / 2}px`;
  ring.style.width = `${size}px`;
  ring.style.height = `${size}px`;
  host.appendChild(ring);
  const remove = () => { if (ring.isConnected) ring.remove(); };
  ring.addEventListener("animationend", remove, { once: true });
  setTimeout(remove, 600);
}

function animateRoute() {
  const view = state.nav;
  if (routeRaf) { cancelAnimationFrame(routeRaf); routeRaf = 0; }
  if (reduceMotion()) { view.progress = 1; repaintNav(); return; }
  view.progress = 0;
  const started = performance.now();
  const duration = 560;   // 560ms:与图表描线同一时长语言
  function frame(now) {
    const t = Math.min(1, (now - started) / duration);
    view.progress = 1 - Math.pow(1 - t, 3);   // easeOutCubic:落笔先快后慢
    repaintNav();
    if (t < 1) {
      routeRaf = requestAnimationFrame(frame);
    } else {
      routeRaf = 0;
      view.progress = 1;
      repaintNav();
      playArrivalRing(view.goal);
    }
  }
  routeRaf = requestAnimationFrame(frame);
}

/* 任意网格画布的描线动画(枢纽路径示意图用);卡片被替换后自动停笔 */
function animateGridCanvas(canvas, view, duration = CHART_DRAW_MS) {
  if (reduceMotion() || !state.nav.grid) { view.progress = 1; if (state.nav.grid) drawGrid(canvas, state.nav.grid, view); return; }
  const t0 = performance.now();
  const frame = (now) => {
    if (!canvas.isConnected) return;
    const t = Math.min(1, (now - t0) / duration);
    view.progress = 1 - Math.pow(1 - t, 3);
    drawGrid(canvas, state.nav.grid, view);
    if (t < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function selectPoint(selectEl, point, label) {
  const value = point.join(",");
  let opt = [...selectEl.options].find((o) => o.value === value);
  if (!opt) {
    selectEl.insertAdjacentHTML("beforeend", `<option value="${value}">${label}</option>`);
    opt = [...selectEl.options].find((o) => o.value === value);
  }
  selectEl.value = value;
}

/* 指针事件 → 网格坐标(点击与悬停准星共用);逻辑坐标 = CSS 像素(fitCanvas) */
function cellFromEvent(event, canvas, grid) {
  const rect = canvas.getBoundingClientRect();
  const W = rect.width;
  const H = rect.height;
  const cx = event.clientX - rect.left;
  const cy = event.clientY - rect.top;
  const cell = Math.min((W - 30) / grid.width, (H - 30) / grid.height);
  const ox = (W - cell * grid.width) / 2;
  const oy = (H - cell * grid.height) / 2;
  const gx = Math.floor((cx - ox) / cell);
  const gy = Math.floor((cy - oy) / cell);
  if (gx < 0 || gy < 0 || gx >= grid.width || gy >= grid.height) return null;
  return [gx, gy];
}

function initNavigation() {
  const canvas = $("navCanvas");
  registerCanvas(canvas, repaintNav);
  canvas.style.cursor = "crosshair";
  canvas.addEventListener("click", (event) => {
    const grid = state.nav.grid;
    if (!grid) return;
    const hit = cellFromEvent(event, canvas, grid);
    if (!hit) return;
    const [gx, gy] = hit;
    if (grid.blocked.some(([bx, by]) => bx === gx && by === gy)) {
      toast("该格为阻挡区域，无法选择", "err");
      return;
    }

    const point = [gx, gy];
    const label = `网格 (${gx},${gy})`;
    if (!state.nav.start || (state.nav.start && state.nav.goal)) {
      state.nav.start = point;
      state.nav.goal = null;
      state.nav.route = null;
      selectPoint($("navStart"), point, label);
      $("navGoal").value = "";
    } else {
      state.nav.goal = point;
      selectPoint($("navGoal"), point, label);
    }
    repaintNav();
    updateNavStopsIfVisible();
  });

  /* 悬停准星:高亮当前格,拾取起终点的瞄准感(触屏不触发,无副作用) */
  canvas.addEventListener("mousemove", (event) => {
    const grid = state.nav.grid;
    if (!grid) return;
    const hit = cellFromEvent(event, canvas, grid);
    const hover = state.nav.hover;
    const same = hit === hover || (hit && hover && hit[0] === hover[0] && hit[1] === hover[1]);
    if (!same) {
      state.nav.hover = hit;
      repaintNav();
    }
  });
  canvas.addEventListener("mouseleave", () => {
    if (state.nav.hover) {
      state.nav.hover = null;
      repaintNav();
    }
  });

  $("btnNavReload").addEventListener("click", () =>
    withBusy($("btnNavReload"), " 加载中", async () => {
      await api.post("/api/navigation/load", { file_path: state.nav.grid.file });
      await loadGrid();
      toast("导航图已重新加载");
    })
  );

  /* 规划参数已收为地图上方内联 OD 条(无模态/无 mask 依赖) */
  $("btnNavPlan").addEventListener("click", () =>
    withBusy($("btnNavPlan"), " 规划中", async () => {
      if (!state.nav.start || !state.nav.goal) {
        toast("请先设定起点与终点", "err");
        return;
      }
      const result = await api.post("/api/navigation/plan", {
        start: state.nav.start,
        goal: state.nav.goal,
        via: [...state.nav.via],
      });
      state.nav.route = result.route;
      animateRoute();
      $("navResultEmpty").style.display = "none";
      $("navResult").style.display = "";
      setTick($("navLen"), `${result.length} 格`);
      setTick($("navVia"), state.nav.via.size ? [...state.nav.via].map(lmName).join("、") : "无");
      renderNavStops();
      showRaw("navRaw", result.route);
      toast(`规划完成：路径长度 ${result.length} 格`);
    })
  );
}

/* ---------------- RL 智能体 ---------------- */

async function loadLatestPolicy() {
  const status = await api.post("/api/rl/load_policy", {});
  updatePolicyUI(status);
  return status;
}

/* 奖励曲线最近一次绘制的数据,供图例高亮/隔离与主题切换重绘 */
let rewardSeriesCache = [];
let rewardIsolated = -1;

function rewardChartOpts(animate) {
  return {
    animate,
    xUnit: "样本步",
    yDecimals: 2,
    tipDecimals: 3,
    readoutId: "rewardReadout",
    emptyText: "暂无 *_env_*.npy 奖励数据（训练后自动出现）\n下一步：运行训练生成奖励序列后点「刷新曲线」",
    singleText: "数据点不足（仅 1 个采样点） · 继续训练后刷新",
  };
}

function renderRewardChart(animate = true) {
  const canvas = $("rewardCanvas");
  if (!canvas) return;
  if (!rewardSeriesCache.length) {
    drawChartEmpty(canvas, rewardChartOpts(false).emptyText);
    setChartReadout({ readoutId: "rewardReadout" }, "暂无奖励数据");
    return;
  }
  const active = rewardIsolated >= 0 && rewardSeriesCache[rewardIsolated]
    ? [rewardSeriesCache[rewardIsolated]]
    : rewardSeriesCache;
  drawLineChart(canvas, active, rewardChartOpts(animate));
}

function highlightRewardSeries(activeIdx) {
  if (rewardIsolated >= 0) return;
  const canvas = $("rewardCanvas");
  if (!canvas || !rewardSeriesCache.length) return;
  const series = rewardSeriesCache.map((s, i) => (activeIdx === -1 || i === activeIdx
    ? { ...s, width: i === activeIdx ? 3 : 2 }
    : { ...s, color: cvar("--t4"), width: 1.5 }));
  drawLineChart(canvas, series, rewardChartOpts(false));
}

async function refreshRewards() {
  const data = await api.get("/api/rl/rewards");
  const colors = chartColors();
  const rawSeries = data.series || [];
  const series = rawSeries.map((s, i) => ({
    name: s.file.replace(/\.npy$/, ""),
    x: s.x,
    y: s.y,
    last: s.last,
    max: s.max,
    points: s.points,
    color: colors[i % colors.length],
  }));
  const canvas = $("rewardCanvas");
  const fmt = (v) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(3));
  const setText = (id, text) => { const el = $(id); if (el) el.textContent = text; };
  const badge = $("rewardLatestBadge");
  if (!series.length) {
    rewardSeriesCache = [];
    rewardIsolated = -1;
    state.ops.rewards = null;
    renderOpsBand();
    drawChartEmpty(canvas, rewardChartOpts(false).emptyText);
    $("rewardLegend").innerHTML = "";
    ["rewardLatest", "rewardBest", "rewardStep"].forEach((id) => setText(id, "—"));
    if (badge) badge.classList.add("hidden");
    setChartReadout({ readoutId: "rewardReadout" }, "暂无奖励数据");
    return;
  }
  rewardSeriesCache = series;
  if (rewardIsolated >= series.length) rewardIsolated = -1;
  /* 摘要取 /api/rl/rewards 既有字段:最新 = 采样最多序列的 last;最佳 = 各序列 max 的最大值;步数 = 最大采样点数 */
  const latestSeries = rawSeries.reduce((best, s) => (!best || (s.points || 0) >= (best.points || 0) ? s : best), null);
  const latestVal = latestSeries ? latestSeries.last : null;
  const finiteMax = rawSeries.map((s) => Number(s.max)).filter((v) => Number.isFinite(v));
  const bestVal = finiteMax.length ? Math.max(...finiteMax) : null;
  const maxPoints = Math.max(...rawSeries.map((s) => Number(s.points) || 0));
  state.ops.rewards = { latest: fmt(latestVal), best: fmt(bestVal), step: maxPoints };
  renderOpsBand();
  setText("rewardLatest", fmt(latestVal));
  setText("rewardBest", fmt(bestVal));
  setText("rewardStep", maxPoints ? String(maxPoints) : "—");
  if (badge) {
    badge.textContent = `最新 ${fmt(latestVal)}`;
    badge.classList.remove("hidden");
    badge.style.animation = "none";
    void badge.offsetWidth;
    badge.style.animation = "";
  }
  renderRewardChart(true);
  $("rewardLegend").innerHTML = series
    .map(
      (s, i) =>
        `<button class="key legend-key${rewardIsolated === i ? " isolated" : ""}" data-series="${i}" type="button" aria-pressed="${rewardIsolated === i}" title="点击隔离该曲线 · 悬停高亮"><span class="swatch" style="background:${colors[i % colors.length]}"></span>${esc(s.name)}</button>`
    )
    .join("");
  /* 图例悬停高亮 + 点选隔离(多 seed 对比时快速分辨) */
  $$("#rewardLegend .legend-key").forEach((key) => {
    const idx = Number(key.dataset.series);
    key.addEventListener("mouseenter", () => highlightRewardSeries(idx));
    key.addEventListener("mouseleave", () => highlightRewardSeries(-1));
    key.addEventListener("click", () => {
      rewardIsolated = rewardIsolated === idx ? -1 : idx;
      $$("#rewardLegend .legend-key").forEach((k) => {
        const on = Number(k.dataset.series) === rewardIsolated;
        k.classList.toggle("isolated", on);
        k.setAttribute("aria-pressed", String(on));
      });
      renderRewardChart(false);
    });
  });
}

function initRL() {
  registerCanvas($("rewardCanvas"), () => renderRewardChart(false));
  $("btnRLRefresh").addEventListener("click", () =>
    withBusy($("btnRLRefresh"), " 刷新中", async () => {
      updatePolicyUI(await api.get("/api/rl/status"));
      toast("状态已刷新");
    })
  );

  $("btnRLPolicy").addEventListener("click", () =>
    withBusy($("btnRLPolicy"), " 加载中", async () => {
      const status = await loadLatestPolicy();
      toast(
        status.policy_loaded ? `已加载 ${status.checkpoint_count} 个检查点` : status.load_error || "无权重，启发式回退",
        status.policy_loaded ? "ok" : "err"
      );
    })
  );

  $("btnRLRewards").addEventListener("click", () => withBusy($("btnRLRewards"), " 刷新中", refreshRewards));

  $("btnRLAct").addEventListener("click", () =>
    withBusy($("btnRLAct"), " 推理中", async () => {
      let observations;
      try {
        observations = JSON.parse($("rlObs").value);
      } catch (_) {
        throw new Error("观测 JSON 格式错误");
      }
      const result = await api.post("/api/rl/act", { observations });
      $("rlActResult").innerHTML = result.actions
        .map(
          (a, i) =>
            `<span class="badge info" style="margin:3px 6px 3px 0">agent_${i} → 前进 ${a[0].toFixed(3)} · 转向 ${a[1].toFixed(3)}（${esc(result.policy_used[i])}）</span>`
        )
        .join("");
    })
  );

  $("btnRLSim").addEventListener("click", () =>
    withBusy($("btnRLSim"), " 仿真中", async () => {
      const result = await api.post("/api/rl/simulate", {
        config: {
          max_steps: Number($("simSteps").value) || 240,
          agents_per_group: Number($("simAgents").value) || 6,
          seed: Number($("simSeed").value) || 42,
        },
      });
      $("simEmpty").style.display = "none";
      $("simResult").style.display = "";
      const rate = Math.round((result.agents_arrived / result.agents_total) * 100);
      setTick($("simArrive"), `${rate}%`);
      setTick($("simAvg"), result.avg_transfer_steps ?? "未到达");
      setTick($("simBase"), result.free_flow_baseline_steps);
      setTick($("simCong"), result.congestion_peak);
      setTick($("simColl"), result.collision_events);
      setTick($("simExec"), result.steps_executed);
      setTick($("simPolicy"), result.policy_source);
      setImage("simImage", "simImageFrame", result.image_url);
      markOnboarding("sim");
      toast(`仿真完成：到达 ${result.agents_arrived}/${result.agents_total}`);
    })
  );
}

/* ---------------- 客流面板 ---------------- */

let flowGroups = [];

function renderGroupRows() {
  $("groupBody").innerHTML = flowGroups
    .map(
      (g, i) => `<tr>
        <td class="strong">${esc(g.name)}</td>
        <td>${esc(g.start)} → ${esc(g.goal)}${g.via_landmarks && g.via_landmarks.length ? `（经 ${esc(g.via_landmarks.join("、"))}）` : ""}</td>
        <td><input type="number" min="0" value="${g.release_time}" data-i="${i}" data-k="release_time" style="width:74px" /></td>
        <td><input type="number" min="1" value="${g.passengers}" data-i="${i}" data-k="passengers" style="width:74px" /></td>
      </tr>`
    )
    .join("");
  $("groupBody")
    .querySelectorAll("input")
    .forEach((input) =>
      input.addEventListener("change", () => {
        flowGroups[Number(input.dataset.i)][input.dataset.k] = Number(input.value);
      })
    );
}

function initFlow() {
  $("btnGroupReset").addEventListener("click", () =>
    withBusy($("btnGroupReset"), " 恢复中", async () => {
      flowGroups = await api.get("/api/scenarios");
      renderGroupRows();
      toast("已恢复默认场景");
    })
  );

  $("btnPanel").addEventListener("click", () =>
    withBusy($("btnPanel"), " 生成中", async () => {
      const result = await api.post("/api/dashboard/run", {
        groups: flowGroups,
        title: "智枢星 · 动态客流面板",
      });
      $("panelEmpty").style.display = "none";
      $("panelResult").style.display = "";
      $("panelGuidance").textContent = result.guidance;
      setImage("panelImage", "panelImage", result.image_url);
      $("panelMeta").textContent = `客流均值 ${result.flow_mean.toFixed(4)} · 峰值 ${result.flow_peak.toFixed(2)}`;
      toast("客流面板已生成");
    })
  );
}

/* ---------------- 路线规划 ---------------- */

function renderPlanKbRefs(refs) {
  const card = $("planKbCard");
  const host = $("planKbRefs");
  if (!card || !host) return;
  const list = Array.isArray(refs) ? refs : [];
  if (!list.length) {
    card.style.display = "none";
    host.innerHTML = "";
    return;
  }
  host.innerHTML = list
    .map((k) => `<li>《${esc(k.title)}》<span class="muted"> · 相关度 ${esc(k.score)} · ${esc(k.source)}</span></li>`)
    .join("");
  card.style.display = "";
}

function renderPlanResult(result, extra = {}) {
  $("planEmpty").style.display = "none";
  $("planResult").style.display = "";
  setTick($("planDur"), result.duration_sec ? `${Math.round(result.duration_sec / 60)} 分` : "—");
  setTick($("planCost"), result.cost !== undefined && result.cost !== null ? `${result.cost} 元` : "—");
  setTick($("planSeg"), result.segments !== undefined ? `${result.segments} 次` : "—");
  setTick($("planEngineUsed"), `${result.engine === "amap" ? "高德" : "枢纽"} · ${result.od_source || "—"}`);
  $("planOD").textContent = `${result.origin_text || "起点"} → ${result.destination_text || "终点"}${result.city ? `（${result.city}）` : ""}`;
  renderPlanProfile(result.profile);

  /* 站序时间线与提醒一律经 esc() 插值,阻断服务端/上游文案的 HTML 注入 */
  const details = result.details && result.details.length ? result.details : ["暂无分段详情"];
  $("planDetails").innerHTML = details
    .map((d) => `<li class="stop-item"><span class="stop-dot" aria-hidden="true"></span><span class="stop-txt">${esc(d)}</span></li>`)
    .join("");
  $("planTips").innerHTML = (result.tips || []).map((t) => `<li>${esc(t)}</li>`).join("");
  showRaw("planRaw", result);
  renderPlanKbRefs(extra.kb_refs || result.kb_refs || []);

  /* 枢纽内路线:主舞台用 DPR-aware 网格路径画布(chatRouteCanvas)呈现 */
  const slot = $("chatRouteSlot");
  if (result.engine === "hub" && Array.isArray(result.route) && result.route.length > 1 && state.nav.grid && slot) {
    slot.innerHTML = `<div class="canvas-box"><canvas id="chatRouteCanvas" class="chat-route-canvas" width="620" height="290" role="img" aria-label="枢纽路径在网格上的示意图"></canvas></div>`;
    const canvas = $("chatRouteCanvas");
    chatRouteView = {
      route: result.route,
      start: result.route[0],
      goal: result.route[result.route.length - 1],
      progress: 0,
    };
    registerCanvas(canvas, () => { if (chatRouteView && state.nav.grid) drawGrid(canvas, state.nav.grid, chatRouteView); });
    animateGridCanvas(canvas, chatRouteView);
  } else if (slot) {
    slot.innerHTML = "";
    chatRouteView = null;
  }
}

/* 对话路线摘要卡「在路线规划展开」:复用 switch_tab 通道带入 route 并滚动到结果 */
function expandChatRoute(data) {
  const r = data && data.route;
  if (!r) return;
  const result = { ...r, engine: r.engine || "hub", profile: data.profile };
  renderPlanResult(result, { kb_refs: data.kb_refs || [] });
  const mapBox = $("planMapBox");
  if (mapBox) mapBox.style.display = "none";
  const target = $("planResult");
  if (target) target.scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "start" });
}

function applySwitchTabAction(action, data) {
  if (!action || action.type !== "switch_tab") return;
  const labels = { overview: "概览", plan: "路线规划", navigation: "枢纽导航",
                   flow: "客流面板", rl: "RL 智能体", reports: "分析报告", settings: "设置" };
  switchTab(action.tab);
  toast(`已为你打开「${labels[action.tab] || action.tab}」`);
  if (action.tab === "plan" && data && data.route) expandChatRoute(data);
}

function initPlan() {
  registerCanvas($("planCanvas"), () => {
    if (polylineCache) drawPolyline($("planCanvas"), polylineCache.coords, polylineCache.labels);
  });
  document.querySelectorAll("#strategyChips .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#strategyChips .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.plan.strategy = chip.dataset.v;
    });
  });
  const bindToggle = (id, key) => {
    $(id).addEventListener("click", () => {
      state.plan[key] = !state.plan[key];
      $(id).classList.toggle("active", state.plan[key]);
    });
  };
  bindToggle("chipWalk", "walkShort");
  bindToggle("chipCrowd", "crowdAvoid");
  bindToggle("chipElevator", "preferElevator");
  bindToggle("chipRestroom", "needRestroom");

  $("btnRealPlan").addEventListener("click", () =>
    withBusy($("btnRealPlan"), " 规划中", async () => {
      const result = await api.post("/api/plan", {
        question: $("planQuestion").value.trim(),
        engine: $("planEngine").value,
        prefs: {
          strategy: state.plan.strategy,
          walk: state.plan.walkShort ? "short" : "normal",
          crowd: state.plan.crowdAvoid ? "avoid" : "normal",
          prefer_elevator: state.plan.preferElevator || false,
          need_restroom: state.plan.needRestroom || false,
        },
      });
      renderPlanResult(result);

      const mapBox = $("planMapBox");
      if (result.engine === "amap" && result.polyline && result.polyline.length > 1) {
        mapBox.style.display = "";
        const container = $("amapContainer");
        const canvas = $("planCanvas");
        const note = $("planMapNote");
        const labels = { origin: result.origin_text, destination: result.destination_text };
        const drawFallback = (reason) => {
          container.style.display = "none";
          canvas.style.display = "";
          animatePolyline(canvas, result.polyline, labels);
          note.textContent = `离线折线示意 · ${reason}`;
        };
        if (window.ZSX_CONFIG && window.ZSX_CONFIG.amapJsKey) {
          try {
            await renderAmapMap(result.polyline, labels);
            canvas.style.display = "none";
            note.textContent = "底图：高德地图 JS API · 折线沿真实道路";
          } catch (error) {
            drawFallback(error.message);
          }
        } else {
          drawFallback("未配置 AMAP_JS_KEY");
        }
      } else {
        mapBox.style.display = "none";
      }
      markOnboarding("plan");
      toast("路线规划完成");
    })
  );
}

/* ---------------- 智能换乘助手 ---------------- */

const PRIORITY_LABELS = { time: "时间优先", distance: "距离优先", comfort: "舒适优先", crowd: "少拥挤优先" };
const PROFILE_BADGE = { hard: "danger", soft: "info", persona: "warn" };

function profileChipHtml(profile) {
  const bits = [];
  const top = Object.entries(profile.priorities || {}).sort((a, b) => b[1] - a[1])[0];
  if (top && top[1] > 0.3) {
    bits.push(`<span class="badge info">${esc(PRIORITY_LABELS[top[0]] || top[0])}</span>`);
  }
  ["hard", "soft", "persona"].forEach((cat) => {
    (profile.labels && profile.labels[cat] || []).forEach((item) => {
      bits.push(`<span class="badge ${PROFILE_BADGE[cat]}">${esc(item.label)}</span>`);
    });
  });
  return bits;
}

function appendChatMessage(role, text, pending) {
  const box = $("chatMessages");
  /* 回读保护:用户已向上翻阅历史(离底 >80px)时,新回复不再把视口拽到底部;
     用户自己发送的消息(role=user)始终滚底——那是主动行为,应当看到自己说的话 */
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  const el = document.createElement("div");
  el.className = `chat-msg ${role}${pending ? " pending" : ""}`;
  if (pending) {
    el.innerHTML = `<span class="spinner-inline"></span><span></span>`;
    el.lastElementChild.textContent = text;
  } else {
    el.textContent = text;
  }
  box.appendChild(el);
  if (nearBottom || role === "user") box.scrollTop = box.scrollHeight;
  return el;
}

function renderProfileChips(profile) {
  const row = $("chatProfileRow");
  const host = $("chatProfileChips");
  if (!profile) {
    row.style.display = "none";
    return;
  }
  const chips = profileChipHtml(profile);
  if (!chips.length) {
    row.style.display = "none";
    return;
  }
  if (profile.source === "merged" || profile.source === "rule") {
    chips.push(`<span class="badge">${profile.source === "merged" ? "多轮累积" : "规则解析"}</span>`);
  }
  host.innerHTML = chips.join(" ");
  row.style.display = "";
}

function renderPlanProfile(profile) {
  const host = $("planProfileChips");
  if (!profile) {
    host.style.display = "none";
    return;
  }
  const chips = profileChipHtml(profile);
  if (!chips.length) {
    host.style.display = "none";
    return;
  }
  chips.push(`<span class="badge">${profile.source === "llm" ? "LLM 解析" : "规则解析"}</span>`);
  host.innerHTML = chips.join(" ");
  host.style.display = "";
}

/* 最近一次枢纽路径画布的视图,供主题切换重绘(canvas 位于路线规划主舞台) */
let chatRouteView = null;

/* 对话路线结果 = 行程票摘要卡(OD + 用时/换乘/费用 + 1 条提醒 + 展开入口);
   不再把整张路线卡与画布塞进 34% 高度的 .chat-analysis */
function renderChatAnalysis(data) {
  const host = $("chatAnalysis");
  const parts = [];

  if (data.route_error) {
    parts.push(`<div class="callout warn">路线获取失败：${esc(data.route_error)}</div>`);
  }

  if (data.route) {
    const r = data.route;
    const engineBadge =
      r.engine === "hub"
        ? `<span class="badge ok">枢纽内偏好规划</span>`
        : `<span class="badge info">高德市际规划</span>`;
    const needs = data.profile && data.profile.summary && data.profile.summary !== "无特殊需求"
      ? `<span class="badge">需求：${esc(data.profile.summary)}</span>`
      : "";
    const dur = r.duration_sec
      ? `${Math.round(r.duration_sec / 60)} 分`
      : (r.meters !== undefined ? `步行 ${esc(r.meters)} 米` : "—");
    const seg = r.segments !== undefined ? `${esc(r.segments)} 次` : "0 次";
    const cost = r.cost !== undefined && r.cost !== null ? `${esc(r.cost)} 元` : "—";
    const tip = r.tips && r.tips.length ? r.tips[0] : "请跟随站内引导标识与电子屏指引前往目标检票口。";
    parts.push(`
      <div class="ticket-card">
        <div class="ticket-main">
          <div class="row">${engineBadge} ${needs}</div>
          <div class="ticket-od"><span>${esc(r.origin_text || "起点")}</span><span class="t-arrow">→</span><span>${esc(r.destination_text || "终点")}</span></div>
          <div class="ticket-meta">
            <span class="ticket-cell">用时<b>${dur}</b></span>
            <span class="ticket-cell">换乘<b>${seg}</b></span>
            <span class="ticket-cell">费用<b>${cost}</b></span>
          </div>
          <p class="ticket-tip">${esc(tip)}</p>
        </div>
        <button class="btn sm ticket-expand" type="button">在路线规划展开</button>
      </div>`);
  } else if (data.od_incomplete) {
    parts.push(`<div class="callout">需要更多信息：告诉我<b>从哪儿出发、到哪儿去</b>(例如「从A口到地铁闸机」),我就能给出完整偏好路线。</div>`);
  }

  if (data.kb_refs && data.kb_refs.length) {
    parts.push(`<div class="chat-kb"><span class="chat-profile-label">站内换乘经验</span><ul class="list">${data.kb_refs
      .map((k) => `<li>《${esc(k.title)}》<span class="muted"> · 相关度 ${esc(k.score)} · ${esc(k.source)}</span></li>`)
      .join("")}</ul></div>`);
  }

  host.innerHTML = parts.join("");
  /* 整块内容换新时轻淡入一次,替代硬切 teleport(reduced-motion 由全局规则抑制) */
  host.classList.remove("ca-in");
  void host.offsetWidth;
  host.classList.add("ca-in");

  const expandBtn = host.querySelector(".ticket-expand");
  if (expandBtn && data.route) {
    expandBtn.addEventListener("click", () =>
      applySwitchTabAction({ type: "switch_tab", tab: "plan" }, data)
    );
  }
}

async function sendChat(message) {
  if (state.chat.busy) return;
  const text = (message !== undefined ? message : $("chatInput").value).trim();
  if (!text) return;
  $("chatInput").value = "";
  state.chat.busy = true;

  setDockOpen(true);   // 底部 Dock 随发送自动展开,对话历史立即可见
  appendChatMessage("user", text);
  const pendingEl = appendChatMessage("assistant", "正在理解您的需求并规划路线…", true);

  try {
    const data = await api.post("/api/chat", {
      message: text,
      session_id: state.chat.sessionId,
      prefs: {
        strategy: state.plan.strategy,
        walk: state.plan.walkShort ? "short" : "normal",
        crowd: state.plan.crowdAvoid ? "avoid" : "normal",
      },
    });
    pendingEl.remove();
    state.chat.sessionId = data.session_id;
    appendChatMessage("assistant", data.reply);
    renderProfileChips(data.profile);
    renderChatAnalysis(data);
    markOnboarding("ask");
    if (data.action && data.action.type === "switch_tab") {
      applySwitchTabAction(data.action);
    }
  } catch (error) {
    pendingEl.remove();
    appendChatMessage("assistant", `出错了:${error.message}`);
  } finally {
    state.chat.busy = false;
  }
}

function initChat() {
  $("btnChatSend").addEventListener("click", () => sendChat());
  $("chatInput").addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    /* 输入法组合态按 Enter 是确认候选词,不能误发送 */
    if (event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    sendChat();
  });

  document.querySelectorAll("#chatExamples .chip").forEach((chip) => {
    chip.addEventListener("click", () => sendChat(chip.dataset.q));
  });

  $("btnChatReset").addEventListener("click", async () => {
    if (state.chat.sessionId) {
      await api.post("/api/chat/reset", { session_id: state.chat.sessionId }).catch(() => null);
    }
    state.chat.sessionId = null;
    $("chatMessages").innerHTML =
      '<div class="chat-msg assistant">已开启新会话。直接说出您的换乘需求即可，例如：<b>「带老人行李多，优先直梯，去地铁前先上趟卫生间，从 A 口出发」</b>。</div>';
    $("chatProfileRow").style.display = "none";
    $("chatAnalysis").innerHTML = "";
    toast("已开启新会话");
  });
}

/* ---------------- 统一弹层语义(role=dialog + aria-modal 的焦点陷阱/Escape/归还) ---------------- */

const modalState = { mask: null, panel: null, trigger: null };

function getFocusable(panel) {
  if (!panel) return [];
  return $$('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])', panel)
    .filter((el) => !el.hidden && el.getClientRects().length > 0);
}

function openModal(mask, panel, trigger, initialEl) {
  modalState.mask = mask;
  modalState.panel = panel;
  modalState.trigger = trigger || document.activeElement;
  mask.classList.remove("hidden");
  const focusables = getFocusable(panel);
  const target = initialEl || focusables[0] || panel;
  if (target && typeof target.focus === "function") target.focus();
}

function closeModal(restore = true) {
  if (!modalState.mask) return;
  const { mask, trigger } = modalState;
  mask.classList.add("hidden");
  modalState.mask = null;
  modalState.panel = null;
  modalState.trigger = null;
  if (restore && trigger && trigger.isConnected && typeof trigger.focus === "function") trigger.focus();
}

/* document 级 Escape + Tab/Shift+Tab 焦点循环(命令面板与对话引擎面板共用) */
document.addEventListener("keydown", (event) => {
  if (!modalState.mask) return;
  if (event.key === "Escape") {
    event.preventDefault();
    closeModal();
    return;
  }
  if (event.key !== "Tab") return;
  const panel = modalState.panel;
  const focusables = getFocusable(panel);
  if (!focusables.length) { event.preventDefault(); return; }
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  const active = document.activeElement;
  if (event.shiftKey) {
    if (active === first || !panel.contains(active)) { event.preventDefault(); last.focus(); }
  } else if (active === last || !panel.contains(active)) {
    event.preventDefault();
    first.focus();
  }
});

/* ---------------- 对话引擎面板(仅状态与切换;模型微调实验区在 RL 视图) ---------------- */

function setLLMPanel(open, trigger) {
  if (open) {
    openModal($("llm-panel-mask"), $("llmPanelDialog"), trigger || $("btnDockTools"), $("btnLLMPanelClose"));
  } else if (modalState.mask === $("llm-panel-mask")) {
    closeModal();
  }
}

function initLLMPanel() {
  $("btnDockTools").addEventListener("click", (event) => setLLMPanel(true, event.currentTarget));
  $("btnLLMPanelClose").addEventListener("click", () => setLLMPanel(false));
  $("llm-panel-mask").addEventListener("click", (event) => {
    if (event.target === event.currentTarget) setLLMPanel(false);
  });
}

/* ---------------- LLM 引擎 / 微调实验区 ---------------- */

let ftSeriesCache = null;   // 最近一次微调指标序列,供主题切换重绘
let ftIsolated = null;      // 微调图例点选隔离: null | "loss" | "bleu4" | "rouge1" | "rougeL"

function ftChartOpts(animate, emptyOverride) {
  return {
    animate,
    xUnit: "epoch",
    yDecimals: 2,
    tipDecimals: 3,
    readoutId: "ftReadout",
    emptyText: emptyOverride || "暂无微调指标数据 · 点击「生成指标报告」",
    singleText: "数据点不足 · 增加 Epochs 后重新生成",
  };
}

function syncFtLegend() {
  $$("#ftLegend .legend-key").forEach((key) => {
    const on = !!ftIsolated && key.dataset.ft === ftIsolated;
    key.classList.toggle("isolated", on);
    key.setAttribute("aria-pressed", String(on));
  });
}

function renderFtCharts(animate = true) {
  if (!ftSeriesCache) return;
  const lossHidden = ftIsolated === "loss";
  const metricIsolated = !!ftIsolated && ftIsolated !== "loss";
  const lossSeries = lossHidden ? [] : ftSeriesCache.loss;
  const metricSeries = metricIsolated
    ? ftSeriesCache.metric.filter((s) => s.key === ftIsolated)
    : ftSeriesCache.metric;
  drawLineChart(
    $("ftLossCanvas"),
    lossSeries,
    lossHidden ? ftChartOpts(animate, "Loss 曲线已隔离隐藏 · 再次点击图例恢复全部") : ftChartOpts(animate)
  );
  drawLineChart(
    $("ftMetricCanvas"),
    metricSeries,
    { ...ftChartOpts(animate, metricIsolated ? "" : undefined), yMin: 0, yMax: 1 }
  );
}

function initLLM() {
  registerCanvas($("ftLossCanvas"), () => renderFtCharts(false));
  registerCanvas($("ftMetricCanvas"), () => renderFtCharts(false));
  $("chipReal").addEventListener("click", () => {
    state.llm.preferReal = !state.llm.preferReal;
    $("chipReal").classList.toggle("active", state.llm.preferReal);
  });

  $$("#ftLegend .legend-key").forEach((key) => {
    key.addEventListener("click", () => {
      if (!ftSeriesCache) return;
      const k = key.dataset.ft;
      ftIsolated = ftIsolated === k ? null : k;
      syncFtLegend();
      renderFtCharts(false);
    });
  });

  $("btnLLMLoad").addEventListener("click", () =>
    withBusy($("btnLLMLoad"), " 加载中", async () => {
      const result = await api.post("/api/llm/load", {
        model_id: $("llmModel").value.trim(),
        prefer_real: state.llm.preferReal,
      });
      const realError = result.real_adapter_error;
      $("llmLoadResult").innerHTML = `<div class="callout ${realError ? "warn" : "ok"}">模型 <b>${esc(result.model_id)}</b> 已就绪（${
        realError ? "Mock 回退：" + esc(realError) : state.llm.preferReal ? "真实适配器" : "Mock 适配器"
      }）</div>`;
      $("stLLM").textContent = result.model_id;
      const real = state.llm.preferReal && !realError;
      setAiModeBadge(real);
      $("side-llm").textContent = `LLM:${realError ? "Mock" : state.llm.preferReal ? result.model_id : "Mock"}`;
      toast(realError ? "真实适配器不可用，已回退 Mock" : "模型已加载", realError ? "err" : "ok");
    })
  );

  $("btnLLMTune").addEventListener("click", () =>
    withBusy($("btnLLMTune"), " 执行中", async () => {
      let config;
      try {
        config = JSON.parse($("llmTuneConfig").value);
      } catch (_) {
        throw new Error("配置 JSON 格式错误");
      }
      const result = await api.post("/api/llm/fine_tune", { config });
      $("llmTuneResult").innerHTML = `<div class="callout">状态：<b>${esc(result.status)}</b><br />产物：<code>${esc(result.artifact.split(
        /[\\/]/
      ).pop())}</code></div>`;
      toast("微调接口执行完成");
    })
  );

  $("btnFT").addEventListener("click", () =>
    withBusy($("btnFT"), " 生成中", async () => {
      const result = await api.post("/api/llm/simulate_metrics", {
        config: { epochs: Number($("ftEpochs").value) || 36, seed: Number($("ftSeed").value) || 42 },
      });
      $("ftEmpty").style.display = "none";
      $("ftResult").style.display = "";
      $("ftLoss").textContent = result.final.loss;
      $("ftBleu").textContent = result.final.bleu4;
      $("ftR1").textContent = result.final.rouge1;
      $("ftRL").textContent = result.final.rougeL;

      const epochs = result.series.epoch;
      /* 序列留档:主题切换后微调画布按新令牌重绘(repaintThemedCanvases);
         序列色随明暗主题取色(ftColors),重绘时按 ftColors() 重映射 */
      const fc = ftColors();
      ftSeriesCache = {
        loss: [{ name: "Loss", key: "loss", x: epochs, y: result.series.loss, color: fc[0] }],
        metric: [
          { name: "BLEU-4", key: "bleu4", x: epochs, y: result.series.bleu4, color: fc[1] },
          { name: "ROUGE-1", key: "rouge1", x: epochs, y: result.series.rouge1, color: fc[2] },
          { name: "ROUGE-L", key: "rougeL", x: epochs, y: result.series.rougeL, color: fc[3] },
        ],
      };
      ftIsolated = null;
      syncFtLegend();
      renderFtCharts(true);
      toast("微调指标报告已生成");
    })
  );
}

/* ---------------- 分析报告 ---------------- */

const REPORT_META = {
  reward_curve: "奖励曲线",
  congestion_heatmap: "拥堵热力图",
  transfer_time_distribution: "换乘时间分布",
  security_queue_comparison: "安检排队对比",
  transfer_efficiency_scenarios: "场景效率对比",
  finetune_metrics: "微调指标",
  transfer_env_animation: "换乘动图",
};

/* 既有前后对比类报告(按报告名判定):灯箱内提供可拖拽分屏对比(同一图内两块子图区域)。
   grid.cols × grid.rows 描述报告图里的子图布局;每个 pane 以 background-size
   (cols×100)% (rows×100)% 显示整图,再用 background-position 对到 col/row 单格。
   舞台宽高比必须等于「单格裁剪比例」= (naturalWidth × rows) / (naturalHeight × cols),
   这样整图被等比缩放到 cols·W × rows·H(无拉伸),单格恰好铺满舞台:
   - congestion_heatmap: 1×3 三联图(训练前/训练后/变化),取前两格(3 倍宽 → 300% 100%)
   - security_queue_comparison: 2×1 两行图(北区/南区),取上下两行(2 倍高 → 100% 200%) */
const REPORT_COMPARE = {
  congestion_heatmap: {
    grid: { cols: 3, rows: 1 },
    a: { label: "训练前", col: 0, row: 0, size: "300% 100%", pos: "0% 50%" },
    b: { label: "训练后", col: 1, row: 0, size: "300% 100%", pos: "50% 50%" },
  },
  security_queue_comparison: {
    grid: { cols: 1, rows: 2 },
    a: { label: "北区闸机群", col: 0, row: 0, size: "100% 200%", pos: "50% 0%" },
    b: { label: "南区闸机群", col: 0, row: 1, size: "100% 200%", pos: "50% 100%" },
  },
};

let galleryItems = [];
let lightboxIndex = 0;
let lightboxOpener = null;
let compareSplit = 50;
let compareDragging = false;

function compareAspectRatio(cfg, img) {
  const w = img && img.naturalWidth ? img.naturalWidth : 0;
  const h = img && img.naturalHeight ? img.naturalHeight : 0;
  if (!w || !h || !cfg || !cfg.grid) return 4 / 3;
  return (w * cfg.grid.rows) / (h * cfg.grid.cols);
}

/* 按单格裁剪比例设置舞台宽高(并限制在灯箱/视口内),保证 background 等比缩放不拉伸 */
function applyCompareLayout(cfg) {
  const stage = $("lightboxCompare");
  const img = $("lightboxImg");
  const host = $("lightboxStage");
  if (!stage || !cfg) return;
  const ratio = compareAspectRatio(cfg, img);
  const availW = Math.max(200, ((host && host.clientWidth) || 900) - 24);
  const maxH = Math.max(200, Math.min(window.innerHeight * 0.64, 600));
  let w = availW;
  let h = w / ratio;
  if (h > maxH) { h = maxH; w = h * ratio; }
  stage.style.aspectRatio = String(ratio);
  stage.style.width = `${w.toFixed(2)}px`;
  stage.style.height = `${h.toFixed(2)}px`;
  stage.dataset.compareRatio = ratio.toFixed(4);
}

function updateCompareVisual() {
  const stage = $("lightboxCompare");
  if (!stage || stage.classList.contains("hidden")) return;
  stage.style.setProperty("--split", `${compareSplit}%`);
  const divider = $("lightboxCompareDivider");
  if (divider) divider.setAttribute("aria-valuenow", String(Math.round(compareSplit)));
}

function closeLightboxCompare() {
  const cmp = $("lightboxCompare");
  if (cmp) cmp.classList.add("hidden");
  const img = $("lightboxImg");
  if (img) img.style.display = "";
  const toggle = $("btnLightboxCompareToggle");
  if (toggle) { toggle.setAttribute("aria-pressed", "false"); toggle.textContent = "分屏对比"; }
  compareDragging = false;
}

function toggleLightboxCompare() {
  const item = galleryItems[lightboxIndex];
  const cfg = item && REPORT_COMPARE[item.report];
  const stage = $("lightboxCompare");
  const img = $("lightboxImg");
  if (!cfg || !stage) return;
  if (!stage.classList.contains("hidden")) { closeLightboxCompare(); return; }
  compareSplit = 50;
  const bg = `url("${img.src}")`;
  const paneA = $("lightboxCompareA");
  const paneB = $("lightboxCompareB");
  paneA.style.backgroundImage = bg;
  paneA.style.backgroundSize = cfg.a.size;
  paneA.style.backgroundPosition = cfg.a.pos;
  paneB.style.backgroundImage = bg;
  paneB.style.backgroundSize = cfg.b.size;
  paneB.style.backgroundPosition = cfg.b.pos;
  $("lightboxCompareLabelA").textContent = cfg.a.label;
  $("lightboxCompareLabelB").textContent = cfg.b.label;
  stage.classList.remove("hidden");
  if (img) img.style.display = "none";
  applyCompareLayout(cfg);
  const toggle = $("btnLightboxCompareToggle");
  if (toggle) { toggle.setAttribute("aria-pressed", "true"); toggle.textContent = "退出分屏对比"; }
  updateCompareVisual();
  const divider = $("lightboxCompareDivider");
  if (divider) divider.focus();
}

function renderLightbox() {
  const item = galleryItems[lightboxIndex];
  if (!item) return;
  closeLightboxCompare();
  const img = $("lightboxImg");
  img.src = item.src;
  img.alt = `${item.title} ${item.name}`;
  $("lightboxTitle").textContent = `${item.title} · ${item.name}`;
  $("lightboxCount").textContent = `${lightboxIndex + 1} / ${galleryItems.length}`;
  const toggle = $("btnLightboxCompareToggle");
  const hasCompare = !!REPORT_COMPARE[item.report];
  toggle.hidden = !hasCompare;
  toggle.classList.toggle("hidden", !hasCompare);
}

function lightboxStep(delta) {
  if (galleryItems.length < 2) return;
  lightboxIndex = (lightboxIndex + delta + galleryItems.length) % galleryItems.length;
  renderLightbox();
}

function openLightbox(index, opener) {
  if (!galleryItems.length) return;
  lightboxIndex = ((index % galleryItems.length) + galleryItems.length) % galleryItems.length;
  lightboxOpener = opener || document.activeElement;
  renderLightbox();
  const dialog = $("reportLightbox");
  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
  $("btnLightboxClose").focus();
}

function closeLightbox() {
  const dialog = $("reportLightbox");
  if (typeof dialog.close === "function" && dialog.open) dialog.close();
  else dialog.removeAttribute("open");
}

function initLightbox() {
  const dialog = $("reportLightbox");
  if (!dialog) return;
  $("btnLightboxClose").addEventListener("click", () => closeLightbox());
  $("btnLightboxPrev").addEventListener("click", () => lightboxStep(-1));
  $("btnLightboxNext").addEventListener("click", () => lightboxStep(1));
  $("btnLightboxCompareToggle").addEventListener("click", () => toggleLightboxCompare());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) closeLightbox();
  });
  dialog.addEventListener("close", () => {
    closeLightboxCompare();
    if (lightboxOpener && lightboxOpener.isConnected) lightboxOpener.focus();
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.target === $("lightboxCompareDivider")) return;
    if (event.key === "ArrowLeft") { event.preventDefault(); lightboxStep(-1); }
    else if (event.key === "ArrowRight") { event.preventDefault(); lightboxStep(1); }
    else if (event.key === "Escape") closeLightbox();
  });
  const stage = $("lightboxCompare");
  const divider = $("lightboxCompareDivider");
  const setSplitFromClientX = (clientX) => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width) return;
    compareSplit = Math.max(5, Math.min(95, ((clientX - rect.left) / rect.width) * 100));
    updateCompareVisual();
  };
  divider.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    compareDragging = true;
    try { divider.setPointerCapture(event.pointerId); } catch (_) { /* 忽略 */ }
    setSplitFromClientX(event.clientX);
  });
  stage.addEventListener("pointermove", (event) => {
    if (compareDragging) setSplitFromClientX(event.clientX);
  });
  const endDrag = () => { compareDragging = false; };
  window.addEventListener("pointerup", endDrag);
  window.addEventListener("pointercancel", endDrag);
  divider.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    event.stopPropagation();
    compareSplit = Math.max(5, Math.min(95, compareSplit + (event.key === "ArrowRight" ? 5 : -5)));
    updateCompareVisual();
  });
  /* 图片晚于点击加载完成 / 窗口尺寸变化时,按单格裁剪比例重算舞台尺寸 */
  $("lightboxImg").addEventListener("load", () => {
    const item = galleryItems[lightboxIndex];
    const cfg = item && REPORT_COMPARE[item.report];
    if (cfg && !stage.classList.contains("hidden")) applyCompareLayout(cfg);
  });
  window.addEventListener("resize", () => {
    const item = galleryItems[lightboxIndex];
    const cfg = item && REPORT_COMPARE[item.report];
    if (cfg && !stage.classList.contains("hidden")) applyCompareLayout(cfg);
  });
}

function initReports() {
  $("btnReportsAll").addEventListener("click", () =>
    withBusy($("btnReportsAll"), " 运行中", async () => {
      $("reportProgress").textContent = "运行中…";
      document.querySelectorAll("#reportBody .rstate").forEach((td) => {
        td.innerHTML = '<span class="badge"><span class="spinner-inline"></span>运行中</span>';
      });
      const result = await api.post("/api/features/run_existing", {});
      const reports = result.reports || {};
      let okCount = 0;
      const images = [];
      Object.entries(reports).forEach(([name, report]) => {
        const row = document.querySelector(`#reportBody tr[data-r="${name}"] .rstate`);
        if (report.ok) okCount += 1;
        if (row) {
          /* spinner → 徽章 180ms 交叉(--dur-2),徽章挂 stateIn 一次性入场 */
          row.innerHTML = report.ok
            ? `<span class="badge ok">完成 · ${report.files.length} 文件</span>`
            : `<span class="badge warn" title="${esc(report.error || "")}">失败</span>`;
        }
        (report.files || []).forEach((f) => {
          if (/\.(png|gif)$/i.test(f)) {
            images.push({ file: f, report: name, title: REPORT_META[name] || name });
          }
        });
      });
      const total = Object.keys(reports).length;
      $("reportProgress").className = `badge ${okCount === total ? "ok" : "warn"}`;
      $("reportProgress").textContent = `${okCount}/${total} 报告完成`;

      const gallery = $("gallery");
      galleryItems = images.map((item) => {
        const name = item.file.split(/[\\/]/).pop();
        return { ...item, name, src: `/outputs/${encodeURIComponent(name)}?t=${Date.now()}` };
      });
      if (galleryItems.length) {
        $("galleryEmpty").style.display = "none";
        gallery.style.display = "";
        gallery.innerHTML = galleryItems
          .map((item, i) =>
            `<figure class="output-frame show" style="margin:0;--gi:${i}"><img src="${esc(item.src)}" loading="lazy" title="点击放大查看" alt="${esc(item.title)} ${esc(item.name)}" tabindex="0" role="button" aria-label="放大查看 ${esc(item.name)}" /><figcaption><b>${esc(item.title)}</b><span>${esc(item.name)}</span></figcaption></figure>`
          )
          .join("");
        /* 画廊图点击/Enter/Space 打开原生 dialog 灯箱(←/→ 切换,Esc 关闭并归还焦点) */
        $$("#gallery img").forEach((img, i) => {
          const open = () => openLightbox(i, img);
          img.addEventListener("click", open);
          img.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              open();
            }
          });
          bindImgFade(img);
        });
      }
      markOnboarding("reports");
      toast(`报告完成：${okCount}/${total}`);
    })
  );
}

/* ---------------- 设置：本地 .env 密钥配置（状态掩码 + 保存热重载） ---------------- */

/* 密钥类配置项用 password 输入框遮蔽；是否允许本机保存由服务端注入的 ZSX_CONFIG 决定 */
const isSecretKey = (key) => /_(KEY|SECRET|CODE|TOKEN)$/.test(key);

function settingsWritable() {
  return !!(window.ZSX_CONFIG && window.ZSX_CONFIG.settingsWritable !== false);
}

function settingsStatusBadge(state) {
  const configured = state.items.filter((item) => item.configured).length;
  const badge = $("settingsBadge");
  badge.className = `badge ${state.ready ? "ok" : "warn"}`;
  badge.textContent = `${configured}/${state.items.length} 项已配置`;
  $("settingsFlag").classList.toggle("hidden", state.missing.length === 0);
}

function formatMaskedValue(masked) {
  return String(masked ?? "").replace(/\*\*\*\(长度 (\d+)\)/, "***（长度 $1）");
}

function settingRowHtml(item) {
  const badge = item.configured
    ? `<span class="badge ok">已配置</span>`
    : `<span class="badge ${item.required ? "warn" : ""}">未配置</span>`;
  const reused = item.reused_from ? `<span class="badge info">复用 ${esc(item.reused_from)}</span>` : "";
  const placeholder = item.configured
    ? `当前 ${esc(formatMaskedValue(item.value_masked))} · 留空表示不修改`
    : item.default
      ? `留空则用默认值 ${esc(item.default)}`
      : "留空则该项走降级链路";
  const clear = item.configured
    ? `<button class="btn subtle sm" data-clear="${esc(item.key)}" title="清空并写入 .env（即时生效，无需重启）">清除</button>`
    : "";
  return `
    <div class="setting-row">
      <div class="setting-head">
        <b>${esc(item.label)}</b><code>${esc(item.key)}</code>${badge}${reused}
      </div>
      <p class="muted">${esc(item.purpose)}</p>
      <p class="muted"><b>申请：</b>${esc(item.apply_entry)}</p>
      <p class="muted"><b>留空降级：</b>${esc(item.degrades_to)}</p>
      <div class="setting-edit">
        <input type="${isSecretKey(item.key) ? "password" : "text"}" data-key="${esc(item.key)}"
               placeholder="${placeholder}" autocomplete="off" spellcheck="false" />
        ${clear}
      </div>
    </div>`;
}

function fallbackRowHtml(label, ready, readyText, degradedText) {
  const badge = ready ? `<span class="badge ok">在线</span>` : `<span class="badge warn">降级</span>`;
  return `<tr><td>${label}</td><td>${badge} ${esc(ready ? readyText : degradedText)}</td></tr>`;
}

function renderSettings(state) {
  $("settingsItems").innerHTML = state.items.map(settingRowHtml).join("");
  $$("#settingsItems [data-clear]").forEach((btn) =>
    btn.addEventListener("click", () => clearSetting(btn.dataset.clear))
  );
  $("settingsEnvFile").textContent =
    `写入目标：${state.env_file}` + (state.env_file_exists ? "" : "（尚不存在，保存时自动创建）") + ` · 模板见 ${state.template_file}`;

  const caps = state.capabilities;
  setAiModeBadge(!!caps.llm_real);
  const sideLlm = $("side-llm");
  if (sideLlm) sideLlm.textContent = `LLM:${caps.llm_real ? "真实适配器" : "Mock"}`;
  $("settingsFallbackBody").innerHTML = [
    fallbackRowHtml("LLM 对话 / 需求解析", caps.llm_real, "真实 OpenAI 兼容适配器", "Mock 确定性模板（规则解析仍生效）"),
    fallbackRowHtml("地图底图", caps.amap_map, "高德 JS API 真实底图", "Canvas 离线折线示意"),
    fallbackRowHtml("路线规划", caps.amap_plan, "高德路线 + 枢纽规划", "内置枢纽引擎（偏好感知 A* + RL）"),
  ].join("");

  const notes = [];
  if (state.missing.length) notes.push(`待配置：${state.missing.join("、")}`);
  if (caps.amap_map_blocked_by_security_code) notes.push("已填 JS Key 但缺安全密钥，底图仍会回退 Canvas");
  if (!settingsWritable()) notes.push("当前服务禁用了密钥写入，请改用环境变量或手工编辑 .env");
  const warn = $("settingsWarn");
  warn.classList.toggle("hidden", notes.length === 0);
  warn.innerHTML = notes.map(esc).join("<br />");
  settingsStatusBadge(state);
}

async function refreshSettings() {
  try {
    renderSettings(await api.get("/api/settings"));
  } catch (error) {
    toast(`读取配置失败：${error.message}`, "err");
  }
}

async function postSettings(payload, successText) {
  try {
    const result = await api.post("/api/settings", payload);
    renderSettings(result.state);
    // JS Key 属前端注入项：服务端已热重载，浏览器要重新拉一次页面才拿到底图新配置
    $("settingsReloadHint").classList.toggle("hidden", !result.client_config_stale);
    toast(`${successText}已写入 ${result.env_file} 并热重载${result.backup_file ? "（旧值已备份）" : ""}`);
  } catch (error) {
    toast(`保存失败：${error.message}`, "err");
  }
}

function collectSettingEdits() {
  const payload = {};
  $$("#settingsItems input[data-key]").forEach((input) => {
    const value = input.value.trim();
    if (value) payload[input.dataset.key] = value; // 留空表示不改动该项
  });
  return payload;
}

/* 清除某一项：写空值 → 热重载后对应能力立即回到降级链路 */
function clearSetting(key) {
  if (!window.confirm(`确认清空 ${key} ？该项会立即回退到降级行为（无需重启服务）。`)) return;
  postSettings({ [key]: "" }, `${key} 已清空：`);
}

function initSettings() {
  $("btnReloadSettings").addEventListener("click", refreshSettings);
  $("btnReloadPage").addEventListener("click", () => location.reload());
  $("btnSaveSettings").addEventListener("click", () =>
    withBusy($("btnSaveSettings"), " 保存中", async () => {
      const payload = collectSettingEdits();
      if (!Object.keys(payload).length) {
        toast("没有需要保存的改动（输入框留空即表示不修改）", "err");
        return;
      }
      await postSettings(payload, "配置：");
    })
  );
  refreshSettings();
}

/* ---------------- 智能换乘助手:页面底部 Dock(记忆开合偏好) ---------------- */

function setDockOpen(open) {
  const body = $("chatDockBody");
  const willOpen = open === undefined ? body.hidden : !!open;
  body.hidden = !willOpen;
  $("btnChatDockToggle").classList.toggle("on", willOpen);
  $("app").classList.toggle("dock-open", willOpen);
  try { localStorage.setItem("zsx_ai_open", willOpen ? "1" : "0"); } catch (_) { /* 忽略 */ }
  if (willOpen) {
    const box = $("chatMessages");
    if (box) box.scrollTop = box.scrollHeight;
  }
}

/* ---------------- 悬浮模式:气泡 ↔ 浮动面板 ----------------
   docked(停靠)→ 拖拽对话按钮脱离(>24px)→ bubble(悬浮泡,可拖动)
   → 点击 → panel(浮动面板);× 收回气泡;图钉停靠回底部。
   形变动画以气泡位置为 transform-origin,纯 transform/opacity。 */

const floatState = { mode: "docked", x: 0, y: 0, bx: 0, by: 0 };
let suppressFabClick = false;
let floatBusy = false;

function persistFloatMode(on) {
  try { localStorage.setItem("zsx_float", on ? "1" : "0"); } catch (_) { /* 忽略 */ }
}

function setFloatPos(x, y, save) {
  const dock = $("chatDock");
  const w = dock.getBoundingClientRect().width || 56;
  const h = dock.getBoundingClientRect().height || 56;
  floatState.x = Math.min(Math.max(8, x), Math.max(8, innerWidth - w - 8));
  floatState.y = Math.min(Math.max(8, y), Math.max(8, innerHeight - h - 8));
  dock.style.left = `${floatState.x}px`;
  dock.style.top = `${floatState.y}px`;
  if (save && floatState.mode === "bubble") {
    try { localStorage.setItem("zsx_float_pos", JSON.stringify({ x: floatState.x, y: floatState.y })); } catch (_) { /* 忽略 */ }
  }
}

/* 悬浮状态标记到 #app:切换头部按钮的图标(弹出 ↔ 图钉)与提示 */
function syncFloatUi() {
  const app = $("app");
  const floating = floatState.mode !== "docked";
  app.classList.toggle("float-mode", floating);
  const btn = $("btnChatRedock");
  const title = floating ? "收回至底部" : "变成悬浮球";
  btn.title = title;
  btn.setAttribute("aria-label", title);
}

function enterFloat(cx, cy, opts = {}) {
  if (floatState.mode !== "docked" || floatBusy) return;
  floatState.mode = "bubble";
  const dock = $("chatDock");
  dock.classList.add("float", "float-bubble", "spawning");
  onceAnimationEnd(dock, "bubbleSpawn", FLOAT_MS.spawn, () => dock.classList.remove("spawning"));
  setDockOpen(false);
  setFloatPos(cx - 28, cy - 28, true);
  persistFloatMode(true);
  syncFloatUi();
  if (!opts.silent && !localStorage.getItem("zsx_float_hint")) {
    toast("智能助手已悬浮:拖动可移动,点击展开");
    try { localStorage.setItem("zsx_float_hint", "1"); } catch (_) { /* 忽略 */ }
  }
}

function exitFloat() {
  floatState.mode = "docked";
  const dock = $("chatDock");
  dock.classList.remove("float", "float-bubble", "float-panel", "morphing", "collapsing", "docking-out");
  dock.style.left = dock.style.top = dock.style.transformOrigin = "";
  persistFloatMode(false);
  try { localStorage.removeItem("zsx_float_pos"); } catch (_) { /* 忽略 */ }
  syncFloatUi();
  setDockOpen(true);
  toast("已停靠到底部输入条");
}

function expandFloatPanel(immediate = false) {
  if (floatState.mode !== "bubble" || floatBusy) return;
  const dock = $("chatDock");
  floatState.bx = floatState.x;
  floatState.by = floatState.y;
  dock.classList.remove("float-bubble");
  dock.classList.add("float-panel");
  floatState.mode = "panel";
  const pw = dock.getBoundingClientRect().width || 400;
  const px = Math.min(Math.max(12, floatState.bx + 28 - pw), Math.max(12, innerWidth - pw - 12));
  const py = Math.min(Math.max(12, floatState.by + 28 - 500), Math.max(12, innerHeight - 500));
  setFloatPos(px, py, false);
  dock.style.transformOrigin = `${floatState.bx + 28 - px}px ${floatState.by + 28 - py}px`;
  if (!immediate) {
    dock.classList.add("morphing");
    onceAnimationEnd(dock, "floatPop", FLOAT_MS.morph, () => dock.classList.remove("morphing"));
  }
  setDockOpen(true);
}

function collapseFloatToBubble() {
  if (floatState.mode !== "panel" || floatBusy) return;
  floatBusy = true;
  const dock = $("chatDock");
  const fr = dock.getBoundingClientRect();
  dock.style.transformOrigin = `${fr.width - 28}px ${fr.height - 28}px`;
  dock.classList.add("collapsing");
  onceAnimationEnd(dock, "floatShrink", FLOAT_MS.collapse, () => {
    dock.classList.remove("float-panel", "collapsing");
    dock.classList.add("float-bubble", "settling");
    floatState.mode = "bubble";
    dock.style.transformOrigin = "";
    setFloatPos(fr.right - 56, fr.bottom - 56, true);
    onceAnimationEnd(dock, "bubbleSettle", FLOAT_MS.settle, () => dock.classList.remove("settling"));
    setDockOpen(false);
    floatBusy = false;
  });
}

function initFloatDrag() {
  const dock = $("chatDock");
  // 泡泡态:拖容器移动;面板态:拖头部移动
  dock.addEventListener("pointerdown", (e) => {
    if (floatState.mode === "docked" || e.button !== 0) return;
    e.preventDefault();                    // 阻止浏览器原生文字选择/拖拽
    suppressFabClick = false;               // 每次按下重置,避免上一次拖拽的标记误吞本次点击
    const onHead = !!e.target.closest(".dock-head");
    if (floatState.mode === "panel" && !onHead) return;
    const rect = dock.getBoundingClientRect();
    const offX = e.clientX - rect.left;
    const offY = e.clientY - rect.top;
    let moved = false;
    let inZone = false;
    const onMove = (ev) => {
      if (!moved && Math.hypot(ev.clientX - rect.left - offX, ev.clientY - rect.top - offY) < 5) return;
      if (!moved) { moved = true; document.body.classList.add("float-dragging"); }
      dock.classList.add("dragging-float");
      inZone = ev.clientY > innerHeight - 96;
      $("dock-drop-hint").classList.toggle("show", inZone);
      dock.classList.toggle("dock-hint", inZone && floatState.mode === "bubble");
      setFloatPos(ev.clientX - offX, ev.clientY - offY);
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      dock.classList.remove("dragging-float", "dock-hint");
      document.body.classList.remove("float-dragging");
      $("dock-drop-hint").classList.remove("show");
      if (moved) suppressFabClick = true;   // 拖拽结束吞掉随后的 click
      if (moved && inZone) magnetDock();    // 在吸附区松手 → 融入底栏
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  });
  // 停靠态:拖拽对话按钮脱离成为悬浮泡
  $("btnChatDockToggle").addEventListener("pointerdown", (e) => {
    if (floatState.mode !== "docked" || e.button !== 0) return;
    e.preventDefault();
    suppressFabClick = false;
    const sx = e.clientX;
    const sy = e.clientY;
    let detached = false;
    let inZone = false;
    const onMove = (ev) => {
      if (!detached && Math.hypot(ev.clientX - sx, ev.clientY - sy) < 24) return;
      if (!detached) {
        detached = true;
        suppressFabClick = true;
        enterFloat(ev.clientX, ev.clientY);
        document.body.classList.add("float-dragging");
      }
      setFloatPos(ev.clientX - 28, ev.clientY - 28);
      inZone = ev.clientY > innerHeight - 96;
      $("dock-drop-hint").classList.toggle("show", inZone);
      dock.classList.toggle("dock-hint", inZone);
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      document.body.classList.remove("float-dragging");
      $("dock-drop-hint").classList.remove("show");
      dock.classList.remove("dock-hint");
      if (detached && inZone) magnetDock();  // 拖到底部松手 → 吸附回底栏
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  });
  // 窗口变化时把悬浮体收回视口
  window.addEventListener("resize", () => {
    if (floatState.mode !== "docked") setFloatPos(floatState.x, floatState.y);
  });
}

/* 磁性吸附:悬浮球滑向底部中央融入底栏;面板直接落回底栏 */
function magnetDock() {
  const dock = $("chatDock");
  dock.classList.remove("dragging-float", "dock-hint");
  document.body.classList.remove("float-dragging");
  $("dock-drop-hint").classList.remove("show");
  if (floatState.mode === "bubble") {
    dock.classList.add("gliding");                                 // 悬浮球滑向底部中央
    setFloatPos((innerWidth - 56) / 2, innerHeight - 76, false);
    onceTransitionEnd(dock, "left", FLOAT_MS.gliding, () => {
      dock.classList.remove("gliding");
      exitFloat();
      dock.classList.add("redocking");
      onceAnimationEnd(dock, "dockBarIn", FLOAT_MS.redock, () => dock.classList.remove("redocking"));
    });
  } else {
    exitFloat();                                                   // 面板直接落回底栏
    dock.classList.add("redocking");
    onceAnimationEnd(dock, "dockBarIn", FLOAT_MS.redock, () => dock.classList.remove("redocking"));
  }
}

function initChatDock() {
  let pref = null;
  try { pref = localStorage.getItem("zsx_ai_open"); } catch (_) { /* 忽略 */ }
  let floatOn = false;
  let floatPos = null;
  try {
    floatOn = localStorage.getItem("zsx_float") === "1";
    floatPos = JSON.parse(localStorage.getItem("zsx_float_pos") || "null");
  } catch (_) { /* 忽略 */ }
  if (floatOn) {
    enterFloat(floatPos ? floatPos.x : innerWidth - 84, floatPos ? floatPos.y : innerHeight - 96, { silent: true });
  }
  setDockOpen(pref === "1");                       // 默认收起:只留底部输入条
  if (floatOn && pref === "1") expandFloatPanel(true);   // 恢复为浮动面板
  $("btnChatDockToggle").addEventListener("click", () => {
    if (suppressFabClick) { suppressFabClick = false; return; }
    if (floatState.mode === "bubble") { expandFloatPanel(); return; }
    if (floatState.mode === "panel") { collapseFloatToBubble(); return; }
    setDockOpen();
  });
  $("btnChatCollapse").addEventListener("click", () => {
    if (floatState.mode === "panel") { collapseFloatToBubble(); return; }
    setDockOpen(false);
  });
  $("btnChatRedock").addEventListener("click", () => {
    if (floatState.mode === "docked") {
      enterFloat(innerWidth - 96, innerHeight - 260);   // 悬浮球在落点原地生成脉冲
    } else if (!floatBusy) {
      // 收回至底部:面板向下潜入底栏方向,底栏随后滑入落位
      floatBusy = true;
      const dock = $("chatDock");
      dock.style.transformOrigin = "50% 100%";
      dock.classList.add("docking-out");
      onceAnimationEnd(dock, "floatDockOut", FLOAT_MS.dockOut, () => {
        exitFloat();
        dock.classList.add("redocking");
        onceAnimationEnd(dock, "dockBarIn", FLOAT_MS.redock, () => { dock.classList.remove("redocking"); floatBusy = false; });
      });
    }
  });
  $("chatInput").addEventListener("focus", () => { if ($("chatDockBody").hidden) setDockOpen(true); });
  initFloatDrag();
  initDockResize();
}

/* 面板高度拖拽:顶边手柄上下拖动,记忆到 localStorage,双击恢复默认 */
function initDockResize() {
  const handle = $("dockResizer");
  const root = document.documentElement;
  let saved = null;
  try { saved = Number(localStorage.getItem("zsx_dock_h")); } catch (_) { /* 忽略 */ }
  if (saved >= 240) root.style.setProperty("--dock-h", `${saved}px`);

  handle.addEventListener("mousedown", (event) => {
    event.preventDefault();
    handle.classList.add("dragging");
    document.body.classList.add("row-resizing");
    const startY = event.clientY;
    const startH = $("chatDockBody").getBoundingClientRect().height;
    const onMove = (e) => {
      const h = Math.min(window.innerHeight * 0.78,
                         Math.max(260, Math.round(startH + (startY - e.clientY))));
      root.style.setProperty("--dock-h", `${h}px`);
    };
    const onUp = () => {
      handle.classList.remove("dragging");
      document.body.classList.remove("row-resizing");
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
      const h = parseInt(root.style.getPropertyValue("--dock-h"), 10);
      try { localStorage.setItem("zsx_dock_h", String(h)); } catch (_) { /* 忽略 */ }
    };
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  });
  handle.addEventListener("dblclick", () => {
    root.style.removeProperty("--dock-h");
    try { localStorage.removeItem("zsx_dock_h"); } catch (_) { /* 忽略 */ }
  });
}

/* ---------------- 侧栏收起 / 展开(图标栏形态,记忆状态) ---------------- */

function setSideCollapsed(collapsed) {
  $("app").classList.toggle("side-collapsed", collapsed);
  try { localStorage.setItem("zsx_side_collapsed", collapsed ? "1" : "0"); } catch (_) { /* 忽略 */ }
  /* 分组标签显隐与侧栏宽度过渡都会改变当前项 rect，立刻与下一帧各校准一次 */
  moveNavPill(true);
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(() => moveNavPill(true));
}

function initSideToggle() {
  let pref = null;
  try { pref = localStorage.getItem("zsx_side_collapsed"); } catch (_) { /* 忽略 */ }
  setSideCollapsed(pref === "1");
  $("side-toggle").addEventListener("click", () =>
    setSideCollapsed(!$("app").classList.contains("side-collapsed")));
}

/* ---------------- 命令面板(Ctrl/⌘+K):分组 / 高亮 / dialog 焦点语义 ---------------- */

let cmdkItems = [];
let cmdkFiltered = [];
let cmdkSel = 0;
let cmdkTrigger = null;
const CMDK_GROUPS = ["页面", "命令", "常用问法", "最近"];
const CMDK_EXAMPLES = [
  "带老人行李多,优先直梯,去地铁前先上趟卫生间,从A口出发",
  "我现在赶时间,从A口经主安检到高铁闸机,少走楼梯",
  "轮椅乘客从B口去公交站,怎么走方便?",
  "从深圳北站到宝安机场,赶时间",
];

function highlightText(text, kw) {
  const raw = String(text ?? "");
  if (!kw) return esc(raw);
  const idx = raw.toLowerCase().indexOf(kw);
  if (idx < 0) return esc(raw);
  return `${esc(raw.slice(0, idx))}<mark>${esc(raw.slice(idx, idx + kw.length))}</mark>${esc(raw.slice(idx + kw.length))}`;
}

async function cmdkActions() {
  /* 图标与全站 sprite 体系统一(不再用 emoji);新增 symbol 时 icons.svg 需升版本号 */
  const ico = (id) => `<svg class="ic" aria-hidden="true"><use href="/static/assets/icons.svg?v=6.1#${id}"/></svg>`;
  const navs = TAB_ORDER.map((tab, i) => {
    const label = tab === "settings" ? "设置（密钥配置）" : (TITLES[tab] ? TITLES[tab][0] : tab);
    const iconId = TAB_ICONS[tab] || "i-overview";
    const recentEntry = { key: `tab:${tab}`, type: "tab", tab, label, iconId };
    return {
      ico: ico(iconId), label, cat: "页面", group: "页面", hint: `Alt+${i + 1}`, key: `tab:${tab}`, recent: recentEntry,
      run: () => { if ($("app").classList.contains("hidden")) enterApp(); switchTab(tab); },
    };
  });
  const cmds = [
    { ico: ico("i-chat"), label: "智能换乘助手(底部对话)", cat: "命令", group: "命令", hint: "打开 Dock",
      run: () => { if ($("app").classList.contains("hidden")) enterApp(); setDockOpen(true); $("chatInput").focus(); } },
    { ico: ico("i-moon"), label: "切换明暗主题", cat: "命令", group: "命令", hint: "夜间 / 白昼",
      run: () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark") },
    { ico: ico("i-download"), label: "加载最新策略权重", cat: "命令", group: "命令", hint: "RL",
      run: () => { if ($("app").classList.contains("hidden")) enterApp(); switchTab("rl"); setTimeout(() => $("btnRLPolicy").click(), 250); } },
    { ico: ico("i-reports"), label: "运行全部报告", cat: "命令", group: "命令", hint: "报告",
      run: () => { if ($("app").classList.contains("hidden")) enterApp(); switchTab("reports"); setTimeout(() => $("btnReportsAll").click(), 250); } },
    { ico: ico("i-phone"), label: "打开移动端 PWA", cat: "命令", group: "命令", hint: "新窗口",
      run: () => window.open("/mobile", "_blank") },
  ];
  const examples = CMDK_EXAMPLES.map((q, i) => ({
    ico: ico("i-chat"), label: q, cat: "常用问法", group: "常用问法", hint: "Enter 发送", key: `ask:${i}`,
    run: () => {
      if ($("app").classList.contains("hidden")) enterApp();
      setDockOpen(true);
      sendChat(q);
    },
  }));
  const recent = loadRecent().map((r) => ({
    ico: ico(r.iconId || "i-overview"), label: r.label || r.tab || "最近访问", cat: "最近", group: "最近", hint: "最近访问", key: r.key,
    run: () => {
      if ($("app").classList.contains("hidden")) enterApp();
      if (r.tab) switchTab(r.tab);
    },
  }));
  return [...recent, ...navs, ...cmds, ...examples];
}

function syncCmdkSel() {
  const host = $("cmdk-list");
  const items = $$(".cmdk-item", host);
  items.forEach((el, i) => {
    const on = i === cmdkSel;
    el.classList.toggle("sel", on);
    el.setAttribute("aria-selected", String(on));
  });
  const input = $("cmdk-input");
  const active = items[cmdkSel];
  if (active) {
    input.setAttribute("aria-activedescendant", active.id);
    active.scrollIntoView({ block: "nearest" });
  } else {
    input.setAttribute("aria-activedescendant", "");
  }
}

function renderCmdk(q = "") {
  const kw = q.trim().toLowerCase();
  const match = (it) => !kw
    || it.label.toLowerCase().includes(kw)
    || it.group.toLowerCase().includes(kw)
    || (it.hint || "").toLowerCase().includes(kw);
  const filtered = cmdkItems.filter(match);
  const grouped = CMDK_GROUPS
    .map((g) => ({ g, items: filtered.filter((it) => it.group === g) }))
    .filter((x) => x.items.length);
  cmdkFiltered = grouped.flatMap((x) => x.items);
  cmdkSel = 0;
  const host = $("cmdk-list");
  if (!cmdkFiltered.length) {
    host.innerHTML = `<div class="cmdk-empty">没有匹配项</div>`;
    $("cmdk-input").setAttribute("aria-activedescendant", "");
    return;
  }
  let flat = 0;
  host.innerHTML = grouped
    .map((x) => {
      const rows = x.items
        .map((it) => {
          const i = flat++;
          return `<div class="cmdk-item ${i === cmdkSel ? "sel" : ""}" id="cmdk-opt-${i}" role="option" aria-selected="${i === cmdkSel}" data-i="${i}">
            <span class="ck-ico">${it.ico}</span><span class="ck-label">${highlightText(it.label, kw)}</span><small>${esc(it.hint || x.g)}</small>
          </div>`;
        })
        .join("");
      return `<div class="cmdk-group-label" role="presentation">${esc(x.g)}</div>${rows}`;
    })
    .join("");
  $$(".cmdk-item", host).forEach((el) => el.addEventListener("click", () => runCmdkItem(Number(el.dataset.i))));
  syncCmdkSel();
}

function runCmdkItem(i) {
  const item = cmdkFiltered[i];
  if (!item) return;
  if (item.recent) pushRecent(item.recent);
  closeCmdk();
  item.run();
}

function openCmdk(trigger) {
  if (!$("cmdk-mask").classList.contains("hidden")) return;
  cmdkTrigger = trigger || document.activeElement;
  openModal($("cmdk-mask"), $("cmdk-dialog"), cmdkTrigger, $("cmdk-input"));
  const input = $("cmdk-input");
  input.value = "";
  cmdkActions().then((items) => {
    cmdkItems = items;
    renderCmdk("");
    input.focus();
  });
}

function closeCmdk() {
  if (modalState.mask === $("cmdk-mask")) closeModal();
  else $("cmdk-mask").classList.add("hidden");
}

function initCmdk() {
  $("cmdk-input").addEventListener("input", (e) => renderCmdk(e.target.value));
  $("cmdk-input").addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!cmdkFiltered.length) return;
      cmdkSel = (cmdkSel + (e.key === "ArrowDown" ? 1 : cmdkFiltered.length - 1)) % cmdkFiltered.length;
      syncCmdkSel();
    } else if (e.key === "Enter") {
      if (cmdkFiltered[cmdkSel]) runCmdkItem(cmdkSel);
    }
  });
  $("btnCmdkClose").addEventListener("click", closeCmdk);
  $("cmdk-mask").addEventListener("click", (e) => {
    if (e.target === $("cmdk-mask")) closeCmdk();
  });
  $("btnDockCmdk").addEventListener("click", (e) => openCmdk(e.currentTarget));
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if ($("cmdk-mask").classList.contains("hidden")) openCmdk(document.activeElement);
      else closeCmdk();
    }
  });
  /* "/" 快捷打开命令面板:输入框/文本域聚焦或输入法组合中不触发 */
  document.addEventListener("keydown", (e) => {
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.isComposing || e.keyCode === 229 || isEditableTarget(e.target)) return;
    if (!$("cmdk-mask").classList.contains("hidden")) return;
    if ($("app").classList.contains("hidden")) return;
    e.preventDefault();
    openCmdk(document.activeElement);
  });
}

/* ---------------- 启动:欢迎页 → 应用壳 ---------------- */

let appInited = false;

function initAppOnce() {
  if (appInited) return;
  appInited = true;
  initOverview();
  initNavigation();
  initRL();
  initFlow();
  initPlan();
  initChat();
  initLLM();
  initReports();
  initLightbox();
  initSettings();
  initChatDock();
  initSideToggle();
  initNavPill();
  initCmdk();
  initLLMPanel();
  switchTab(lastTab() || "overview");

  /* 首屏等待反馈(F7):refreshTopbar/loadGrid 期间 KPI 卡等待 >300ms 才出现
     等高骨架(短等待禁闪骨架防噪);数据到站由 setTick/tickIn(--dur-3)淡入替换;
     初始化失败骨架退为「—」可读占位 + toast。reduced-motion 下骨架为静色块
     (全局块兜底),文本照常先入 DOM 不等动画 */
  (async () => {
    const kpiIds = ["kpiPolicy", "kpiSteps", "kpiCheckpoints", "kpiRewards"];
    const skeletonTimer = setTimeout(() => {
      kpiIds.forEach((id) => {
        const el = $(id);
        /* 已先到站的值不退回骨架占位,避免慢请求下被定时器清空 */
        if (!el.textContent || el.textContent === "—") {
          el.textContent = "";
          el.classList.add("skeleton");
        }
      });
    }, 300);
    const clearSkeleton = (refill) => {
      clearTimeout(skeletonTimer);
      let had = false;
      kpiIds.forEach((id) => {
        const el = $(id);
        if (el.classList.contains("skeleton")) { had = true; el.classList.remove("skeleton"); }
        if (refill && !el.textContent) el.textContent = "—";
      });
      return had;
    };
    try {
      await Promise.all([refreshTopbar(), loadGrid()]);
      flowGroups = await api.get("/api/scenarios");
      renderGroupRows();
      await refreshRewards();
      /* 数据到站:骨架若出现过,数值文本已在等待期写入,重放一次 tick 入场淡入 */
      if (clearSkeleton(false)) {
        kpiIds.forEach((id) => {
          const el = $(id);
          el.classList.remove("tick");
          void el.offsetWidth;
          el.classList.add("tick");
        });
      }
    } catch (error) {
      clearSkeleton(true);
      toast(`初始化失败：${error.message}`, "err");
    }
  })();
}

function boot() {
  initTheme();
  initWelcomeReveals();
  $$(".nav-item[data-tab]").forEach((item) =>
    item.addEventListener("click", () => switchTab(item.dataset.tab)));
  showView("welcome");
  refreshTopbar(); // 欢迎页统计与服务状态(应用壳元素隐藏但已存在)
  /* 顶栏滚动投影:主区内容滑到顶栏之下时加深(被动监听,阈值切换) */
  const scrollArea = $("scroll-area");
  const topbar = document.querySelector(".topbar");
  if (scrollArea && topbar) {
    scrollArea.addEventListener("scroll", () => {
      topbar.classList.toggle("scrolled", scrollArea.scrollTop > 8);
    }, { passive: true });
  }
  /* Alt+1..7 直达视图:输入/文本框聚焦或输入法组合中不触发(避免抢输入) */
  document.addEventListener("keydown", (event) => {
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (!$("app") || $("app").classList.contains("hidden")) return;
    const idx = Number(event.key);
    if (!Number.isInteger(idx) || idx < 1 || idx > TAB_ORDER.length) return;
    if (event.isComposing || event.keyCode === 229 || isEditableTarget(event.target)) return;
    event.preventDefault();
    switchTab(TAB_ORDER[idx - 1]);
  });
}

/* 欢迎页下半屏内容滚动显现:只播一次,进过视口即标记,不打扰回读 */
function initWelcomeReveals() {
  const items = $$(".reveal");
  if (!items.length) return;
  const showAll = () => items.forEach((el) => el.classList.add("in"));
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce || !("IntersectionObserver" in window)) { showAll(); return; }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add("in");
      io.unobserve(entry.target);
    });
  }, { threshold: 0.15 });
  items.forEach((el, i) => {
    el.style.transitionDelay = `${Math.min(i * 70, 210)}ms`;
    io.observe(el);
  });
}

document.addEventListener("DOMContentLoaded", boot);
