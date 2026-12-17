// studies.js — задел движка Главы 4 (§9): факторный дизайн, запуск перебора,
// мониторинг исследования, сводка модель×режим, экспорт таблиц.

const $ = (id) => document.getElementById(id);
const RUNNING = new Set(["pending", "running"]);
const SUMMARY_COLS = [
  ["condition_id", "ID условий"], ["profile_id", "Профиль"], ["profile_revision", "Ревизия"],
  ["terms_method", "KWE"], ["top_k", "top k"], ["t_max", "T max"], ["max_generation_requests", "Лимит"],
  ["assigned", "Назначено"], ["completed", "Завершено"], ["diagnosed", "С диагнозом"],
  ["errors", "Ошибки"], ["documents", "Документы"], ["repeat_indices", "Повторы"],
  ["backend", "Бэкенд"],
  ["model", "Модель"], ["think", "Размышл."], ["num_ctx", "Окно"], ["mode", "Режим"], ["n", "N"], ["mean_q", "Q̄"],
  ["share_c1", "доля c1"], ["mean_z_lex", "z̄ lex"], ["mean_z_sem", "z̄ sem"],
  ["mean_z_comp", "z̄ comp"], ["mean_iterations", "итер.̄"],
  ["share_early_stop", "c1 на последнем шаге"], ["policy_version", "Политика"], ["selection_strategy", "Отбор"],
];

let openId = null;
let listTimer = null;
let detailTimer = null;
let studyActive = false;
let lastServices = null;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  onServices(applyGating);
  refreshServices();
  setInterval(refreshServices, 10000);

  $("run-study").addEventListener("click", startStudy);
  $("reload").addEventListener("click", loadList);
  $("reload-ref").addEventListener("click", () => loadReference().then(updateGridSize));
  $("resume-btn").addEventListener("click", resumeStudy);
  $("tables-btn").addEventListener("click", writeTables);
  // Живой пересчёт размера сетки при любой правке осей.
  document.querySelectorAll("#ax-models, #ax-profiles, #ax-methods, #ax-num_ctx").forEach(
    (b) => b.addEventListener("change", updateGridSize));
  for (const id of ["base-backend", "ax-use_keywords", "ax-use_feedback", "ax-revise",
    "base-selection", "base-limit", "base-seed", "ax-repeat", "ax-think", "ax-t_max", "ax-instruction", "ax-fmt", "ax-k", "ax-temperature",
    "ax-target_words"]) {
    $(id).addEventListener("input", updateGridSize);
    $(id).addEventListener("change", updateGridSize);
  }

  await Promise.all([loadReference(), loadList()]);
  updateGridSize();
}

// Гейтинг (§7): перебор — это генерация, нужны KGS + TSM + БД.
function applyGating(svc) {
  lastServices = svc;
  const ok = serviceUp(svc, "kgs") && serviceUp(svc, "tsm") && serviceUp(svc, "db");
  const missing = ["kgs", "tsm", "db"].filter((n) => !serviceUp(svc, n))
    .map((n) => ({ kgs: "KGS", tsm: "TSM", db: "БД" }[n]));
  $("gate-msg").textContent = ok ? "" : "Перебор недоступен: нет " + missing.join(", ") + ".";
  if (!studyActive) $("run-study").disabled = !ok;
  const keywords = $("ax-use_keywords");
  const kweDisabled = svc.kwe?.status === "not_configured";
  if (kweDisabled && keywords.value !== "off") {
    keywords.value = "off";
    updateGridSize();
  }
  keywords.disabled = kweDisabled;
}

// ── Справочники → чекбоксы/мультиселекты осей ─────────────────────────
async function loadReference() {
  try {
    const profiles = (await api("/api/profiles")).filter(p => p.encoder_local);
    $("base-profile").replaceChildren(el("option", { value: "", text: "Выберите профиль и энкодер" }),
      ...profiles.map(p => el("option", { value: p.profile_id, text: p.profile_id + " · " + profileEncoderLabel(p) })));
    $("base-profile").value = profiles.find(p => p.is_default)?.profile_id || "";
    fillChecks($("ax-profiles"), profiles.map((p) => p.profile_id));
  } catch (e) { $("base-profile").replaceChildren(el("option", { text: "(TSM недоступен)" })); }
  try {
    await loadModelBackendPairs();
    const reg = await api("/api/kgs/registries");
    fillSelect($("ax-instruction"), reg.instructions || []);
    fillSelect($("ax-fmt"), reg.formats || []);
  } catch (e) { /* KGS недоступен — оси моделей/реестров пусты */ }
  try {
    const methods = await api("/api/kwe/methods");
    fillChecks($("ax-methods"), (methods.methods || []).map((m) => m.name));
  } catch (e) { /* KWE недоступен */ }
}

// Модели каждого бэкенда → чекбоксы уровней оси «бэкенд · модель».
// Значение чекбокса — "backend|model": уровень задаёт оба поля разом, поэтому
// невалидных пар (локальный бэкенд + облачный id) в сетке не возникает.
async function loadModelBackendPairs() {
  const box = $("ax-models");
  let backends = [];
  try {
    const deps = await api("/api/kgs/deps");
    backends = deps.backends || [];
  } catch (e) { /* нет /deps — спросим бэкенд по умолчанию */ }
  if (!backends.length) backends = [""];   // "" → бэкенд сервиса по умолчанию

  const groups = [];
  for (const b of backends) {
    const q = b ? "?backend=" + encodeURIComponent(b) : "";
    try {
      const d = await api("/api/kgs/models" + q);
      // По алфавиту внутри группы (без учёта регистра, версии — по числам).
      const ids = (d.models || []).map((m) => m.id)
        .sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" }));
      if (ids.length) groups.push({ backend: b || (d.default_backend || ""), ids });
    } catch (e) { /* бэкенд недоступен — пропускаем группу */ }
  }

  box.replaceChildren(...groups.map((g) => el("div", { style: "margin-bottom:.4rem" }, [
    el("span", { class: "muted", style: "font-size:.8rem",
                 text: (g.backend || "по умолчанию") + ": " }),
    el("span", { class: "terms" }, g.ids.map((id) =>
      el("label", { style: "display:inline-flex; gap:.3rem; align-items:center" }, [
        el("input", { type: "checkbox", value: g.backend + "|" + id,
                      "data-check": "1", onchange: updateGridSize }),
        document.createTextNode(id)]))),
  ])));
}

function fillSelect(sel, values) {
  sel.replaceChildren(...values.map((v) => el("option", { value: v, text: v })));
}

function fillChecks(box, values) {
  box.replaceChildren(...values.map((v) =>
    el("label", { style: "display:inline-flex; gap:.3rem; align-items:center" }, [
      el("input", { type: "checkbox", value: v, "data-check": "1" }),
      document.createTextNode(v)])));
}

function checkedValues(box) {
  return [...box.querySelectorAll("input:checked")].map((i) => i.value);
}

function csvNums(id, parse) {
  return $(id).value.split(",").map((s) => s.trim()).filter(Boolean).map(parse);
}

function multiVals(id) {
  return [...$(id).selectedOptions].map((o) => o.value);
}

// ── Сбор дизайна ──────────────────────────────────────────────────────
// Каждый мод-селект: off → зафиксировать false, on → true (в base), vary →
// ось [false, true]. Фиксированные значения кладём в base ЯВНО, а не полагаемся
// на дефолты RunConfig.
const MODE_SELECTS = [["ax-use_keywords", "use_keywords"],
  ["ax-use_feedback", "use_feedback"], ["ax-revise", "revise"]];

function collectModeBase() {
  const base = {selection_strategy: $("base-selection").value};
  if ($("base-seed").value !== "") base.seed = $("base-seed").valueAsNumber;
  if ($("base-limit").value !== "") base.max_generation_requests = $("base-limit").valueAsNumber;
  for (const [id, axis] of MODE_SELECTS) base[axis] = ($(id).value === "on");
  // Базовый бэкенд: применяется, когда ось «бэкенд · модель» не задана
  // (иначе уровень оси перекрывает и бэкенд, и модель).
  const backend = $("base-backend") && $("base-backend").value;
  if (backend) base.backend = backend;
  // Размышление: наследовать ("") / vary → не трогаем (null или ось); off/on —
  // фиксируем в базе.
  const think = $("ax-think").value;
  if (think === "off") base.think = false;
  else if (think === "on") base.think = true;
  return base;   // off/vary → false; при vary значение перекрывается осью
}

function collectDesign() {
  const design = {};
  for (const [id, axis] of MODE_SELECTS) {
    if ($(id).value === "vary") design[axis] = [false, true];
  }
  // Уровни "backend|model" — ось пар (задаёт backend и model разом).
  const pairs = checkedValues($("ax-models"));
  if (pairs.length) design.model_backend = pairs;
  const profiles = checkedValues($("ax-profiles"));
  if (profiles.length) design.profile_id = profiles;
  const methods = checkedValues($("ax-methods"));
  if (methods.length) design.terms_method = methods;
  const repeats = csvNums("ax-repeat", Number);
  if (repeats.length) design.repeat = repeats;
  const tmax = csvNums("ax-t_max", (s) => parseInt(s, 10)).filter((n) => !isNaN(n));
  if (tmax.length) design.t_max = tmax;
  const instr = multiVals("ax-instruction"); if (instr.length) design.instruction = instr;
  const fmt = multiVals("ax-fmt"); if (fmt.length) design.fmt = fmt;
  const k = csvNums("ax-k", (s) => parseInt(s, 10)).filter((n) => !isNaN(n));
  if (k.length) design.k = k;
  const temp = csvNums("ax-temperature", Number).filter((n) => !isNaN(n));
  if (temp.length) design.temperature = temp;
  const s = csvNums("ax-target_words", (x) => parseInt(x, 10)).filter((n) => !isNaN(n));
  if (s.length) design.target_words = s;
  if ($("ax-think").value === "vary") design.think = [false, true];
  // Окно контекста: отмеченные значения ("" → null=максимум, иначе токены).
  const ctxs = checkedValues($("ax-num_ctx"));
  if (ctxs.length) design.num_ctx = ctxs.map((v) => (v === "" ? null : parseInt(v, 10)));
  return design;
}

let gridTimer = null;
// Реальный размер сетки считает бэкенд (после дедупликации нерелевантных осей:
// без КС метод не влияет, без итераций нет ревизии/T_max). Дебаунс — на правки.
function updateGridSize() {
  clearTimeout(gridTimer);
  gridTimer = setTimeout(async () => {
    const body = {
      base: { profile_id: $("base-profile").value || "preview", ...collectModeBase() },
      design: collectDesign(), selection: {},
    };
    try {
      const d = await api("/api/studies/preview",
        { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body) });
      $("grid-size").textContent = d.grid_size;
    } catch (e) { /* оставить прежнее значение */ }
  }, 300);
}

async function startStudy() {
  $("msg").textContent = "";
  if (!$("base-seed").reportValidity()) return;
  const profile = $("base-profile").value;
  if (!profile) { $("msg").textContent = "нужен базовый профиль TSM"; return; }
  const body = {
    base: { profile_id: profile, ...collectModeBase() },
    design: collectDesign(),
    selection: { source: $("f-source").value || null, tag: $("f-tag").value || null,
      limit: parseInt($("f-limit").value, 10) || null },
  };
  studyActive = true;
  $("run-study").disabled = true;
  try {
    const accepted = await api("/api/studies",
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
    await loadList();
    openDetail(accepted.run_id);
  } catch (e) {
    $("msg").textContent = "Перебор не запущен — " + e.message;
  } finally {
    studyActive = false;
    if (lastServices) applyGating(lastServices);
  }
}

// ── Список исследований ───────────────────────────────────────────────
async function loadList() {
  const tbody = $("rows");
  try {
    const d = await api("/api/runs?kind=study&limit=100");
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "6", class: "muted",
        text: "исследований нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(rowFor));
    clearTimeout(listTimer);
    if (d.items.some((it) => RUNNING.has(it.status))) listTimer = setTimeout(loadList, 2000);
  } catch (e) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "6", class: "notice",
      text: e.message })));
  }
}

function rowFor(info) {
  const cfg = info.config || {};
  const p = info.progress || {};
  const r = info.result || {};
  const created = (info.created_at || "").replace("T", " ").slice(0, 19);
  const configs = r.configs != null ? r.configs
    : (p.configs_done != null ? `${p.configs_done}/${p.configs_total}` : "—");
  return el("tr", { class: "clickable", onclick: () => openDetail(info.run_id) }, [
    el("td", { text: "#" + info.run_id }),
    el("td", {}, statusPill(info.status)),
    el("td", { text: cfg.grid_size != null ? String(cfg.grid_size) : "—" }),
    el("td", { text: String(configs) }),
    el("td", { text: r.items_done != null ? String(r.items_done) : "—" }),
    el("td", { class: "muted", text: created }),
  ]);
}

function statusPill(status) {
  const kind = { done: "c1", error: "cx", cancelled: "cl", interrupted: "co",
    running: "cl", pending: "" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

// ── Детали исследования ───────────────────────────────────────────────
async function openDetail(id) {
  openId = id;
  $("detail-card").hidden = false;
  clearTimeout(detailTimer);
  await refreshDetail();
  $("detail-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function refreshDetail() {
  if (openId == null) return;
  let d;
  try { d = await api("/api/studies/" + openId); }
  catch (e) { $("detail-summary").innerHTML = `<span class="notice">${e.message}</span>`; return; }

  const study = d.study;
  const r = study.result || {};
  const p = study.progress || {};
  $("detail-id").textContent = `#${study.run_id} · ${study.status}`;

  $("detail-summary").replaceChildren(el("div", { class: "kv" }, [
    kvItem("Конфигураций", p.configs_total != null
      ? `${p.configs_done || 0} / ${p.configs_total}` : String(r.configs ?? "—")),
    kvItem("Завершено из назначенных", `${r.items_done ?? "—"} / ${r.assigned ?? "—"}`),
    (study.config && study.config.grid_size != null) && kvItem("Размер сетки", String(study.config.grid_size)),
  ].filter(Boolean)));
  if (RUNNING.has(study.status)) {
    $("detail-summary").append(el("p", { class: "muted" },
      [el("span", { class: "spinner" }), " перебор выполняется…"]));
  }

  renderSummaryTable(r.rows || []);
  $("detail-config").textContent = JSON.stringify(
    { provenance: study.config,
      experiments: d.experiments.map((e) => ({ id: e.run_id, status: e.status,
        model: (e.config || {}).model, mode: (e.config || {}).use_feedback })) },
    null, 2);

  $("csv-link").hidden = !(r.rows && r.rows.length);
  $("csv-link").href = `/api/studies/${study.run_id}/export.csv`;
  // Провенанс есть всегда (даже у сбойного исследования — тем он и ценен).
  $("prov-link").hidden = false;
  $("prov-link").href = `/api/studies/${study.run_id}/provenance.json`;
  $("resume-btn").hidden = RUNNING.has(study.status);
  $("resume-btn").dataset.id = study.run_id;
  $("tables-btn").dataset.id = study.run_id;

  // Кнопки экспертной анкеты по всему исследованию (обе — с полным режимом):
  // ведут на страницу expert-studies с преднастройкой (study + full + kind).
  const hasResults = (r.items_done || 0) > 0;
  const expertLink = (kind) =>
    `/expert-studies?study=${study.run_id}&full=1&kind=${kind}`;
  $("expert-rating-btn").hidden = !hasResults;
  $("expert-rating-btn").href = expertLink("rating");
  $("expert-ranking-btn").hidden = !hasResults;
  $("expert-ranking-btn").href = expertLink("ranking");

  clearTimeout(detailTimer);
  if (RUNNING.has(study.status)) detailTimer = setTimeout(refreshDetail, 2000);
}

function renderSummaryTable(rows) {
  const table = $("summary-table");
  const head = el("tr", {}, SUMMARY_COLS.map(([, title]) => el("th", { text: title })));
  const body = rows.length
    ? rows.map((row) => el("tr", {}, SUMMARY_COLS.map(([key]) => {
        const v = row[key];
        if (key === "condition_id" && row.condition_json)
          return el("td", {}, el("details", {}, [el("summary", {text: v}),
            el("pre", {text: JSON.stringify(JSON.parse(row.condition_json), null, 2)})]));
        return el("td", { text: v == null ? "—" : String(v) });
      })))
    : [el("tr", {}, el("td", { colspan: String(SUMMARY_COLS.length), class: "muted",
        text: "нет завершённых элементов" }))];
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, body));
}

async function resumeStudy() {
  const id = $("resume-btn").dataset.id;
  try { await api("/api/studies/" + id + "/resume", { method: "POST" });
    openDetail(Number(id)); loadList();
  } catch (e) { $("msg").textContent = "Возобновление: " + e.message; }
}

// Таблицы — производные от БД: если расчёт прервался и файлы не записались,
// их можно восстановить, не пересчитывая исследование заново.
async function writeTables() {
  const id = $("tables-btn").dataset.id;
  const btn = $("tables-btn");
  btn.disabled = true;
  try {
    const d = await api("/api/studies/" + id + "/tables", { method: "POST" });
    $("msg").textContent = "Таблицы записаны: " + Object.values(d.tables).join(", ");
  } catch (e) {
    $("msg").textContent = "Запись таблиц: " + e.message;
  } finally { btn.disabled = false; }
}

init();
