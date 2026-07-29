// expert-studies.js — операторская страница экспертной валидации (§ 4.3.4):
// подготовка выборки, состав экспертов, наблюдение за ходом опроса.

const $ = (id) => document.getElementById(id);

let openId = null;
let lastServices = null;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  onServices(applyGating);
  refreshServices();
  setInterval(refreshServices, 10000);

  $("preview").addEventListener("click", previewSample);
  $("create").addEventListener("click", createStudy);
  $("reload").addEventListener("click", loadList);
  $("toggle-status").addEventListener("click", toggleStatus);
  $("run-analysis").addEventListener("click", runAnalysis);
  $("write-tables").addEventListener("click", writeTables);
  $("import-anketa").addEventListener("click", importAnketa);
  $("kind").addEventListener("change", toggleKind);
  $("scope").addEventListener("change", toggleScope);
  $("full").addEventListener("change", toggleFull);
  toggleKind();
  await Promise.all([loadStudies(), loadList()]);
  applyUrlPrefill();          // deep-link из страницы «Исследования»
  toggleScope();
  toggleFull();
}

// Тип исследования переключает набор параметров отбора.
function toggleKind() {
  const ranking = $("kind").value === "ranking";
  $("rating-params").hidden = ranking;
  $("ranking-params").hidden = !ranking;
  $("preview-out").textContent = "";
}

// Источник выборки: корпус (по source) либо конкретное факторное исследование.
function toggleScope() {
  const study = $("scope").value === "study";
  $("source-wrap").hidden = study;
  $("study-wrap").hidden = !study;
  $("preview-out").textContent = "";
}

// Полный режим — вся выборка целиком: параметры сэмплирования не нужны.
function toggleFull() {
  const full = $("full").checked;
  for (const id of ["core", "strata", "anchors", "total", "min_per_class",
    "rk-documents", "rk-per-document"]) {
    $(id).disabled = full;
  }
  $("preview-out").textContent = "";
}

// Список факторных исследований для селектора источника.
async function loadStudies() {
  try {
    const d = await api("/api/runs?kind=study&limit=200");
    const opts = (d.items || []).map((s) =>
      el("option", { value: s.run_id,
        text: `#${s.run_id} · ${s.status}` +
              (s.result && s.result.items_done != null
                ? ` · ${s.result.items_done} рефератов` : "") }));
    $("study-select").replaceChildren(
      el("option", { value: "", text: "— выберите исследование —" }), ...opts);
  } catch (e) {
    $("study-select").replaceChildren(el("option", { value: "", text: "(нет БД)" }));
  }
}

// Префилл из URL: /expert-studies?study=<id>&full=1&kind=ranking
function applyUrlPrefill() {
  const q = new URLSearchParams(location.search);
  const study = q.get("study");
  if (!study) return;
  $("scope").value = "study";
  $("study-select").value = study;
  if (q.get("full") === "1") $("full").checked = true;
  const kind = q.get("kind");
  if (kind === "rating" || kind === "ranking") $("kind").value = kind;
  toggleKind();
}

function scopeStudyId() {
  return $("scope").value === "study" && $("study-select").value
    ? Number($("study-select").value) : null;
}

function studyRequestBody() {
  const codes = expertCodes();
  const label = $("label").value.trim() || null;
  const source = $("source").value.trim() || null;
  const seed = Number($("seed").value) || 0;
  const study_id = scopeStudyId();
  const full = $("full").checked;
  if ($("kind").value === "ranking") {
    const per = $("rk-per-document").value.trim();
    return {
      kind: "ranking", label, experts: codes,
      ranking: {
        documents: Number($("rk-documents").value) || 30,
        per_document: per === "" ? null : Number(per),
        distinct_models: $("rk-distinct").checked,
        source, study_id, full, seed,
      },
    };
  }
  return { kind: "rating", label, experts: codes, design: design() };
}

// Отбор выборки читает прогоны и корпус из БД — без неё подготовка невозможна.
// Сервисы генерации/диагностики здесь не нужны: диагноз уже посчитан в прогонах.
function applyGating(svc) {
  lastServices = svc;
  const ok = serviceUp(svc, "db");
  $("gate-msg").textContent = ok ? "" : "Подготовка недоступна: нет БД.";
  $("create").disabled = !ok;
  $("preview").disabled = !ok;
}

function design() {
  const num = (id) => {
    const v = $(id).value.trim();
    return v === "" ? null : Number(v);
  };
  return {
    core: num("core") ?? 70, strata: num("strata") ?? 20,
    anchors: num("anchors") ?? 10, total: num("total"),
    min_per_class: num("min_per_class") ?? 10,
    source: $("source").value.trim() || null,
    study_id: scopeStudyId(), full: $("full").checked,
    seed: num("seed") ?? 0,
  };
}

function expertCodes() {
  return $("experts").value.split(",").map((s) => s.trim()).filter(Boolean);
}

async function previewSample() {
  $("msg").textContent = "";
  $("preview-out").textContent = "считаю…";
  try {
    const d = await api("/api/expert-studies/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(studyRequestBody()),
    });
    const sample = d.sample || {};
    if (d.kind === "ranking") {
      const byModel = Object.entries(sample.by_model || {})
        .sort().map(([k, v]) => `${k}: ${v}`).join(", ") || "—";
      $("preview-out").replaceChildren(
        el("div", { text: `Документов: ${sample.documents || 0} ` +
                          `(в пуле кандидатов ${d.pool.candidates})` }),
        el("div", { text: `Рефератов на документ: от ${sample.min_per_document || 0} ` +
                          `до ${sample.max_per_document || 0} (в среднем ${sample.avg_per_document || 0})` }),
        el("div", { text: "По моделям — " + byModel }));
      return;
    }
    const s = d.sizes;
    const byClass = Object.entries(sample.by_class || {})
      .sort().map(([k, v]) => `${k}: ${v}`).join(", ") || "—";
    $("preview-out").replaceChildren(
      el("div", { text: `Размеры: ядро ${s.core} · добор ${s.strata} · якоря ` +
                        `${s.anchors} = ${s.total}` }),
      el("div", { text: `Отобрано фактически: ${sample.total || 0} ` +
                        `(в пуле машинных ${d.pool.machine}, авторских ${d.pool.author})` }),
      el("div", { text: "По классам — " + byClass }));
    if ((sample.total || 0) < s.total) {
      $("preview-out").append(el("div", { class: "notice",
        text: "Материала в корпусе меньше запрошенного — выборка будет короче." }));
    }
  } catch (e) { $("preview-out").textContent = ""; $("msg").textContent = e.message; }
}

async function createStudy() {
  $("msg").textContent = "";
  const codes = expertCodes();
  if (!codes.length) { $("msg").textContent = "Укажите коды экспертов."; return; }
  $("create").disabled = true;
  try {
    const detail = await api("/api/expert-studies", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(studyRequestBody()),
    });
    await loadList();
    openDetail(detail.study.study_id);
  } catch (e) {
    $("msg").textContent = "Не создано — " + e.message;
  } finally {
    if (lastServices) applyGating(lastServices); else $("create").disabled = false;
  }
}

// ── Список ────────────────────────────────────────────────────────────
async function loadList() {
  const tbody = $("rows");
  try {
    const d = await api("/api/expert-studies");
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "muted",
        text: "исследований нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(rowFor));
  } catch (e) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "notice",
      text: e.message })));
  }
}

function rowFor(s) {
  const created = (s.created_at || "").replace("T", " ").slice(0, 19);
  const kindLabel = s.kind === "ranking" ? "ранжирование" : "оценки 1–5";
  return el("tr", { class: "clickable", onclick: () => openDetail(s.study_id) }, [
    el("td", { text: "#" + s.study_id }),
    el("td", {}, [el("div", { text: s.label || "—" }),
                  el("div", { class: "muted", style: "font-size:.78rem", text: kindLabel })]),
    el("td", {}, statusPill(s.status)),
    el("td", { text: String(s.items_count) }),
    el("td", { text: String(s.experts_count) }),
    el("td", { text: String(s.ratings_count) }),
    el("td", { class: "muted", text: created }),
  ]);
}

function statusPill(status) {
  const kind = { open: "c1", closed: "cl", draft: "" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

// ── Детали ────────────────────────────────────────────────────────────
async function openDetail(id) {
  const switched = openId !== id;
  openId = id;
  let d;
  try { d = await api("/api/expert-studies/" + id); }
  catch (e) { $("msg").textContent = e.message; return; }

  // Показанный анализ относится к прежнему исследованию — прячем, чтобы на
  // экране не остались чужие числа.
  if (switched) {
    $("analysis").hidden = true;
    $("an-csv").hidden = true;
    $("an-msg").textContent = "";
  }

  const s = d.study;
  $("detail-card").hidden = false;
  $("detail-id").textContent = `#${s.study_id} · ${s.label || "без названия"} · ${s.status}`;
  $("ratings-link").href = `/api/expert-studies/${s.study_id}/ratings`;
  $("toggle-status").textContent = s.status === "closed" ? "Открыть" : "Закрыть";
  $("toggle-status").dataset.next = s.status === "closed" ? "open" : "closed";

  const sample = d.sample || {};
  if (s.kind === "ranking") {
    $("detail-summary").replaceChildren(el("div", { class: "kv" }, [
      kvItem("Тип", "ранжирование рефератов"),
      kvItem("Документов", String(sample.documents ?? s.items_count)),
      kvItem("Рефератов на документ",
             `${sample.min_per_document ?? "—"}–${sample.max_per_document ?? "—"}`),
      kvItem("Упорядочений", String(s.ratings_count)),
    ]));
    const byModel = Object.entries(sample.by_model || {}).sort();
    if (byModel.length) {
      $("detail-summary").append(el("div", { class: "terms" }, byModel.map(
        ([m, n]) => el("span", { class: "pill", text: `${m} × ${n}` }))));
    }
  } else {
    const roles = sample.by_role || {};
    $("detail-summary").replaceChildren(el("div", { class: "kv" }, [
      kvItem("Позиций", String(sample.items ?? s.items_count)),
      kvItem("Ядро", String(roles.core ?? 0)),
      kvItem("Добор классов", String(roles.strata ?? 0)),
      kvItem("Якоря", String((roles.anchor_author ?? 0) + (roles.anchor_degenerate ?? 0))),
      kvItem("Оценок", String(s.ratings_count)),
    ]));
    const byClass = Object.entries(sample.by_class || {}).sort();
    if (byClass.length) {
      $("detail-summary").append(el("div", { class: "terms" }, byClass.map(
        ([cls, n]) => el("span", { class: "pill" }, [classPill(cls), " × " + n]))));
    }
  }

  const total = sample.items ?? s.items_count ?? 0;
  $("experts-rows").replaceChildren(...(d.experts || []).map((e) => {
    const pct = total ? Math.round((e.rated / total) * 100) : 0;
    const link = `/expert?study=${s.study_id}&expert=${encodeURIComponent(e.code)}`;
    const anketa = el("a", { href: "#", text: "⤓ .md" });
    // Режим включения текста документа читаем в момент клика, а не при отрисовке.
    anketa.addEventListener("click", (ev) => {
      ev.preventDefault();
      const mode = $("anketa-original").value;
      window.location.href =
        `/api/expert-studies/${s.study_id}/questionnaire.md` +
        `?expert=${encodeURIComponent(e.code)}&original=${mode}`;
    });
    return el("tr", {}, [
      el("td", { text: e.code }),
      el("td", { text: `${e.rated} из ${e.total}` }),
      el("td", {}, el("div", { class: "progressbar" },
        el("span", { style: `width:${pct}%` }))),
      el("td", {}, el("a", { href: link, target: "_blank", text: "открыть" })),
      el("td", {}, anketa),
    ]);
  }));

  $("detail-design").textContent = JSON.stringify(s.design, null, 2);
  $("detail-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ── Анализ результатов (§ 4.3.4) ──────────────────────────────────────
// Считает TSM; здесь только отрисовка таблиц и диаграммы.
const CRITERIA_TITLES = {
  coherence: "связность", consistency: "согласованность",
  fluency: "беглость", relevance: "релевантность", mean: "усреднённая",
};

function analysisParams() {
  return new URLSearchParams({
    scope: $("an-scope").value, method: $("an-method").value,
    vote: $("an-vote").value,
  });
}

async function runAnalysis() {
  if (openId == null) return;
  $("an-msg").textContent = "считаю…";
  $("run-analysis").disabled = true;
  try {
    const result = await api(
      `/api/expert-studies/${openId}/analysis?` + analysisParams(),
      { method: "POST" });
    renderAnalysis(result);
    $("an-msg").textContent = "";
    $("an-csv").hidden = false;
    $("an-csv").href = `/api/expert-studies/${openId}/export.csv?table=correlations&`
      + analysisParams();
  } catch (e) {
    $("an-msg").textContent = e.message;
  } finally {
    $("run-analysis").disabled = false;
  }
}

async function writeTables() {
  if (openId == null) return;
  $("an-msg").textContent = "записываю…";
  try {
    const d = await api(`/api/expert-studies/${openId}/tables?` + analysisParams(),
                        { method: "POST" });
    const dir = Object.values(d.files)[0].replace(/\/[^/]+$/, "");
    $("an-msg").textContent = "таблицы записаны: " + dir;
  } catch (e) { $("an-msg").textContent = e.message; }
}

function renderAnalysis(result) {
  $("analysis").hidden = false;
  $("an-notes").textContent = (result.notes || []).join(" ");
  if (result.kind === "ranking") { renderRankingAnalysis(result); return; }

  // Разделы, специфичные для rating (для ranking — скрыты).
  $("h-agreement").textContent = "Таблица 4.x.1 — согласие экспертов";
  $("h-correlations").textContent =
    "Таблица 4.x.2 — согласованность метрик с экспертной оценкой";
  $("sec-defects").hidden = false;
  $("sec-scatter").hidden = false;
  $("comparisons").hidden = false;

  // 4.x.1 — согласие экспертов.
  fillTable($("tbl-agreement"),
    ["Критерий", "α Криппендорфа", "ICC(2,1)", "ICC(2,k)", "N полных", "Интерпретация"],
    (result.agreement || []).map((r) => [
      CRITERIA_TITLES[r.criterion] || r.criterion,
      fmtNum(r.alpha), fmtNum(r.icc_single), fmtNum(r.icc_mean),
      r.n_complete, r.interpretation]));

  // 4.x.2 — корреляции.
  const cells = (result.correlations || {}).cells || [];
  fillTable($("tbl-correlations"),
    ["Оценка", "Критерий", "ρ", "95% ДИ", "p (BH)", "N"],
    cells.map((c) => [
      c.metric, CRITERIA_TITLES[c.criterion] || c.criterion,
      fmtNum(c.rho),
      c.ci_low == null ? "—" : `[${fmtNum(c.ci_low, 2)}; ${fmtNum(c.ci_high, 2)}]`,
      c.p_adjusted == null ? "—" : fmtNum(c.p_adjusted, 4),
      c.n]));

  // Сравнение Q с базовыми метриками (тест зависимых корреляций).
  const comparisons = (result.correlations || {}).comparisons || [];
  $("comparisons").replaceChildren(...comparisons.map((c) => {
    const w = c.williams;
    const verdict = !w ? "тест неприменим"
      : (w.p_value < 0.05
         ? (w.difference > 0 ? "Q согласуется лучше (значимо)"
                             : "базовая метрика лучше (значимо)")
         : "различие незначимо");
    return el("div", { text:
      `Q против ${c.baseline}: ρ(Q)=${fmtNum(c.rho_q)}, ` +
      `ρ(${c.baseline})=${fmtNum(c.rho_baseline)}` +
      (w ? `, Δ=${fmtNum(w.difference)}, p=${fmtNum(w.p_value, 4)}` : "") +
      ` — ${verdict}` });
  }));

  // 4.x.3 — класс × недостаток.
  const block = result.defects || {};
  const codes = block.defects || [];
  fillTable($("tbl-defects"),
    ["Класс", "N", ...codes, "Свой недостаток", "Точность", "Полнота"],
    (block.rows || []).map((r) => [
      r.class, r.n,
      ...codes.map((code) => fmtNum((r.shares || {})[code], 2)),
      r.own_defect || "—", fmtNum(r.precision, 2), fmtNum(r.recall, 2)]));

  drawScatter(result.points || []);
}

// Анализ ранжирования: согласие экспертов (W) и воспроизведение порядка метрикой.
function renderRankingAnalysis(result) {
  $("sec-defects").hidden = true;       // недостатки/рисунок — только для rating
  $("sec-scatter").hidden = true;
  $("comparisons").hidden = true;
  $("comparisons").replaceChildren();

  const ag = result.agreement || {};
  $("h-agreement").textContent = "Согласие экспертов (конкордация Кендалла W)";
  fillTable($("tbl-agreement"),
    ["Показатель", "Значение", "Документов", "Интерпретация"],
    [["W Кендалла (среднее по документам)", fmtNum(ag.kendall_w_mean),
      ag.n_documents ?? 0, ag.interpretation || "—"]]);

  $("h-correlations").textContent =
    "Согласованность метрик с экспертным порядком (по документам)";
  fillTable($("tbl-correlations"),
    ["Оценка", "ρ порядка (средн.)", "точность пар", "95% ДИ точности",
     "докум. с ρ", "пар"],
    (result.metrics || []).map((m) => [
      m.metric, fmtNum(m.mean_rho),
      m.pairwise_accuracy == null ? "—" : fmtNum(m.pairwise_accuracy, 3),
      m.ci_low == null ? "—" : `[${fmtNum(m.ci_low, 2)}; ${fmtNum(m.ci_high, 2)}]`,
      m.n_docs_rho ?? 0, m.n_pairs ?? 0]));
}

function fillTable(table, headers, rows) {
  const head = el("tr", {}, headers.map((h) => el("th", { text: String(h) })));
  const body = rows.length
    ? rows.map((cells) => el("tr", {}, cells.map(
        (v) => el("td", { text: v == null ? "—" : String(v) }))))
    : [el("tr", {}, el("td", { colspan: String(headers.length), class: "muted",
        text: "нет данных" }))];
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, body));
}

// Диаграмма рассеяния «экспертная оценка × Q» — inline SVG, без библиотек.
// Точки окрашены по диагностическому классу, нанесена линия регрессии.
function drawScatter(points) {
  const box = $("scatter");
  const usable = points.filter((p) => p.q != null && p.expert_mean != null);
  if (usable.length < 2) {
    box.replaceChildren(el("p", { class: "muted", text: "недостаточно данных" }));
    $("scatter-note").textContent = "";
    return;
  }
  const W = 640, H = 360, m = { l: 56, r: 16, t: 12, b: 42 };
  const xs = usable.map((p) => p.expert_mean), ys = usable.map((p) => p.q);
  const xMin = 1, xMax = 5;                       // шкала критериев фиксирована
  const yMin = Math.min(0, Math.min(...ys)), yMax = Math.max(1, Math.max(...ys));
  const px = (x) => m.l + (x - xMin) / (xMax - xMin) * (W - m.l - m.r);
  const py = (y) => H - m.b - (y - yMin) / (yMax - yMin || 1) * (H - m.t - m.b);

  // Линия регрессии (МНК по исходным значениям).
  const n = usable.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  const slope = den ? num / den : 0, intercept = my - slope * mx;

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", "100%");
  svg.style.maxWidth = W + "px";

  const add = (tag, attrs) => {
    const node = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    svg.append(node);
    return node;
  };
  const axis = "currentColor";
  add("line", { x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b,
                stroke: axis, "stroke-opacity": .35 });
  add("line", { x1: m.l, y1: m.t, x2: m.l, y2: H - m.b,
                stroke: axis, "stroke-opacity": .35 });
  for (let v = 1; v <= 5; v++) {
    add("line", { x1: px(v), y1: H - m.b, x2: px(v), y2: H - m.b + 5,
                  stroke: axis, "stroke-opacity": .35 });
    add("text", { x: px(v), y: H - m.b + 18, "text-anchor": "middle",
                  "font-size": 11, fill: axis, "fill-opacity": .7 })
      .textContent = String(v);
  }
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    if (v < yMin || v > yMax) continue;
    add("line", { x1: m.l - 5, y1: py(v), x2: W - m.r, y2: py(v),
                  stroke: axis, "stroke-opacity": .12 });
    add("text", { x: m.l - 9, y: py(v) + 4, "text-anchor": "end",
                  "font-size": 11, fill: axis, "fill-opacity": .7 })
      .textContent = v.toFixed(2);
  }
  add("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle",
                "font-size": 12, fill: axis, "fill-opacity": .8 })
    .textContent = "усреднённая экспертная оценка";
  add("text", { x: 14, y: (m.t + H - m.b) / 2, "font-size": 12, fill: axis,
                "fill-opacity": .8,
                transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`,
                "text-anchor": "middle" }).textContent = "Q";

  // Линия регрессии.
  add("line", { x1: px(xMin), y1: py(intercept + slope * xMin),
                x2: px(xMax), y2: py(intercept + slope * xMax),
                stroke: "currentColor", "stroke-opacity": .55,
                "stroke-dasharray": "6 4", "stroke-width": 2 });

  // Точки: цвет — класс, форма различает якоря (их видно отдельно).
  const palette = { c1: "#2e9e44", c2: "#c98a1e", c3: "#3b7bd4", c4: "#3b7bd4",
                    c5: "#c98a1e", c6: "#3b7bd4", c7: "#b1439c" };
  for (const p of usable) {
    const anchor = (p.role || "").startsWith("anchor");
    const node = add("circle", {
      cx: px(p.expert_mean), cy: py(p.q), r: anchor ? 6 : 4.5,
      fill: palette[p.class] || "#8a8f98", "fill-opacity": anchor ? .95 : .7,
      stroke: anchor ? "currentColor" : "none", "stroke-opacity": .6,
    });
    const title = document.createElementNS(svgNS, "title");
    title.textContent = `#${p.item_id} · ${p.class || "—"} · ${p.role}\n` +
      `Q=${fmtNum(p.q)} · оценка=${fmtNum(p.expert_mean, 2)}`;
    node.append(title);
  }
  box.replaceChildren(svg);

  const classes = [...new Set(usable.map((p) => p.class).filter(Boolean))].sort();
  $("scatter-note").textContent =
    `Точек: ${usable.length}; цвет — диагностический класс (${classes.join(", ")}), ` +
    `увеличенные точки — якорные случаи; штриховая линия — регрессия ` +
    `(наклон ${fmtNum(slope, 3)}). Данные — points.csv.`;
}

// ── Загрузка заполненной анкеты ───────────────────────────────────────
async function importAnketa() {
  const input = $("anketa-file");
  const file = input.files && input.files[0];
  if (openId == null) { $("import-msg").textContent = "выберите исследование"; return; }
  if (!file) { $("import-msg").textContent = "выберите файл анкеты"; return; }

  $("import-msg").textContent = "читаю файл…";
  try {
    const markdown = await file.text();
    const r = await api(`/api/expert-studies/${openId}/import`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ markdown }),
    });
    $("import-msg").textContent =
      `эксперт ${r.expert}: записано ${r.applied} из ${r.filled} заполненных ` +
      `(позиций в файле ${r.items_in_file}` +
      (r.skipped ? `, пропущено ${r.skipped}` : "") + ")";
    input.value = "";
    openDetail(openId);          // обновить прогресс экспертов
  } catch (e) {
    $("import-msg").textContent = e.message;
  }
}

async function toggleStatus() {
  const next = $("toggle-status").dataset.next;
  try {
    await api(`/api/expert-studies/${openId}/status?status=${next}`,
              { method: "POST" });
    await loadList();
    openDetail(openId);
  } catch (e) { $("msg").textContent = e.message; }
}

init();
