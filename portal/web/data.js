// data.js — страница «Данные»: обзор БД, выделение прогонов (экспорт/удаление),
// браузер корпуса и рефератов.
//
// Удаление всегда двухшаговое: сперва предпросмотр на сервере (dry_run) —
// оператор видит, что выбор одного исследования тянет сотни элементов, — и
// только после подтверждения удаление применяется. Ограничения (корпус,
// авторские рефераты) держит сервер, UI лишь показывает их.

const $ = (id) => document.getElementById(id);

const selectedRuns = new Set();
const selectedPubs = new Set();
const toolView = document.querySelector("main").dataset.dataView;

const OVERVIEW_TITLES = {
  runs: "Прогоны портала", publications: "Публикации (по source)",
  abstracts: "Рефераты (по типу)", metrics: "Метрики (по сравнению)",
  keywords: "Ключевые слова",
};

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  if (!toolView || toolView === "upload") {
    onServices(applyIngestGating);
    bindIngest();
  }
  refreshServices();
  setInterval(refreshServices, 10000);

  const active = document.querySelector(`.data-tool-nav a[href="${location.pathname}"]`);
  if (active) {
    active.classList.add("data-action-primary");
    active.setAttribute("aria-current", "page");
  }
  if (toolView === "upload") return;
  $("reload-overview").addEventListener("click", loadOverview);
  if (toolView === "statistics") return loadOverview();
  $("reload-runs").addEventListener("click", loadRuns);
  $("f-kind").addEventListener("change", loadRuns);
  $("f-status").addEventListener("change", loadRuns);
  $("f-limit").addEventListener("change", loadRuns);
  $("select-all").addEventListener("change", toggleSelectAll);
  $("export-runs").addEventListener("click", exportRuns);
  $("delete-runs").addEventListener("click", deleteRuns);
  $("reload-pubs").addEventListener("click", loadPublications);
  $("delete-pubs").addEventListener("click", deletePublications);
  $("load-filters").addEventListener("click", loadPublicationFilters);
  $("p-sort").addEventListener("change", loadPublications);
  
  loadPublicationFilters();
  $("load-filters").addEventListener("click", loadPublicationFilters);
  $("p-sort").addEventListener("change", loadPublications);
  
  loadPublicationFilters();
  if (toolView === "manage") return loadRuns();
  await Promise.all([loadOverview(), loadRuns()]);
}

function bindIngest() {
  $("ing-parse").addEventListener("click", ingestParse);
  $("ing-commit").addEventListener("click", ingestCommit);
  $("ing-select-all").addEventListener("change", ingestToggleAll);
  $("ing-tab-files").addEventListener("click", () => ingestSetMode("files"));
  $("ing-tab-dir").addEventListener("click", () => ingestSetMode("dir"));
  $("ing-text-area").addEventListener("input", onTextEdited);
  $("ing-text-close").addEventListener("click", () => { $("ing-text-panel").hidden = true; });
  $("ing-text-reset").addEventListener("click", resetText);
}

// ── Обзор ─────────────────────────────────────────────────────────────
async function loadOverview() {
  if (toolView && toolView !== "statistics") return;
  const box = $("overview");
  const coverage = $("coverage");
  const refresh = $("reload-overview");
  refresh.disabled = true;
  coverage.hidden = true;
  box.replaceChildren(loadingIndicator("Загружаем статистику БД…"));
  try {
    const d = await api("/api/data/overview" + (toolView ? "?include_coverage=true" : ""));
    const cards = [];
    // Прогоны — двухуровневые (вид → статус), остальное — плоские счётчики.
    const runLines = Object.entries(d.runs).map(([kind, byStatus]) => {
      const total = Object.values(byStatus).reduce((a, b) => a + b, 0);
      const parts = Object.entries(byStatus)
        .map(([st, n]) => `${st}: ${n}`).join(", ");
      return el("div", { style: "font-size:.85rem" },
        [el("b", { text: `${kind} — ${total}` }),
         el("div", { class: "muted", text: parts })]);
    });
    cards.push(overviewCard(OVERVIEW_TITLES.runs, runLines.length ? runLines
      : [el("div", { class: "muted", text: "прогонов нет" })]));

    for (const key of ["publications", "abstracts", "metrics", "keywords"]) {
      const entries = Object.entries(d[key] || {});
      cards.push(overviewCard(OVERVIEW_TITLES[key], entries.length
        ? entries.map(([k, n]) => el("div", { style: "font-size:.85rem" },
            [el("b", { text: String(n) }), " — ", k]))
        : [el("div", { class: "muted", text: "нет данных" })]));
    }
    box.replaceChildren(...cards);
    if (toolView === "statistics") {
      coverage.hidden = !d.coverage.length;
      coverage.replaceChildren(el("h2", { text: "Сгенерированные рефераты по корпусам" }),
        el("div", { class: "card catalog-table" }, el("table", {}, [
          el("thead", {}, el("tr", {}, ["Корпус", "Документы с рефератами", "Документы без рефератов"]
            .map((text) => el("th", { scope: "col", text })))),
          el("tbody", {}, d.coverage.map((row) => el("tr", {}, [
            el("td", { text: row.source || "—" }),
            el("td", { text: row.with_abstracts }),
            el("td", { text: row.without_abstracts }),
          ]))),
        ])));
    }
  } catch (e) {
    coverage.hidden = true;
    box.replaceChildren(el("p", { class: "notice", text: e.message }));
  } finally { refresh.disabled = false; }
}

function overviewCard(title, children) {
  return el("div", { class: "card", style: "margin:0" },
    [el("h3", { text: title }), ...children]);
}

// ── Прогоны ───────────────────────────────────────────────────────────
async function loadRuns() {
  const params = new URLSearchParams({ limit: $("f-limit").value });
  if ($("f-kind").value) params.set("kind", $("f-kind").value);
  if ($("f-status").value) params.set("status", $("f-status").value);
  const tbody = $("runs-rows");
  try {
    const d = await api("/api/runs?" + params);
    $("runs-msg").textContent = `всего под фильтром: ${d.total}`;
    selectedRuns.clear();
    $("select-all").checked = false;
    updateRunSelection();
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "8", class: "muted",
        text: "прогонов нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(runRow));
  } catch (e) {
    $("runs-msg").textContent = e.message;
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "8", class: "notice",
      text: e.message })));
  }
}

function runRow(info) {
  const r = info.result || {};
  const created = (info.created_at || "").replace("T", " ").slice(0, 19);
  const cb = el("input", { type: "checkbox", value: info.run_id,
    onchange: (ev) => {
      if (ev.target.checked) selectedRuns.add(info.run_id);
      else selectedRuns.delete(info.run_id);
      updateRunSelection();
    } });
  return el("tr", {}, [
    el("td", {}, cb),
    el("td", { text: "#" + info.run_id }),
    el("td", { text: info.kind }),
    el("td", {}, statusPill(info.status)),
    el("td", {}, classPill(r.class)),
    el("td", { text: r.q != null ? fmtNum(r.q) : (r.mean_q != null ? fmtNum(r.mean_q) : "—") }),
    el("td", { text: info.publication_id != null ? "#" + info.publication_id : "—" }),
    el("td", { class: "muted", text: created }),
  ]);
}

function statusPill(status) {
  const kind = { done: "c1", error: "cx", cancelled: "cl", interrupted: "co",
    running: "cl", pending: "" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

function toggleSelectAll(ev) {
  const on = ev.target.checked;
  for (const cb of $("runs-rows").querySelectorAll("input[type=checkbox]")) {
    cb.checked = on;
    const id = Number(cb.value);
    if (on) selectedRuns.add(id); else selectedRuns.delete(id);
  }
  updateRunSelection();
}

function updateRunSelection() {
  $("sel-count").textContent = selectedRuns.size;
  $("export-runs").disabled = selectedRuns.size === 0;
  $("delete-runs").disabled = selectedRuns.size === 0;
}

async function exportRuns() {
  try {
    const resp = await fetch("/api/data/runs/export.csv", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ids: [...selectedRuns] }),
    });
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.statusText);
    // Ответ — файл: отдаём его браузеру как загрузку.
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = el("a", { href: url, download: "runs.csv" });
    document.body.append(a); a.click(); a.remove();
    URL.revokeObjectURL(url);
    $("runs-msg").textContent = `выгружено прогонов: ${selectedRuns.size}`;
  } catch (e) { $("runs-msg").textContent = "Экспорт: " + e.message; }
}

async function deleteRuns() {
  const withResults = $("with-results").checked;
  const body = { run_ids: [...selectedRuns], with_results: withResults };
  try {
    const p = await api("/api/data/runs/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, dry_run: true }),
    });
    const kinds = Object.entries(p.runs_by_kind)
      .map(([k, n]) => `${k}: ${n}`).join(", ");
    let text = `Будет удалено прогонов: ${p.runs} (${kinds}).`;
    if (withResults) {
      text += `\nТакже машинных рефератов: ${p.abstracts}, их метрик: ${p.metrics}.`;
      text += "\nАвторские рефераты не затрагиваются.";
    } else {
      text += "\nРефераты и метрики НЕ удаляются.";
    }
    text += "\n\nДействие необратимо. Продолжить?";
    if (!confirm(text)) return;

    const done = await api("/api/data/runs/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, dry_run: false }),
    });
    $("runs-msg").textContent =
      `удалено прогонов: ${done.runs}` +
      (withResults ? `, рефератов: ${done.abstracts}` : "");
    await Promise.all([loadRuns(), loadOverview()]);
  } catch (e) { $("runs-msg").textContent = "Удаление: " + e.message; }
}

// ── Корпус ────────────────────────────────────────────────────────────

// Загрузить доступные значения source и tag
async function loadPublicationFilters() {
  try {
    const d = await api("/api/data/overview");
    
    // Заполнить source
    const sourceSelect = $("p-source");
    const currentSource = sourceSelect.value;
    sourceSelect.replaceChildren(el("option", { value: "", text: "все" }));
    
    if (d.publications) {
      const sources = Object.keys(d.publications).sort();
      sources.forEach(src => {
        sourceSelect.append(el("option", { value: src, text: src }));
      });
      if (currentSource) sourceSelect.value = currentSource;
    }
    
    // Получить уникальные теги
    const tagsResp = await api("/api/publications?limit=1000");
    const tags = new Set();
    tagsResp.items.forEach(p => { if (p.tag) tags.add(p.tag); });
    
    const tagSelect = $("p-tag");
    const currentTag = tagSelect.value;
    tagSelect.replaceChildren(el("option", { value: "", text: "все" }));
    
    Array.from(tags).sort().forEach(tag => {
      tagSelect.append(el("option", { value: tag, text: tag }));
    });
    if (currentTag) tagSelect.value = currentTag;
    
  } catch (e) {
    console.error("Failed to load filters:", e);
  }
}

async function loadPublications() {
  const params = new URLSearchParams({ limit: $("p-limit").value || "50" });
  // Пустой source → без фильтра (в API "" означает «все источники»).
  params.set("source", $("p-source").value || "");
  if ($("p-tag").value) params.set("tag", $("p-tag").value);
  
  const tbody = $("pub-rows");
  try {
    const d = await api("/api/publications?" + params);
    $("pubs-msg").textContent = `всего под фильтром: ${d.total}`;
    selectedPubs.clear();
    updatePubSelection();
    
    // Клиентская фильтрация по поиску
    let items = d.items;
    const searchTerm = ($("p-search").value || "").toLowerCase().trim();
    if (searchTerm) {
      items = items.filter(p => (p.title || "").toLowerCase().includes(searchTerm));
    }
    
    // Клиентская сортировка
    const sortBy = $("p-sort").value;
    if (sortBy === "title_asc") {
      items.sort((a, b) => (a.title || "").localeCompare(b.title || ""));
    } else if (sortBy === "title_desc") {
      items.sort((a, b) => (b.title || "").localeCompare(a.title || ""));
    } else if (sortBy === "chars_asc") {
      items.sort((a, b) => (a.chars || 0) - (b.chars || 0));
    } else if (sortBy === "chars_desc") {
      items.sort((a, b) => (b.chars || 0) - (a.chars || 0));
    } else if (sortBy === "id_asc") {
      items.sort((a, b) => a.id - b.id);
    } else {  // id_desc по умолчанию
      items.sort((a, b) => b.id - a.id);
    }
    
    if (!items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "8", class: "muted",
        text: searchTerm ? "ничего не найдено" : "публикаций нет" })));
      return;
    }
    tbody.replaceChildren(...items.map(pubRow));
  } catch (e) {
    $("pubs-msg").textContent = e.message;
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "8", class: "notice",
      text: e.message })));
  }
}

function pubRow(p) {
  const deletable = p.source === "portal";
  const cb = el("input", { type: "checkbox", value: p.id,
    // Корпус не выделяем: сервер всё равно откажет, но честнее не предлагать.
    disabled: deletable ? null : "disabled",
    title: deletable ? "" : "корпус исследования — удаление запрещено",
    onchange: (ev) => {
      if (ev.target.checked) selectedPubs.add(p.id); else selectedPubs.delete(p.id);
      updatePubSelection();
    } });
  return el("tr", { class: "clickable" }, [
    el("td", {}, cb),
    el("td", { text: "#" + p.id, onclick: () => showPublication(p.id) }),
    el("td", { text: (p.title || "").slice(0, 90), onclick: () => showPublication(p.id) }),
    el("td", {}, el("span", { class: "pill " + (deletable ? "" : "c1"),
      title: deletable ? "создана порталом" : "корпус — защищена",
      text: p.source || "—" })),
    el("td", { text: p.tag || "—" }),
    el("td", { text: p.chars != null ? String(p.chars) : "—" }),
    el("td", { text: p.has_author_abstract ? "да" : "—" }),
    el("td", { text: p.machine_abstracts_count || "—", class: "muted" }),
  ]);
}

function updatePubSelection() {
  $("psel-count").textContent = selectedPubs.size;
  $("delete-pubs").disabled = selectedPubs.size === 0;
}

async function deletePublications() {
  const body = { publication_ids: [...selectedPubs] };
  try {
    const p = await api("/api/data/publications/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, dry_run: true }),
    });
    let text = `Будет удалено публикаций портала: ${p.publications}.`;
    text += `\nКаскадом уйдут: рефераты ${p.abstracts}, метрики ${p.metrics}, ` +
            `термины ${p.keywords}.`;
    if (p.protected) text += `\nЗащищено (корпус, пропущено): ${p.protected}.`;
    text += "\n\nДействие необратимо. Продолжить?";
    if (!confirm(text)) return;

    const done = await api("/api/data/publications/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, dry_run: false }),
    });
    $("pubs-msg").textContent = `удалено публикаций: ${done.publications}` +
      (done.protected ? `, защищено: ${done.protected}` : "");
    await Promise.all([loadPublications(), loadOverview()]);
  } catch (e) { $("pubs-msg").textContent = "Удаление: " + e.message; }
}

// ── Карточка документа ────────────────────────────────────────────────
async function showPublication(id) {
  const card = $("pub-detail-card");
  card.hidden = false;
  $("pub-detail").replaceChildren(el("p", { class: "muted", text: "загрузка…" }));
  let d;
  try { d = await api("/api/data/publications/" + id); }
  catch (e) {
    $("pub-detail").replaceChildren(el("p", { class: "notice", text: e.message }));
    return;
  }

  $("pub-detail-id").textContent = `#${d.id} · ${d.title.slice(0, 80)}`;
  $("pub-detail-badges").replaceChildren(
    el("span", { class: "pill", text: d.source || "—" }),
    d.tag ? el("span", { class: "pill", text: d.tag }) : document.createTextNode(""),
    el("span", { class: "pill " + (d.deletable ? "cx" : "c1"),
      text: d.deletable ? "создана порталом" : "корпус — защищена" }));

  const box = $("pub-detail");
  box.replaceChildren();

  const authorKw = d.keywords.filter((k) => k.source === "author");
  const extracted = d.keywords.filter((k) => k.source === "extracted");
  if (authorKw.length) {
    box.append(el("h3", { text: `Авторские ключевые слова (${authorKw.length})` }),
      el("div", { class: "terms" }, authorKw.map((k) =>
        el("span", { class: "pill", text: k.word }))));
  }
  if (extracted.length) {
    // Извлечённые термины группируем по методу — иначе смесь нечитаема.
    // Показан топ по весу внутри метода (списки ранжированы), см. *_total.
    const byMethod = {};
    for (const k of extracted) (byMethod[k.method || "—"] ||= []).push(k);
    box.append(el("h3", { text: "Извлечённые термины" }),
      el("p", { class: "muted", text:
        `показано ${extracted.length} из ${d.keywords_total - authorKw.length} ` +
        "(топ по весу в каждом методе)" }));
    for (const [method, list] of Object.entries(byMethod)) {
      box.append(el("details", {}, [
        el("summary", { class: "muted", text: `${method} — ${list.length}` }),
        el("div", { class: "terms", style: "margin-top:.4rem" }, list.map((k) =>
          el("span", { class: "pill", title: "вес " + fmtNum(k.weight),
            text: k.word }))),
      ]));
    }
  }

  if (d.abstracts.length) {
    box.append(el("h3", { text: "Рефераты" }),
      el("p", { class: "muted", text: d.abstracts_total > d.abstracts.length
        ? `показано ${d.abstracts.length} из ${d.abstracts_total} (свежие сверху)`
        : `${d.abstracts_total}` }));
    for (const a of d.abstracts) {
      const model = a.model_name
        ? `${a.model_name}${a.model_version ? " " + a.model_version : ""}` : "—";
      box.append(el("details", {}, [
        el("summary", {}, [
          el("span", { class: "pill " + (a.abstract_type === "author" ? "c1" : ""),
            text: a.abstract_type }),
          document.createTextNode(` #${a.id} · ${model} · ` +
            `${(a.created_at || "").replace("T", " ").slice(0, 19)}`),
        ]),
        el("div", { class: "summary-text", text: a.text }),
        a.keywords_config ? el("pre", {
          text: JSON.stringify(a.keywords_config, null, 2) }) : null,
      ].filter(Boolean)));
    }
  }

  if (d.metrics.length) {
    box.append(el("h3", { text: "Метрики" }),
      el("p", { class: "muted", text:
        `показано ${d.metrics.length} из ${d.metrics_total} ` +
        "(только для показанных выше рефератов)" }));
    const head = el("tr", {}, ["сравнение", "метрика", "значение", "реферат"]
      .map((h) => el("th", { text: h })));
    const rows = d.metrics.map((m) => el("tr", {}, [
      el("td", { text: m.comparison_type }),
      el("td", { text: m.metric_name }),
      el("td", { text: fmtNum(m.metric_value, 4) }),
      el("td", { text: m.abstract_id != null ? "#" + m.abstract_id : "—" }),
    ]));
    box.append(el("table", {}, [el("thead", {}, head), el("tbody", {}, rows)]));
  }

  const text = d.clean_text || d.full_text || "";
  box.append(el("details", { style: "margin-top:1rem" }, [
    el("summary", { class: "muted",
      text: `Текст документа (${text.length} симв.${d.clean_text ? ", очищенный" : ""})` }),
    el("div", { class: "summary-text", style: "max-height:20rem; overflow:auto",
      text: text }),
  ]));
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ── Загрузка документов в корпус (ingest) ─────────────────────────────
let ingRunId = null;
let ingTimer = null;
let ingManifest = [];
let ingMode = "files";           // "files" (браузер) | "dir" (каталог на сервере)
const ingEdits = {};             // idx → правленый оператором текст (для commit)
let ingTextIdx = null;           // документ, открытый в панели текста

function ingestSetMode(mode) {
  ingMode = mode;
  $("ing-src-files").hidden = mode !== "files";
  $("ing-src-dir").hidden = mode !== "dir";
  $("ing-tab-files").classList.toggle("on", mode === "files");
  $("ing-tab-dir").classList.toggle("on", mode === "dir");
  $("ing-msg").textContent = "";
}

// Гейтинг (§7): загрузка пишет в БД — нужна доступная БД.
function applyIngestGating(svc) {
  const up = serviceUp(svc, "db");
  $("ing-parse").disabled = !up;
  $("ing-gate").hidden = up;
  if (!up) $("ing-gate").textContent = "Загрузка недоступна: нет БД.";
}

async function ingestParse() {
  $("ing-msg").textContent = "";
  const withTables = $("ing-tables").checked;
  try {
    let accepted;
    if (ingMode === "dir") {
      const dir = $("ing-dir").value.trim();
      if (!dir) { $("ing-msg").textContent = "укажите путь к каталогу"; return; }
      $("ing-parse").disabled = true;
      accepted = await api("/api/data/ingest/preview/scan",
        { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dir_path: dir, with_tables: withTables }) });
    } else {
      const files = $("ing-files").files;
      const form = new FormData();
      let n = 0;
      for (const f of (files || [])) {
        if (f.name.toLowerCase().endsWith(".pdf")) { form.append("files", f); n++; }
      }
      if (!n) { $("ing-msg").textContent = "выберите PDF-файлы"; return; }
      form.append("with_tables", withTables ? "true" : "false");
      $("ing-parse").disabled = true;
      $("ing-msg").textContent = `загрузка ${n} файлов…`;
      const resp = await fetch("/api/data/ingest/preview/upload",
        { method: "POST", body: form });
      accepted = await resp.json();
      if (!resp.ok) throw new Error(accepted.detail || resp.statusText);
    }
    $("ing-msg").textContent = "";
    watchPreview(accepted.run_id);            // снимет блокировку по завершении
  } catch (e) {
    $("ing-msg").textContent = "не удалось разобрать — " + e.message;
    $("ing-parse").disabled = false;
  }
}

function watchPreview(runId) {
  ingRunId = runId;
  for (const k of Object.keys(ingEdits)) delete ingEdits[k];   // новая партия — сброс правок
  ingTextIdx = null;
  $("ing-text-panel").hidden = true;
  $("ing-preview").hidden = false;
  $("ing-run-id").textContent = "#" + runId;
  $("ing-rows").replaceChildren(el("tr", {}, el("td", { colspan: "8", class: "muted",
    text: "разбор…" })));
  $("ing-commit").disabled = true;

  const poll = async () => {
    let d;
    try { d = await api("/api/data/ingest/" + runId); }
    catch (e) { $("ing-status").textContent = "ошибка опроса: " + e.message; return; }
    const run = d.ingest;
    if (run.status === "done") {
      $("ing-status").textContent = "готово";
      renderManifest((run.result || {}).manifest || []);
      $("ing-parse").disabled = false;
      return;
    }
    if (run.status === "error") {
      $("ing-status").textContent = "ошибка: " + (run.error || "");
      $("ing-parse").disabled = false;
      return;
    }
    const p = run.progress || {};
    $("ing-status").replaceChildren(el("span", { class: "spinner" }),
      document.createTextNode(` разбор ${p.parsed || 0}/${p.total || "?"}`));
    ingTimer = setTimeout(poll, 700);
  };
  poll();
}

function renderManifest(manifest) {
  ingManifest = manifest;
  const rows = manifest.map((e) => {
    if (!e.ok) {
      return el("tr", { style: "opacity:.6" }, [
        el("td", {}, el("input", { type: "checkbox", disabled: "" })),
        el("td", { text: e.filename }),
        el("td", { colspan: "6", class: "notice", text: "ошибка разбора: " + (e.error || "") }),
      ]);
    }
    const dup = e.dup_in_db || e.dup_in_batch;
    const cb = el("input", { type: "checkbox", "data-idx": e.idx,
      onchange: ingestUpdateCount });
    if (!dup) cb.checked = true;                    // дубли по умолчанию сняты
    const badges = [];
    if (e.is_scanned) badges.push(pill("скан", "cx"));
    if (e.problem_chars) badges.push(pill("символы: " + e.problem_chars, "cx"));
    if (e.dup_in_db) badges.push(pill("дубль в БД", "cl"));
    if (e.dup_in_batch) badges.push(pill("дубль в партии", "cl"));
    return el("tr", {}, [
      el("td", {}, cb),
      el("td", { title: e.filename, text: (e.filename || "").slice(0, 40) }),
      el("td", {}, el("input", { type: "text", "data-title": e.idx,
        value: e.title || "", style: "width:22rem" })),
      el("td", { text: e.n_pages ?? "—" }),
      el("td", { text: e.n_chars ?? "—" }),
      el("td", { text: e.has_tables ? "✓" : "" }),
      el("td", {}, el("span", { class: "terms" }, badges)),
      el("td", {}, el("button", { style: "font-size:.8rem",
        "data-view": e.idx, onclick: () => showText(e.idx) }, "просмотр")),
    ]);
  });
  $("ing-rows").replaceChildren(...(rows.length ? rows
    : [el("tr", {}, el("td", { colspan: "8", class: "muted", text: "пусто" }))]));
  ingestUpdateCount();
}

// ── Полный текст документа: просмотр и правка до записи ────────────────
async function showText(idx) {
  ingTextIdx = idx;
  const entry = ingManifest.find((e) => e.idx === idx) || {};
  $("ing-text-panel").hidden = false;
  $("ing-text-title").textContent = entry.filename || ("#" + idx);
  $("ing-text-badge").replaceChildren(
    entry.problem_chars ? pill("символы: " + entry.problem_chars, "cx") : "");
  const area = $("ing-text-area");
  if (idx in ingEdits) {
    area.value = ingEdits[idx];
  } else {
    area.value = "загрузка…";
    try {
      const d = await api(`/api/data/ingest/${ingRunId}/text/${idx}`);
      if (ingTextIdx === idx) area.value = d.text || "";
    } catch (e) {
      if (ingTextIdx === idx) area.value = "не удалось загрузить: " + e.message;
    }
  }
  updateTextEditedFlag();
  $("ing-text-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function onTextEdited() {
  if (ingTextIdx == null) return;
  ingEdits[ingTextIdx] = $("ing-text-area").value;
  updateTextEditedFlag();
}

function updateTextEditedFlag() {
  $("ing-text-edited").hidden = !(ingTextIdx != null && ingTextIdx in ingEdits);
}

function resetText() {
  if (ingTextIdx == null) return;
  delete ingEdits[ingTextIdx];
  showText(ingTextIdx);                              // перечитать исходный из стейджинга
}

function pill(text, kind) {
  return el("span", { class: "pill " + (kind || ""), text });
}

function ingestToggleAll(ev) {
  for (const cb of $("ing-rows").querySelectorAll("input[data-idx]")) {
    cb.checked = ev.target.checked;
  }
  ingestUpdateCount();
}

function ingestUpdateCount() {
  const checked = $("ing-rows").querySelectorAll("input[data-idx]:checked").length;
  $("ing-sel-count").textContent = checked;
  $("ing-commit").disabled = checked === 0;
}

async function ingestCommit() {
  const source = $("ing-source").value.trim();
  if (!source) { $("ing-commit-msg").textContent = "укажите набор (source)"; return; }
  const items = [...$("ing-rows").querySelectorAll("input[data-idx]")].map((cb) => {
    const idx = Number(cb.dataset.idx);
    const ti = $("ing-rows").querySelector(`input[data-title="${idx}"]`);
    return { idx, include: cb.checked, title: ti ? ti.value : null,
             text: (idx in ingEdits) ? ingEdits[idx] : null };
  });
  $("ing-commit").disabled = true;
  $("ing-commit-msg").textContent = "запись…";
  try {
    const resp = await api("/api/data/ingest/" + ingRunId + "/commit",
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source, tag: $("ing-tag").value || null, items }) });
    watchCommit(ingRunId);
  } catch (e) {
    $("ing-commit-msg").textContent = "не удалось — " + e.message;
    $("ing-commit").disabled = false;
  }
}

function watchCommit(runId) {
  const poll = async () => {
    let d;
    try { d = await api("/api/data/ingest/" + runId); }
    catch (e) { $("ing-commit-msg").textContent = "ошибка опроса: " + e.message; return; }
    const c = (d.ingest.result || {}).commit;
    if (c) {
      $("ing-commit-msg").textContent =
        `записано ${c.committed}, пропущено ${c.skipped}` +
        (c.failed ? `, ошибок ${c.failed}` : "");
      loadOverview();                               // счётчики БД обновились
      return;
    }
    ingTimer = setTimeout(poll, 700);
  };
  poll();
}

init();
