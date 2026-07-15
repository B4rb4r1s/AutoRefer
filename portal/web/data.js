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

const OVERVIEW_TITLES = {
  runs: "Прогоны портала", publications: "Публикации (по source)",
  abstracts: "Рефераты (по типу)", metrics: "Метрики (по сравнению)",
  keywords: "Ключевые слова",
};

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  refreshServices();
  setInterval(refreshServices, 10000);

  $("reload-overview").addEventListener("click", loadOverview);
  $("reload-runs").addEventListener("click", loadRuns);
  $("f-kind").addEventListener("change", loadRuns);
  $("f-status").addEventListener("change", loadRuns);
  $("f-limit").addEventListener("change", loadRuns);
  $("select-all").addEventListener("change", toggleSelectAll);
  $("export-runs").addEventListener("click", exportRuns);
  $("delete-runs").addEventListener("click", deleteRuns);
  $("reload-pubs").addEventListener("click", loadPublications);
  $("delete-pubs").addEventListener("click", deletePublications);

  await Promise.all([loadOverview(), loadRuns()]);
}

// ── Обзор ─────────────────────────────────────────────────────────────
async function loadOverview() {
  const box = $("overview");
  try {
    const d = await api("/api/data/overview");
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
  } catch (e) {
    box.replaceChildren(el("p", { class: "notice", text: e.message }));
  }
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
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "muted",
        text: "публикаций нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(pubRow));
  } catch (e) {
    $("pubs-msg").textContent = e.message;
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "notice",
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

init();
