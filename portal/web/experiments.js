// experiments.js — пакетные эксперименты (бриф §5): список с прогрессом,
// детали (агрегаты + документы), CSV-выгрузка. Активные эксперименты
// автообновляются, пока не завершатся.

const $ = (id) => document.getElementById(id);
const RUNNING = new Set(["pending", "running"]);

let openId = null;      // раскрытый эксперимент
let listTimer = null;
let detailTimer = null;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  refreshServices();
  setInterval(refreshServices, 10000);

  $("reload").addEventListener("click", loadList);
  await loadList();

  // Переход из консоли после запуска: сразу открыть эксперимент.
  const highlight = new URLSearchParams(location.search).get("highlight");
  if (highlight) openDetail(Number(highlight));
}

async function loadList() {
  const tbody = $("rows");
  try {
    const d = await api("/api/runs?kind=experiment&limit=100");
    $("msg").textContent = "";
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "muted",
        text: "экспериментов нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(rowFor));
    // Автообновление, пока есть незавершённые.
    clearTimeout(listTimer);
    if (d.items.some((it) => RUNNING.has(it.status))) {
      listTimer = setTimeout(loadList, 1500);
    }
  } catch (e) {
    $("msg").textContent = e.message;
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "notice",
      text: "не удалось загрузить: " + e.message })));
  }
}

function rowFor(info) {
  const p = info.progress || {};
  const r = info.result || {};
  const created = (info.created_at || "").replace("T", " ").slice(0, 19);
  const progress = p.total != null
    ? `${p.processed || 0} / ${p.total}` : "—";
  return el("tr", { class: "clickable", onclick: () => openDetail(info.run_id) }, [
    el("td", { text: "#" + info.run_id }),
    el("td", {}, statusPill(info.status)),
    el("td", { text: progress }),
    el("td", { text: r.mean_q != null ? fmtNum(r.mean_q) : "—" }),
    el("td", { text: r.share_c1 != null ? fmtNum(r.share_c1, 2) : "—" }),
    el("td", { text: (r.failed != null ? r.failed : (p.failed || 0)) }),
    el("td", { class: "muted", text: created }),
  ]);
}

function statusPill(status) {
  const kind = { done: "c1", error: "cx", cancelled: "cl", interrupted: "co",
                 running: "cl", pending: "" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

async function openDetail(expId) {
  openId = expId;
  $("detail-card").hidden = false;
  clearTimeout(detailTimer);
  await refreshDetail();
  $("detail-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function refreshDetail() {
  if (openId == null) return;
  let d;
  try { d = await api("/api/experiments/" + openId); }
  catch (e) { $("detail-summary").innerHTML =
    `<span class="notice">${e.message}</span>`; return; }

  const exp = d.experiment;
  $("detail-id").textContent = `#${exp.run_id} · ${exp.status}`;
  renderSummary(exp);
  renderItems(d.items);
  $("detail-config").textContent = JSON.stringify(exp.config, null, 2);

  const link = $("csv-link");
  link.hidden = !(exp.result && exp.result.total);
  link.href = `/api/experiments/${exp.run_id}/export.csv`;

  // Пока эксперимент идёт — обновляем детали.
  clearTimeout(detailTimer);
  if (RUNNING.has(exp.status)) detailTimer = setTimeout(refreshDetail, 1500);
}

function renderSummary(exp) {
  const p = exp.progress || {};
  const r = exp.result || {};
  const box = $("detail-summary");
  box.replaceChildren();

  const done = (r.processed != null ? r.processed : (p.processed || 0));
  const total = (r.total != null ? r.total : p.total) || 0;
  const pct = total ? Math.round(done / total * 100) : 0;
  box.append(el("div", { class: "kv" }, [
    kvItem("Прогресс", `${done} / ${total} (${pct}%)`),
    kvItem("Ошибок", String(r.failed != null ? r.failed : (p.failed || 0))),
    r.mean_q != null && kvItem("Средняя Q", fmtNum(r.mean_q)),
    r.share_c1 != null && kvItem("Доля c1", fmtNum(r.share_c1, 2)),
    p.current_publication && RUNNING.has(exp.status) &&
      kvItem("Текущий документ", "#" + p.current_publication),
  ].filter(Boolean)));

  if (r.by_class && Object.keys(r.by_class).length) {
    box.append(el("div", { class: "terms" }, Object.entries(r.by_class).map(
      ([cls, n]) => el("span", { class: "pill" }, [classPill(cls), " × " + n]))));
  }
  if (RUNNING.has(exp.status)) {
    box.append(el("p", { class: "muted" },
      [el("span", { class: "spinner" }), " выполняется…"]));
  }
}

function renderItems(items) {
  const tbody = $("items");
  if (!items.length) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "6", class: "muted",
      text: "документы ещё не обработаны" })));
    return;
  }
  tbody.replaceChildren(...items.map((it) => {
    const r = it.result || {};
    return el("tr", {}, [
      el("td", { text: "#" + it.run_id }),
      el("td", { text: it.publication_id != null ? "#" + it.publication_id : "—" }),
      el("td", {}, statusPill(it.status)),
      el("td", {}, classPill(r.class)),
      el("td", { text: r.q != null ? fmtNum(r.q) : "—" }),
      el("td", { class: "muted", text: it.error ? it.error.slice(0, 60) : "" }),
    ]);
  }));
}

init();
