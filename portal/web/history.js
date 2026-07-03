// history.js — история прогонов из БД (бриф §4): таблица с фильтрами,
// клик по строке → детали (результат через общий renderResult + конфигурация).

const $ = (id) => document.getElementById(id);

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  refreshServices();
  setInterval(refreshServices, 10000);

  $("reload").addEventListener("click", loadRuns);
  $("f-kind").addEventListener("change", loadRuns);
  $("f-status").addEventListener("change", loadRuns);
  loadRuns();
}

async function loadRuns() {
  const params = new URLSearchParams({ limit: "100" });
  if ($("f-kind").value) params.set("kind", $("f-kind").value);
  if ($("f-status").value) params.set("status", $("f-status").value);
  const tbody = $("rows");
  try {
    const d = await api("/api/runs?" + params);
    $("msg").textContent = "";
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "muted",
        text: "прогонов нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(rowFor));
  } catch (e) {
    $("msg").textContent = e.message;
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "notice",
      text: "не удалось загрузить: " + e.message })));
  }
}

function rowFor(info) {
  const r = info.result || {};
  const created = (info.created_at || "").replace("T", " ").slice(0, 19);
  const tr = el("tr", { class: "clickable", onclick: () => showDetail(info) }, [
    el("td", { text: "#" + info.run_id }),
    el("td", { text: info.kind }),
    el("td", {}, statusPill(info.status)),
    el("td", {}, classPill(r.class)),
    el("td", { text: r.q != null ? fmtNum(r.q) : "—" }),
    el("td", { text: info.publication_id != null ? "#" + info.publication_id : "—" }),
    el("td", { class: "muted", text: created }),
  ]);
  return tr;
}

function statusPill(status) {
  const kind = { done: "c1", error: "cx", cancelled: "cl", interrupted: "co" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

function showDetail(info) {
  $("detail-card").hidden = false;
  $("detail-id").textContent = `#${info.run_id} · ${info.kind} · ${info.status}`;
  renderResult($("detail"), info);
  $("detail-config").textContent = JSON.stringify(info.config, null, 2);
  $("detail-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

init();
