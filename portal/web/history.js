// history.js — история прогонов из БД (бриф §4): таблица с фильтрами,
// клик по строке → детали (результат через общий renderResult + конфигурация).

const $ = (id) => document.getElementById(id);
let listRequest = 0;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  if (openLinkedHistoryRun("/history", showDetail)) return;
  refreshServices();
  setInterval(refreshServices, 10000);
  $("reload").addEventListener("click", loadRuns);
  $("f-kind").addEventListener("change", loadRuns);
  $("f-status").addEventListener("change", loadRuns);
  loadRuns();
}

async function loadRuns() {
  const request = ++listRequest;
  const params = new URLSearchParams({ limit: "100" });
  if ($("f-kind").value) params.set("kind", $("f-kind").value);
  if ($("f-status").value) params.set("status", $("f-status").value);
  const tbody = $("rows");
  try {
    const d = await api("/api/runs?" + params);
    if (request !== listRequest) return;
    $("msg").textContent = "";
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "muted",
        text: "прогонов нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.flatMap(rowFor));
  } catch (e) {
    if (request !== listRequest) return;
    $("msg").textContent = e.message;
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "notice",
      text: "не удалось загрузить: " + e.message })));
  }
}

function rowFor(info) {
  return historyRows(info, [
    el("td", { text: info.kind }),
    historyStatus(info),
    ...historyQuality(info),
    el("td", { text: info.publication_id != null ? "#" + info.publication_id : "—" }),
    historyCreated(info),
  ], showDetail);
}

function showDetail(container, info) {
  renderDocumentResult(container, info, renderResult);
  container.append(el("details", { class: "history-settings" }, [
    el("summary", { class: "muted", text: "Конфигурация (провенанс)" }),
    el("pre", { text: JSON.stringify(info.config, null, 2) }),
  ]));
}

init();
