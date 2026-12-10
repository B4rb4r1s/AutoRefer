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
  const params = new URLSearchParams();
  if ($("f-kind").value) params.set("kind", $("f-kind").value);
  if ($("f-status").value) params.set("status", $("f-status").value);
  const tbody = $("rows");
  try {
    const items = await api("/api/history/versions?" + params);
    if (request !== listRequest) return;
    $("msg").textContent = items.length ? "" : "Прогонов нет.";
    tbody.replaceChildren(...articleHistory(items, rowFor));
  } catch (e) {
    if (request !== listRequest) return;
    $("msg").textContent = "Не удалось загрузить историю — " + e.message;
    tbody.replaceChildren();
  }
}

function rowFor(info) {
  return historyRows(info, [
    el("td", { text: info.kind }),
    historyStatus(info),
    ...historyQuality(info),
    el("td", { text: info.publication_id != null ? "#" + info.publication_id : "—" }),
    historyCreated(info),
    versionParameters(info, true),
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
