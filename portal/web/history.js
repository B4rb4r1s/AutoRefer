// history.js — история прогонов из БД (бриф §4): таблица с фильтрами,
// клик по строке → детали (результат через общий renderResult + конфигурация).

const $ = (id) => document.getElementById(id);


async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  if (openLinkedHistoryRun("/history", showDetail)) return;
  refreshServices();
  setInterval(refreshServices, 10000);
  mountHistory({ list: $("rows"), status: $("msg"), refresh: $("reload"),
    filters: { kind: $("f-kind"), status: $("f-status") }, versionRows: rowFor });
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
