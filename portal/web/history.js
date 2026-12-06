// history.js — история прогонов из БД (бриф §4): таблица с фильтрами,
// клик по строке → детали (результат через общий renderResult + конфигурация).

const $ = (id) => document.getElementById(id);
const focusedRun = new URLSearchParams(location.search).get("run");
let listRequest = 0;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  if (focusedRun && /^[0-9]+$/.test(focusedRun)) {
    showLinkedRun(focusedRun);
    return;
  }
  refreshServices();
  setInterval(refreshServices, 10000);
  $("reload").addEventListener("click", loadRuns);
  $("f-kind").addEventListener("change", loadRuns);
  $("f-status").addEventListener("change", loadRuns);
  loadRuns();
}

async function showLinkedRun(runId) {
  const content = el("section", { class: "card" },
    el("p", { class: "muted", role: "status", text: "Загружаем результат…" }));
  const main = document.querySelector("main");
  main.replaceChildren(
    el("a", { href: "/history", text: "← К истории прогонов" }),
    el("h2", { text: "Прогон #" + runId }),
    content,
  );
  try {
    showDetail(content, await api("/api/runs/" + runId));
  } catch (error) {
    content.replaceChildren(el("p", { class: "notice", role: "status",
      text: "Не удалось открыть прогон. " + error.message }));
  }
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
