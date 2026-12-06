// Общие колонки и раскрытие строки для обеих страниц истории.
function openLinkedHistoryRun(historyPath, renderDetail) {
  const runId = new URLSearchParams(location.search).get("run");
  if (!runId || !/^[0-9]+$/.test(runId)) return false;
  showLinkedRun(runId, historyPath, renderDetail);
  return true;
}

async function showLinkedRun(runId, historyPath, renderDetail) {
  const content = el("section", { class: "card" },
    el("p", { class: "muted", role: "status", text: "Загружаем результат…" }));
  document.querySelector("main").replaceChildren(
    el("a", { href: historyPath, text: "← К истории прогонов" }),
    el("h2", { text: "Прогон #" + runId }),
    content,
  );
  try {
    renderDetail(content, await api("/api/runs/" + runId));
  } catch (error) {
    content.replaceChildren(el("p", { class: "notice", role: "status",
      text: "Не удалось открыть прогон. " + error.message }));
  }
}

function historyRows(run, cells, renderDetail) {
  const content = el("div", { id: `run-detail-${run.run_id}` });
  const detail = el("tr", { class: "history-detail", hidden: "" },
    el("td", { colspan: cells.length + 1 }, content));
  const toggle = el("button", {
    class: "history-toggle", type: "button", text: "#" + run.run_id,
    "aria-expanded": "false", "aria-controls": content.id,
    "aria-label": `Прогон #${run.run_id}, подробности`,
    onclick: toggleDetail,
  });
  const row = el("tr", { class: "clickable", onclick: (event) => {
    if (!toggle.contains(event.target)) {
      toggle.focus({ preventScroll: true });
      toggleDetail();
    }
  } }, [el("td", {}, toggle), ...cells]);
  let loading = false;
  let complete = false;

  async function toggleDetail() {
    const opening = detail.hidden;
    detail.hidden = !opening;
    toggle.setAttribute("aria-expanded", String(opening));
    if (!opening || loading || complete) return;

    loading = true;
    content.replaceChildren(el("p", { class: "muted", role: "status", text: "Загружаем результат…" }));
    try {
      const current = await api("/api/runs/" + run.run_id);
      if (!content.isConnected) return;
      renderDetail(content, current);
      complete = !["pending", "running"].includes(current.status);
    } catch (e) {
      content.replaceChildren(el("p", { class: "notice", role: "status",
        text: "Не удалось открыть прогон — " + e.message }));
    } finally { loading = false; }
  }
  return [row, detail];
}

function historyStatus(run, label = run.status) {
  const kind = { done: "c1", error: "cx", cancelled: "cl", interrupted: "co" }[run.status] || "";
  return el("td", {}, el("span", { class: "pill " + kind, text: label }));
}

function historyQuality(run) {
  const result = run.result || {};
  const entries = result.aspects?.length ? result.aspects : [result];
  return [
    el("td", {}, entries.map((entry) =>
      el("div", { class: "history-quality", title: entry.aspect }, classPill(entry.class)))),
    el("td", {}, entries.map((entry) =>
      el("div", { class: "history-quality", title: entry.aspect, text: fmtNum(entry.q) }))),
  ];
}

function historyCreated(run) {
  return el("td", { class: "muted" }, run.created_at
    ? el("time", { datetime: run.created_at, text: run.created_at.replace("T", " ").slice(0, 19) })
    : "—");
}
