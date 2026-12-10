const $ = (id) => document.getElementById(id);

async function loadHistory() {
  const status = $("user-history-status");
  const refresh = $("user-history-refresh");
  refresh.disabled = true;
  status.textContent = "Загружаем историю…";
  try {
    const items = await api("/api/history/versions?kind=single");
    $("user-history-list").replaceChildren(...articleHistory(items, historyItem));
    status.textContent = items.length ? "" : "Одиночных прогонов пока нет.";
  } catch (e) {
    status.textContent = "Не удалось загрузить историю — " + e.message;
  } finally { refresh.disabled = false; }
}

function historyItem(run) {
  return historyRows(run, [
    historyStatus(run, USER_RUN_STATUS[run.status]),
    ...historyQuality(run),
    historyCreated(run),
    versionParameters(run),
  ], showHistoryResult);
}

function showHistoryResult(container, run) {
  renderDocumentResult(container, run, renderUserResult);
  const config = run.config || {};
  const length = config.theta0?.target_words;
  const temperature = config.theta0?.temperature;
  const budget = config.lang === "ru" && config.use_feedback ? config.t_max : null;
  const prompts = config.prompts || {};
  if (!length && temperature == null && !budget && !prompts.system && !prompts.user) return;

  container.append(el("details", { class: "user-result-details" }, [
    el("summary", { text: "Параметры прогона" }),
    length ? el("p", { text: `Целевая длина — ${length} слов` }) : null,
    temperature != null ? el("p", { text: `Начальная температура — ${Number(temperature).toLocaleString("ru-RU")}` }) : null,
    budget ? el("p", { text: `Бюджет итераций — ${budget}` }) : null,
    prompts.system ? el("p", { text: "Системный промпт" }) : null,
    prompts.system ? el("pre", { text: prompts.system }) : null,
    prompts.user ? el("p", { text: "Пользовательский промпт" }) : null,
    prompts.user ? el("pre", { text: prompts.user }) : null,
  ]));
}

if (!openLinkedHistoryRun("/user/history", showHistoryResult)) {
  $("user-history-refresh").addEventListener("click", loadHistory);
  loadHistory();
}
