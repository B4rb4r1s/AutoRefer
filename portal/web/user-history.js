const $ = (id) => document.getElementById(id);
let detailRequest = 0;
let detailTrigger = null;

async function loadHistory() {
  const status = $("user-history-status");
  const refresh = $("user-history-refresh");
  refresh.disabled = true;
  status.textContent = "Загружаем историю…";
  try {
    const { items } = await api("/api/runs?kind=single&limit=100");
    $("user-history-list").replaceChildren(...items.map(historyItem));
    status.textContent = items.length ? "" : "Одиночных прогонов пока нет.";
  } catch (e) {
    status.textContent = "Не удалось загрузить историю — " + e.message;
  } finally { refresh.disabled = false; }
}

function historyItem(run) {
  const created = new Date(run.created_at);
  const date = run.created_at && !Number.isNaN(created.getTime()) ? created.toLocaleString("ru-RU") : "";
  const button = el("button", {
    type: "button", text: `Открыть #${run.run_id}`,
    onclick: () => openHistoryRun(run.run_id, button),
  });
  return el("li", { class: "row user-heading" }, [
    el("div", {}, [
      el("strong", { text: USER_RUN_STATUS[run.status] || run.status }),
      date ? el("small", { class: "muted", text: " · " + date }) : null,
    ]),
    button,
  ]);
}

async function openHistoryRun(id, trigger) {
  const request = ++detailRequest;
  detailTrigger = trigger;
  const detail = $("user-history-detail");
  const title = $("user-history-title");
  const result = $("user-history-result");
  detail.hidden = false;
  title.textContent = `Прогон #${id}`;
  result.replaceChildren(el("p", { text: "Загружаем результат…" }));
  title.focus();
  try {
    const run = await api("/api/runs/" + id);
    if (request !== detailRequest) return;
    renderUserResult(result, run);
    const config = run.config || {};
    const length = config.theta0?.target_words;
    const budget = config.lang === "ru" && config.use_feedback ? config.t_max : null;
    const prompts = config.prompts || {};
    if (length || budget || prompts.system || prompts.user) {
      result.append(el("details", { class: "user-result-details" }, [
        el("summary", { text: "Параметры прогона" }),
        length ? el("p", { text: `Целевая длина — ${length} слов` }) : null,
        budget ? el("p", { text: `Бюджет итераций — ${budget}` }) : null,
        prompts.system ? el("p", { text: "Системный промпт" }) : null,
        prompts.system ? el("pre", { text: prompts.system }) : null,
        prompts.user ? el("p", { text: "Пользовательский промпт" }) : null,
        prompts.user ? el("pre", { text: prompts.user }) : null,
      ]));
    }
  } catch (e) {
    if (request === detailRequest)
      result.replaceChildren(el("p", { text: "Не удалось открыть прогон — " + e.message }));
  }
}

$("user-history-refresh").addEventListener("click", loadHistory);
$("user-history-close").addEventListener("click", () => {
  ++detailRequest;
  $("user-history-detail").hidden = true;
  (detailTrigger?.isConnected ? detailTrigger : $("user-history-refresh")).focus();
});
loadHistory();
