// Представление результатов, общее для пользовательского запуска и истории.
const USER_RUN_STATUS = {
  pending: "Ожидает запуска",
  running: "Готовится реферат",
  done: "Готово",
  error: "Ошибка",
  cancelled: "Отменён",
  interrupted: "Прерван",
};
const USER_TERMINAL_STATUS = new Set(["done", "error", "cancelled", "interrupted"]);

function renderUserResult(container, run) {
  container.replaceChildren();
  const result = run.result || {};
  if (run.status !== "done") {
    container.append(el("p", { text: run.error || USER_RUN_STATUS[run.status] }));
    return;
  }
  const entries = result.aspects?.length ? result.aspects : [result];
  for (const entry of entries) {
    container.append(el("h3", { text: entry.aspect || "Реферат" }));
    if (!entry.summary) {
      container.append(el("p", { class: "muted", text: "Текст реферата отсутствует." }));
      continue;
    }
    const text = el("div", { class: "summary-text", text: entry.summary });
    const message = el("span", { class: "muted", role: "status" });
    const copy = el("button", { type: "button", text: "Копировать", onclick: async () => {
      try {
        await navigator.clipboard.writeText(entry.summary);
        message.textContent = "Реферат скопирован.";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(text);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        message.textContent = "Текст выделен. Нажмите Ctrl+C для копирования.";
      }
    } });
    container.append(text, el("div", { class: "row" }, [copy, message]));
    if (entry.class || entry.q != null) {
      const label = CLASS_INFO[entry.class]?.label ?? entry.class;
      const diagnosis = [label, entry.q == null ? null : "Q " + fmtNum(entry.q)].filter(Boolean);
      container.append(el("details", { class: "user-result-details" }, [
        el("summary", { text: "Оценка качества" }),
        el("p", { text: diagnosis.join(" · ") }),
        entry.encoder ? el("p", { text: [entry.profile_id, entry.encoder,
          entry.metrics?.sem == null ? null : "BERTScore-F1 " + fmtNum(entry.metrics.sem)]
          .filter(Boolean).join(" · ") }) : null,
      ]));
    }
  }
}
