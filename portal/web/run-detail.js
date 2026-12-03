// Результат документного прогона с исходным текстом из корпуса.
function renderDocumentResult(container, run, renderSummary) {
  const result = el("div");
  renderSummary(result, run);
  if (run.publication_id == null && !["single", "experiment_item"].includes(run.kind)) {
    container.replaceChildren(result);
    return;
  }

  const original = el("section", { class: "run-original", "aria-label": "Оригинальный текст" }, [
    el("h3", { text: "Оригинальный текст" }),
  ]);
  const status = el("p", { class: "muted", role: "status" });
  original.append(status);
  container.replaceChildren(original, result);
  if (run.publication_id == null) {
    status.textContent = "Исходная публикация недоступна.";
    return;
  }
  status.textContent = "Загружаем оригинал…";
  loadRunOriginal(original, status, run.publication_id);
}

async function loadRunOriginal(original, status, publicationId) {
  try {
    const { title, text } = await api(`/api/data/publications/${publicationId}/text`);
    if (!text) {
      status.textContent = "Текст публикации отсутствует.";
      return;
    }

    const area = el("textarea", { readonly: "", rows: 5, "aria-label": "Оригинальный текст" });
    area.value = text;
    const resize = el("button", {
      type: "button", text: "Развернуть текст", "aria-expanded": "false",
      onclick: () => {
        const expanded = resize.getAttribute("aria-expanded") !== "true";
        area.style.height = "";
        area.rows = expanded ? 18 : 5;
        resize.textContent = expanded ? "Свернуть текст" : "Развернуть текст";
        resize.setAttribute("aria-expanded", String(expanded));
      },
    });
    status.remove();
    if (title) original.append(el("p", { class: "run-original-title", text: title }));
    original.append(area, resize);
  } catch (e) {
    status.textContent = e.message.startsWith("404:")
      ? "Исходная публикация недоступна."
      : "Не удалось загрузить оригинал — " + e.message;
  }
}
