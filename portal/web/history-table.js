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

function versionParameters(run, developer = false) {
  const values = (run.result?.aspects || []).map(entry => entry.aspect).filter(Boolean);
  if (run.target_words) values.push(run.target_words + " слов");
  if (developer && run.model) values.push(run.model);
  return el("td", { text: values.join(" · ") || "—" });
}

function articleHistory(items, versionRows) {
  const groups = new Map();
  for (const run of items) {
    let key = "run-" + run.run_id;
    if (["single", "experiment_item"].includes(run.kind) && run.publication_id != null) {
      key = run.text_hash ? "text-" + run.text_hash : "publication-" + run.publication_id;
    }
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(run);
  }
  return Array.from(groups.values(), versions => {
    const newest = versions[0];
    const ready = versions.filter(run => run.status === "done" && run.has_summary);
    const output = el("div", { class: "version-output" });
    const details = el("details", {}, el("summary", { text: "Все версии (" + versions.length + ")" }));
    details.addEventListener("toggle", () => {
      if (!details.open || details.querySelector("table")) return;
      const table = document.getElementById("version-table").content.cloneNode(true);
      table.querySelector("tbody").append(...versions.flatMap(versionRows));
      details.append(table);
    });
    const status = USER_RUN_STATUS[newest.status] || newest.status;
    const date = newest.created_at?.replace("T", " ").slice(0, 16);
    const actions = el("div", { class: "row" });
    if (ready.length) {
      actions.append(el("button", { type: "button", text: "Открыть последний реферат",
        onclick: async () => {
          const content = el("div", { role: "region", "aria-label": "Последний готовый реферат" });
          output.replaceChildren(content);
          content.textContent = "Загружаем реферат…";
          try {
            renderUserResult(content, await api("/api/runs/" + ready[0].run_id));
          } catch (error) {
            content.textContent = "Не удалось открыть реферат — " + error.message;
          }
        } }));
    }
    if (ready.length >= 2) {
      actions.append(el("button", { type: "button", text: "Сравнить с предыдущей",
        onclick: () => compareVersions(output, ready) }));
    }
    return el("section", { class: "card article-versions" }, [
      el("h3", { text: newest.title || (newest.publication_id != null
        ? "Публикация #" + newest.publication_id : newest.kind + " · #" + newest.run_id) }),
      el("p", { class: "muted", text: [date, status].filter(Boolean).join(" · ") }),
      actions, output, details,
    ]);
  });
}

function compareVersions(output, ready) {
  const selectors = ["Первая версия", "Вторая версия"].map((label, index) => {
    const select = el("select", { "aria-label": label }, ready.map(run =>
      el("option", { value: run.run_id, text: "#" + run.run_id + " · " +
        (run.created_at || "").replace("T", " ").slice(0, 16) })));
    select.selectedIndex = index;
    select.addEventListener("change", render);
    return select;
  });
  const result = el("div");
  let request = 0;
  async function render() {
    const token = ++request;
    const ids = selectors.map(select => select.value);
    if (ids[0] === ids[1]) {
      result.replaceChildren(el("p", { role: "status", text: "Выберите две разные версии." }));
      return;
    }
    result.replaceChildren(el("p", { role: "status", text: "Загружаем рефераты…" }));
    try {
      const runs = await Promise.all(ids.map(id => api("/api/runs/" + id)));
      if (token !== request) return;
      const columns = runs.map(run => {
        const summary = el("div");
        renderUserResult(summary, run);
        return el("section", {}, [el("h4", { text: "Прогон #" + run.run_id }), summary]);
      });
      const changes = el("dl");
      function diff(left, right, path) {
        const object = value => value && typeof value === "object" && !Array.isArray(value);
        if ((object(left) || left == null) && (object(right) || right == null) &&
            (object(left) || object(right))) {
          for (const key of new Set([...Object.keys(left || {}), ...Object.keys(right || {})])) {
            diff(left?.[key], right?.[key], path ? path + "." + key : key);
          }
        } else if (JSON.stringify(left) !== JSON.stringify(right)) {
          const format = value => value == null ? "—" : typeof value === "string" ? value : JSON.stringify(value);
          changes.append(el("dt", { text: path }), el("dd", { text: format(left) + " → " + format(right) }));
        }
      }
      diff(runs[0].config, runs[1].config, "");
      result.replaceChildren(el("div", { class: "version-columns" }, columns),
        el("h4", { text: "Различия в настройках" }),
        changes.childElementCount ? changes : el("p", { text: "Настройки совпадают." }));
    } catch (error) {
      if (token === request) result.replaceChildren(el("p", { role: "status", text: error.message }));
    }
  }
  output.replaceChildren(el("div", { class: "row" }, [
    ...selectors.map((select, i) => el("label", {}, [i ? "Вторая версия" : "Первая версия", select])),
    el("button", { type: "button", text: "Закрыть сравнение", onclick: () => output.replaceChildren() }),
  ]), result);
  render();
}
