// common.js — общие помощники операторского интерфейса портала:
// шапка/индикаторы сервисов (§7 базово), палитра классов c1…c7, рендер
// результата прогона (переиспользуется на страницах «Новый прогон» и «История»).

const SERVICE_NAMES = { kwe: "KWE", kgs: "KGS", tsm: "TSM", db: "БД" };

// Классы диагноза c1…c7 — цвета и названия ЕДИНЫ с TSM (dashboard
// styling.CLASS_COLORS + q_kernel.CLASS_LABELS), чтобы совпадать с дашбордом.
const CLASS_INFO = {
  c1: { color: "#2ecc71", label: "целевая зона" },
  c2: { color: "#3498db", label: "избыточное копирование" },
  c3: { color: "#9b59b6", label: "семантическая неполнота" },
  c4: { color: "#f39c12", label: "лексическая неполнота" },
  c5: { color: "#e74d3c", label: "недостаточное сжатие" },
  c6: { color: "#008f8f", label: "избыточное сжатие" },
  c7: { color: "#95a5a6", label: "семантический выброс" },
};

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v != null) node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) {
    if (c != null) node.append(c.nodeType ? c : document.createTextNode(c));
  }
  return node;
}

function loadingIndicator(text) {
  return el("span", { class: "loading-indicator", role: "status", text });
}

function classPill(cls) {
  if (!cls) return el("span", { class: "muted", text: "—" });
  const info = CLASS_INFO[cls];
  if (!info) return el("span", { class: "pill", text: cls });
  return el("span", {
    class: "pill",
    style: `background: color-mix(in srgb, ${info.color} 22%, transparent);`
      + `color: ${info.color}; font-weight: 600`,
    title: info.label, text: cls,
  });
}

// Легенда классов c1…c7 (словесные описания + цвета TSM).
function renderClassLegend(container) {
  container.replaceChildren(...Object.entries(CLASS_INFO).map(([cls, info]) =>
    el("div", { style: "display:flex; gap:.5rem; align-items:center; margin:.25rem 0" },
      [classPill(cls), el("span", { text: info.label })])));
}

// Автомонтаж легенды на страницах, где есть контейнер #class-legend-body.
function mountClassLegend() {
  const box = document.getElementById("class-legend-body");
  if (box) renderClassLegend(box);
}

function fmtNum(x, digits = 3) {
  return (x == null || Number.isNaN(x)) ? "—" : Number(x).toFixed(digits);
}

async function api(path, opts) {
  const resp = await fetch(path, opts);
  let body = null;
  try { body = await resp.json(); } catch (_) { /* пусто */ }
  if (!resp.ok) {
    const detail = (body && body.detail) || resp.statusText;
    throw new Error(`${resp.status}: ${detail}`);
  }
  return body;
}

// ── Индикаторы сервисов и гейтинг (бриф §7) ──────────────────────────
// Сервис считается доступным при статусе ok или dummy; unavailable / error /
// not_configured — недоступен (операция, которой он нужен, блокируется).
function serviceUp(data, name) {
  const s = data && data[name];
  return !!s && (s.status === "ok" || s.status === "dummy");
}

// Страницы подписываются на изменения доступности (onServices) и включают/
// выключают свои операции — единый источник опроса, без дублирования.
const _serviceListeners = [];
function onServices(cb) { _serviceListeners.push(cb); }

async function refreshServices() {
  const box = document.getElementById("services");
  let data;
  try { data = await api("/api/services"); }
  catch (_) {
    if (box) box.innerHTML = '<span class="notice">портал недоступен</span>';
    return;
  }
  if (box) {
    box.replaceChildren(...Object.keys(SERVICE_NAMES).map((key) => {
      const s = data[key] || { status: "error" };
      const extra = s.latency_ms != null ? ` · ${s.latency_ms} мс` : "";
      return el("span", { class: "svc " + s.status, title: s.detail || "" }, [
        el("span", { class: "dot" }),
        el("b", { text: SERVICE_NAMES[key] }),
        el("span", { class: "st", text: s.status + extra }),
      ]);
    }));
  }
  for (const cb of _serviceListeners) {
    try { cb(data); } catch (e) { /* слушатель страницы не должен ронять опрос */ }
  }
  return data;
}

// ── Рендер результата прогона ─────────────────────────────────────────
// Форма result зависит от вида прогона: калибровка (profile_id), агрегат
// эксперимента (total без summary) или документный прогон (summary/class).

// Отображение результатов аспектных рефератов
function renderAspectResults(container, result) {
  const header = el("div", { style: "margin-bottom:1rem" }, [
    el("h3", { text: `Сгенерировано аспектных рефератов: ${result.aspects_count}` }),
    result.keywords && result.keywords.length > 0
      ? el("p", { class: "muted" }, [
          document.createTextNode("Ключевые термины: "),
          ...result.keywords.slice(0, 10).map((kw, i) => [
            i > 0 ? document.createTextNode(", ") : null,
            el("span", { class: "pill", text: kw.term,
              title: kw.score ? `вес: ${fmtNum(kw.score, 3)}` : "" })
          ]).flat().filter(Boolean)
        ])
      : null
  ].filter(Boolean));
  container.append(header);

  // Отобразить каждый аспектный реферат
  result.aspects.forEach((aspectResult, index) => {
    const aspectCard = el("div", {
      class: "card",
      style: "margin-bottom:1.5rem; padding:1.2rem; border-left:4px solid #1976d2"
    });

    const aspectHeader = el("div", { class: "row", style: "margin-bottom:.8rem" }, [
      el("h4", { text: `${index + 1}. ${aspectResult.aspect}`,
        style: "margin:0; color:#1976d2" }),
      aspectResult.class ? classPill(aspectResult.class) : null,
      aspectResult.q != null ? el("span", { class: "pill",
        text: `Q: ${fmtNum(aspectResult.q, 3)}` }) : null
    ].filter(Boolean));

    const summaryDiv = el("div", {
      class: "summary-text",
      text: aspectResult.summary || aspectResult.best_summary || "—",
      style: "margin-top:.6rem"
    });

    const metaInfo = el("div", { class: "muted", style: "margin-top:.6rem; font-size:.85rem" });
    const metaParts = [];
    if (aspectResult.selection_strategy) metaParts.push(aspectResult.selection_strategy);
    if (aspectResult.best_q != null) metaParts.push(`рекорд Q ${fmtNum(aspectResult.best_q)}`);
    if (aspectResult.iterations != null) metaParts.push(`итераций: ${aspectResult.iterations}`);
    if (aspectResult.stop_reason) metaParts.push(`причина остановки: ${aspectResult.stop_reason}`);
    if (aspectResult.abstract_id) metaParts.push(`ID реферата: #${aspectResult.abstract_id}`);
    if (metaParts.length > 0) {
      metaInfo.textContent = metaParts.join(" · ");
    }

    aspectCard.append(aspectHeader, summaryDiv);
    if (aspectResult.encoder) aspectCard.append(el("p", { class: "muted",
      text: [aspectResult.profile_id, aspectResult.encoder].filter(Boolean).join(" · ") }));
    if (metaParts.length > 0) aspectCard.append(metaInfo);

    // z-отклонения если есть
    if (aspectResult.z) {
      const zDiv = el("div", { class: "kv", style: "margin-top:.6rem" }, [
        kvItem("z (лекс/сем/сжат)",
          `${fmtNum(aspectResult.z.lex, 2)} / ${fmtNum(aspectResult.z.sem, 2)} / ${fmtNum(aspectResult.z.comp, 2)}`)
      ]);
      aspectCard.append(zDiv);
    }

    if (aspectResult.accounting) aspectCard.append(requestLog(aspectResult.accounting));
    container.append(aspectCard);
  });

  // Общая информация о прогоне
  if (result.timings) {
    const timingsDiv = el("details", { style: "margin-top:1rem" }, [
      el("summary", { class: "muted", text: "Тайминги" }),
      el("pre", { text: JSON.stringify(result.timings, null, 2),
        style: "font-size:.8rem; margin-top:.4rem" })
    ]);
    container.append(timingsDiv);
  }
}


function requestLog(report) {
  const box = el("details", {}, el("summary", {
    text: `Журнал запросов · генерация ${report.generation_requests ?? "—"} · служебные ${report.service_requests ?? "—"}`,
  }));
  const items = [
    kvItem("Базовый seed", report.seed_base), kvItem("Повтор", report.repeat),
    kvItem("Лимит", report.request_limit),
    kvItem("Обращения к кэшу контекста", report.context_cache_hits),
  ];
  if (report.unsupported_parameters?.length)
    items.push(kvItem("Не поддерживаются", report.unsupported_parameters.join(", ")));
  box.append(el("div", { class: "kv" }, items));
  const headings = ["№", "Шаг", "Причина", "Seed", "Секунды", "Вход", "Выход", "Доступно", "Кэш", "Результат"];
  const rows = (report.attempts || []).map(a => el("tr", {}, [
    a.attempt, a.iteration, a.reason, a.seed, fmtNum(a.seconds, 2),
    a.prompt_tokens, a.completion_tokens, a.available_tokens,
    a.cache_hit == null ? null : a.cache_hit ? "да" : "нет",
    a.rejected || a.error || a.finish_reason || a.status,
  ].map(text => el("td", { text: text ?? "—" }))));
  if (rows.length) box.append(el("div", {class: "history-table"}, el("table", {}, [
    el("thead", {}, el("tr", {}, headings.map(text => el("th", {text})))),
    el("tbody", {}, rows),
  ])));
  box.append(el("details", {}, [el("summary", {text: "Параметры, версии и служебные запросы"}),
    el("pre", {text: JSON.stringify(report, null, 2)})]));
  return box;
}

function renderResult(container, info) {
  container.replaceChildren();
  const r = info.result || {};

  if (info.status === "error") {
    container.append(el("p", { class: "notice", text: "Ошибка: " + (info.error || "—") }));
  }
  if (info.kind === "calibration" && r.profile_id != null) { renderCalibrationResult(container, r); return; }
  if (r.total != null && r.summary == null) {
    renderExperimentResult(container, r); return;
  }
  // Аспектные рефераты
  if (r.aspects && r.aspects.length > 0) {
    renderAspectResults(container, r);
    return;
  }
  if (r.summary) {
    container.append(el("h3", { text: "Реферат" }),
      el("div", { class: "summary-text", text: r.summary }));
  }

  const kv = el("div", { class: "kv" }, [
    kvItem("Класс", classPill(r.class)),
    kvItem("Q выдачи", fmtNum(r.q)),
    r.selected_iteration != null && kvItem("Шаг выдачи", r.selected_iteration),
    r.best_q != null && kvItem("Рекорд Q", fmtNum(r.best_q)),
    r.best_iteration != null && r.best_q != null && kvItem("Шаг рекорда", r.best_iteration),
    r.selection_strategy && kvItem("Отбор", r.selection_strategy),
    r.policy_version && kvItem("Политика", r.policy_version),
    r.last_class && kvItem("Последний класс", classPill(r.last_class)),
    r.ever_reached_target != null && kvItem("Был c1", r.ever_reached_target ? "да" : "нет"),
    r.accounting && kvItem("Запросов генерации", String(r.accounting.generation_requests)),
    r.z && kvItem("z (лекс/сем/сжат)",
      `${fmtNum(r.z.lex, 2)} / ${fmtNum(r.z.sem, 2)} / ${fmtNum(r.z.comp, 2)}`),
    r.model && kvItem("Модель", r.model),
    r.encoder && kvItem("Энкодер TSM", r.encoder),
    r.profile_id && kvItem("Профиль TSM", r.profile_id),
    r.metrics?.sem != null && kvItem("BERTScore-F1", fmtNum(r.metrics.sem)),
    r.iterations != null && kvItem("Итераций", String(r.iterations)),
    r.stop_reason && kvItem("Останов", r.stop_reason),
    r.abstract_id != null && kvItem("abstract_id", String(r.abstract_id)),
  ].filter(Boolean));
  container.append(kv);

  if (r.accounting) container.append(requestLog(r.accounting));
  if (r.timings) {
    const t = r.timings;
    const parts = Object.entries(t).map(([k, v]) => `${k}=${fmtNum(v)}`).join("  ");
    container.append(el("p", { class: "muted", text: "Тайминги, с: " + parts }));
  }

  if (r.keywords && r.keywords.length) {
    container.append(el("h3", { text: `Ключевые термины (${r.keywords.length})` }),
      el("div", { class: "terms" }, r.keywords.map((k) =>
        el("span", { class: "pill", title: "score " + fmtNum(k.score),
                     text: k.term }))));
  }

  if (r.trajectory && r.trajectory.length) {
    container.append(el("h3", { text: "Траектория итераций" }),
      el("p", { class: "muted", text: "Кликните строку, чтобы прочитать "
        + "сгенерированный на итерации текст (в т.ч. неудачных)." }),
      trajectoryTable(r.trajectory, r.trajectory_file, r.selected_iteration ?? r.best_iteration));
  }
}

function renderCalibrationResult(container, r) {
  container.append(el("h3", { text: "Профиль калибровки" }));
  container.append(el("div", { class: "kv" }, [
    kvItem("profile_id", r.profile_id),
    r.corpus_size != null && kvItem("Размер выборки", String(r.corpus_size)),
    r.outliers_removed != null && kvItem("Отсеяно (3σ)", String(r.outliers_removed)),
    r.method && kvItem("Метод", r.method),
  ].filter(Boolean)));
  if (r.normality_p && Object.keys(r.normality_p).length) {
    const parts = Object.entries(r.normality_p)
      .map(([k, v]) => `${k}=${fmtNum(v)}`).join("  ");
    container.append(el("p", { class: "muted", text: "Нормальность (p): " + parts }));
  }
}

function renderExperimentResult(container, r) {
  container.append(el("div", { class: "kv" }, [
    kvItem("Обработано", `${r.processed ?? 0} / ${r.total ?? 0}`),
    kvItem("Ошибок", String(r.failed ?? 0)),
    r.mean_q != null && kvItem("Средняя Q", fmtNum(r.mean_q)),
    r.share_c1 != null && kvItem("Доля c1", fmtNum(r.share_c1, 2)),
  ].filter(Boolean)));
  if (r.by_class && Object.keys(r.by_class).length) {
    container.append(el("div", { class: "terms" }, Object.entries(r.by_class).map(
      ([cls, n]) => el("span", { class: "pill" }, [classPill(cls), " × " + n]))));
  }
  if (r.csv) container.append(el("p", { class: "muted", text: "CSV: " + r.csv }));
}

function kvItem(label, value) {
  return el("div", {}, [el("b", { text: label }),
    value && value.nodeType ? value : document.createTextNode(value ?? "—")]);
}

// Строка-подпись итерации: z-отклонения по осям, параметры θ, тайминги.
function iterationMeta(rec) {
  const z = rec.z || {};
  const t = rec.theta || {};
  const zLine = "z: лекс " + fmtNum(z.lex, 2) + " · сем " + fmtNum(z.sem, 2)
    + " · сжат " + fmtNum(z.comp, 2);
  const theta = [
    t.instruction && "ι=" + t.instruction,
    t.fmt && "f=" + t.fmt,
    t.k != null && "k=" + t.k,
    t.temperature != null && "τ=" + t.temperature,
    t.target_words != null && "s=" + t.target_words,
  ].filter(Boolean).join(", ");
  const timings = (rec.gen_seconds != null || rec.diag_seconds != null)
    ? `ген ${fmtNum(rec.gen_seconds, 2)}с / диаг ${fmtNum(rec.diag_seconds, 2)}с`
    : "";
  const parts = [zLine, theta && "θ: " + theta, timings,
    rec.theta_changed != null && (rec.theta_changed ? "θ изменена" : "θ прежняя"),
    rec.request_changed != null && (rec.request_changed ? "запрос изменён" : "запрос прежний"),
  ].filter(Boolean);
  return el("div", { class: "muted",
    style: "font-size:.82rem; margin-bottom:.3rem" }, parts.join("   ·   "));
}

function trajectoryTable(traj, file, bestIteration) {
  const head = el("tr", {}, ["", "#", "класс", "Q", "действие", "сек", ""].map((h) =>
    el("th", { text: h })));
  const body = el("tbody", {});
  for (const rec of traj) {
    const hasText = !!(rec.summary_text && rec.summary_text.trim());
    const isBest = bestIteration != null && rec.iteration === bestIteration;

    // Скрытая строка-раскрытие: z-отклонения, параметры θ, тайминги и текст
    // итерации (в т.ч. неудачной).
    const detail = el("tr", { hidden: true }, el("td", { colspan: "7" },
      [iterationMeta(rec),
       el("div", { class: "summary-text",
         text: rec.summary_text || "(пустой ответ на этой итерации)" })]));
    const caret = el("td", { class: "muted", text: hasText ? "▶" : "" });
    const row = el("tr", {
      class: hasText ? "clickable" : "",
      onclick: () => {
        if (!hasText) return;
        detail.hidden = !detail.hidden;
        caret.textContent = detail.hidden ? "▶" : "▼";
      },
    }, [
      caret,
      el("td", { text: rec.iteration }),
      el("td", {}, classPill(rec.class)),
      el("td", { text: fmtNum(rec.q) }),
      el("td", { text: rec.action || "—" }),
      el("td", { text: fmtNum(rec.seconds, 2) }),
      el("td", {}, isBest
        ? el("span", { class: "pill", title: "выданный реферат",
            style: "color: var(--ok); font-weight:600", text: "r*" })
        : null),
    ]);
    body.append(row, detail);
  }
  const table = el("table", {}, [el("thead", {}, head), body]);
  const wrap = el("div", {}, [table]);
  if (file) wrap.append(el("p", { class: "muted", text: "Траектория (H): " + file }));
  return wrap;
}

// Скрипты подключены в конце body — DOM уже разобран.
mountClassLegend();

function encoderWarning(encoder, configured) {
  return encoder && configured && encoder !== configured ? "отличается от энкодера сервиса" : "";
}

function profileEncoderLabel(p) {
  return [p.encoder, encoderWarning(p.encoder, p.configured_encoder)].filter(Boolean).join(" · ");
}

function missingEncoderText(state) {
  return state.missing_encoders?.length ? "Нет локально: " + state.missing_encoders.join(", ") + "." : "";
}
