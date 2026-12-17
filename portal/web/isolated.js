"use strict";

const $ = id => document.getElementById(id);
const revisions = new Map();
let mode = "compare";
let loading = 0;
let stopping = false;
let runNumber = 0;
const urls = {};
const labels = {
  valid: "По схеме", missing_field: "Нет поля", extra_field: "Лишнее поле",
  wrong_type: "Ошибка типа", invalid_json: "Неверный JSON", transport_error: "Ошибка запроса",
  constant: "Постоянный запрос", reached_target: "Достигнут c1", stagnation: "Стагнация Q",
  q_early_stop: "Порог Q", unchanged_request: "Запрос прежний", stuck_theta: "Параметры прежние",
  t_max_reached: "Предел итераций", budget: "Бюджет исчерпан", no_feasible_action: "Нет действий",
};

function selectMode(next) {
  mode = next;
  for (const id of ["json", "compare"]) {
    $(id).disabled = $(id).hidden = id !== mode;
    $(id + "-tab").setAttribute("aria-pressed", String(id === mode));
    $(id + "-tab").classList.toggle("on", id === mode);
  }
  $("start").textContent = mode === "json" ? "Запустить пилот" : "Запустить сравнение";
  estimate();
  loadOptions();
}

function taskLines() {
  return $("tasks").value.split(/\r?\n/).filter(line => line.trim());
}

function estimate() {
  const b = Number($("branch-budget").value);
  const count = taskLines().length;
  $("estimate").textContent = mode === "json"
    ? `Заданий — ${count} из 50 · до ${count * Number($("task-budget").value)} запросов`
    : `3 × ${b} по ветвям · ${3*b-2} отправок · экономия 2`;
}

async function loadOptions() {
  const id = ++loading;
  const backend = $("provider").value;
  const test = backend === "dummy";
  const model = $("model"), profile = $("profile");
  const oldModel = model.value, oldProfile = profile.value;
  $("start").disabled = true;
  $("load-status").textContent = "";
  $("provider-note").textContent = test
    ? "Заглушка проверяет работу интерфейса без языковой модели. Результаты не подходят для оценки качества."
    : backend === "openrouter" ? "Тексты запросов будут переданы внешнему провайдеру OpenRouter."
    : "Запросы поступят в настроенный сервис Ollama.";
  if (test) {
    model.replaceChildren(new Option("Заглушка", "dummy"));
    profile.replaceChildren(new Option("Заглушка", "dummy"));
  } else {
    model.replaceChildren(new Option("Загрузка…", ""));
    profile.replaceChildren(new Option("Загрузка…", ""));
    try {
      const [response, profiles] = await Promise.all([
        api("/api/kgs/models?backend=" + backend), mode === "compare" ? api("/api/profiles") : [],
      ]);
      if (id !== loading) return;
      const models = response.models.filter(m => m.backend === backend);
      model.replaceChildren(...models.map(m => new Option(m.id, m.id)));
      if (!models.length) throw Error("Нет доступных моделей. Проверьте настройки KGS.");
      const preferred = models.some(m => m.id === oldModel) ? oldModel : response.default;
      if (models.some(m => m.id === preferred)) model.value = preferred;
      if (mode === "compare") {
        const available = profiles.filter(p => p.encoder_local !== false);
        for (const p of available) {
          if (!revisions.has(p.profile_id)) revisions.set(p.profile_id, p.profile_revision);
        }
        profile.replaceChildren(...available.map(p => el("option", {
          text: [p.profile_id, profileEncoderLabel(p)].filter(Boolean).join(" · "), value: p.profile_id,
          "data-encoder": p.encoder, "data-revision": revisions.get(p.profile_id),
        })));
        if (!available.length) throw Error("Нет профилей с локальным энкодером TSM.");
        const chosen = available.find(p => p.profile_id === oldProfile) || available.find(p => p.is_default);
        if (chosen) profile.value = chosen.profile_id;
      }
    } catch (e) {
      if (id === loading) $("load-status").textContent = e.message;
      return;
    }
  }
  $("start").disabled = false;
}

function readTasks() {
  const lines = taskLines();
  if (!lines.length || lines.length > 50) throw Error("Укажите от 1 до 50 заданий.");
  const ids = new Set();
  return lines.map((line, i) => {
    let task;
    try { task = JSON.parse(line); }
    catch { throw Error(`Строка ${i+1} содержит некорректный JSON.`); }
    if (!task || Object.keys(task).sort().join() !== "description,id,instruction,parameters"
        || typeof task.id !== "string" || !task.id.trim() || ids.has(task.id))
      throw Error(`Строка ${i+1} не является открытым заданием с уникальным id. Используйте public.jsonl.`);
    ids.add(task.id);
    return task;
  });
}

function post(operation, data) {
  return api("/api/isolated/" + operation, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  });
}

function setDownload(filename, contents, opts, manifest) {
  function attach(id, name, data) {
    if (urls[id]) URL.revokeObjectURL(urls[id]);
    const button = $(id);
    button.hidden = !data;
    if (!data) return;
    urls[id] = URL.createObjectURL(new Blob([data], {type: "application/octet-stream"}));
    button.onclick = () => el("a", {href: urls[id], download: name}).click();
  }
  $("download-run").textContent = `Выгрузка запуска №${runNumber} · ${opts.backend} / ${opts.model} · повтор ${opts.repeat}`;
  $("download").textContent = "Скачать " + filename;
  attach("download", filename, contents);
  attach("manifest", filename + ".manifest.json", manifest && JSON.stringify(manifest, null, 2));
}

function table(headers, rows) {
  return el("div", {class: "history-table"}, el("table", {}, [
    el("thead", {}, el("tr", {}, headers.map(text => el("th", {text})))),
    el("tbody", {}, rows.map(row => el("tr", {}, row.map(v => el("td", {}, v ?? "—"))))),
  ]));
}

function renderComparison(data) {
  const panel = $("results");
  const slice = el("select", { "aria-label": "Срез по бюджету" },
    Object.keys(data.slices).map(key => new Option(key, key)));
  slice.value = String(data.budget);
  const rule = el("select", {"aria-label": "Показать отбор"},
    Object.keys(data.selections).map(key => new Option(key, key)));
  rule.value = data.selection_strategy;
  const output = el("div");
  const first = data.branches.BON.accounting.attempts[0];
  const diagnostic = data.diagnostic_backend === "dummy" ? "диагностика на заглушке" : first.profile_id;
  panel.replaceChildren(el("h2", {text: "Сравнение ветвей"}),
    el("p", {text: [first.backend, first.model, diagnostic, data.policy_version,
      data.version, "исходный отбор " + data.selection_strategy].join(" · ")}),
    el("div", {class: "kv"}, [kvItem("Начислено", data.charged), kvItem("Фактически", data.physical),
      kvItem("Сэкономлено", data.saved), kvItem("Служебных", data.services)]),
    el("div", {class: "row"}, [
      el("label", {}, ["Срез по бюджету на ветвь", slice]),
      el("label", {}, ["Показать отбор", rule]),
    ]), output);
  function show() {
    const b = Number(slice.value);
    const cost = data.slice_costs[b];
    const rows = [], sections = [];
    for (const [name, selected] of Object.entries(data.selections[rule.value][b])) {
      const branch = data.branches[name];
      const traj = branch.trajectory.slice(0, b);
      const record = traj[selected.iteration];
      const frozen = branch.frozen_at != null && branch.frozen_at < b;
      const reason = frozen ? `№${branch.frozen_at} · ${labels[branch.stop] || branch.stop}` : "—";
      const scores = traj.map(r => r.q).filter(q => q != null);
      rows.push([name, selected.iteration, fmtNum(selected.q), classPill(record?.class),
        fmtNum(scores.length ? Math.max(...scores) : null), traj.some(r => r.class === "c1") ? "да" : "нет",
        selected.invalid, reason]);
      const log = branch.accounting;
      const services = log.services.filter(row => row.iteration < b);
      sections.push(el("section", {class: "card"}, [
        el("h3", {text: name}),
        el("div", {class: "summary-text", text: record?.summary_text || "Нет оценённого кандидата"}),
        el("details", {}, [el("summary", {text: "Траектория и действия"}),
          trajectoryTable(traj, null, selected.iteration)]),
        requestLog({...log, attempts: log.attempts.slice(0, b), services,
                    generation_requests: b, service_requests: services.length}),
      ]));
    }
    output.replaceChildren(el("p", {text: `Срез на ${b} · ${cost.physical} физических отправок. Новых запросов нет. Нумерация шагов с нуля.`}),
      table(["Ветвь","Шаг","Q выдачи","Класс","Рекорд Q","Был c1","Ошибок","Заморозка"], rows), ...sections);
  }
  slice.onchange = rule.onchange = show;
  show();
}

async function runPilot(opts, tasks) {
  const {manifest} = await post("validate", {tasks, options: opts});
  const completed = [];
  const panel = $("results");
  $("stop").hidden = tasks.length < 2;
  let valid = 0, requests = 0;
  for (const task of tasks) {
    if (stopping) break;
    $("status").textContent = `Выполняется задание ${completed.length + 1} из ${tasks.length}…`;
    const result = await post("json", {...opts, task});
    if (!completed.length) panel.replaceChildren(el("h2", {text: "Пилот JSON"}), el("p", {text:
    [opts.backend, opts.model, opts.selection_strategy, "Нумерация шагов с нуля"].join(" · ")}));
    completed.push(result);
    setDownload("answers.jsonl", completed.map(r => JSON.stringify(r)).join("\n") + "\n", opts, manifest);
    requests += result.accounting.generation_requests;
    const selected = result.trajectory[result.selected_iteration];
    if (selected?.diagnosis === "valid") valid++;
    const rows = result.trajectory.map(r => [r.iteration, labels[r.diagnosis] || r.diagnosis,
      fmtNum(r.q), r === selected ? "да" : "—", el("pre", {text: r.text || "—"})]);
    panel.append(el("details", {class: "card", open: tasks.length === 1 ? "" : null}, [
      el("summary", {text: [result.id, labels[selected?.diagnosis] || "Нет ответа",
        `запросов — ${rows.length}`].join(" · ")}),
      table(["Шаг","Диагноз","Q","Выдан","Ответ"], rows), requestLog(result.accounting),
    ]));
  }
  return `Завершено ${completed.length} из ${tasks.length}. По схеме ${valid} из ${tasks.length}. Отправок — ${requests}.`;
}

$("protocol").onsubmit = async event => {
  event.preventDefault();
  if ($("setup").disabled || $("start").disabled) return;
  runNumber++;
  stopping = false;
  $("setup").disabled = true;
  $("status").classList.remove("failed");
  $("stop").disabled = false;
  try {
    const opts = {backend: $("provider").value, model: $("model").value,
      selection_strategy: $("strategy").value, seed: $("base-seed").valueAsNumber,
      repeat: $("repeat").valueAsNumber};
    if (![opts.seed, opts.repeat].every(Number.isSafeInteger)) throw Error("Проверьте seed и номер повтора.");
    const tasks = mode === "json" ? readTasks() : null;
    if (!tasks && !$("article").value.trim()) throw Error("Введите текст документа.");

    if (tasks) {
      $("status").textContent = "Проверка открытых заданий…";
      $("status").textContent = await runPilot({...opts, budget: Number($("task-budget").value)}, tasks);
    } else {
      $("status").textContent = "Сравнение выполняется. Дождитесь ответа KGS…";
      const data = await post("compare", {...opts, budget: Number($("branch-budget").value),
        original_text: $("article").value, target_words: $("words").valueAsNumber || null,
        expected_revision: $("profile").selectedOptions[0].dataset.revision,
        profile_id: $("profile").value, expected_encoder: $("profile").selectedOptions[0].dataset.encoder});
      setDownload("comparison.json", JSON.stringify(data, null, 2), opts);
      if (data.status === "protocol_violation") {
        $("results").replaceChildren(el("h2", {text: "Нарушение протокола"}),
          el("p", {text: `Ветвь ${data.failed_arm} · отправок ${data.physical} · опыт исключён из сравнения`}),
          ...Object.values(data.branches).map(b => requestLog(b.accounting)));
        throw Error(data.error);
      }
      renderComparison(data);
      $("status").textContent = data.comparable ? "Сравнение завершено."
        : "Нет оценки хотя бы для одной ветви. Сравнение недоступно.";
    }
  } catch (e) {
    $("status").classList.add("failed");
    $("status").textContent = e.message;
  } finally {
    $("setup").disabled = false;
    $("stop").hidden = true;
  }
};

$("stop").onclick = () => { stopping = true; $("stop").disabled = true; };
$("compare-tab").onclick = () => selectMode("compare");
$("json-tab").onclick = () => selectMode("json");
$("provider").onchange = loadOptions;
$("protocol").oninput = estimate;
$("upload").onchange = async () => {
  const file = $("upload").files[0];
  if (!file) return;
  try {
    $("tasks").value = await file.text();
    readTasks();
    $("load-status").textContent = "";
  } catch (e) {
    $("tasks").value = "";
    $("load-status").textContent = e.message;
  }
  estimate();
};
$("example").onclick = () => {
  $("tasks").value = JSON.stringify({id: "room-01", description: "Reserve a meeting room",
    instruction: "Book room A for 4 attendees with a projector.",
    parameters: {type:"object", additionalProperties:false, required:["room","seats","projector"],
      properties:{room:{type:"string"}, seats:{type:"integer"}, projector:{type:"boolean"}}}});
  $("upload").value = "";
  $("load-status").textContent = "";
  estimate();
};
selectMode("compare");
