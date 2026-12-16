// run.js — операторская консоль запуска (бриф §4): собрать конфигурацию,
// запустить прогон, следить за прогрессом и показать результат.

const $ = (id) => document.getElementById(id);

// Пресеты E1–E5 (бриф §5) — только выставляют три флага; свободный выбор
// остаётся базовым способом настройки.
const PRESETS = {
  E1: [false, false, false], E2: [true, false, false], E3: [false, true, false],
  E4: [true, true, false], E5: [true, true, true],
};
const PRESET_LABELS = {
  E1: "один проход",
  E2: "один проход с ключевыми словами",
  E3: "итерации",
  E4: "итерации с ключевыми словами",
  E5: "итерации с ключевыми словами и ревизией",
};
const STEP_LABELS = {
  prepare: "подготовка",
  extract: "извлечение терминов",
  generate: "генерация реферата",
  generate_aspects: "генерация аспектных рефератов"
};

let pollTimer = null;
let methodsCache = {};
let runActive = false;      // идёт прогон — не переопределять кнопку гейтингом
let kweDown = false;        // KWE недоступен — режим «с КС» заблокирован (§7)
let lastServices = null;
let configActionPending = false;

// ── Инициализация ─────────────────────────────────────────────────────
async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  onServices(applyGating);
  refreshServices();
  setInterval(refreshServices, 10000);

  buildPresets();
  wireSourceTabs();
  wireModeFlags();
  wireClassHelp();
  await Promise.all([loadModels(), loadRegistries(), loadMethods(), loadProfiles()]);

  $("load-pubs").addEventListener("click", loadPublications);
  $("run").addEventListener("click", startRun);
  $("cancel").addEventListener("click", cancelRun);
  $("run-experiment").addEventListener("click", startExperiment);
  $("reload-models").addEventListener("click", loadModels);
  $("backend").addEventListener("change", loadModels);   // список — под бэкенд
  $("load-model-btn").addEventListener("click", loadNewModel);
  $("publish-config").addEventListener("click", publishUserConfig);
  $("load-config").addEventListener("click", loadUserConfig);
  const configPanel = $("user-config");
  $("publish-config").disabled = false;
  configPanel.addEventListener("toggle", () => {
    if (configPanel.open) refreshUserConfigPreview();
  });
  if (configPanel.open) refreshUserConfigPreview();
  // Смена языка перестраивает зависимости и гейтинг (EN — без TSM/KWE/профиля).
  $("lang").addEventListener("change", () => {
    if (lastServices) applyGating(lastServices); else syncModeDeps();
  });
}

function wireClassHelp() {
  const help = $("class-legend");
  document.addEventListener("click", (event) => {
    if (help.open && !help.contains(event.target)) help.open = false;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && help.open) {
      help.open = false;
      if (help.contains(document.activeElement)) help.querySelector("summary").focus();
    }
  });
}

// ── Гейтинг операций по доступности сервисов (бриф §7) ────────────────
// Генерация (прогон и эксперимент) требует KGS + TSM + БД: KGS генерирует,
// внутри цикла зовёт TSM за диагнозом, portal пишет прогон в БД. Без KWE
// доступен только режим без ключевых слов (KWE извлекает термины).
function langEn() {
  const sel = $("lang");
  return !!sel && sel.value === "en";
}

function applyGating(svc) {
  lastServices = svc;
  // EN — однопроходно без диагноза: TSM не нужен (нужны KGS и БД). RU — как раньше.
  const en = langEn();
  const need = en ? ["kgs", "db"] : ["kgs", "tsm", "db"];
  const canGenerate = need.every((n) => serviceUp(svc, n));
  const missing = need.filter((n) => !serviceUp(svc, n))
    .map((n) => ({ kgs: "KGS", tsm: "TSM", db: "БД" }[n]));
  $("gate-msg").textContent = canGenerate ? ""
    : "Генерация недоступна: нет " + missing.join(", ") + ".";
  $("gate-msg").hidden = canGenerate;
  if (!runActive) $("run").disabled = !canGenerate;
  $("run-experiment").disabled = !canGenerate;

  // KWE нужен только для русского режима «с ключевыми словами».
  kweDown = !serviceUp(svc, "kwe");
  const note = $("kwe-gate");
  note.hidden = !(kweDown && !en);
  if (kweDown && !en) note.textContent = svc.kwe?.status === "not_configured"
    ? "KWE не подключён. Рефераты создаются без ключевых слов."
    : "KWE недоступен — доступен только режим без ключевых слов.";
  syncModeDeps();
}

// ── Справочники (прокси к сервисам) ───────────────────────────────────
async function fillSelect(sel, items, { value, label, def } = {}) {
  sel.replaceChildren();
  for (const it of items) {
    const v = value ? value(it) : it;
    const opt = el("option", { value: v, text: label ? label(it) : v });
    if (def && def === v) { opt.selected = true; opt.textContent += " (по умолч.)"; }
    sel.append(opt);
  }
}

async function loadModels() {
  // Список зависит от бэкенда (ollama показывает реально скачанные модели).
  const backend = $("backend").value;
  const q = backend ? "?backend=" + encodeURIComponent(backend) : "";
  try {
    const d = await api("/api/kgs/models" + q);
    // KGS /models → {default, models:[{id, loaded, backend}]}: берём id.
    await fillSelect($("model"), d.models || [], {
      value: (m) => m.id,
      label: (m) => m.id + (m.loaded ? " ✓" : ""),
      def: d.default,
    });
    delete $("model").dataset.unavailable;
  } catch (e) { markUnavailable($("model"), "KGS недоступен"); }
}

// Загрузка/скачивание модели через KGS (для ollama — pull; для transformers —
// загрузка весов с HF). Долгая операция — показываем спиннер.
async function loadNewModel() {
  const name = $("load-model-name").value.trim();
  if (!name) { $("model-msg").textContent = "укажите имя модели"; return; }
  const backend = strOrNull("backend");
  const btn = $("load-model-btn");
  btn.disabled = true;
  $("model-msg").replaceChildren(el("span", { class: "spinner" }),
    document.createTextNode(" загрузка модели… (может занять минуты)"));
  try {
    await api("/api/kgs/load_model", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: name, backend }),
    });
    await loadModels();
    $("model").value = name;                 // выбрать только что загруженную
    $("model-msg").textContent = "загружена: " + name;
    $("load-model-name").value = "";
  } catch (e) {
    $("model-msg").textContent = "не удалось загрузить — " + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function loadRegistries() {
  try {
    const d = await api("/api/kgs/registries");
    // «(по умолчанию)» = пусто → KGS применит свои θ0.
    await fillSelect($("instruction"),
      ["", ...(d.instructions || [])], { label: (v) => v || "(по умолчанию)" });
    await fillSelect($("fmt"),
      ["", ...(d.formats || [])], { label: (v) => v || "(по умолчанию)" });
  } catch (e) {
    markUnavailable($("instruction"), "KGS"); markUnavailable($("fmt"), "KGS");
  }
}

async function loadMethods() {
  try {
    const d = await api("/api/kwe/methods");
    methodsCache = Object.fromEntries((d.methods || []).map((m) => [m.name, m]));
    await fillSelect($("method"), d.methods || [], {
      value: (m) => m.name,
      label: (m) => m.name + (m.available ? "" : " — недоступен"),
      def: d.default,
    });
    $("method").addEventListener("change", renderMethodParams);
    renderMethodParams();
  } catch (e) { markUnavailable($("method"), "KWE недоступен"); }
}

async function loadProfiles() {
  try {
    const [profiles, state] = await Promise.all([api("/api/profiles"), api("/api/profile-settings")]);
    $("encoder-local-status").textContent = missingEncoderText(state);
    const d = profiles.filter(p => p.encoder_local);
    if (!d || !d.length) {
      markUnavailable($("profile_id"), "нет профилей для локальных энкодеров");
      return;
    }
    const encoder = $("run-encoder");
    const encoders = [...new Set(d.map(p => p.encoder))];
    const preferred = d.find(p => p.is_default);
    encoder.replaceChildren(el("option", { value: "", text: "Выберите энкодер" }),
      ...encoders.map(text => el("option", { value: text, text })));
    encoder.value = preferred?.encoder || (encoders.includes(state.configured_encoder) ? state.configured_encoder : "");
    const selectProfiles = () => {
      $("run-encoder-warning").textContent = encoderWarning(encoder.value, state.configured_encoder);
      const profiles = d.filter(p => p.encoder === encoder.value);
      $("profile_id").replaceChildren(el("option", { value: "", text: "Выберите профиль" }),
        ...profiles.map(p => el("option", { value: p.profile_id, text: p.profile_id +
          (p.is_default ? " (по умолчанию)" : "") })));
      $("profile_id").value = profiles.find(p => p.is_default)?.profile_id ||
        (profiles.length === 1 ? profiles[0].profile_id : "");
    };
    encoder.onchange = selectProfiles;
    selectProfiles();
  } catch (e) { markUnavailable($("profile_id"), "TSM недоступен"); }
}

function markUnavailable(sel, why) {
  sel.replaceChildren(el("option", { value: "", text: `(${why})` }));
  sel.dataset.unavailable = "1";
}

function renderMethodParams() {
  const m = methodsCache[$("method").value];
  const box = $("method-params");
  box.replaceChildren();
  $("method-note").textContent = m && !m.available && m.unavailable_reason
    ? "Метод недоступен: " + m.unavailable_reason : (m && m.description || "");
  for (const p of (m && m.params) || []) {
    const isNum = p.type === "int" || p.type === "float" || p.type === "number";
    box.append(el("label", {}, [
      el("span", { text: p.name, title: p.description || "" }),
      el("input", { type: isNum ? "number" : "text", "data-param": p.name,
        "data-ptype": p.type || "str",
        placeholder: p.default != null ? String(p.default) : "" }),
    ]));
  }
}

// ── Источник документа: вкладки ───────────────────────────────────────
function wireSourceTabs() {
  const showText = (isText) => {
    $("src-text").hidden = !isText;
    $("src-corpus").hidden = isText;
    $("run-experiment").hidden = isText;
    $("exp-hint").hidden = isText;
    $("tab-text").classList.toggle("on", isText);
    $("tab-corpus").classList.toggle("on", !isText);
    $("tab-text").setAttribute("aria-pressed", String(isText));
    $("tab-corpus").setAttribute("aria-pressed", String(!isText));
  };
  $("tab-text").addEventListener("click", () => showText(true));
  $("tab-corpus").addEventListener("click", () => showText(false));
}

async function loadPublications() {
  const params = new URLSearchParams();
  params.set("source", $("f-source").value);
  if ($("f-tag").value) params.set("tag", $("f-tag").value);
  params.set("limit", $("f-limit").value || "50");
  const button = $("load-pubs");
  const status = $("corpus-msg");
  button.disabled = true;
  status.hidden = true;
  try {
    const d = await api("/api/publications?" + params);
    const sel = $("publication");
    sel.replaceChildren(el("option", { value: "",
      text: `— выберите (${d.total} всего) —` }));
    for (const p of d.items) {
      sel.append(el("option", { value: p.id,
        text: `#${p.id} · ${p.title.slice(0, 70)} · ${p.chars || 0} симв.` }));
    }
  } catch (e) {
    status.hidden = false;
    status.textContent = "Не удалось загрузить публикации: " + e.message;
  } finally { button.disabled = false; }
}

// ── Режим: флаги и пресеты ────────────────────────────────────────────
function buildPresets() {
  const box = $("presets");
  for (const name of Object.keys(PRESETS)) {
    const label = `${name} — ${PRESET_LABELS[name]}`;
    box.append(el("button", { type: "button", class: "chip", text: name,
      title: label, "aria-label": label, "aria-pressed": "false",
      onclick: () => applyPreset(name) }));
  }
}

function markPreset(name) {
  for (const button of $("presets").children) {
    const active = button.textContent === name;
    button.classList.toggle("on", active);
    button.setAttribute("aria-pressed", String(active));
  }
}

function applyPreset(name) {
  const [kw, fb, rev] = PRESETS[name];
  $("use_keywords").checked = kw; $("use_feedback").checked = fb; $("revise").checked = rev;
  markPreset(name);
  syncModeDeps();
}

function wireModeFlags() {
  for (const id of ["use_keywords", "use_feedback", "revise"]) {
    $(id).addEventListener("change", () => {
      markPreset(null);
      syncModeDeps();
    });
  }
  syncModeDeps();
}

// Зависимости UI: ревизия и T_max — только для итерационного режима;
// источник терминов — только при use_keywords. При недоступном KWE (§7)
// режим «с КС» принудительно выключен и заблокирован.
function syncModeDeps() {
  const en = langEn();
  // EN-режим: реферирование однопроходное, без КС, без ревизии и без диагноза —
  // соответствующие поля выключены и заблокированы.
  if (en) {
    $("use_keywords").checked = false;
    $("use_feedback").checked = false;
    $("revise").checked = false;
  } else if (kweDown) {
    $("use_keywords").checked = false;
  }
  $("use_keywords").disabled = en || kweDown;
  $("use_feedback").disabled = en;

  const iterative = $("use_feedback").checked;
  const withKw = $("use_keywords").checked;
  $("revise").disabled = !iterative || en;
  if (!iterative) $("revise").checked = false;
  $("tmax-wrap").hidden = !iterative || en;
  $("t_max").disabled = !iterative || en;
  $("terms-card").hidden = !withKw;
  for (const el2 of $("terms-card").querySelectorAll("input,select")) el2.disabled = !withKw;

  // Профиль TSM не нужен в EN (диагноза нет).
  $("profile_id").disabled = en;
  $("profile-wrap").hidden = en;
  $("encoder-wrap").hidden = en;
  const en_note = $("lang-note");
  if (en_note) en_note.hidden = !en;

  for (const button of $("presets").children) {
    const [keywords, feedback, revise] = PRESETS[button.textContent];
    button.disabled = (keywords && kweDown) || ((keywords || feedback) && en);
    if (button.classList.contains("on")
        && (keywords !== withKw || feedback !== iterative || revise !== $("revise").checked)) {
      markPreset(null);
    }
  }
}

// ── Сбор конфигурации и запуск ────────────────────────────────────────
function numOrNull(id) {
  const v = $(id).value.trim();
  return v === "" ? null : Number(v);
}
function strOrNull(id) {
  const v = $(id).value.trim();
  return v === "" ? null : v;
}
// Тристейт-селект ("" | "false" | "true") → null | false | true.
function triBool(id) {
  const v = $(id).value;
  return v === "" ? null : v === "true";
}

function collectTheta0() {
  const theta = {
    instruction: strOrNull("instruction"), fmt: strOrNull("fmt"),
    k: numOrNull("k"), temperature: numOrNull("temperature"),
    target_words: numOrNull("target_words"),
    instruction_text: strOrNull("instruction_text"),
    user_template: strOrNull("user_template"),
    format_template: strOrNull("format_template"),
  };
  return Object.values(theta).some((v) => v != null) ? theta : null;
}

function collectMethodParams() {
  const params = {};
  for (const inp of $("method-params").querySelectorAll("[data-param]")) {
    const v = inp.value.trim();
    if (v === "") continue;
    const t = inp.dataset.ptype;
    params[inp.dataset.param] = (t === "int") ? parseInt(v, 10)
      : (t === "float" || t === "number") ? Number(v) : v;
  }
  return params;
}

function collectConfig() {
  const en = langEn();
  const withKw = !en && $("use_keywords").checked;
  const cfg = {
    lang: en ? "en" : "ru",
    use_keywords: withKw,
    use_feedback: !en && $("use_feedback").checked,
    revise: !en && $("revise").checked,
    preset: [...$("presets").children].find((b) => b.classList.contains("on"))?.textContent || null,
    model: strOrNull("model"),
    backend: strOrNull("backend"),
    think: triBool("think"),          // "" → null (дефолт KGS), false, true
    num_ctx: numOrNull("num_ctx"),    // "" → null (максимум модели), иначе токены
    theta0: collectTheta0(),
    prompts: null,
    selection_strategy: $("selection_strategy").value,
    max_generation_requests: numOrNull("max_generation_requests"),
    seed: numOrNull("seed"), repeat: numOrNull("repeat") ?? 0,
    t_max: (!en && $("use_feedback").checked) ? numOrNull("t_max") : null,
    terms: { method: $("method").value || "dep_tree",
             top_k: numOrNull("top_k") || 15, params: collectMethodParams() },
    expected_encoder: en ? null : $("run-encoder").value || null,
    profile_id: en ? null : ($("profile_id").value || null),
    clean: $("clean").checked,
  };
  const system = strOrNull("prompt-system");
  const user = strOrNull("prompt-user");
  if (system || user) cfg.prompts = { system, user };
  return cfg;
}

async function withConfigControlsBusy(action) {
  if (configActionPending) return;
  configActionPending = true;
  $("publish-config").disabled = true;
  $("load-config").disabled = true;
  try {
    await action();
  } finally {
    configActionPending = false;
    $("publish-config").disabled = false;
    $("load-config").disabled = $("config-preview").hidden;
  }
}

function renderUserConfigPreview({ config, updated_at }, message = "") {
  const preview = $("config-preview");
  const status = $("config-preview-status");
  preview.hidden = !config;
  preview.replaceChildren();
  if (!config) {
    status.textContent = message || "Конфигурация ещё не сохранена.";
    return;
  }

  const saved = new Date(updated_at);
  status.replaceChildren("Сохранённая конфигурация");
  if (updated_at && Number.isFinite(saved.getTime())) {
    status.append(" · ", el("time", { datetime: updated_at, text: saved.toLocaleString("ru-RU", {
      dateStyle: "short", timeStyle: "short",
    }) }));
  }

  const english = config.lang === "en";
  const iterative = !english && config.use_feedback;
  const mode = iterative ? (config.revise ? "Итерационный с ревизией" : "Итерационный")
    : "Однопроходный";
  const theta = config.theta0 || {};
  const customPrompts = [
    config.prompts?.system && "системный",
    config.prompts?.user && "пользовательский",
  ].filter(Boolean);
  const serviceDefault = "По умолчанию KGS";
  const rows = [
    ["Модель", config.model || serviceDefault],
    ["Бэкенд", config.backend || serviceDefault],
    ["Язык реферата", english ? "Английский" : "Русский"],
    ["Режим", mode],
    ["Профиль TSM", english ? "Не используется" : config.profile_id],
    ["Энкодер TSM", english ? "Не используется" : config.expected_encoder || "Из профиля"],
    ["Целевая длина", theta.target_words == null ? serviceDefault : `${theta.target_words} слов`],
    ["Отбор", config.selection_strategy ?? "R0"],
    ["Макс. итераций", iterative ? (config.t_max ?? "5 по умолчанию") : "Не применяется"],
    ["Начальная температура", theta.temperature?.toLocaleString("ru-RU", {
      maximumFractionDigits: 20,
    }) ?? serviceDefault],
    ["Ключевые термины", !english && config.use_keywords ? config.terms.method : "Отключены"],
    ["Свои промпты", customPrompts.length ? customPrompts.join(", ") : "Не заданы"],
  ];
  preview.append(...rows.map(([label, value]) => el("div", {}, [
    el("dt", { text: label }), el("dd", { text: value }),
  ])));
}

function refreshUserConfigPreview() {
  return withConfigControlsBusy(async () => {
    $("config-preview-status").textContent = "Загружаем сохранённые параметры…";
    $("config-preview").hidden = true;
    try {
      renderUserConfigPreview(await api("/api/user/config", { cache: "no-store" }));
    } catch (e) {
      renderUserConfigPreview({}, "Не удалось получить сохранённые параметры — " + e.message);
    }
  });
}

function publishUserConfig() {
  return withConfigControlsBusy(async () => {
    try {
      const config = collectConfig();
      if (config.lang === "ru" && !config.profile_id)
        throw new Error("выберите калибровочный профиль TSM");
      const saved = await api("/api/user/config", {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      renderUserConfigPreview(saved);
      $("config-msg").textContent = "Конфигурация сохранена для новых прогонов.";
    } catch (e) {
      $("config-msg").textContent = "Не удалось сохранить — " + e.message;
    }
  });
}

function restoreField(id, value) {
  const field = $(id);
  if (field.tagName === "SELECT" && value != null
      && ![...field.options].some((option) => option.value === String(value))) {
    field.append(el("option", { value, text: value }));
  }
  field.value = value ?? "";
}

function loadUserConfig() {
  return withConfigControlsBusy(async () => {
    try {
      const saved = await api("/api/user/config", { cache: "no-store" });
      renderUserConfigPreview(saved);
      if (!saved.config) {
        $("config-msg").textContent = "Конфигурация ещё не сохранена.";
        return;
      }
      await restoreUserConfig(saved.config);
      $("config-msg").textContent = "Сохранённая конфигурация загружена в форму.";
    } catch (e) {
      $("config-msg").textContent = "Не удалось загрузить — " + e.message;
    }
  });
}

async function restoreUserConfig(config) {
  restoreField("backend", config.backend);
  await loadModels();
  if (config.model != null) restoreField("model", config.model);
  if (config.lang === "ru" && config.profile_id) {
    const profile = await api("/api/profiles/" + encodeURIComponent(config.profile_id));
    const actual = profile.metric_convention?.encoder || profile.encoder;
    if (config.expected_encoder && config.expected_encoder !== actual)
      throw new Error("Сохранённый энкодер отличается от текущего профиля");
    $("run-encoder").value = actual;
    $("run-encoder").dispatchEvent(new Event("change"));
    if (![...$("profile_id").options].some(opt => opt.value === config.profile_id))
      throw new Error("Обновите список профилей TSM");
  }
  for (const id of ["lang", "profile_id", "think", "num_ctx", "t_max", "max_generation_requests", "seed", "repeat"])
    restoreField(id, config[id]);
  for (const id of ["use_keywords", "use_feedback", "revise", "clean"])
    $(id).checked = config[id];
  $("selection_strategy").value = config.selection_strategy ?? "R0";
  markPreset(config.preset);
  for (const id of ["instruction", "fmt", "k", "temperature", "target_words",
    "instruction_text", "format_template", "user_template"])
    restoreField(id, config.theta0?.[id]);
  restoreField("method", config.terms.method);
  restoreField("top_k", config.terms.top_k);
  renderMethodParams();
  for (const field of $("method-params").querySelectorAll("[data-param]"))
    field.value = config.terms.params[field.dataset.param] ?? "";
  restoreField("prompt-system", config.prompts?.system);
  restoreField("prompt-user", config.prompts?.user);
  if (lastServices) applyGating(lastServices); else syncModeDeps();
}

function buildRequest() {
  const cfg = collectConfig();
  if (cfg.lang === "ru" && !cfg.profile_id)
    throw new Error("выберите калибровочный профиль TSM");

  // Собрать аспекты
  const aspectsInput = $("aspects") ? $("aspects").value.trim() : "";
  const aspects = aspectsInput
    ? aspectsInput.split(',').map(a => a.trim()).filter(a => a.length > 0)
    : null;

  if (!$("src-corpus").hidden) {
    const pub = $("publication").value;
    if (!pub) throw new Error("выберите публикацию из корпуса");
    return { publication_id: Number(pub), config: cfg, aspects };
  }
  const text = $("text").value.trim();
  if (!text) throw new Error("вставьте текст статьи");
  return { text, title: strOrNull("title"), config: cfg, aspects };
}

async function startRun() {
  $("run-msg").textContent = "";
  let request;
  try { request = buildRequest(); }
  catch (e) { $("run-msg").textContent = e.message; return; }

  runActive = true;
  $("run").disabled = true;
  try {
    const accepted = await api("/api/runs",
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request) });
    watchRun(accepted.run_id);
  } catch (e) {
    $("run-msg").textContent = "Запуск не удался — " + e.message;
    runActive = false;
    if (lastServices) applyGating(lastServices); else $("run").disabled = false;
  }
}

// ── Слежение за прогоном ──────────────────────────────────────────────
function watchRun(runId) {
  $("result-card").hidden = false;
  $("run-id").textContent = "#" + runId;
  $("cancel").hidden = false;
  $("cancel").dataset.runId = runId;
  $("result").replaceChildren();

  const poll = async () => {
    let info;
    try { info = await api("/api/runs/" + runId); }
    catch (e) { setStatus("ошибка опроса: " + e.message); return; }

    if (["done", "error", "cancelled"].includes(info.status)) {
      clearTimeout(pollTimer); pollTimer = null;
      finishRun(info);
      return;
    }
    const step = info.progress && info.progress.step;
    const aspect = info.progress && info.progress.aspect;
    let statusText = STEP_LABELS[step] || step || "…";
    if (aspect) statusText += ` (${aspect})`;
    setStatus(`выполняется — ${statusText}`, true);
    pollTimer = setTimeout(poll, 700);
  };
  poll();
}

function setStatus(text, spinning = false) {
  const badge = $("run-status");
  badge.replaceChildren();
  if (spinning) badge.append(el("span", { class: "spinner" }), " ");
  badge.append(document.createTextNode(text));
}

function finishRun(info) {
  $("cancel").hidden = true;
  runActive = false;
  if (lastServices) applyGating(lastServices); else $("run").disabled = false;
  const label = { done: "готово", error: "ошибка", cancelled: "отменён" }[info.status];
  setStatus(label);
  renderDocumentResult($("result"), info, renderResult);
}

async function cancelRun() {
  const runId = $("cancel").dataset.runId;
  try { await api("/api/runs/" + runId + "/cancel", { method: "POST" }); }
  catch (e) { $("run-msg").textContent = "Отмена: " + e.message; }
}

// ── Эксперимент над выборкой (§5): та же конфигурация, вся выборка ─────
async function startExperiment() {
  $("run-msg").textContent = "";
  let cfg;
  try {
    cfg = collectConfig();
    if (cfg.lang === "ru" && !cfg.profile_id)
      throw new Error("выберите калибровочный профиль TSM");
  } catch (e) { $("run-msg").textContent = e.message; return; }

  const selection = { source: $("f-source").value || null,
    tag: $("f-tag").value || null,
    limit: numOrNull("f-limit") };
  try {
    const accepted = await api("/api/experiments",
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config: cfg, selection }) });
    // Мониторинг — на странице экспериментов.
    window.location.href = "/experiments?highlight=" + accepted.run_id;
  } catch (e) {
    $("run-msg").textContent = "Эксперимент не запущен — " + e.message;
  }
}

init();
