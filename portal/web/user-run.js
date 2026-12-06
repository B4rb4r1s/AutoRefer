const $ = (id) => document.getElementById(id);
const PROMPTS_KEY = "autorefer.user.prompts.v1";
const PROMPT_FIELDS = { system: "user-prompt-system", user: "user-prompt-user" };
const CORPUS_LIMIT = 25;

let config = null;
let corpusOffset = 0;
let loadingCorpus = false;
let corpusLoaded = false;
let active = false;
let runId = null;
let temperatureEdited = false;

function readSavedPrompts() {
  try {
    const data = JSON.parse(localStorage.getItem(PROMPTS_KEY) || "{}");
    const prompts = {};
    for (const name of Object.keys(PROMPT_FIELDS))
      if (typeof data?.[name] === "string") prompts[name] = data[name];
    return prompts;
  } catch { return {}; }
}

function showPrompts(saved) {
  for (const [name, id] of Object.entries(PROMPT_FIELDS))
    $(id).value = saved[name] ?? config?.prompts?.[name] ?? "";
}

function personalPrompts() {
  const prompts = {};
  for (const [name, id] of Object.entries(PROMPT_FIELDS)) {
    const value = $(id).value.trim();
    if (value && value !== config?.prompts?.[name]) prompts[name] = value;
  }
  return prompts;
}

function savePrompts() {
  const prompts = personalPrompts();
  try {
    localStorage.setItem(PROMPTS_KEY, JSON.stringify(prompts));
    showPrompts(prompts);
    $("user-prompt-status").textContent = "Промпты сохранены в этом браузере.";
  } catch {
    $("user-prompt-status").textContent = "Браузер не смог сохранить промпты.";
  }
}

function resetPrompts() {
  try {
    localStorage.removeItem(PROMPTS_KEY);
    showPrompts({});
    $("user-prompt-status").textContent = "Загружены общие промпты.";
  } catch {
    $("user-prompt-status").textContent = "Браузер не смог сбросить сохранённые промпты.";
  }
}

function syncStartButton() {
  const missingPublication = !$("user-corpus-fields").hidden && !$("user-publication").value;
  $("user-start").disabled = active || !config || missingPublication;
}

function showTemperature(value) {
  const temperature = $("user-temperature");
  const output = $("user-temperature-value");
  const label = value.toLocaleString("ru-RU");
  const caution = value >= 0.7;
  output.value = label;
  output.classList.toggle("caution", caution);
  temperature.setAttribute("aria-valuetext", label + (caution ? ", повышенная вариативность" : ""));
}

async function loadUserConfig() {
  const retry = $("user-reload-config");
  retry.hidden = true;
  $("user-run-status").textContent = "Загружаем настройки…";
  try {
    ({ config } = await api("/api/user/config"));
    if (!config) {
      $("user-run-status").textContent = "Разработчик ещё не опубликовал конфигурацию.";
      retry.hidden = false;
      return;
    }
    const iterative = config.lang === "ru" && config.use_feedback;
    $("user-budget-field").hidden = !iterative;
    $("user-budget").disabled = !iterative;
    $("user-budget").value = config.t_max ?? 5;
    $("user-target").value = config.theta0?.target_words ?? "";
    const temperature = config.theta0?.temperature ?? 0.3;
    $("user-temperature").value = temperature;
    $("user-temperature").disabled = false;
    temperatureEdited = false;
    showTemperature(temperature);
    $("user-save-prompts").disabled = false;
    $("user-reset-prompts").disabled = false;
    showPrompts(readSavedPrompts());
    $("user-run-status").textContent = "";
  } catch (e) {
    $("user-run-status").textContent = "Не удалось загрузить настройки — " + e.message;
    retry.hidden = false;
  } finally { syncStartButton(); }
}

async function loadCorpus(offset) {
  if (loadingCorpus) return;
  loadingCorpus = true;
  const select = $("user-publication");
  const back = $("user-corpus-back");
  const next = $("user-corpus-next");
  const status = $("user-corpus-status");
  const canGoBack = !back.disabled;
  const canGoNext = !next.disabled;
  back.disabled = next.disabled = select.disabled = true;
  const wasSelected = select.value;
  select.value = "";
  syncStartButton();
  status.textContent = "Загружаем публикации…";
  try {
    const query = new URLSearchParams({ source: "", offset, limit: CORPUS_LIMIT });
    const { items, total } = await api("/api/publications?" + query);
    select.replaceChildren(el("option", { value: "", text: "Выберите публикацию" }));
    for (const entry of items)
      select.append(el("option", { value: entry.id, text: entry.title || `Публикация #${entry.id}` }));
    corpusOffset = offset;
    corpusLoaded = true;
    back.disabled = offset === 0;
    next.disabled = offset + CORPUS_LIMIT >= total;
    status.textContent = items.length
      ? `${offset + 1}–${offset + items.length} из ${total}`
      : "Публикаций на этой странице нет.";
  } catch (e) {
    select.value = wasSelected;
    back.disabled = !canGoBack;
    next.disabled = !canGoNext;
    status.textContent = "Не удалось загрузить корпус — " + e.message;
  } finally {
    select.disabled = false;
    loadingCorpus = false;
    syncStartButton();
  }
}

function switchSource(event) {
  const useCorpus = event.target.value === "corpus";
  $("user-text-fields").hidden = useCorpus;
  $("user-text").required = !useCorpus;
  $("user-corpus-fields").hidden = !useCorpus;
  if (useCorpus && !corpusLoaded) loadCorpus(0);
  syncStartButton();
}

function finishRun(info) {
  runId = null;
  active = false;
  $("user-cancel").hidden = true;
  $("user-run-status").textContent = USER_RUN_STATUS[info.status];
  syncStartButton();
  $("user-result-panel").hidden = false;
  renderDocumentResult($("user-result"), info, renderUserResult);
  $("user-result-title").focus();
}

async function pollRun(id) {
  if (runId !== id) return;
  try {
    const info = await api("/api/runs/" + id);
    if (USER_TERMINAL_STATUS.has(info.status)) {
      finishRun(info);
      return;
    }
    $("user-run-status").textContent = USER_RUN_STATUS[info.status];
  } catch (e) {
    if (e.message.startsWith("404:")) {
      finishRun({ status: "error", error: "Прогон больше недоступен." });
      return;
    }
    $("user-run-status").textContent = "Связь потеряна. Повторяем проверку статуса…";
  }
  setTimeout(() => pollRun(id), 1000);
}

async function startRun(event) {
  event.preventDefault();
  if (active || !config) return;
  const useCorpus = !$("user-corpus-fields").hidden;
  const request = useCorpus
    ? { publication_id: Number($("user-publication").value) }
    : { text: $("user-text").value.trim(), title: $("user-title").value.trim() || null };
  if (useCorpus ? !request.publication_id : !request.text) {
    $("user-run-status").textContent = useCorpus ? "Выберите публикацию." : "Вставьте текст статьи.";
    return;
  }
  if ($("user-target").value) request.target_words = $("user-target").valueAsNumber;
  if (!$("user-budget").disabled && $("user-budget").value)
    request.t_max = $("user-budget").valueAsNumber;
  const aspect = $("user-aspect").value.trim();
  if (aspect) request.aspect = aspect;
  if (temperatureEdited) request.temperature = $("user-temperature").valueAsNumber;
  request.prompts = personalPrompts();
  active = true;
  syncStartButton();
  $("user-result-panel").hidden = true;
  $("user-run-status").textContent = "Запускаем реферирование…";
  try {
    const accepted = await api("/api/user/runs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    runId = accepted.run_id;
    $("user-cancel").hidden = false;
    pollRun(runId);
  } catch (e) {
    active = false;
    syncStartButton();
    $("user-run-status").textContent = "Не удалось запустить — " + e.message;
  }
}

async function cancelUserRun() {
  if (runId == null) return;
  $("user-cancel").disabled = true;
  try {
    await api("/api/runs/" + runId + "/cancel", { method: "POST" });
  } catch (e) {
    $("user-run-status").textContent = "Не удалось отменить — " + e.message;
  } finally { $("user-cancel").disabled = false; }
}

$("user-run-form").addEventListener("submit", startRun);
for (const source of $("user-run-form").querySelectorAll('input[name="source"]'))
  source.addEventListener("change", switchSource);
$("user-publication").addEventListener("change", syncStartButton);
$("user-temperature").addEventListener("input", (event) => {
  temperatureEdited = true;
  showTemperature(event.target.valueAsNumber);
});
$("user-corpus-back").addEventListener("click", () => loadCorpus(corpusOffset - CORPUS_LIMIT));
$("user-corpus-next").addEventListener("click", () => loadCorpus(corpusOffset + CORPUS_LIMIT));
$("user-save-prompts").addEventListener("click", savePrompts);
$("user-reset-prompts").addEventListener("click", resetPrompts);
$("user-reload-config").addEventListener("click", loadUserConfig);
$("user-cancel").addEventListener("click", cancelUserRun);
loadUserConfig();
