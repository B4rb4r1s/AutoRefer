// calibration.js — управление калибровкой (бриф §6): запуск через TSM,
// список калибровок из БД, перечень готовых профилей TSM.

const $ = (id) => document.getElementById(id);
const RUNNING = new Set(["pending", "running"]);

// Поля параметров TSM /calibrate (контракт TSM swagger). Числовые — числами.
const NUM_FIELDS = ["h_lex", "h_sem", "h_comp", "beta", "alpha", "kfold", "bootstrap"];
const STR_FIELDS = ["source", "tag", "label", "encoder", "update_profile"];

let listTimer = null;
let calActive = false;      // калибровка идёт — не переопределять кнопку гейтингом
let lastServices = null;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  onServices(applyGating);
  refreshServices();
  setInterval(refreshServices, 10000);

  $("save-service-encoder").onclick = async () => {
    $("save-service-encoder").disabled = true;
    await editCatalog("default_encoder", $("service-encoder").value);
    $("save-service-encoder").disabled = false;
  };
  $("encoder-add").onclick = () => editCatalog("add_encoder", $("encoder-name").value.trim());
  $("encoder-remove").onclick = () => editCatalog("remove_encoder", $("encoder-remove-name").value);
  $("split-mode").onchange = () => {
    $("test-ids-label").hidden = $("split-mode").value !== "ids";
    $("test-size-label").hidden = $("split-mode").value !== "strata";
    $("split-seed").disabled = $("split-mode").value !== "strata";
  };
  $("split-mode").onchange();
  $("update_profile").onchange = async () => {
    $("split-mode").value = $("update_profile").value ? "legacy" : "ids";
    $("split-mode").disabled = !!$("update_profile").value;
    $("split-mode").onchange();
    const id = $("update_profile").value;
    if (!id) {
      $("encoder").value = $("encoder").dataset.configured || "";
      $("encoder").dispatchEvent(new Event("change"));
      return;
    }
    if ($("update_profile").selectedOptions[0]?.dataset.invalid) {
      $("msg").textContent = "Выберите энкодер и выборку для новой калибровки этого файла.";
      return;
    }
    try {
      const p = await api("/api/profiles/" + encodeURIComponent(id));
      if ($("update_profile").value !== id) return;
      $("encoder").value = p.metric_convention.encoder;
      $("encoder").dispatchEvent(new Event("change"));
      $("label").value = p.label || id;
      for (const key of ["h_lex", "h_sem", "h_comp", "beta", "alpha"]) $(key).value = p.hyperparams?.[key] ?? "";
      for (const key of ["source", "tag", "bootstrap", "kfold"]) {
        if (key in (p.meta?.parameters || {})) $(key).value = p.meta.parameters[key] ?? "";
      }
    } catch (e) { $("msg").textContent = e.message; }
  };
  $("run-calibration").addEventListener("click", startCalibration);
  $("reload-profiles").addEventListener("click", () => loadProfiles());
  await Promise.all([loadCalibrations(), loadProfiles()]);
}

// Гейтинг (§7): калибровку считает TSM, прогон пишется в БД — нужны оба.
function applyGating(svc) {
  lastServices = svc;
  const canCalibrate = serviceUp(svc, "tsm") && serviceUp(svc, "db");
  const missing = ["tsm", "db"].filter((n) => !serviceUp(svc, n))
    .map((n) => ({ tsm: "TSM", db: "БД" }[n]));
  $("cal-gate").textContent = canCalibrate ? ""
    : "Калибровка недоступна: нет " + missing.join(", ") + ".";
  if (!calActive) $("run-calibration").disabled = !canCalibrate;
}

function collectParams() {
  const params = {};
  for (const id of STR_FIELDS) {
    const v = $(id).value.trim();
    if (v !== "") params[id] = v;
  }
  for (const id of NUM_FIELDS) {
    const v = $(id).value.trim();
    if (v !== "") params[id] = Number(v);
  }
  if ($("split-mode").value === "ids") {
    const ids = $("test-ids").value.trim().split(/[,\s]+/).map(Number);
    if (!ids.every(id => Number.isSafeInteger(id) && id > 0) || new Set(ids).size !== ids.length)
      throw Error("Укажите уникальные положительные ID теста.");
    params.test_ids = ids;
  } else if ($("split-mode").value === "strata") {
    params.test_size = $("test-size").valueAsNumber;
    params.split_seed = $("split-seed").valueAsNumber;
    if (!Number.isSafeInteger(params.test_size) || params.test_size < 1 ||
        !Number.isSafeInteger(params.split_seed) || params.split_seed < 0)
      throw Error("Проверьте размер и seed разбиения.");
  }
  return params;
}

async function startCalibration() {
  $("msg").textContent = "";
  if (!$("encoder").value) { $("msg").textContent = "Выберите энкодер"; return; }
  if ($("update_profile").value && !confirm("Пересчитать и заменить профиль " + $("update_profile").value + "?")) return;
  calActive = true;
  $("run-calibration").disabled = true;
  try {
    const accepted = await api("/api/calibrations",
      { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectParams()) });
    watchCalibration(accepted.run_id);
    loadCalibrations();
  } catch (e) {
    $("msg").textContent = "Калибровка не запущена — " + e.message;
    calActive = false;
    if (lastServices) applyGating(lastServices); else $("run-calibration").disabled = false;
  }
}

function watchCalibration(calId) {
  const badge = $("cal-status");
  const poll = async () => {
    let info;
    try { info = await api("/api/runs/" + calId); }
    catch (e) { badge.textContent = "Ошибка опроса: " + e.message; setTimeout(poll, 5000); return; }

    if (["done", "error", "cancelled", "interrupted"].includes(info.status)) {
      const label = info.status === "done"
        ? `готово — профиль ${info.result && info.result.profile_id}`
        : (info.status === "error" ? "ошибка: " + (info.error || "") : info.status);
      badge.replaceChildren(document.createTextNode(label));
      calActive = false;
      if (lastServices) applyGating(lastServices);
      loadCalibrations();
      loadProfiles();
      return;
    }
    badge.replaceChildren(el("span", { class: "spinner" }),
      document.createTextNode(" калибровка #" + calId + " выполняется…"));
    setTimeout(poll, 1500);
  };
  poll();
}

async function loadCalibrations() {
  const tbody = $("cal-rows");
  try {
    const d = await api("/api/runs?kind=calibration&limit=50");
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "5", class: "muted",
        text: "калибровок ещё не было" })));
      return;
    }
    tbody.replaceChildren(...d.items.map((info) => {
      const r = info.result || {};
      const cfg = info.config || {};
      const created = (info.created_at || "").replace("T", " ").slice(0, 19);
      return el("tr", {}, [
        el("td", { text: "#" + info.run_id }),
        el("td", {}, statusPill(info.status)),
        el("td", { text: r.profile_id || "—" }),
        el("td", { text: cfg.source || "—" }),
        el("td", { class: "muted", text: created }),
      ]);
    }));
    // Автообновление, пока есть незавершённые калибровки.
    clearTimeout(listTimer);
    if (d.items.some((it) => RUNNING.has(it.status))) {
      listTimer = setTimeout(loadCalibrations, 2000);
    }
  } catch (e) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "5", class: "notice",
      text: e.message })));
  }
}

function statusPill(status) {
  const kind = { done: "c1", error: "cx", cancelled: "cl", interrupted: "co",
                 running: "cl", pending: "" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

async function editCatalog(action, value) {
  try {
    await api("/api/profile-settings?" + new URLSearchParams({ action, value }), { method: "POST" });
    $("catalog-msg").textContent = "Настройки сохранены.";
    await loadProfiles(action === "default_encoder");
  } catch (e) { $("catalog-msg").textContent = e.message; }
}

function deleteProfile(id) {
  if (confirm("Удалить профиль " + id + "? Для повторной диагностики он станет недоступен."))
    editCatalog("delete_profile", id);
}

async function loadProfiles(resetEncoder = false) {
  const tbody = $("profile-rows");
  try {
    const [profiles, state] = await Promise.all([api("/api/profiles"), api("/api/profile-settings")]);
    const service = $("service-encoder");
    service.replaceChildren(new Option("Из окружения · " + state.environment_encoder, ""),
      ...state.local_encoders.map(name => new Option(name, name)));
    if (state.default_encoder && !state.local_encoders.includes(state.default_encoder)) {
      service.add(new Option(state.default_encoder + " · нет локально", state.default_encoder));
      service.lastElementChild.disabled = true;
    }
    service.value = state.default_encoder || "";
    $("save-service-encoder").disabled = false;
    const encoder = $("encoder");
    encoder.dataset.configured = state.configured_encoder;
    encoder.onchange = () => {
      $("encoder-warning").textContent = encoderWarning(encoder.value, state.configured_encoder);
    };
    for (const id of ["encoder", "encoder-remove-name"]) {
      const previous = resetEncoder && id === "encoder" && !$("update_profile").value
        ? "" : $(id).value;
      const options = id === "encoder" ? state.local_encoders : state.encoders;
      $(id).replaceChildren(...options.map(name => el("option", { value: name,
        text: state.local_encoders.includes(name) ? name : name + " · нет локально" })));
      $(id).value = options.includes(previous) ? previous :
        options.includes(state.configured_encoder) ? state.configured_encoder : options[0] || "";
    }
    encoder.onchange();
    $("encoder-config").textContent = "Энкодер сервиса: " + state.configured_encoder +
      ". " + missingEncoderText(state);
    $("profile-issues").replaceChildren(...Object.entries(state.issues).map(([id, issue]) =>
      el("p", {}, [issue, " ", el("button", { text: "Удалить", onclick: () => deleteProfile(id) })])));
    const selected = $("update_profile").value;
    $("update_profile").replaceChildren(el("option", { value: "", text: "Создать новый" }),
      ...profiles.map(p => el("option", { value: p.profile_id, text: p.profile_id + " · " + profileEncoderLabel(p) })),
      ...Object.keys(state.issues).map(id => el("option", { value: id, text: id + " · восстановить", "data-invalid": "true" })));
    $("update_profile").value = selected;

    if (!profiles.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "5", class: "muted",
        text: "профилей нет — запустите калибровку" })));
      return;
    }
    tbody.replaceChildren(...profiles.map((p) => {
      const created = (p.created_at || "").replace("T", " ").slice(0, 19);
      return el("tr", { class: "clickable", onclick: () => showProfile(p.profile_id) }, [
        el("td", { text: p.profile_id + (p.is_default ? " (по умолчанию)" : "") }),
        el("td", { text: p.label || "—" }),
        el("td", { text: profileEncoderLabel(p) + (!p.encoder_local ? " · нет локально" : "") }),
        el("td", { text: p.corpus_size != null ? String(p.corpus_size) : "—" }),
        el("td", { class: "muted", text: created }),
        el("td", { onclick: e => e.stopPropagation() }, [
          el("button", { text: p.is_default ? "Снять по умолчанию" : "По умолчанию",
            onclick: () => editCatalog("default", p.is_default ? "" : p.profile_id) }),
          el("button", { text: "Удалить", disabled: p.is_default ? "" : null,
            onclick: () => deleteProfile(p.profile_id) }),
        ]),
      ]);
    }));
  } catch (e) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "5", class: "notice",
      text: "TSM недоступен: " + e.message })));
  }
}

async function showProfile(profileId) {
  const box = $("profile-detail");
  box.hidden = false;
  $("profile-detail-id").textContent = profileId;
  $("profile-detail-body").textContent = "загрузка…";
  try {
    const full = await api("/api/profiles/" + encodeURIComponent(profileId));
    $("profile-detail-body").textContent = JSON.stringify(full, null, 2);
  } catch (e) {
    $("profile-detail-body").textContent = "ошибка: " + e.message;
  }
  box.open = true;
}

init();
