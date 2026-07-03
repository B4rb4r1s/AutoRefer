// calibration.js — управление калибровкой (бриф §6): запуск через TSM,
// список калибровок из БД, перечень готовых профилей TSM.

const $ = (id) => document.getElementById(id);
const RUNNING = new Set(["pending", "running"]);

// Поля параметров TSM /calibrate (контракт TSM swagger). Числовые — числами.
const NUM_FIELDS = ["h_sem", "h_comp", "beta", "alpha", "kfold", "bootstrap"];
const STR_FIELDS = ["source", "tag", "label", "encoder"];

let calTimer = null;
let calActive = false;      // калибровка идёт — не переопределять кнопку гейтингом
let lastServices = null;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  onServices(applyGating);
  refreshServices();
  setInterval(refreshServices, 10000);

  $("run-calibration").addEventListener("click", startCalibration);
  $("reload-profiles").addEventListener("click", loadProfiles);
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
  return params;
}

async function startCalibration() {
  $("msg").textContent = "";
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
    catch (e) { badge.textContent = "ошибка опроса: " + e.message; return; }

    if (["done", "error", "cancelled"].includes(info.status)) {
      const label = info.status === "done"
        ? `готово — профиль ${info.result && info.result.profile_id}`
        : (info.status === "error" ? "ошибка: " + (info.error || "") : info.status);
      badge.replaceChildren(document.createTextNode(label));
      $("run-calibration").disabled = false;
      loadCalibrations();
      loadProfiles();
      return;
    }
    badge.replaceChildren(el("span", { class: "spinner" }),
      document.createTextNode(" калибровка #" + calId + " выполняется…"));
    calTimer = setTimeout(poll, 1500);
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
    clearTimeout(calTimer);
    if (d.items.some((it) => RUNNING.has(it.status))) {
      calTimer = setTimeout(loadCalibrations, 2000);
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

async function loadProfiles() {
  const tbody = $("profile-rows");
  try {
    const profiles = await api("/api/profiles");
    if (!profiles.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "5", class: "muted",
        text: "профилей нет — запустите калибровку" })));
      return;
    }
    tbody.replaceChildren(...profiles.map((p) => {
      const created = (p.created_at || "").replace("T", " ").slice(0, 19);
      return el("tr", { class: "clickable", onclick: () => showProfile(p.profile_id) }, [
        el("td", { text: p.profile_id }),
        el("td", { text: p.label || "—" }),
        el("td", { text: p.encoder || "—" }),
        el("td", { text: p.corpus_size != null ? String(p.corpus_size) : "—" }),
        el("td", { class: "muted", text: created }),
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
