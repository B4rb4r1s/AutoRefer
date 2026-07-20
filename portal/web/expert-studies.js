// expert-studies.js — операторская страница экспертной валидации (§ 4.3.4):
// подготовка выборки, состав экспертов, наблюдение за ходом опроса.

const $ = (id) => document.getElementById(id);

let openId = null;
let lastServices = null;

async function init() {
  fetch("/health").then((r) => r.json())
    .then((h) => { $("version").textContent = h.version; }).catch(() => {});
  onServices(applyGating);
  refreshServices();
  setInterval(refreshServices, 10000);

  $("preview").addEventListener("click", previewSample);
  $("create").addEventListener("click", createStudy);
  $("reload").addEventListener("click", loadList);
  $("toggle-status").addEventListener("click", toggleStatus);
  await loadList();
}

// Отбор выборки читает прогоны и корпус из БД — без неё подготовка невозможна.
// Сервисы генерации/диагностики здесь не нужны: диагноз уже посчитан в прогонах.
function applyGating(svc) {
  lastServices = svc;
  const ok = serviceUp(svc, "db");
  $("gate-msg").textContent = ok ? "" : "Подготовка недоступна: нет БД.";
  $("create").disabled = !ok;
  $("preview").disabled = !ok;
}

function design() {
  const num = (id) => {
    const v = $(id).value.trim();
    return v === "" ? null : Number(v);
  };
  return {
    core: num("core") ?? 70, strata: num("strata") ?? 20,
    anchors: num("anchors") ?? 10, total: num("total"),
    min_per_class: num("min_per_class") ?? 10,
    source: $("source").value.trim() || null, seed: num("seed") ?? 0,
  };
}

function expertCodes() {
  return $("experts").value.split(",").map((s) => s.trim()).filter(Boolean);
}

async function previewSample() {
  $("msg").textContent = "";
  $("preview-out").textContent = "считаю…";
  try {
    const d = await api("/api/expert-studies/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ design: design() }),
    });
    const s = d.sizes, sample = d.sample || {};
    const byClass = Object.entries(sample.by_class || {})
      .sort().map(([k, v]) => `${k}: ${v}`).join(", ") || "—";
    $("preview-out").replaceChildren(
      el("div", { text: `Размеры: ядро ${s.core} · добор ${s.strata} · якоря ` +
                        `${s.anchors} = ${s.total}` }),
      el("div", { text: `Отобрано фактически: ${sample.total || 0} ` +
                        `(в пуле машинных ${d.pool.machine}, авторских ${d.pool.author})` }),
      el("div", { text: "По классам — " + byClass }));
    if ((sample.total || 0) < s.total) {
      $("preview-out").append(el("div", { class: "notice",
        text: "Материала в корпусе меньше запрошенного — выборка будет короче." }));
    }
  } catch (e) { $("preview-out").textContent = ""; $("msg").textContent = e.message; }
}

async function createStudy() {
  $("msg").textContent = "";
  const codes = expertCodes();
  if (!codes.length) { $("msg").textContent = "Укажите коды экспертов."; return; }
  $("create").disabled = true;
  try {
    const detail = await api("/api/expert-studies", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        label: $("label").value.trim() || null,
        design: design(), experts: codes,
      }),
    });
    await loadList();
    openDetail(detail.study.study_id);
  } catch (e) {
    $("msg").textContent = "Не создано — " + e.message;
  } finally {
    if (lastServices) applyGating(lastServices); else $("create").disabled = false;
  }
}

// ── Список ────────────────────────────────────────────────────────────
async function loadList() {
  const tbody = $("rows");
  try {
    const d = await api("/api/expert-studies");
    if (!d.items.length) {
      tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "muted",
        text: "исследований нет" })));
      return;
    }
    tbody.replaceChildren(...d.items.map(rowFor));
  } catch (e) {
    tbody.replaceChildren(el("tr", {}, el("td", { colspan: "7", class: "notice",
      text: e.message })));
  }
}

function rowFor(s) {
  const created = (s.created_at || "").replace("T", " ").slice(0, 19);
  return el("tr", { class: "clickable", onclick: () => openDetail(s.study_id) }, [
    el("td", { text: "#" + s.study_id }),
    el("td", { text: s.label || "—" }),
    el("td", {}, statusPill(s.status)),
    el("td", { text: String(s.items_count) }),
    el("td", { text: String(s.experts_count) }),
    el("td", { text: String(s.ratings_count) }),
    el("td", { class: "muted", text: created }),
  ]);
}

function statusPill(status) {
  const kind = { open: "c1", closed: "cl", draft: "" }[status] || "";
  return el("span", { class: "pill " + kind, text: status });
}

// ── Детали ────────────────────────────────────────────────────────────
async function openDetail(id) {
  openId = id;
  let d;
  try { d = await api("/api/expert-studies/" + id); }
  catch (e) { $("msg").textContent = e.message; return; }

  const s = d.study;
  $("detail-card").hidden = false;
  $("detail-id").textContent = `#${s.study_id} · ${s.label || "без названия"} · ${s.status}`;
  $("ratings-link").href = `/api/expert-studies/${s.study_id}/ratings`;
  $("toggle-status").textContent = s.status === "closed" ? "Открыть" : "Закрыть";
  $("toggle-status").dataset.next = s.status === "closed" ? "open" : "closed";

  const sample = d.sample || {};
  const roles = sample.by_role || {};
  $("detail-summary").replaceChildren(el("div", { class: "kv" }, [
    kvItem("Позиций", String(sample.items ?? s.items_count)),
    kvItem("Ядро", String(roles.core ?? 0)),
    kvItem("Добор классов", String(roles.strata ?? 0)),
    kvItem("Якоря", String((roles.anchor_author ?? 0) + (roles.anchor_degenerate ?? 0))),
    kvItem("Оценок", String(s.ratings_count)),
  ]));
  const byClass = Object.entries(sample.by_class || {}).sort();
  if (byClass.length) {
    $("detail-summary").append(el("div", { class: "terms" }, byClass.map(
      ([cls, n]) => el("span", { class: "pill" }, [classPill(cls), " × " + n]))));
  }

  const total = sample.items ?? s.items_count ?? 0;
  $("experts-rows").replaceChildren(...(d.experts || []).map((e) => {
    const pct = total ? Math.round((e.rated / total) * 100) : 0;
    const link = `/expert?study=${s.study_id}&expert=${encodeURIComponent(e.code)}`;
    return el("tr", {}, [
      el("td", { text: e.code }),
      el("td", { text: `${e.rated} из ${e.total}` }),
      el("td", {}, el("div", { class: "progressbar" },
        el("span", { style: `width:${pct}%` }))),
      el("td", {}, el("a", { href: link, target: "_blank", text: "открыть" })),
    ]);
  }));

  $("detail-design").textContent = JSON.stringify(s.design, null, 2);
  $("detail-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function toggleStatus() {
  const next = $("toggle-status").dataset.next;
  try {
    await api(`/api/expert-studies/${openId}/status?status=${next}`,
              { method: "POST" });
    await loadList();
    openDetail(openId);
  } catch (e) { $("msg").textContent = e.message; }
}

init();
