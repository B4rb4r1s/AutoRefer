// expert.js — рабочее место эксперта (§ 4.3.4): слепое оценивание рефератов.
//
// Позиции приходят уже анонимизированными и в порядке этого эксперта (сервер
// не отдаёт ни модель, ни автоматическую оценку). Ответы сохраняются по мере
// заполнения, поэтому работу можно прервать и продолжить позже.

const $ = (id) => document.getElementById(id);
const STORE_KEY = "autorefer.expert";
const CRITERIA_KEYS = ["coherence", "consistency", "fluency", "relevance"];
const SCALE_ENDS = { 1: "1 — плохо", 5: "5 — отлично" };

let studyId = null;
let expertCode = null;
let criteria = [];
let defects = [];
let items = [];
let index = 0;
let saveTimer = null;

async function init() {
  $("switch").addEventListener("click", forget);
  $("start").addEventListener("click", start);
  $("prev").addEventListener("click", () => move(-1));
  $("next").addEventListener("click", () => move(1));
  $("next-unrated").addEventListener("click", gotoUnrated);
  $("comment").addEventListener("input", onEdit);

  const saved = readStore();
  const params = new URLSearchParams(location.search);
  const wanted = {
    study: Number(params.get("study")) || (saved && saved.study),
    expert: params.get("expert") || (saved && saved.expert),
  };
  await loadStudies(wanted);
  if (wanted.study && wanted.expert) start();
}

// ── Выбор исследования и эксперта ─────────────────────────────────────
async function loadStudies(wanted) {
  let listing;
  try { listing = await api("/api/expert-studies"); }
  catch (e) { $("chooser-msg").textContent = "Не удалось загрузить: " + e.message; return; }

  const open = listing.items.filter((s) => s.status !== "draft");
  if (!open.length) {
    $("chooser-msg").textContent = "Нет доступных исследований — обратитесь к организатору.";
    return;
  }
  $("study").replaceChildren(...open.map((s) => el("option", {
    value: s.study_id,
    text: `#${s.study_id} · ${s.label || "без названия"}` +
          (s.status === "closed" ? " (закрыто)" : ""),
  })));
  if (wanted.study) $("study").value = String(wanted.study);
  $("study").addEventListener("change", () => loadExperts());
  await loadExperts(wanted.expert);
}

async function loadExperts(preferred) {
  const id = Number($("study").value);
  if (!id) return;
  try {
    const detail = await api("/api/expert-studies/" + id);
    const codes = detail.experts || [];
    if (!codes.length) {
      $("expert").replaceChildren(el("option", { text: "(экспертов нет)" }));
      return;
    }
    $("expert").replaceChildren(...codes.map((e) => el("option", {
      value: e.code, text: `${e.code} — оценено ${e.rated} из ${e.total}`,
    })));
    if (preferred) $("expert").value = preferred;
  } catch (e) { $("chooser-msg").textContent = e.message; }
}

async function start() {
  studyId = Number($("study").value);
  expertCode = $("expert").value;
  if (!studyId || !expertCode) {
    $("chooser-msg").textContent = "Выберите исследование и эксперта."; return;
  }
  let work;
  try { work = await api(`/api/expert-studies/${studyId}/worklist?expert=` +
                         encodeURIComponent(expertCode)); }
  catch (e) { $("chooser-msg").textContent = e.message; return; }

  criteria = work.criteria || [];
  defects = work.defects || [];
  items = work.items || [];
  if (!items.length) {
    $("chooser-msg").textContent = "В исследовании нет позиций."; return;
  }
  writeStore({ study: studyId, expert: expertCode });
  $("who").textContent = `исследование #${studyId} · эксперт ${expertCode}`;
  $("chooser").hidden = true;
  $("work").hidden = false;
  $("switch").hidden = false;
  index = firstUnrated();
  render();
}

function forget() {
  localStorage.removeItem(STORE_KEY);
  location.href = "/expert";
}

function readStore() {
  try { return JSON.parse(localStorage.getItem(STORE_KEY) || "null"); }
  catch (e) { return null; }
}
function writeStore(value) {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(value)); } catch (e) { /* нет места — не критично */ }
}

// ── Отрисовка позиции ─────────────────────────────────────────────────
function current() { return items[index]; }

function isRated(item) {
  const r = item.rating;
  return !!r && CRITERIA_KEYS.every((k) => r[k] != null);
}

function firstUnrated() {
  const i = items.findIndex((it) => !isRated(it));
  return i === -1 ? 0 : i;
}

function render() {
  const item = current();
  const rating = item.rating || {};

  $("counter").textContent = `Позиция ${index + 1} из ${items.length}`;
  const done = items.filter(isRated).length;
  $("done-count").textContent = `оценено ${done} из ${items.length}`;
  $("bar").style.width = Math.round(done / items.length * 100) + "%";
  $("pub-title").textContent = item.publication_title || "";
  $("original").textContent = item.original_text || "(текст документа недоступен)";
  $("summary").textContent = item.summary_text || "";

  // Критерии — шкала 1–5.
  $("criteria").replaceChildren(...criteria.map((c) => {
    const scale = el("div", { class: "scale" }, [
      el("span", { class: "ends", text: SCALE_ENDS[1] }),
      ...[1, 2, 3, 4, 5].map((v) => el("label", {}, [
        el("input", {
          type: "radio", name: "crit-" + c.key, value: v,
          ...(Number(rating[c.key]) === v ? { checked: "checked" } : {}),
          onchange: onEdit,
        }),
        document.createTextNode(String(v)),
      ])),
      el("span", { class: "ends", text: SCALE_ENDS[5] }),
    ]);
    return el("div", { class: "criterion" }, [
      el("span", { class: "title", text: c.title || c.key }), scale]);
  }));

  // Чек-лист недостатков.
  const marked = new Set(rating.defects || []);
  $("defects").replaceChildren(...defects.map((d) => el("label", {}, [
    el("input", {
      type: "checkbox", value: d.code,
      ...(marked.has(d.code) ? { checked: "checked" } : {}),
      onchange: onEdit,
    }),
    document.createTextNode(d.title || d.code),
  ])));

  $("comment").value = rating.comment || "";
  $("prev").disabled = index === 0;
  $("next").disabled = index >= items.length - 1;
  $("saved").textContent = "";
  $("work-msg").textContent = "";
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ── Сбор и сохранение ─────────────────────────────────────────────────
function collect() {
  const rating = { defects: [], comment: $("comment").value.trim() || null };
  for (const c of criteria) {
    const checked = document.querySelector(`input[name="crit-${c.key}"]:checked`);
    rating[c.key] = checked ? Number(checked.value) : null;
  }
  rating.defects = [...$("defects").querySelectorAll("input:checked")]
    .map((i) => i.value);
  return rating;
}

// Автосохранение с дебаунсом: эксперт правит несколько полей подряд, слать
// запрос на каждый клик незачем.
function onEdit() {
  const item = current();
  item.rating = collect();
  const done = items.filter(isRated).length;
  $("done-count").textContent = `оценено ${done} из ${items.length}`;
  $("bar").style.width = Math.round(done / items.length * 100) + "%";
  $("saved").textContent = "сохранение…";
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 500);
}

async function save() {
  const item = current();
  const rating = item.rating || {};
  try {
    await api(`/api/expert-studies/${studyId}/ratings`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        expert: expertCode, item_id: item.item_id,
        coherence: rating.coherence, consistency: rating.consistency,
        fluency: rating.fluency, relevance: rating.relevance,
        defects: rating.defects || [], comment: rating.comment,
      }),
    });
    $("saved").textContent = "сохранено";
  } catch (e) {
    $("saved").textContent = "";
    $("work-msg").textContent = "Не сохранено: " + e.message;
  }
}

// ── Навигация ─────────────────────────────────────────────────────────
async function move(step) {
  clearTimeout(saveTimer);
  await save();
  const next = index + step;
  if (next < 0 || next >= items.length) return;
  index = next;
  render();
}

async function gotoUnrated() {
  clearTimeout(saveTimer);
  await save();
  const i = items.findIndex((it) => !isRated(it));
  if (i === -1) {
    $("work-msg").textContent = "Все позиции оценены — спасибо!";
    return;
  }
  index = i;
  render();
}

// Незакрытое сохранение при уходе со страницы.
window.addEventListener("beforeunload", () => {
  if (saveTimer) { clearTimeout(saveTimer); save(); }
});

init();
