const $ = (id) => document.getElementById(id);
const dataPath = $("catalog-back").getAttribute("href");
const historyPath = dataPath === "/user/data" ? "/user/history" : "/history";
const params = new URLSearchParams(location.search);
const catalogParams = new URLSearchParams();
const PAGE_SIZE = 25;
const ABSTRACTS_PER_PAGE = 10;

function url(path, query) {
  const search = query.toString();
  return search ? path + "?" + search : path;
}

for (const name of ["q", "source", "tag", "has_abstracts", "sort", "page"]) {
  if (params.get(name)) catalogParams.set(name, params.get(name));
}

function fillFilter(select, values, selected) {
  const options = new Set(values);
  if (selected) options.add(selected);
  select.replaceChildren(el("option", { value: "", text: "Все" }),
    ...Array.from(options, (value) => el("option", { value, text: value })));
  select.value = selected;
}

async function loadFilters() {
  const source = catalogParams.get("source") || "";
  const tag = catalogParams.get("tag") || "";
  fillFilter($("catalog-source"), [], source);
  fillFilter($("catalog-tag"), [], tag);
  try {
    const data = await api("/api/data/publication-filters");
    fillFilter($("catalog-source"), data.sources, source);
    fillFilter($("catalog-tag"), data.tags, tag);
  } catch (error) {
    const status = $("catalog-filter-status");
    status.hidden = false;
    status.textContent = "Не удалось загрузить список корпусов и тегов. " + error.message;
  }
}

function pageLink(page, text) {
  const next = new URLSearchParams(catalogParams);
  if (page > 1) next.set("page", String(page));
  else next.delete("page");
  return el("a", { href: url(dataPath, next), class: "data-action", text });
}

function documentRow(doc) {
  return el("tr", {}, [
    el("td", {}, [
      el("a", { href: url(`${dataPath}/documents/${doc.id}`, catalogParams), text: doc.title }),
      el("small", { class: "muted", text: "#" + doc.id }),
    ]),
    el("td", { text: doc.source || "—" }),
    el("td", { text: doc.tag || "—" }),
    el("td", { text: doc.machine_abstracts_count }),
  ]);
}

async function loadCatalog() {
  $("catalog").hidden = false;
  for (const [param, field] of [
    ["q", "query"], ["has_abstracts", "has-abstracts"], ["sort", "sort"],
  ]) {
    if (catalogParams.has(param)) $("catalog-" + field).value = catalogParams.get(param);
  }
  $("catalog-filters").open = ["source", "tag", "has_abstracts"]
    .some((key) => catalogParams.has(key)) || catalogParams.get("sort") === "title";
  loadFilters();

  const requestedPage = Number(catalogParams.get("page"));
  const page = Number.isSafeInteger(requestedPage) && requestedPage > 0
    ? Math.min(requestedPage, Math.floor(Number.MAX_SAFE_INTEGER / PAGE_SIZE)) : 1;
  const query = new URLSearchParams(catalogParams);
  query.delete("page");
  query.set("limit", PAGE_SIZE);
  const offset = (page - 1) * PAGE_SIZE;
  query.set("offset", offset);
  const status = $("catalog-status");
  try {
    const { total, items } = await api(url("/api/data/publications", query));
    if (!total) {
      status.textContent = "Документы не найдены.";
      return;
    }
    if (!items.length) {
      status.textContent = "На этой странице больше нет документов.";
      $("catalog-pages").append(pageLink(Math.ceil(total / PAGE_SIZE), "К последней странице"));
      return;
    }
    status.textContent = `Документы ${offset + 1}–${offset + items.length} из ${total}`;
    $("catalog-rows").replaceChildren(...items.map(documentRow));
    $("catalog-table").hidden = false;
    const pages = $("catalog-pages");
    if (page > 1) pages.append(pageLink(page - 1, "← Назад"));
    if (offset + items.length < total) pages.append(pageLink(page + 1, "Далее →"));
  } catch (error) {
    status.textContent = "Не удалось загрузить документы. " + error.message;
  }
}

function originalText(doc) {
  const title = doc.full_text || !doc.clean_text ? "Оригинальный текст" : "Очищенный текст";
  const section = el("section", { class: "card document-original" }, el("h3", { text: title }));
  const text = doc.full_text || doc.clean_text;
  if (!text) {
    section.append(el("p", { class: "muted", text: "Текст публикации отсутствует." }));
    return section;
  }
  const area = el("textarea", { readonly: "", rows: 7, "aria-label": title, id: "document-text" });
  area.value = text;
  const toggle = el("button", {
    type: "button", text: "Развернуть текст", "aria-expanded": "false", "aria-controls": area.id,
    onclick: () => {
      const expanded = toggle.getAttribute("aria-expanded") !== "true";
      area.style.height = "";
      area.rows = expanded ? 22 : 7;
      toggle.textContent = expanded ? "Свернуть текст" : "Развернуть текст";
      toggle.setAttribute("aria-expanded", String(expanded));
    },
  });
  section.append(area, toggle);
  return section;
}

function abstractCard(abstract, metrics, open) {
  const model = [abstract.model_name, abstract.model_version].filter(Boolean).join(" ");
  const machine = abstract.abstract_type === "machine";
  const meta = [
    model && el("span", { text: model }),
    abstract.aspect && el("span", { text: "Аспект — " + abstract.aspect }),
    abstract.created_at && el("time", { datetime: abstract.created_at,
      text: abstract.created_at.replace("T", " ").slice(0, 16) }),
    abstract.diagnostic_class && classPill(abstract.diagnostic_class),
    abstract.q != null && el("span", { text: "Q " + fmtNum(abstract.q) }),
  ].filter(Boolean);
  const card = el("details", { class: "document-abstract", open: open ? "" : null }, [
    el("summary", {}, [
      el("span", { class: "pill", text: machine ? "Сгенерированный" : "Авторский" }),
      el("span", { class: "document-abstract-meta muted" }, meta),
    ]),
    el("div", { class: "summary-text", text: abstract.text }),
  ]);
  if (abstract.run_id != null) {
    card.append(el("a", { class: "document-run-link", href: `${historyPath}?run=${abstract.run_id}`,
      text: `Открыть прогон #${abstract.run_id}` }));
  }
  if (metrics.length) {
    card.append(el("details", {}, [
      el("summary", { text: "Метрики" }),
      el("div", { class: "document-metrics" }, el("table", {}, [
        el("thead", {}, el("tr", {}, ["Сравнение", "Метрика", "Значение"]
          .map((text) => el("th", { scope: "col", text })))),
        el("tbody", {}, metrics.map((metric) => el("tr", {}, [
          el("td", { text: metric.comparison_type }),
          el("td", { text: metric.metric_name }),
          el("td", { text: fmtNum(metric.metric_value, 4) }),
        ]))),
      ])),
    ]));
  }
  return card;
}

async function loadDocument(id) {
  $("catalog-document").hidden = false;
  $("catalog-back").href = url(dataPath, catalogParams);
  const content = $("catalog-document-content");
  const list = el("div");
  const status = el("p", { class: "muted", role: "status" });
  const more = el("button", { type: "button", text: "Показать ещё", hidden: "", onclick: loadPage });
  let offset = 0;
  let initialized = false;

  async function loadPage() {
    more.disabled = true;
    try {
      const query = new URLSearchParams({ abstracts_limit: ABSTRACTS_PER_PAGE,
        abstracts_offset: offset, keywords_per_method: 1, include_runs: true });
      const doc = await api(url(`/api/data/publications/${id}`, query));
      if (!initialized) {
        document.title = doc.title + " — AutoRefer Portal";
        const meta = ["#" + doc.id, doc.source, doc.tag].filter(Boolean).join(" · ");
        content.replaceChildren(
          el("h2", { class: "document-title", text: doc.title }),
          el("p", { class: "muted document-meta", text: meta }),
          originalText(doc),
          el("section", { class: "card" }, [el("h3", { text: "Рефераты" }), list, status, more]),
        );
        initialized = true;
      }
      const firstMachine = doc.abstracts.find((abstract) => abstract.abstract_type === "machine");
      for (const abstract of doc.abstracts) {
        list.append(abstractCard(abstract, doc.metrics.filter((m) => m.abstract_id === abstract.id),
          offset === 0 && abstract === (firstMachine || doc.abstracts[0])));
      }
      offset += doc.abstracts.length;
      status.textContent = doc.abstracts_total
        ? `Показано ${offset} из ${doc.abstracts_total}` : "У документа пока нет рефератов.";
      more.hidden = !doc.abstracts.length || offset >= doc.abstracts_total;
    } catch (error) {
      const message = "Не удалось загрузить " + (initialized ? "рефераты. " : "документ. ") + error.message;
      if (initialized) status.textContent = message;
      else content.replaceChildren(el("p", { class: "notice", role: "status", text: message }));
    } finally {
      more.disabled = false;
    }
  }

  loadPage();
}

const documentId = location.pathname.match(/\/data\/documents\/([0-9]+)\/?$/)?.[1];
if (documentId) loadDocument(documentId);
else loadCatalog();
