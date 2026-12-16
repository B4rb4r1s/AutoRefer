"use strict";

function storage(service, title, label, example) {
  const panel = document.querySelector("template").content.firstElementChild.cloneNode(true);
  document.querySelector("main").append(panel);
  const el = selector => panel.querySelector(selector);
  el("h3").textContent = title;
  el("label span").textContent = label;
  const input = el("input");
  input.placeholder = example;
  const url = "/api/model-storage/" + service;
  let timer;

  function message(text, error = false) {
    const status = el("[role=status]");
    status.textContent = text;
    status.style.color = error ? "var(--bad)" : "";
  }

  function disable(busy) {
    panel.querySelectorAll("button:not(.refresh)").forEach(btn => btn.disabled = busy);
  }

  async function request(options) {
    const response = await fetch(url, {cache: "no-store", ...options});
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Ошибка сервиса");
    return result;
  }

  async function change(action, name) {
    if (!name) return input.focus();
    const warning = service === "tsm"
      ? "Будут удалены все локальные версии энкодера. Профили сохранятся, но для расчёта может понадобиться повторная загрузка."
      : "Модель станет недоступна всем пользователям этого сервера Ollama.";
    if (action === "delete" && !confirm('Удалить «' + name + '»?\n' + warning)) return;
    clearTimeout(timer);
    disable(true);
    el(".refresh").disabled = true;
    try {
      await request({method: "POST", headers: {"Content-Type": "application/json"},
                     body: JSON.stringify({action, name})});
      if (action === "download") input.value = "";
      await refresh();
    } catch (error) {
      message(error.message, true);
      el(".refresh").disabled = false;
      disable(false);
    }
  }

  async function setDefault(name) {
    disable(true);
    el(".refresh").disabled = true;
    try {
      const params = new URLSearchParams({action: "default_encoder", value: name});
      const response = await fetch("/api/profile-settings?" + params, {method: "POST"});
      if (!response.ok) throw new Error((await response.json()).detail || "Ошибка TSM");
      await refresh();
    } catch (error) {
      message(error.message, true);
      el(".refresh").disabled = false;
      disable(false);
    }
  }

  async function refresh() {
    clearTimeout(timer);
    el(".refresh").disabled = true;
    disable(true);
    try {
      const data = await request();
      const {installed, suggestions, job} = data;
      el(".count").textContent = installed.length ? "На диске · " + installed.length : "На диске пока нет моделей";
      el(".models").replaceChildren();
      for (const name of installed) {
        const row = document.createElement("li");
        row.className = "line";
        const text = document.createElement("strong");
        text.textContent = name;
        const remove = document.createElement("button");
        remove.className = "danger";
        remove.textContent = "Удалить";
        remove.onclick = () => change("delete", name);
        const actions = document.createElement("div");
        actions.className = "presets";
        if (service === "tsm") {
          if (name === data.default) text.textContent += " · энкодер сервиса";
          else {
            const choose = document.createElement("button");
            choose.textContent = "По умолчанию";
            choose.title = "Для новых калибровок TSM. Готовые профили сохранят свой энкодер.";
            choose.onclick = () => setDefault(name);
            actions.append(choose);
          }
        }
        actions.append(remove);
        row.append(text, actions);
        el(".models").append(row);
      }
      el(".presets").replaceChildren();
      for (const name of suggestions.filter(n => !installed.includes(n))) {
        const preset = document.createElement("button");
        preset.textContent = name;
        preset.onclick = () => { input.value = name; input.focus(); };
        el(".presets").append(preset);
      }
      el(".model-default").textContent = "По умолчанию — " + data.default +
        (el(".presets").childElementCount ? ". Выберите имя для скачивания или введите своё." : "");
      disable(Boolean(job?.running));
      if (job?.running) {
        message((job.action === "download" ? "Скачиваем " : "Удаляем ") + job.name + "…");
        timer = setTimeout(refresh, 2500);
      } else if (job?.error) message(job.error, true);
      else message(job ? "Последняя операция завершена · " + job.name : "");
    } catch (error) {
      el(".count").textContent = "Список недоступен";
      for (const selector of [".models", ".presets", ".model-default"]) el(selector).replaceChildren();
      message(error.message, true);
    } finally {
      el(".refresh").disabled = false;
    }
  }

  el("form").onsubmit = event => {
    event.preventDefault();
    change("download", input.value.trim());
  };
  el(".refresh").onclick = refresh;
  refresh();
}

storage("kgs", "KGS · Ollama", "Название модели и тег", "qwen2.5:7b-instruct");
storage("tsm", "TSM · BERTScore", "Энкодер на Hugging Face", "ai-forever/ruRoberta-large");
