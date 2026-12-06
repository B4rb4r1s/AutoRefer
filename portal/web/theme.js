(() => {
  const key = "autorefer-theme";
  const themes = new Set(["system", "light", "dark"]);

  function readTheme() {
    try {
      const theme = localStorage.getItem(key);
      if (themes.has(theme)) return theme;
    } catch {
      // Тема системы остаётся доступной при заблокированном хранилище.
    }
    return "system";
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
  }

  applyTheme(readTheme());
  window.addEventListener("storage", (event) => {
    if (event.key !== key && event.key !== null) return;
    const theme = readTheme();
    applyTheme(theme);
    const field = document.getElementById("theme-choice");
    if (field) field.value = theme;
  });

  document.addEventListener("DOMContentLoaded", () => {
    const field = document.getElementById("theme-choice");
    if (!field) return;
    const status = document.getElementById("theme-status");
    field.value = document.documentElement.dataset.theme;
    field.addEventListener("change", () => {
      const theme = field.value;
      applyTheme(theme);
      try {
        localStorage.setItem(key, theme);
        status.textContent = "Тема сохранена.";
      } catch {
        status.textContent = "Тема применена. Браузер заблокировал сохранение.";
      }
    });
  });
})();
