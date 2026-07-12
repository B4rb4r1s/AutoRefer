"""ch4lib — библиотека анализа Главы 4 (поверх снапшота results/snapshot/).

Модули:
    data   — загрузка снапшота, канонические фильтры, дедупликация;
    stats  — парные тесты (Wilcoxon), поправка Холма, bootstrap-CI;
    style  — стиль рисунков (палитра, rcParams), сохранение рисунков/таблиц.

Ноутбук ``chapter4_analysis.ipynb`` — единственный потребитель; математика
метрики Q НЕ дублируется (импортируется из ``modules/TSM/src`` в Фазе B).
"""

from . import data, qtools, stats, style  # noqa: F401
