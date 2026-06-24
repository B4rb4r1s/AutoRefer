# shared/ — общие контракты AutoRefer

Единый источник истины для типов на границах модулей (Фаза 1, contract-first).
Import-light: только `pydantic` + stdlib (без stanza/torch), чтобы пакет можно
было использовать в портале, раннере экспериментов и скриптах экспорта.

```
shared/
  __init__.py            # CONTRACTS_VERSION
  contracts/
    comparisons.py       # ComparisonType (БД) ↔ TSM-коды (OT-AR/OT-SR/AR-SR)
    calibration.py       # CalibrationProfile (схема профиля + поле encoder, Ф2.3)
    kwe.py               # ExtractRequest / KeywordOutput / ExtractionOutput
    kgs.py               # Summarize*/Iterate* + служебные
    experiment.py        # ExperimentManifest, E1–E5, маппинг истор. имён (Фаза 3)
```

**Версионирование контрактов:** `shared.CONTRACTS_VERSION` (semver).

**OpenAPI:** `./.auref/bin/python scripts/export_openapi.py` → `docs/api/*.openapi.json`.
Реальные сервисы отдают `/docs` (Swagger UI) и `/openapi.json` при запуске.

> Примечание по миграции: пока модули не переехали в `modules/` и docker-монтирования
> не обновлены, рабочие контейнеры НЕ импортируют `shared/` жёстко. Типизация клиентов
> (`kwe_client`/`kgs_client` → модели вместо сырых dict) выполняется вместе с переездом
> структуры/контейнеров, чтобы не сломать работающий портал. См. docs/decisions.md ADR-0003.
