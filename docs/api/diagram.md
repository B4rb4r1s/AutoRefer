# Схема взаимодействия модулей по API (AutoRefer, Глава 3)

Сгенерировано в Фазе 1 (contract-first). Контракты — `shared/contracts/*`,
машинные спецификации — `docs/api/{kwe,kgs,portal}.openapi.json`.

## Компонентная диаграмма

```mermaid
flowchart LR
    subgraph Client["Оператор / браузер"]
        UI[Portal UI<br/>Jinja2 + HTMX]
    end

    subgraph Portal["portal :8080 — FastAPI (оркестратор)"]
        P_API[(REST + страницы)]
        KWEC[kwe_client]
        KGSC[kgs_client]
        TSMM[tsm_metrics]
        DB[(DATA/db.py)]
    end

    KWE["KWE :8008 — FastAPI<br/>извлечение терминов"]
    KGS["KGS :8010 — FastAPI<br/>реферирование + диагностика (TSM-ядро)"]
    TSM["TSM :8050 — Dash<br/>визуализация диагностики"]
    PG[("PostgreSQL<br/>publications / keywords /<br/>abstracts / similarity_metrics")]

    UI -->|HTTP| P_API
    P_API --> KWEC -->|POST /extract| KWE
    P_API --> KGSC -->|POST /summarize, /iterate| KGS
    P_API --> TSMM -->|compute_* лёгкие метрики| LOCAL[metrics_compute.py]
    P_API --> DB --> PG
    KGS -->|читает| PG
    TSM -->|читает| PG
    UI -. iframe .-> TSM

    KGS -. использует ядро .-> QK[shared q_kernel / diagnostics<br/>Q == q_inf, классы c1..c7]
```

## Сквозной сценарий: текст → реферат + диагностика

```mermaid
sequenceDiagram
    autonumber
    actor Op as Оператор
    participant Po as portal
    participant DB as PostgreSQL
    participant KW as KWE
    participant KG as KGS (+TSM-ядро)
    participant TM as TSM-метрики

    Op->>Po: текст статьи + параметры
    Po->>DB: add_publication()
    Po->>KW: POST /extract {text, config_overrides}
    KW-->>Po: ExtractionOutput {keywords[…], processing_meta}
    Po->>DB: add_extracted_keywords()

    alt mode = single (E2/E3)
        Po->>KG: POST /summarize {text, keywords, …}
        KG-->>Po: SummarizeResponse {summary, model, time_ms}
    else mode = iterative (E4/E5)
        Po->>KG: POST /iterate {text, keywords, calibration_name, t_max, θ₀}
        loop t = 0..T_max (Алгоритм 2.1)
            KG->>KG: generate → z-вектор → класс c1..c7 → Q_inf
            KG->>KG: θ_{t+1} по диагнозу (останов при c1 / стагнации)
        end
        KG-->>Po: IterateResponse {best_summary, best_q_inf, trajectory[…], stop_reason}
    end

    Po->>DB: add_machine_abstract()
    Po->>TM: compute(source, summary) лёгкие метрики
    TM-->>Po: {rouge, bleu, chrf, meteor, compression_ratio}
    Po->>DB: add_metric(comparison_type=text_vs_machine)
    Po-->>Op: реферат + Q + класс + метрики
```

## Эндпоинты (сводно)

| Сервис | Метод | Путь | Запрос → Ответ (shared.contracts) |
|---|---|---|---|
| KWE | POST | `/extract` | `kwe.ExtractRequest` → `kwe.ExtractionOutput` |
| KWE | GET | `/health` | → `kwe.HealthResponse` |
| KGS | POST | `/summarize` | `kgs.SummarizeRequest` → `kgs.SummarizeResponse` |
| KGS | POST | `/iterate` | `kgs.IterateRequest` → `kgs.IterateResponse` |
| KGS | GET | `/models` | → `kgs.ModelsResponse` |
| KGS | POST | `/load_model` | `kgs.LoadModelRequest` → `{status, model}` |
| KGS | GET/PUT | `/prompts` | `kgs.PromptsRequest` → диагностические промпты |
| KGS | GET | `/calibrations[/{name}]` | → список/содержимое профилей |
| portal | GET | `/api/health` | → `{status, version}` |

> Порт KWE: канон — **8008** (см. docs/plan.md §4.5; рассогласование compose будет
> устранено при сборке `docker/`). Реальные `/docs` (Swagger UI) и `/openapi.json`
> отдаёт каждый FastAPI-сервис при запуске.
