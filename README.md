# AutoRefer — система автоматического реферирования научных публикаций

Исследовательская программная система для **автоматического реферирования
русскоязычных научных текстов с диагностической обратной связью**. Разработана
как экспериментальный стенд диссертации (Глава 4): извлечение ключевых терминов,
итерационная генерация рефератов локальной языковой моделью и диагностическая
оценка качества по калибруемой метрике.

Система построена из **четырёх самодостаточных сервисов**, связываемых
оркестратором **Portal**, и общего слоя данных **PostgreSQL**. Сквозной принцип
разработки — *чем проще, тем лучше*: синхронные HTTP-вызовы, фоновые задачи без
брокеров, состояние процессов в БД, чёткое разделение ответственности.

---

## 1. Состав системы

| Компонент | Назначение | Порт | Технологии |
|---|---|---|---|
| **KWE** | Извлечение ключевых терминов (обход дерева зависимостей + 4-факторное ранжирование) | 8008 | FastAPI, Stanza, pymorphy3, razdel |
| **KGS** | Итерационное реферирование локальной LLM с коррекцией по обратной связи | 8010 | FastAPI, Transformers / Ollama |
| **TSM** | Диагностическая оценка (класс c1…c7, метрика Q, вектор z) и калибровка профилей | 8020 | FastAPI, BERTScore, SciPy |
| **TSM-дашборд** | Визуализация диагностики, рисунки Главы 4 | 8050 | Dash, Plotly |
| **Portal** | Оркестратор и главное приложение (операторский интерфейс) | 8080 | FastAPI, vanilla JS |
| **БД** | Общий корпус, термины, рефераты, метрики, прогоны | 5534 | PostgreSQL 17 |
| **Ollama** | Сервис генерации (веса локальной LLM) | 11434 | Ollama |

**Разделение ответственности (строго):** метрики и калибровку считает только
**TSM**; модели генерации грузит только **KGS**; термины извлекает **KWE**, а
передаёт их в KGS — **Portal**. Portal не содержит математики оценки и не
загружает модели — он только оркеструет и предъявляет результат оператору.

---

## 2. Структурная схема программной системы

> Блок-схема в нотации **ГОСТ 19.701-90** (ЕСПД. Схемы алгоритмов, программ,
> данных и систем). Соответствие символов — в легенде под схемой.

```mermaid
flowchart TD
    OP["Оператор"]:::actor

    subgraph PORTAL["Portal — оркестратор и главное приложение · :8080"]
        WEB["Веб-интерфейс (vanilla JS):<br/>консоль · эксперименты · исследования ·<br/>калибровка · история"]
        API["FastAPI · /api/* (21 операция)"]
        ORCH[["Оркестратор + фоновые задачи"]]
    end

    KWE["KWE · :8008<br/>извлечение терминов"]:::svc
    KGS["KGS · :8010<br/>реферирование LLM"]:::svc
    TSM["TSM · :8020<br/>диагностика · калибровка"]:::svc
    OLL["Ollama · :11434<br/>локальная LLM"]:::svc
    DASH["Дашборд TSM · :8050"]:::svc
    DB[("PostgreSQL<br/>общая БД")]:::db

    OP --> WEB --> API --> ORCH
    ORCH -->|"POST /extract"| KWE
    ORCH -->|"POST /summarize · /iterate"| KGS
    ORCH -->|"POST /calibrate"| TSM
    KGS -->|"POST /diagnose"| TSM
    KGS --> OLL
    ORCH --> DB
    KGS --> DB
    TSM --> DB
    DASH --> DB
    KWE -.-> DB

    classDef actor fill:#e8e8e8,stroke:#333,color:#000
    classDef svc fill:#dceefb,stroke:#3b7bd4,color:#000
    classDef db fill:#e7f5e7,stroke:#2e9e44,color:#000
```

**Легенда (ГОСТ 19.701-90):** прямоугольник — *процесс*; прямоугольник с
двойными боковыми гранями (`Оркестратор`) — *предопределённый процесс
(подпрограмма)*; цилиндр — *запоминаемые данные (БД)*; линии со стрелками —
*потоки управления/данных*; штриховая линия — *необязательное обращение*.

---

## 3. Диаграмма вариантов использования

> UML Use-Case. Первичный актёр — **Оператор**; вторичные актёры — внешние
> сервисы KWE / KGS / TSM, участвующие в реализации вариантов.

```mermaid
flowchart LR
    OP(["👤 Оператор"]):::actor

    subgraph SYS["Система AutoRefer (Portal)"]
        U1(["Выполнить одиночный прогон"])
        U2(["Запустить эксперимент над выборкой"])
        U3(["Запустить факторное исследование"])
        U4(["Управлять калибровкой профилей"])
        U5(["Просматривать историю и результаты"])
        U6(["Экспортировать сводные таблицы"])
        U7(["Наблюдать доступность сервисов"])
    end

    KWE["«сервис»<br/>KWE"]:::ext
    KGS["«сервис»<br/>KGS"]:::ext
    TSM["«сервис»<br/>TSM"]:::ext

    OP --- U1 & U2 & U3 & U4 & U5
    U2 -. «extend» .-> U6
    U3 -. «extend» .-> U6
    U1 -. «include» .-> U7
    U1 --- KWE & KGS & TSM
    U2 --- KWE & KGS & TSM
    U3 --- KWE & KGS & TSM
    U4 --- TSM

    classDef actor fill:#e8e8e8,stroke:#333,color:#000
    classDef ext fill:#f5efe0,stroke:#c98a1e,color:#000
```

---

## 4. Диаграмма последовательности (сквозной сценарий)

> UML Sequence. Обработка одного документа: текст → термины → реферат →
> диагноз → сохранение. Длительные сценарии исполняются **в фоне**, состояние
> ведётся в БД.

```mermaid
sequenceDiagram
    actor OP as Оператор
    participant P as Portal
    participant DB as БД
    participant KWE as KWE
    participant KGS as KGS
    participant TSM as TSM

    OP->>P: POST /api/runs (текст/документ + конфигурация)
    P->>DB: создать прогон (status = pending)
    P-->>OP: 202 Accepted (run_id)

    Note over P,DB: фоновая задача

    P->>DB: status = running · шаг = «подготовка»
    P->>KWE: POST /extract (текст, метод, top_k)
    KWE-->>P: ранжированные термины K
    P->>DB: сохранить извлечённые термины

    P->>KGS: POST /iterate (текст, K, θ₀, профиль)
    loop итерации t = 1..T_max
        KGS->>TSM: POST /diagnose (оригинал, реферат, профиль)
        TSM-->>KGS: класс c1…c7, Q, z(lex,sem,comp)
        Note over KGS: коррекция θ по политике π
    end
    KGS->>DB: реферат r* (таблица abstracts)
    TSM->>DB: метрики (similarity_metrics)
    KGS-->>P: r*, класс, Q, траектория H

    P->>DB: итог прогона (status = done)
    OP->>P: GET /api/runs/{id}
    P-->>OP: реферат, класс, Q, тайминги, траектория
```

---

## 5. Диаграмма потоков данных (ДПД)

> Диаграмма потоков данных, декомпозиция уровня 1 (нотация Гейна—Сарсона).
> Круг — *процесс*, прямоугольник — *внешняя сущность*, цилиндр — *накопитель
> данных* (таблица БД), стрелка — *поток данных*.

```mermaid
flowchart LR
    OP["Оператор<br/>(внешняя сущность)"]:::ext

    P0(("0<br/>Загрузка<br/>документов")):::proc
    P1(("1<br/>Извлечение<br/>терминов")):::proc
    P2(("2<br/>Генерация<br/>реферата")):::proc
    P3(("3<br/>Диагностика,<br/>калибровка")):::proc
    P4(("4<br/>Оркестрация<br/>и учёт")):::proc

    D1[("D1 · publications")]:::store
    D2[("D2 · publication_keywords")]:::store
    D3[("D3 · abstracts")]:::store
    D4[("D4 · similarity_metrics")]:::store
    D5[("D5 · portal_runs")]:::store

    OP -->|"PDF (файлы/каталог)"| P0
    P0 -->|"текст + инлайн-таблицы"| D1
    P0 -->|"статус разбора"| OP
    OP -->|"текст, конфигурация"| P4
    P4 -->|"статус, результаты"| OP
    P4 -->|"текст"| P1
    P1 -->|"термины K"| P4
    P4 -->|"термины"| D2
    P4 -->|"текст, K, θ₀"| P2
    P2 -->|"оригинал + реферат"| P3
    P3 -->|"класс, Q, z"| P2
    P2 -->|"реферат r*"| D3
    P3 -->|"метрики"| D4
    P4 -->|"публикация"| D1
    P4 <-->|"конфигурация, статус, итог"| D5

    classDef ext fill:#e8e8e8,stroke:#333,color:#000
    classDef proc fill:#dceefb,stroke:#3b7bd4,color:#000
    classDef store fill:#e7f5e7,stroke:#2e9e44,color:#000
```

---

## 6. Диаграмма состояний прогона

> UML Statechart. Жизненный цикл записи `portal_runs` (одиночный прогон,
> эксперимент, элемент, калибровка, исследование). Состояние — **в БД**, чтобы
> переживать перезапуск процесса.

```mermaid
stateDiagram-v2
    [*] --> pending: POST /api/runs · /experiments · /studies · /calibrations
    pending --> running: фоновая задача стартовала
    pending --> cancelled: отмена до старта
    running --> done: успешно завершён
    running --> error: сбой сервиса или данных
    running --> cancelled: мягкая отмена (на границе шага/документа)
    pending --> interrupted: перезапуск портала
    running --> interrupted: перезапуск портала
    done --> [*]
    error --> [*]
    cancelled --> [*]
    interrupted --> running: возобновление (идемпотентно, §9)
```

---

## 7. Диаграмма состояний интерфейса

> UML Statechart операторской консоли (страница «Новый прогон»). Отражает
> реактивную блокировку операций по доступности сервисов (§7).

```mermaid
stateDiagram-v2
    [*] --> Настройка
    Настройка --> Настройка: правка конфигурации (режим, θ₀, термины, профиль)
    Настройка --> Заблокировано: нет KGS / TSM / БД
    Заблокировано --> Настройка: сервисы восстановлены
    Настройка --> Проверка: «Запустить»
    Проверка --> Настройка: ошибка валидации (нет текста/профиля)
    Проверка --> Отправка: конфигурация корректна
    Отправка --> Слежение: 202 (run_id)
    Отправка --> Настройка: ошибка запуска
    Слежение --> Слежение: опрос статуса — подготовка / извлечение / генерация
    Слежение --> Результат: done / error / cancelled
    Результат --> Настройка: новый прогон
```

Навигация между разделами интерфейса (шесть страниц одного приложения):

```mermaid
flowchart LR
    C["Новый прогон /"] --- E["Эксперименты /experiments"]
    E --- S["Исследования /studies"]
    S --- K["Калибровка /calibration"]
    K --- H["История /history"]
    H --- D["API /docs"]
    C -. «запуск эксперимента» .-> E
    C -. «запуск исследования» .-> S
    E & S & K -. «прогоны» .-> H
```

---

## 8. Схема данных (ER)

> Общая БД. Таблицы `publications … similarity_metrics` — исследовательский
> корпус (владелец схемы — слой `data/`); `portal_runs` — состояние прогонов
> оркестратора (миграция портала).

```mermaid
erDiagram
    publications           ||--o{ publication_keywords : "имеет"
    keywords               ||--o{ publication_keywords : "нормализует"
    extraction_methods     ||--o{ publication_keywords : "метод"
    publications           ||--o{ abstracts            : "рефераты"
    models                 ||--o{ abstracts            : "модель"
    publications           ||--o{ similarity_metrics   : "метрики"
    abstracts              ||--o{ similarity_metrics   : "оценивается"
    publications           ||--o{ portal_runs          : "прогон над"
    portal_runs            ||--o{ portal_runs          : "parent (study→exp→item)"

    publications {
        int id PK
        text title
        text full_text
        text clean_text
        varchar source "480 · 17k · portal"
        varchar tag
    }
    abstracts {
        int id PK
        int publication_id FK
        varchar abstract_type "author · machine"
        text text
        int model_id FK
        jsonb keywords_config "θ · Q · stop_reason"
    }
    similarity_metrics {
        int id PK
        int publication_id FK
        int abstract_id FK
        varchar comparison_type "text_vs_author · text_vs_machine"
        varchar metric_name "ROUGE-L-P · BERTScore-F1 · compression_ratio_chars"
        float metric_value
    }
    portal_runs {
        int id PK
        varchar kind "single · experiment · experiment_item · calibration · study"
        int parent_id FK
        varchar status "pending · running · done · error · cancelled · interrupted"
        int publication_id FK
        jsonb config "конфигурация · провенанс"
        jsonb result "класс · Q · z · тайминги · сводка"
        jsonb progress
    }
    publication_keywords {
        int id PK
        int publication_id FK
        int keyword_id FK
        varchar source "author · extracted"
        float weight
        int extraction_method_id FK
    }
```

---

## 9. Структурная декомпозиция Portal

> Схема программной системы (ГОСТ 19.701-90): модули оркестратора и их связи.
> Клиентский слой изолирует контракты соседей; движки надстраиваются друг над
> другом (исследование → эксперимент → сквозной прогон).

```mermaid
flowchart TD
    API["api.py · FastAPI-маршруты"]
    subgraph ENGINES["Движки (фоновые задачи)"]
        ORCH["orchestrator.py<br/>сквозной прогон 1 документа"]
        EXP["experiments.py<br/>пакетный прогон над выборкой"]
        STU["study.py<br/>факторный перебор (Глава 4)"]
        CAL["calibration.py<br/>калибровка через TSM"]
    end
    subgraph IO["Ввод-вывод и данные"]
        CLI["clients/ · kwe · kgs · tsm"]
        DBM["db.py · PortalDB (portal_runs)"]
        RES["results.py · CSV/MD/LaTeX"]
        HLT["health.py · индикаторы"]
    end
    TASKS["tasks.py · фоновые задачи"]
    CFG["config.py · адреса, DSN, таймауты"]

    API --> TASKS --> ORCH & EXP & STU & CAL
    STU --> EXP --> ORCH
    ORCH --> CLI & DBM
    CAL --> CLI & DBM
    EXP --> RES
    STU --> RES
    API --> HLT & DBM
    CLI -.-> CFG
```

---

## 10. Порты и переменные окружения

| Сервис | Внешний порт | В сети compose |
|---|---|---|
| Portal | `8080` | `portal:8080` |
| KWE | `8008` | `kwe:8008` |
| KGS | `8010` | `kgs:8010` |
| TSM (API) | `8020` | `tsm:8020` |
| TSM (дашборд) | `8050` | `tsm-dashboard:8050` |
| Ollama | `11434` | `ollama:11434` |
| PostgreSQL | `5534` | `db:5432` |
| KWE GUI (демо) | `8501` | `kwe-gui:8501` |

Ключевые переменные (полный перечень — [`.env.example`](.env.example)):

| Переменная | Назначение |
|---|---|
| `DB_DSN` | Строка подключения к общей БД (строго; портал/KGS/TSM не уходят в живую удалённую БД) |
| `KWE_URL` · `KGS_URL` · `TSM_URL` | Адреса сервисов для оркестратора |
| `KGS_BACKEND` | Бэкенд генерации: `ollama` \| `transformers` \| `dummy` |
| `BERTSCORE_DEVICE` | `cpu` \| `cuda` — устройство семантической метрики TSM |
| `PORTAL_*_DUMMY` | Клиенты-заглушки портала (проверка UX без сервисов) |

---

## 11. Быстрый старт (Docker Compose)

Единый стенд поднимает все сервисы; внутри сети они находят друг друга по имени.
Требуется живая копия БД в `data/articles_pgdata/` (том PostgreSQL).

```bash
# Сервер с GPU — полный стек:
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:7b-instruct   # один раз, качает веса
#   → Portal:  http://localhost:8080
#   → Дашборд TSM: http://localhost:8050
#   → Демо-страницы компонентов: KWE :8008/docs, KGS :8010/docs, TSM :8020/docs

# Проверка интерфейса без тяжёлых моделей (клиенты-заглушки портала):
PORTAL_KWE_DUMMY=true PORTAL_KGS_DUMMY=true PORTAL_TSM_DUMMY=true \
  docker compose up --build portal db

# Демо-GUI KWE (Streamlit) — по профилю:
docker compose --profile demo up kwe-gui
```

GPU включается раскомментированием блоков `deploy.resources` в
[`docker-compose.yaml`](docker-compose.yaml) (нужен `nvidia-container-toolkit`)
и `BERTSCORE_DEVICE=cuda` для TSM.

---

## 12. Структура репозитория

```
AutoRefer/
├── docker-compose.yaml        # общий стенд всех сервисов
├── .env.example               # переменные окружения
├── portal/                    # оркестратор и главное приложение (:8080)
│   ├── src/                   # api, orchestrator, experiments, study, calibration,
│   │                          #   clients/, db, health, results, tasks, config
│   ├── web/                   # операторский интерфейс (vanilla JS, 6 страниц)
│   └── tests/                 # контракты, клиенты, движки, e2e (52 теста)
├── modules/
│   ├── KWE/                   # извлечение ключевых терминов (:8008)
│   ├── KGS/                   # итерационное реферирование LLM (:8010)
│   └── TSM/                   # диагностика, калибровка, дашборд (:8020 / :8050)
├── data/                      # общий слой БД: db.py, schema.sql, migrations/,
│                              #   articles_pgdata/ (том PostgreSQL, вне VCS)
└── CHANGELOG.md               # сводки по фазам всех модулей
```

Каждый модуль самодостаточен: имеет собственные `README.md`, `Dockerfile`,
`docs/api/*.openapi.json` и тесты.

---

## 13. Метод (кратко)

0. **Загрузка корпуса.** Оператор пополняет корпус через страницу «Данные»:
   PDF-файлы или каталог на сервере → извлечение текстового слоя (PyMuPDF) с
   сохранением таблиц **инлайн-разметкой Markdown**, очистка (список литературы,
   колонтитулы) → предпросмотр с правкой → запись в `publications` (дедуп по
   хэшу содержимого). Сканы отбраковываются по длине текста (без OCR).
1. **KWE** извлекает ключевые термины *K(d)* обходом дерева синтаксических
   зависимостей с четырёхфакторным ранжированием (TF-IDF, C-value, TextRank,
   позиция) — оригинальный вклад работы.
2. **KGS** порождает реферат локальной LLM по промпту *T(d, K, θ)* и
   **итерационно** его правит: на каждом шаге получает от TSM диагноз и
   корректирует параметры θ по политике π (режимы E1–E5 — комбинации трёх
   бинарных признаков).
3. **TSM** сводит два текста к вектору отклонений *z = (z_lex, z_sem, z_comp)*,
   классифицирует состояние (**c1** — целевая зона … **c7**) и вычисляет
   интегральную метрику качества **Q ∈ [0, 1]**; пороги и нормировка берутся из
   **калибровочного профиля**, построенного по парам «оригинал — авторский
   реферат».
4. **Portal** оркеструет сценарий, ведёт эксперименты и факторный перебор
   конфигураций Главы 4, сохраняет результаты в БД и выгружает сводные таблицы
   (CSV / Markdown / LaTeX).

---

## 14. Тестирование

```bash
# Портал (через WSL-venv .auref): контракты, клиенты, движки, e2e
.auref/bin/python -m pytest portal/tests -q          # 52 теста
# Компоненты — в своих каталогах (см. их README):
#   modules/KWE  — 61 тест ; modules/KGS — 68 ; modules/TSM — 42+
```

E2E-тесты портала и живой стенд используют локальную БД (`data/articles_pgdata`),
поднимаемую через `docker compose up db`; без БД такие тесты пропускаются.

---

## 15. Соответствие ГОСТ

Схемы раздела оформлены с опорой на действующие стандарты ЕСПД:

- **ГОСТ 19.701-90** (ИСО 5807-85) — символы схем алгоритмов, программ, данных
  и систем: структурные схемы (§2, §9) и накопители данных в ДПД (§5);
- **UML-нотация** для диаграмм вариантов использования (§3), последовательности
  (§4) и состояний (§6, §7) — как расширение, согласованное с практикой
  документирования по ЕСПД;
- **ГОСТ 19.402-78 / 19.404-79** — стиль описания программы и пояснительной
  записки, которому следует настоящий документ и `README` компонентов.

Диаграммы приведены в текстовом формате Mermaid (рендерятся в Markdown-браузерах
и большинстве IDE), что позволяет версионировать их вместе с кодом.

---

## 16. Статус

**Все фазы разработки завершены.** Компоненты KWE, KGS, TSM реализованы по своим
брифам; Portal оркеструет их через все шесть фаз (Ф0–Ф6): каркас и клиенты →
сквозной сценарий → операторский интерфейс → пакетные эксперименты → калибровка
→ индикаторы и гейтинг → факторный движок Главы 4. История изменений по фазам —
в [`CHANGELOG.md`](CHANGELOG.md).
