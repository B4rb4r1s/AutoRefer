# Keyword Extraction PoC

Система извлечения ключевых слов и словосочетаний из русскоязычных научных текстов.

## 🎯 Возможности

### Базовые возможности
- ✅ Извлечение однословных и многословных ключевых фраз
- ✅ Морфологический анализ (pymorphy2)
- ✅ TF-IDF скоринг с позиционными признаками
- ✅ POS-фильтрация для повышения качества
- ✅ REST API (FastAPI)
- ✅ CLI интерфейс
- ✅ Docker-ready

### Продвинутые возможности (Phase 2) 🆕
- ✅ **Dependency Parsing** (Stanza) - синтаксический анализ зависимостей
- ✅ **NP-Chunking** - извлечение именных групп на основе синтаксиса
- ✅ **TextRank** - графовый алгоритм для выделения ключевых слов
- ✅ **C-value** - метрика для оценки качества многословных терминов
- ✅ Множественные методы генерации кандидатов:
  - Single-word (существительные)
  - Dependency-based (на основе дерева зависимостей)
  - Chunk-based (именные группы)
  - N-gram with POS filtering

## 📋 Требования

- Python 3.11+
- Docker (опционально)

## 🚀 Быстрый старт

### Шаг 1: Установка зависимостей

```bash
# Клонировать проект
git clone <repo-url>
cd keyword-extractor

# Создать виртуальное окружение
python -m venv venv
source venv/bin/activate

# Установить зависимости
pip install -r requirements.txt
pip install -e .
```

### Шаг 2: Загрузка моделей (первый запуск)

```bash
# Загрузить модели Stanza для русского языка
python download_models.py --model-dir ./models

# Это займёт ~5 минут и загрузит ~500MB
# Модели сохранятся в ./models/ для offline использования
```

### Шаг 3: Запуск

**Вариант A: Docker (рекомендуется)**

```bash
docker-compose up -d
curl http://localhost:8000/health
```

**Вариант B: Локально**

```bash
python test_example.py
```

## 💻 Использование

### CLI

**Обработка одного документа:**

```bash
python -m src.cli extract -i example.txt -o results.json
```

**Пакетная обработка:**

```bash
python -m src.cli bulk -i ./documents/ -o ./results/ --pattern "*.txt"
```

**С настройкой top-K:**

```bash
python -m src.cli extract -i example.txt -o results.json --top-k 10
```

### REST API

**Запуск сервера:**

```bash
# Через uvicorn
uvicorn src.app:app --host 0.0.0.0 --port 8000
# затем
streamlit run GUI/app.py --server.port 8501

# Или через Docker
docker-compose up
```

**Примеры запросов:**

```bash
# Извлечь ключевые слова
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Со временем, когда УДК упрочила свои позиции...",
    "doc_id": "example_001"
  }'

# Проверить здоровье сервиса
curl http://localhost:8000/health

# Получить текущую конфигурацию
curl http://localhost:8000/config
```

### Python API

```python
from src import KeywordExtractionService, Document, load_config

# Загрузить конфигурацию
config = load_config("config.yml")

# Создать сервис
service = KeywordExtractionService(config)

# Извлечь ключевые слова
doc = Document(
    doc_id="test_001",
    text="Ваш текст здесь..."
)
result = service.extract(doc)

# Результат
for kw in result.keywords:
    print(f"{kw.normalized_surface_form}: {kw.score}")
```

## 🔧 Конфигурация

Создайте файл `config.yml`:

```yaml
max_phrase_len: 10
score_threshold: 0.1
top_k: 20

weights:
  tfidf: 0.6
  position: 0.2
  pos_pattern: 0.15
```

Подробнее см. `config.example.yml`

## 📊 Пример вывода

```json
{
  "doc_id": "example_001",
  "keywords": [
    {
      "surface_form": "УДК",
      "normalized_surface_form": "УДК",
      "canonical_lemma_form": ["удк"],
      "tokens": [
        {"text": "УДК", "lemma": "УДК", "pos": "PROPN", "start": 17, "end": 20}
      ],
      "origin": ["single", "dep"],
      "score": 0.8924,
      "features": {
        "tf": 2.0,
        "tfidf": 2.6,
        "c_value": 1.85,
        "textrank": 0.142,
        "position": 0.9512
      }
    },
    {
      "surface_form": "система индексирования источников",
      "normalized_surface_form": "система индексирования источников",
      "canonical_lemma_form": ["система", "индексирование", "источник"],
      "tokens": [...],
      "origin": ["dep", "chunk"],
      "score": 0.7831,
      "features": {
        "tf": 1.0,
        "tfidf": 1.95,
        "c_value": 2.41,
        "textrank": 0.098,
        "position": 0.8234
      }
    }
  ],
  "processing_meta": {
    "time_seconds": 2.145,
    "total_candidates": 45,
    "used_models": {
      "morph": "pymorphy2-0.9",
      "parser": "stanza-ru",
      "tokenizer": "razdel-0.5"
    }
  }
}
```

## 📁 Структура проекта

```
keyword-extractor/
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── app.py              # REST API
│   ├── cli.py              # CLI
│   ├── service.py          # Main service
│   ├── config.py           # Configuration
│   ├── types.py            # Data structures
│   ├── preprocess/
│   │   └── tokenizer.py
│   ├── linguistics/
│   │   └── morph.py
│   ├── candidates/
│   │   └── generator.py
│   ├── features/
│   │   └── stats.py
│   ├── ranking/
│   │   └── rule_based.py
│   ├── postproc/
│   │   └── filter.py
│   └── outputs/
│       └── json_exporter.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── config.example.yml
└── README.md
```

## 🧪 Тестирование

```bash
# Создать тестовый файл
echo "Со временем, когда УДК упрочила свои позиции, как система индексирования источников НТИ, часть библиотек перешла к ведению систематических каталогов по УДК." > test.txt

# Запустить извлечение
python -m src.cli extract -i test.txt --top-k 10

# Или через API
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d @- << EOF
{
  "text": "Со временем, когда УДК упрочила свои позиции, как система индексирования источников НТИ, часть библиотек перешла к ведению систематических каталогов по УДК.",
  "config_overrides": {"top_k": 10}
}
EOF
```

## 🔄 Roadmap

### ✅ Реализовано (Phase 1 + Phase 2)
- [x] Базовая токенизация и морфология
- [x] Single-word и N-gram генерация
- [x] TF-IDF скоринг
- [x] REST API + CLI
- [x] Docker контейнеризация
- [x] **Dependency parsing (Stanza)**
- [x] **NP-chunking**
- [x] **TextRank алгоритм**
- [x] **C-value метрика**
- [x] **Dependency-based генерация фраз**

### 🔜 Планируется (Phase 3)
- [ ] Семантический мерджинг через embeddings (fastText)
- [ ] ML-ранжирование (LightGBM)
- [ ] Поддержка PDF документов
- [ ] Корпусная статистика (IDF из корпуса)
- [ ] Unit и integration тесты
- [ ] Метрики качества (Precision@K, Recall@K)
- [ ] Web UI для демонстрации

### 💡 Идеи для будущего
- [ ] Поддержка английского языка
- [ ] RAKE алгоритм
- [ ] YAKE алгоритм  
- [ ] Named Entity Recognition интеграция
- [ ] Кластеризация похожих документов
- [ ] Automatic keyphrase generation

## 📝 Лицензия

MIT License

## 👥 Авторы

KWE Team

## 🐛 Известные ограничения

### Текущие ограничения
- Нет семантического мерджинга (планируется в Phase 3)
- Нет корпусной статистики для IDF (используется heuristic IDF)
- Базовая токенизация (razdel) - достаточно для большинства случаев
- Первый запуск медленный из-за загрузки Stanza (~30-60 сек)

### Решенные ограничения (Phase 2) ✅
- ~~Нет dependency parsing~~ → **Реализовано через Stanza**
- ~~Только POS patterns~~ → **Добавлено dependency-based и chunk-based**
- ~~Нет TextRank~~ → **Реализовано**
- ~~Нет C-value~~ → **Реализовано**