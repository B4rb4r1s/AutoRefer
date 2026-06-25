Структура проекта
KGS/
├── config.yaml          # конфигурация (модель, БД, промпт, генерация)
├── generate.py          # batch-обработка публикаций из БД
├── infer.py             # одиночный инференс (без записи в БД)
├── requirements.txt
└── src/
    ├── __init__.py
    ├── config.py        # dataclass-конфиг + YAML-загрузка
    ├── db_reader.py     # обёртка над DATA/db.py
    ├── model_loader.py  # загрузка модели с кэшем в .hf_cache/
    ├── prompt.py        # сборка промптов (с/без ключевых слов)
    └── summarizer.py    # ядро генерации (общее для всех точек входа)

Примеры использования

Batch-генерация (из БД, с сохранением обратно):
```bash
# С авторскими ключевыми словами
python generate.py --config config.yaml --source 480

# С извлечёнными ключевыми словами (TF-IDF)
python generate.py --config config.yaml --source 480 \
    --kw-source extracted --kw-method "TF-IDF"

# Без ключевых слов (для сравнения)
python generate.py --config config.yaml --source 480 --no-keywords

# Другая модель через override
python generate.py --config config.yaml --source 480 \
    --set model.name=Qwen/Qwen3-8B
```

Одиночный инференс (без записи в БД):
```bash
# Текст из файла + ключевые слова вручную
python infer.py --config config.yaml --file article.txt \
    --keywords "нейросеть, NLP, токенизация"

# Текст из БД по ID
python infer.py --config config.yaml --pub-id 42

# Без ключевых слов
python infer.py --config config.yaml --pub-id 42 --no-keywords
```

Доступные модели:
- `Qwen/Qwen2.5-7B-Instruct`
- `Qwen/Qwen3-8B`
- `ai-sage/GigaChat3-10B-A1.8B-bf16`
- `yandex/YandexGPT-5-Lite-8B-instruct`
- `IlyaGusev/saiga_llama_12b` (опционально)
- `IlyaGusev/saiga_nemo_12b` (опционально)

Тест запуска расчета метрик:
```bash
# Все метрики (кроме BERTScore/SentenceEmbedding — они тяжёлые):
python test_metrics.py --config config.yaml --source 480 \
    --metrics compression_ratio_chars compression_ratio_words \
             ROUGE-1 ROUGE-2 ROUGE-L BLEU chrF++ METEOR TER BERTScore

# Все метрики включая семантические:
python test_metrics.py --config config.yaml --source 480

# Конкретная модель, 3 примера:
python test_metrics.py --config config.yaml --source 480 \
    --model-name "Qwen/Qwen2.5-7B-Instruct" --model-version "no_keywords" --n 3
```

Запуск расчета метрик:
```bash
# Посмотреть доступные модели и метрики:
python evaluate.py --config config.yaml --list-models
python evaluate.py --config config.yaml --list-metrics

# Все метрики для всех моделей:
python evaluate.py --config config.yaml --source 480

# Конкретная модель + конкретные метрики:
python evaluate.py --config config.yaml --source 480 \
    --model-name "Qwen/Qwen2.5-7B-Instruct" --model-version "author" \
    --metrics ROUGE-1 ROUGE-2 ROUGE-L BERTScore

# Сохранить в JSON:
python evaluate.py --config config.yaml --source 480 --output results/metrics.json
```

| Группа | Метрики |
| ------ | ------- |
| Сжатие | compression_ratio_chars, compression_ratio_words |
| Лексические | ROUGE-1, ROUGE-2, ROUGE-L, BLEU, chrF++, METEOR, TER |
| Семантические | BERTScore, SentenceEmbedding |


Запуск пилота (Этап 0)

1. Калибровка (однократно, ~30 минут с BERTScore)
```bash
PYTHONPATH=. python scripts/calibrate.py --config config.yaml --source 480 \
    --kfold 5 --bootstrap 1000 --output calibration/calib.json
```

2. E2 — базовая линия без ключевых слов
```bash
PYTHONPATH=. python scripts/generate.py --config config.yaml --source 480 --n 50 \
    --mode E2 --calibration calibration/calib.json \
    --output results/pilot_E2.json
```
E2-4 - итеративный алгоритм без ключевых слов
```bash
PYTHONPATH=. python scripts/generate.py --config config.yaml --source 480 --n 50 \
    --mode E2-4 --calibration calibration/calib.json --t-max 5 \
    --output results/pilot_E2-4.json
```

3. E3 — однопроходный с ключевыми словами
```bash
PYTHONPATH=. python scripts/generate.py --config config.yaml --source 480 --n 50 \
    --mode E3 --calibration calibration/calib.json \
    --output results/pilot_E3.json
```

4. E4 — итеративный (Алгоритм 2.1)
```bash
PYTHONPATH=. python scripts/generate.py --config config.yaml --source 480 --n 50 \
    --mode E4 --calibration calibration/calib.json --t-max 5 \
    --output results/pilot_E4.json
```