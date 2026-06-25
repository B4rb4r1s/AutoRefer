# experiments/ — манифесты, пресеты E1–E5, факторный раннер (Фаза 3)

Заготовка под движок экспериментов. Контракт манифеста — уже в
`shared/contracts/experiment.py` (`ExperimentManifest`, `ExperimentMode` E1–E5,
`PRESET_DEFAULTS`, `HISTORICAL_NAME_PATTERNS`).

Планируемая раскладка (Фаза 3):
```
experiments/
  manifests/     # *.yaml манифесты прогонов
  presets/       # E1–E5 как готовые наборы факторов
  runner/        # факторный раннер: декартово произведение, идемпотентность,
                 # возобновляемость, кэш базовых метрик, провенанс
```

## Реализовано (Фаза 3, ядро)

```
experiments/
  run_experiment.py        # CLI: python experiments/run_experiment.py <manifest.yaml>
  presets/e1_e5_dummy.yaml # демо-манифест E1–E5 (dummy/CPU)
  runner/
    grid.py        # RunSpec + раскрытие манифеста (декартово произв.) + run_hash
    executor.py    # DummyExecutor (детерминированный, отражает факторы) + RunResult
    store.py       # FileStore: идемпотентность/возобновляемость по (run_hash, doc_id)
    provenance.py  # снимок окружения (python, версии библиотек, git-commit)
    corpus.py      # dummy-корпус (real — выборка из БД по тэгу '480', на сервере)
    orchestrator.py# run_experiment(manifest, results_dir, executor, limit_docs)
```

Запуск (dummy, локально):
```
python experiments/run_experiment.py experiments/presets/e1_e5_dummy.yaml --limit-docs 2
```
Свойства: раскрытие E1–E5 (use_keywords/feedback/revision из PRESET_DEFAULTS);
идемпотентность и возобновление по `(run_hash, doc_id)`; провенанс на прогон
(`runs/<hash>/meta.json`) + результаты по документу (`runs/<hash>/results.jsonl`).
Покрыто smoke (Ярус E).

## Осталось (real-режим, за автором / след. шаги)
- HTTP-исполнитель (реальные вызовы KWE/KGS-сервисов) вместо dummy;
- кэш базовых метрик (ROUGE/BERTScore) по (doc, summary), чтобы не пересчитывать
  при смене лишь агрегирующих параметров;
- запись провенанса/результатов также в БД (сейчас — файлы; БД живая, пишем по флагу);
- реальная выборка корпуса из БД по тэгу «480».
