-- Прогоны портала (бриф portal §3, §8): состояние и результаты сквозных
-- сценариев, экспериментов и калибровок — В БД, не в памяти процесса,
-- чтобы прогресс переживал перезапуск и UI мог следить за ним.
--
-- Одна таблица на все виды работ:
--   single           — одиночный прогон (текст → KWE → KGS(→TSM) → БД);
--   experiment       — пакетный прогон конфигурации над выборкой (§5);
--   experiment_item  — прогон одного документа внутри эксперимента (parent_id);
--   calibration      — калибровка профиля через TSM /calibrate (§6).
--
-- config — полная конфигурация запуска (провенанс §9: флаги режима, модель,
-- бэкенд, θ0, T_max, источник терминов, profile_id, версии сервисов).
-- result — итог (abstract_id, class, Q, z, stop_reason, траектория, тайминги).
-- Метрики сюда НЕ пишутся — они принадлежат TSM (similarity_metrics).
--
-- Идемпотентно (IF NOT EXISTS): применяется и psql-скриптом, и порталом
-- на старте (portal/src/db.py ensure_schema).

BEGIN;

CREATE TABLE IF NOT EXISTS portal_runs (
    id              SERIAL PRIMARY KEY,
    kind            VARCHAR(20) NOT NULL
        CHECK (kind IN ('single', 'experiment', 'experiment_item', 'calibration')),
    parent_id       INTEGER REFERENCES portal_runs(id) ON DELETE CASCADE,
    status          VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'done', 'error',
                          'cancelled', 'interrupted')),
    publication_id  INTEGER REFERENCES publications(id) ON DELETE SET NULL,
    config          JSONB NOT NULL,
    result          JSONB,
    progress        JSONB,
    error           TEXT,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    started_at      TIMESTAMP,
    finished_at     TIMESTAMP
);

COMMENT ON TABLE  portal_runs            IS 'Прогоны портала: одиночные, эксперименты, элементы экспериментов, калибровки';
COMMENT ON COLUMN portal_runs.kind       IS 'single | experiment | experiment_item | calibration';
COMMENT ON COLUMN portal_runs.parent_id  IS 'Для experiment_item — id родительского experiment';
COMMENT ON COLUMN portal_runs.status     IS 'pending → running → done|error|cancelled; interrupted — прерван перезапуском портала';
COMMENT ON COLUMN portal_runs.config     IS 'Полная конфигурация запуска (провенанс, бриф §9)';
COMMENT ON COLUMN portal_runs.result     IS 'Итог: abstract_id, class, Q, z, stop_reason, траектория, тайминги шагов';
COMMENT ON COLUMN portal_runs.progress   IS 'Прогресс длительных задач: total/processed/failed/текущий документ';

CREATE INDEX IF NOT EXISTS idx_portal_runs_kind_status ON portal_runs(kind, status);
CREATE INDEX IF NOT EXISTS idx_portal_runs_parent      ON portal_runs(parent_id);
CREATE INDEX IF NOT EXISTS idx_portal_runs_publication ON portal_runs(publication_id);
CREATE INDEX IF NOT EXISTS idx_portal_runs_created     ON portal_runs(created_at);

COMMIT;
