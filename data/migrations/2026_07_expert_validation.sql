-- Экспертная валидация метрики (§ 4.3.4 диссертации): подтвердить, что
-- автоматическая оценка согласуется с человеческим суждением.
--
-- Сущности:
--   expert_studies — исследование (кампания): параметры отбора, критерии,
--       чек-лист дефектов, seed. Исследований может быть несколько, каждое со
--       своей случайной выборкой и своей группой экспертов.
--   experts        — эксперт внутри исследования (анонимный код) + порядок
--       предъявления позиций (перестановка по seed — у каждого свой).
--   expert_items   — позиция выборки: реферат из `abstracts` + роль в дизайне
--       (случайное ядро / добор редких классов / якорь) и автоматический
--       диагноз. Диагноз хранится для анализа и НИКОГДА не показывается
--       эксперту (слепое оценивание).
--   expert_ratings — оценка одной позиции одним экспертом: четыре критерия
--       (шкала 1–5, батарея SummEval), отмеченные дефекты, комментарий.
--
-- Идемпотентно (IF NOT EXISTS): применяется и psql-скриптом, и порталом на
-- старте (portal/src/db.py ensure_schema).

BEGIN;

CREATE TABLE IF NOT EXISTS expert_studies (
    id          SERIAL PRIMARY KEY,
    label       VARCHAR(255),
    status      VARCHAR(20) NOT NULL DEFAULT 'open'
        CHECK (status IN ('draft', 'open', 'closed')),
    design      JSONB NOT NULL,
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    closed_at   TIMESTAMP
);

COMMENT ON TABLE  expert_studies        IS 'Экспертное исследование (кампания оценивания), § 4.3.4';
COMMENT ON COLUMN expert_studies.design IS 'Параметры отбора (ядро/страты/якоря, seed), критерии, чек-лист дефектов';
COMMENT ON COLUMN expert_studies.status IS 'draft — черновик; open — идёт оценивание; closed — закрыто для правок';

CREATE TABLE IF NOT EXISTS experts (
    id          SERIAL PRIMARY KEY,
    study_id    INTEGER NOT NULL REFERENCES expert_studies(id) ON DELETE CASCADE,
    code        VARCHAR(64) NOT NULL,
    item_order  JSONB,
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_expert_code UNIQUE (study_id, code)
);

COMMENT ON COLUMN experts.code       IS 'Анонимный код эксперта в пределах исследования';
COMMENT ON COLUMN experts.item_order IS 'Порядок предъявления позиций (перестановка по seed, своя у каждого эксперта)';

CREATE TABLE IF NOT EXISTS expert_items (
    id             SERIAL PRIMARY KEY,
    study_id       INTEGER NOT NULL REFERENCES expert_studies(id) ON DELETE CASCADE,
    abstract_id    INTEGER NOT NULL REFERENCES abstracts(id) ON DELETE CASCADE,
    publication_id INTEGER REFERENCES publications(id) ON DELETE SET NULL,
    run_id         INTEGER REFERENCES portal_runs(id) ON DELETE SET NULL,
    role           VARCHAR(20) NOT NULL
        CHECK (role IN ('core', 'strata', 'anchor_author', 'anchor_degenerate')),
    stratum        VARCHAR(10),
    diagnosis      JSONB,
    created_at     TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_expert_item UNIQUE (study_id, abstract_id)
);

COMMENT ON COLUMN expert_items.role      IS 'core — случайное ядро (для корреляций); strata — добор редких классов; anchor_* — якорные случаи';
COMMENT ON COLUMN expert_items.stratum   IS 'Диагностический класс c1…c7 на момент отбора';
COMMENT ON COLUMN expert_items.diagnosis IS 'Автоматическая оценка (class, q, z, модель) — для анализа, эксперту НЕ показывается';

CREATE TABLE IF NOT EXISTS expert_ratings (
    id          SERIAL PRIMARY KEY,
    item_id     INTEGER NOT NULL REFERENCES expert_items(id) ON DELETE CASCADE,
    expert_id   INTEGER NOT NULL REFERENCES experts(id) ON DELETE CASCADE,
    coherence   SMALLINT CHECK (coherence   BETWEEN 1 AND 5),
    consistency SMALLINT CHECK (consistency BETWEEN 1 AND 5),
    fluency     SMALLINT CHECK (fluency     BETWEEN 1 AND 5),
    relevance   SMALLINT CHECK (relevance   BETWEEN 1 AND 5),
    defects     JSONB NOT NULL DEFAULT '[]'::jsonb,
    comment     TEXT,
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_expert_rating UNIQUE (item_id, expert_id)
);

COMMENT ON TABLE  expert_ratings         IS 'Оценка позиции экспертом: 4 критерия SummEval (1–5) + отмеченные дефекты';
COMMENT ON COLUMN expert_ratings.defects IS 'Коды отмеченных дефектов (чек-лист из design), напр. ["copying","too_short"]';

CREATE INDEX IF NOT EXISTS idx_expert_items_study   ON expert_items(study_id);
CREATE INDEX IF NOT EXISTS idx_expert_items_stratum ON expert_items(study_id, stratum);
CREATE INDEX IF NOT EXISTS idx_experts_study        ON experts(study_id);
CREATE INDEX IF NOT EXISTS idx_expert_ratings_item  ON expert_ratings(item_id);
CREATE INDEX IF NOT EXISTS idx_expert_ratings_exp   ON expert_ratings(expert_id);

COMMIT;
