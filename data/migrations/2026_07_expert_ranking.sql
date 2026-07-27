-- Ранжирование рефератов (§ 4.3.4, второй формат экспертизы): к одному
-- документу даётся несколько рефератов из БД, эксперт упорядочивает их от
-- лучшего к худшему. Единица оценивания — ДОКУМЕНТ с набором рефератов, а не
-- отдельный реферат (как в rating-формате).
--
-- Аддитивно к 2026_07_expert_validation.sql: существующие исследования
-- получают kind='rating' по умолчанию и не затрагиваются.
--
-- Иерархия ranking-исследования:
--   expert_studies (kind='ranking')
--     → expert_items          — позиция = документ (abstract_id NULL, есть publication_id)
--         → expert_candidates — рефераты набора (по одному на модель)
--     → expert_rankings        — упорядочение набора экспертом (ранги, ничьи допускаются)

BEGIN;

-- Тип исследования. Существующие строки → 'rating' (обратная совместимость).
ALTER TABLE expert_studies
    ADD COLUMN IF NOT EXISTS kind VARCHAR(20) NOT NULL DEFAULT 'rating';

ALTER TABLE expert_studies DROP CONSTRAINT IF EXISTS expert_studies_kind_check;
ALTER TABLE expert_studies
    ADD CONSTRAINT expert_studies_kind_check CHECK (kind IN ('rating', 'ranking'));

COMMENT ON COLUMN expert_studies.kind IS
    'rating — абсолютные оценки 1–5 (§4.3.4 осн.); ranking — упорядочение рефератов документа';

-- В ranking позиция — документ без единственного реферата: abstract_id пуст,
-- рефераты набора лежат в expert_candidates. Для rating остаётся как было.
ALTER TABLE expert_items ALTER COLUMN abstract_id DROP NOT NULL;

-- Роль позиции пополняется значением 'ranking' (документ-набор).
ALTER TABLE expert_items DROP CONSTRAINT IF EXISTS expert_items_role_check;
ALTER TABLE expert_items
    ADD CONSTRAINT expert_items_role_check
    CHECK (role IN ('core', 'strata', 'anchor_author', 'anchor_degenerate',
                    'ranking'));

-- Рефераты набора (кандидаты на ранжирование) одной позиции-документа.
CREATE TABLE IF NOT EXISTS expert_candidates (
    id           SERIAL PRIMARY KEY,
    item_id      INTEGER NOT NULL REFERENCES expert_items(id) ON DELETE CASCADE,
    abstract_id  INTEGER NOT NULL REFERENCES abstracts(id) ON DELETE CASCADE,
    slot         INTEGER NOT NULL,
    run_id       INTEGER REFERENCES portal_runs(id) ON DELETE SET NULL,
    diagnosis    JSONB,

    CONSTRAINT uq_expert_candidate UNIQUE (item_id, abstract_id)
);

COMMENT ON TABLE  expert_candidates           IS 'Рефераты набора для ранжирования (по одному на модель)';
COMMENT ON COLUMN expert_candidates.slot      IS 'Каноническая позиция кандидата в наборе (порядок предъявления — свой у эксперта)';
COMMENT ON COLUMN expert_candidates.diagnosis IS 'Автоматическая оценка кандидата (class, q, z, модель) — для анализа, эксперту НЕ показывается';

-- Упорядочение набора экспертом: ранг каждого кандидата (1 — лучший).
-- Ничьи допускаются (одинаковый ранг у двух кандидатов), поэтому храним
-- отображение {expert_candidates.id: ранг}, а не строгий список.
CREATE TABLE IF NOT EXISTS expert_rankings (
    id          SERIAL PRIMARY KEY,
    item_id     INTEGER NOT NULL REFERENCES expert_items(id) ON DELETE CASCADE,
    expert_id   INTEGER NOT NULL REFERENCES experts(id) ON DELETE CASCADE,
    ranks       JSONB NOT NULL DEFAULT '{}'::jsonb,
    comment     TEXT,
    created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_expert_ranking UNIQUE (item_id, expert_id)
);

COMMENT ON TABLE  expert_rankings       IS 'Упорядочение набора документа экспертом (ранги кандидатов, 1 — лучший)';
COMMENT ON COLUMN expert_rankings.ranks IS 'JSON {expert_candidates.id: ранг}; одинаковые ранги — ничья';

CREATE INDEX IF NOT EXISTS idx_expert_candidates_item ON expert_candidates(item_id);
CREATE INDEX IF NOT EXISTS idx_expert_rankings_item   ON expert_rankings(item_id);
CREATE INDEX IF NOT EXISTS idx_expert_rankings_exp    ON expert_rankings(expert_id);

COMMIT;
