BEGIN;

-- ============================================================
-- Публикации (научные статьи)
-- ============================================================
CREATE TABLE publications (
    id              SERIAL PRIMARY KEY,
    title           TEXT NOT NULL,
    full_text       TEXT NOT NULL,
    clean_text      TEXT,
    tag             VARCHAR(255),
    source          VARCHAR(255),
    language        VARCHAR(50) DEFAULT 'ru',
    publication_date DATE,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON TABLE  publications            IS 'Научные публикации';
COMMENT ON COLUMN publications.full_text  IS 'Исходный (сырой) текст статьи';
COMMENT ON COLUMN publications.clean_text IS 'Очищенный текст статьи';
COMMENT ON COLUMN publications.tag        IS 'Научная область (ИТ, физика, медицина и т.д.)';

-- ============================================================
-- Справочник ключевых слов
-- ============================================================
CREATE TABLE keywords (
    id   SERIAL PRIMARY KEY,
    word VARCHAR(512) NOT NULL UNIQUE
);

COMMENT ON TABLE keywords IS 'Нормализованные ключевые слова';

-- ============================================================
-- Алгоритмы извлечения ключевых слов
-- ============================================================
CREATE TABLE extraction_methods (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(255) NOT NULL UNIQUE,
    description TEXT
);

COMMENT ON TABLE extraction_methods IS 'Алгоритмы: TF-IDF, TextRank, RAKE и др.';

-- ============================================================
-- Ключевые слова публикаций (авторские + извлечённые)
-- ============================================================
CREATE TABLE publication_keywords (
    id                    SERIAL PRIMARY KEY,
    publication_id        INTEGER NOT NULL REFERENCES publications(id) ON DELETE CASCADE,
    keyword_id            INTEGER NOT NULL REFERENCES keywords(id) ON DELETE CASCADE,
    source                VARCHAR(20) NOT NULL CHECK (source IN ('author', 'extracted')),
    weight                FLOAT,
    extraction_method_id  INTEGER REFERENCES extraction_methods(id) ON DELETE SET NULL,

    CONSTRAINT uq_pub_kw_source_method
        UNIQUE (publication_id, keyword_id, source, extraction_method_id)
);

COMMENT ON COLUMN publication_keywords.source IS 'author — авторское, extracted — извлечённое алгоритмом';
COMMENT ON COLUMN publication_keywords.weight IS 'Вес ключевого слова (NULL для авторских)';

-- ============================================================
-- Модели реферирования
-- ============================================================
CREATE TABLE models (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(255) NOT NULL,
    version     VARCHAR(100),
    description TEXT,
    parameters  JSONB,

    CONSTRAINT uq_model_version UNIQUE (name, version)
);

COMMENT ON TABLE models IS 'Модели генерации рефератов';

-- ============================================================
-- Рефераты (авторские и машинные)
-- ============================================================
CREATE TABLE abstracts (
    id              SERIAL PRIMARY KEY,
    publication_id  INTEGER NOT NULL REFERENCES publications(id) ON DELETE CASCADE,
    abstract_type   VARCHAR(20) NOT NULL CHECK (abstract_type IN ('author', 'machine')),
    text            TEXT NOT NULL,
    model_id        INTEGER REFERENCES models(id) ON DELETE SET NULL,
    keywords_config JSONB,
    aspect          VARCHAR(255),
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

COMMENT ON COLUMN abstracts.abstract_type   IS 'author — авторский, machine — сгенерированный';
COMMENT ON COLUMN abstracts.model_id        IS 'NULL для авторских рефератов';
COMMENT ON COLUMN abstracts.keywords_config IS 'JSON: ключевые слова, поданные на вход модели';
COMMENT ON COLUMN abstracts.aspect          IS 'Предметная область аспектного реферата (NULL — обычный реферат)';

-- ============================================================
-- Метрики сходства
-- ============================================================
CREATE TABLE similarity_metrics (
    id                       SERIAL PRIMARY KEY,
    publication_id           INTEGER NOT NULL REFERENCES publications(id) ON DELETE CASCADE,
    abstract_id              INTEGER NOT NULL REFERENCES abstracts(id) ON DELETE CASCADE,
    comparison_type          VARCHAR(30) NOT NULL
        CHECK (comparison_type IN ('text_vs_author', 'text_vs_machine', 'author_vs_machine')),
    compared_with_abstract_id INTEGER REFERENCES abstracts(id) ON DELETE CASCADE,
    metric_name              VARCHAR(100) NOT NULL,
    metric_value             FLOAT NOT NULL,
    calculated_at            TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_metric_entry
        UNIQUE (publication_id, abstract_id, comparison_type, compared_with_abstract_id, metric_name)
);

COMMENT ON TABLE similarity_metrics IS 'Метрики сходства между текстами и рефератами';
COMMENT ON COLUMN similarity_metrics.abstract_id
    IS 'Реферат, для которого считается метрика';
COMMENT ON COLUMN similarity_metrics.compared_with_abstract_id
    IS 'Второй реферат в паре (NULL при сравнении с полным текстом)';
COMMENT ON COLUMN similarity_metrics.comparison_type
    IS 'text_vs_author, text_vs_machine, author_vs_machine';

-- ============================================================
-- Индексы для ускорения частых запросов
-- ============================================================
CREATE INDEX idx_pub_kw_publication   ON publication_keywords(publication_id);
CREATE INDEX idx_pub_kw_keyword       ON publication_keywords(keyword_id);
CREATE INDEX idx_abstracts_publication ON abstracts(publication_id);
CREATE INDEX idx_abstracts_type        ON abstracts(abstract_type);
CREATE INDEX IF NOT EXISTS idx_abstracts_aspect ON abstracts(publication_id, aspect) WHERE aspect IS NOT NULL;
CREATE INDEX idx_metrics_publication   ON similarity_metrics(publication_id);
CREATE INDEX idx_metrics_abstract      ON similarity_metrics(abstract_id);
CREATE INDEX idx_publications_tag      ON publications(tag);

COMMIT;
