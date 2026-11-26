-- Добавление поддержки аспектных рефератов: поле aspect в abstracts.
-- Аспект — предметная область, под которую генерируется реферат из одной статьи.
-- Например, статья о сварке и поршневых двигателях может дать два аспектных
-- реферата: один для области "сварка", другой для "поршневые двигатели".
--
-- Идемпотентно: применяется и psql-скриптом, и порталом на старте.

BEGIN;

-- Добавить поле aspect (NULL — обычный реферат, не аспектный).
ALTER TABLE abstracts
ADD COLUMN IF NOT EXISTS aspect VARCHAR(255);

COMMENT ON COLUMN abstracts.aspect IS 'Предметная область аспектного реферата (NULL — обычный реферат)';

-- Индекс для быстрого поиска аспектных рефератов публикации.
CREATE INDEX IF NOT EXISTS idx_abstracts_aspect ON abstracts(publication_id, aspect)
WHERE aspect IS NOT NULL;

COMMIT;
