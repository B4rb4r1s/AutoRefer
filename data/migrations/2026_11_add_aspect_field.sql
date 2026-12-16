-- Миграция: добавление поля aspect для аспектных рефератов
-- Дата: 2026-11-21
-- Описание: Добавляет возможность генерировать рефераты по отдельным 
-- предметным областям из одной статьи

BEGIN;

-- Добавить поле aspect в таблицу abstracts
ALTER TABLE abstracts 
ADD COLUMN IF NOT EXISTS aspect VARCHAR(255);

-- Добавить комментарий к полю
COMMENT ON COLUMN abstracts.aspect IS 'Предметная область аспектного реферата (NULL — обычный реферат)';

-- Создать индекс для быстрого поиска аспектных рефератов
CREATE INDEX IF NOT EXISTS idx_abstracts_aspect 
ON abstracts(publication_id, aspect) 
WHERE aspect IS NOT NULL;

COMMIT;
