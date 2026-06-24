-- Исправление дубликатов ключевых слов из-за разного регистра.
-- "МАШИННОЕ ОБУЧЕНИЕ" и "машинное обучение" → одна запись "машинное обучение".

BEGIN;

-- Шаг 1: Перепривязать publication_keywords к каноническому (lowercase) keyword.
-- Для каждого keyword находим каноническую запись (с минимальным id среди дублей).
UPDATE publication_keywords pk
SET keyword_id = canonical.min_id
FROM (
    SELECT k.id AS old_id, canon.min_id
    FROM keywords k
    JOIN (
        SELECT MIN(id) AS min_id, LOWER(TRIM(word)) AS norm
        FROM keywords
        GROUP BY LOWER(TRIM(word))
    ) canon ON LOWER(TRIM(k.word)) = canon.norm
    WHERE k.id != canon.min_id
) canonical
WHERE pk.keyword_id = canonical.old_id;

-- Шаг 2: Удалить осиротевшие дубли-ключевые слова из publication_keywords
-- (конфликтующие строки после перепривязки)
DELETE FROM publication_keywords a
USING publication_keywords b
WHERE a.id > b.id
  AND a.publication_id = b.publication_id
  AND a.keyword_id = b.keyword_id
  AND a.source = b.source
  AND COALESCE(a.extraction_method_id, -1) = COALESCE(b.extraction_method_id, -1);

-- Шаг 3: Удалить дубликаты из keywords, оставив каноническую запись
DELETE FROM keywords
WHERE id NOT IN (
    SELECT MIN(id) FROM keywords GROUP BY LOWER(TRIM(word))
);

-- Шаг 4: Привести все оставшиеся к lowercase
UPDATE keywords SET word = LOWER(TRIM(word))
WHERE word != LOWER(TRIM(word));

COMMIT;

-- Проверка: не должно быть дубликатов
SELECT LOWER(TRIM(word)) AS norm, COUNT(*) AS cnt
FROM keywords
GROUP BY LOWER(TRIM(word))
HAVING COUNT(*) > 1;
