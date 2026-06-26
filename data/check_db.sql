-- ============================================================
-- Проверочные запросы для БД автоматического реферирования
-- ============================================================

-- 1. Общая статистика: сколько публикаций по каждому источнику
SELECT source,
       COUNT(*)                              AS total,
       COUNT(clean_text)                     AS with_clean_text,
       COUNT(*) - COUNT(clean_text)          AS without_clean_text
FROM publications
GROUP BY source
ORDER BY source;


-- 2. Сколько публикаций имеют авторские рефераты
SELECT p.source,
       COUNT(DISTINCT p.id)  AS publications,
       COUNT(a.id)           AS author_abstracts
FROM publications p
LEFT JOIN abstracts a ON a.publication_id = p.id
                     AND a.abstract_type = 'author'
GROUP BY p.source
ORDER BY p.source;


-- 3. Топ-10 самых частых ключевых слов во всей базе
SELECT k.word,
       COUNT(*)  AS usage_count
FROM publication_keywords pk
JOIN keywords k ON k.id = pk.keyword_id
GROUP BY k.word
ORDER BY usage_count DESC
LIMIT 10;


-- 4. Распределение публикаций по научным областям (tag), топ-15
SELECT tag,
       COUNT(*) AS cnt
FROM publications
GROUP BY tag
ORDER BY cnt DESC
LIMIT 15;


-- 5. Среднее количество ключевых слов на публикацию по источнику
SELECT p.source,
       ROUND(AVG(kw_cnt), 1) AS avg_keywords_per_pub
FROM publications p
LEFT JOIN (
    SELECT publication_id, COUNT(*) AS kw_cnt
    FROM publication_keywords
    GROUP BY publication_id
) pk ON pk.publication_id = p.id
GROUP BY p.source
ORDER BY p.source;


-- 6. Проверка целостности: публикации без текста (должно быть 0)
SELECT COUNT(*) AS empty_publications
FROM publications
WHERE full_text IS NULL
   OR TRIM(full_text) = '';


-- 7. Средняя длина текста (сырого и очищенного) по источнику
SELECT source,
       ROUND(AVG(LENGTH(full_text)))   AS avg_full_text_len,
       ROUND(AVG(LENGTH(clean_text)))  AS avg_clean_text_len
FROM publications
GROUP BY source
ORDER BY source;
