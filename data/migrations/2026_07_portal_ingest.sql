-- Загрузка новых документов в корпус через приложение (фича «ingest»).
--
-- В portal_runs добавляем виды прогонов загрузки:
--   ingest       — партия загрузки (предпросмотр разбора PDF; в result — манифест);
--   ingest_item  — один загруженный документ (parent_id=ingest, publication_id).
--
-- В publications добавляем content_hash — хэш содержимого для дедупликации
-- загружаемых документов (существующие записи корпуса остаются NULL; дедуп
-- работает среди загружаемых и будущих документов). Колонка аддитивная и
-- необязательная — остальные потребители общей схемы её игнорируют.
--
-- Идемпотентно (IF NOT EXISTS / DROP IF EXISTS): применяется и psql-скриптом,
-- и порталом на старте (portal/src/db.py ensure_schema).

BEGIN;

ALTER TABLE portal_runs DROP CONSTRAINT IF EXISTS portal_runs_kind_check;

-- NOT VALID (см. пояснение в 2026_07_portal_study.sql): переустановка CHECK на
-- каждом старте не должна перевалидировать существующие строки — иначе будущий
-- новый вид прогона ломал бы применение миграций.
ALTER TABLE portal_runs
    ADD CONSTRAINT portal_runs_kind_check
    CHECK (kind IN ('single', 'experiment', 'experiment_item',
                    'calibration', 'study', 'ingest', 'ingest_item')) NOT VALID;

COMMENT ON COLUMN portal_runs.kind IS
    'single | experiment | experiment_item | calibration | study | ingest | ingest_item';

ALTER TABLE publications ADD COLUMN IF NOT EXISTS content_hash VARCHAR(40);
CREATE INDEX IF NOT EXISTS idx_publications_content_hash ON publications(content_hash);

COMMENT ON COLUMN publications.content_hash IS
    'SHA1 извлечённого текста PDF — дедупликация загрузки (NULL у корпуса до фичи)';

COMMIT;
