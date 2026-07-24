-- Задел движка экспериментов Главы 4 (бриф portal §9): факторный перебор
-- многих конфигураций. Верхний уровень — «исследование» (study): декартово
-- произведение осей → набор конфигураций, каждая исполняется как эксперимент
-- (§5) над выборкой. Добавляем вид прогона 'study' в portal_runs.
--
-- Иерархия: study → experiment (на конфигурацию, parent_id=study) →
-- experiment_item (на документ, parent_id=experiment). Идемпотентно.

BEGIN;

ALTER TABLE portal_runs DROP CONSTRAINT IF EXISTS portal_runs_kind_check;

-- NOT VALID: новые строки проверяются, но существующие НЕ перевалидируются при
-- повторном применении (ensure_schema прогоняет миграции каждый старт). Иначе,
-- когда позднейшая миграция добавит новый вид прогона и такие строки появятся,
-- переустановка ЭТОГО (более старого) CHECK падала бы «violated by some row» и
-- обрывала бы применение последующих миграций.
ALTER TABLE portal_runs
    ADD CONSTRAINT portal_runs_kind_check
    CHECK (kind IN ('single', 'experiment', 'experiment_item',
                    'calibration', 'study')) NOT VALID;

COMMENT ON COLUMN portal_runs.kind IS
    'single | experiment | experiment_item | calibration | study (факторный перебор §9)';

COMMIT;
