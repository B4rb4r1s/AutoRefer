-- Задел движка экспериментов Главы 4 (бриф portal §9): факторный перебор
-- многих конфигураций. Верхний уровень — «исследование» (study): декартово
-- произведение осей → набор конфигураций, каждая исполняется как эксперимент
-- (§5) над выборкой. Добавляем вид прогона 'study' в portal_runs.
--
-- Иерархия: study → experiment (на конфигурацию, parent_id=study) →
-- experiment_item (на документ, parent_id=experiment). Идемпотентно.

BEGIN;

ALTER TABLE portal_runs DROP CONSTRAINT IF EXISTS portal_runs_kind_check;

ALTER TABLE portal_runs
    ADD CONSTRAINT portal_runs_kind_check
    CHECK (kind IN ('single', 'experiment', 'experiment_item',
                    'calibration', 'study'));

COMMENT ON COLUMN portal_runs.kind IS
    'single | experiment | experiment_item | calibration | study (факторный перебор §9)';

COMMIT;
