-- Расширяем abstract_type, чтобы можно было хранить рефераты из РЖ:
--   author              — авторская аннотация (author_abstract в CSV)
--   abstract_main_xml   — незаимствованный реферат РЖ
--   abstracts_other_xml — заимствованные рефераты РЖ
--   machine             — машинно сгенерированный (как раньше)

BEGIN;

ALTER TABLE abstracts DROP CONSTRAINT IF EXISTS abstracts_abstract_type_check;

ALTER TABLE abstracts
    ADD CONSTRAINT abstracts_abstract_type_check
    CHECK (abstract_type IN ('author', 'machine',
                             'abstract_main_xml', 'abstracts_other_xml'));

COMMIT;
