-- Полная экспертная выборка (анкета по всему исследованию §9): в rating-режиме
-- позиции берутся целиком, без сэмплирования и якорей. Пополняем допустимые
-- роли позиции значением 'full' (роль всех позиций такого исследования).
--
-- Идемпотентно: DROP IF EXISTS + пересоздание CHECK со всеми ролями.

BEGIN;

ALTER TABLE expert_items DROP CONSTRAINT IF EXISTS expert_items_role_check;
ALTER TABLE expert_items
    ADD CONSTRAINT expert_items_role_check
    CHECK (role IN ('core', 'strata', 'anchor_author', 'anchor_degenerate',
                    'ranking', 'full'));

COMMIT;
