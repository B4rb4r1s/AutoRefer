#!/usr/bin/env bash
# Перенос модулей в modules/ (Фаза «структура», ADR-0003).
# Шаг 1: бэкап историй (git bundle) + перенос каталогов. Удаление вложенных
# .git вынесено в отдельный вызов (--drop-git) после верификации.
#
# Идемпотентно: повторный запуск пропускает уже перенесённое.
# Имена каталогов сохраняются как есть (KWE/KGS/TSM/portal/KWE-evaluation),
# чтобы не править cross-module импорты (from TSM.*, from KGS.*).
set -euo pipefail

R="/home/b4rb4r1s/ForAll/AutoRefer"
BK="/home/b4rb4r1s/ForAll/autorefer-legacy-git"
MODS="KWE KGS TSM portal KWE-evaluation"

mkdir -p "$BK" "$R/modules"

if [ "${1:-}" = "--drop-git" ]; then
    for M in $MODS; do
        if [ -e "$R/modules/$M/.git" ]; then
            rm -rf "$R/modules/$M/.git"
            echo "dropped .git: modules/$M"
        fi
    done
    echo "DONE drop-git"
    exit 0
fi

# Бэкап историй (пока репозитории на месте или уже перенесены)
for M in $MODS; do
    SRC="$R/$M"
    [ -d "$SRC/.git" ] || SRC="$R/modules/$M"
    if [ -d "$SRC/.git" ]; then
        ( cd "$SRC" && git bundle create "$BK/$M.bundle" --all >/dev/null )
        echo "bundled $M  ($(du -h "$BK/$M.bundle" | cut -f1))"
    else
        echo "skip bundle $M (нет .git)"
    fi
done

# Перенос каталогов
for M in $MODS; do
    if [ -d "$R/$M" ] && [ ! -e "$R/modules/$M" ]; then
        mv "$R/$M" "$R/modules/$M"
        echo "moved $M -> modules/$M"
    elif [ -e "$R/modules/$M" ]; then
        echo "already moved: modules/$M"
    else
        echo "WARN: $M не найден"
    fi
done

echo "DONE move (nested .git ПОКА сохранены — проверь и запусти с --drop-git)"
