#!/usr/bin/env bash
# Запуск smoke-теста Фазы 0 на venv проекта (.auref) или системном python3.
# Использование (из корня репозитория или откуда угодно):
#   bash tests/smoke/run_smoke.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

if [[ -x "$REPO_ROOT/.auref/bin/python" ]]; then
    PY="$REPO_ROOT/.auref/bin/python"
else
    PY="$(command -v python3 || command -v python)"
fi

echo "python: $PY"
exec "$PY" "$REPO_ROOT/tests/smoke/smoke_core.py"
