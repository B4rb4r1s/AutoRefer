#!/usr/bin/env bash
# Requires the local postgres:17 image. No persistent volumes or external database.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${PYTHON:-.auref/bin/python}"
password=$(openssl rand -hex 18)
id=$(docker run --rm -d --pull=never --tmpfs /var/lib/postgresql/data -p 127.0.0.1::5432 \
    -e POSTGRES_PASSWORD="$password" -e POSTGRES_DB=articles postgres:17)
trap 'docker stop "$id" >/dev/null' EXIT
port=$(docker port "$id" 5432/tcp | cut -d: -f2)
for i in {1..30}; do
    if docker exec "$id" pg_isready -h 127.0.0.1 -U postgres -d articles >/dev/null; then break; fi
    sleep 1
done
docker exec -i "$id" psql -v ON_ERROR_STOP=1 -q -U postgres -d articles <data/schema.sql
export AUTOREFER_TEST_DSN="postgresql://postgres:$password@127.0.0.1:$port/articles"
export DB_DSN="$AUTOREFER_TEST_DSN"
"$python" -m pytest tests/check_postgres_audit.py -q --tb=short
# Run separately from test_contracts, which removes DB_DSN during collection.
"$python" -m pytest portal/tests/test_data_page.py portal/tests/test_e2e_run.py -q --tb=short
"$python" portal/tests/test_db_runs.py > /dev/null
echo "portal_runs OK"
