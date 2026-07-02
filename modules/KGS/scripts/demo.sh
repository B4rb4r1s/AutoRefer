#!/usr/bin/env bash
# demo.sh — демонстрационный прогон KGS против ЗАПУЩЕННОГО сервиса (бриф §10, Ф7).
#
# Использование:
#   bash scripts/demo.sh [BASE_URL] [PROFILE_ID]
#   BASE_URL   — адрес KGS (по умолчанию http://localhost:8010)
#   PROFILE_ID — профиль калибровки TSM (по умолчанию "default")
#
# Требования: сервис KGS поднят (docker compose up -d). Для /iterate KGS должен
# достучаться до TSM /diagnose — либо поднимите TSM с профилем PROFILE_ID, либо
# запустите KGS с KGS_TSM_DUMMY=true (офлайн-демо цикла без TSM).
set -euo pipefail

BASE="${1:-http://localhost:8010}"
PROFILE="${2:-default}"
DOC="В работе рассматривается метод автоматического реферирования научных статей на основе локальной языковой модели с диагностической обратной связью. Предложен итерационный алгоритм коррекции параметров запроса по классу диагностики и метрике качества. Приведены результаты экспериментов на корпусе русскоязычных публикаций."

echo "== GET ${BASE}/health =="
curl -fsS "${BASE}/health"; echo; echo

for MODE in E2 E4 E5; do
  echo "== POST ${BASE}/iterate (${MODE}) =="
  curl -fsS -X POST "${BASE}/iterate" \
    -H 'Content-Type: application/json' -d @- <<JSON | python3 -c '
import sys, json
r = json.load(sys.stdin)
print("stop=%s  Q*=%.3f  iters=%d  reached=%s  model=%s"
      % (r["stop_reason"], r["best_q"], r["total_iterations"],
         r["reached_target"], r["model"]))
for it in r["trajectory"]:
    th = it["theta"]
    print("  t%d: class=%s Q=%.3f  ι=%s f=%s k=%s τ=%s s=%s"
          % (it["iteration"] + 1, it["class"], it["q"], th["instruction"],
             th["fmt"], th["k"], th["temperature"], th["target_words"]))
print("  r*:", r["best_summary"][:220].replace("\n", " "), "…")
if r.get("trajectory_file"):
    print("  траектория:", r["trajectory_file"])
'
{"original_text": "${DOC}", "profile_id": "${PROFILE}", "keywords": ["реферирование","языковая модель","диагностика","метрика качества"], "mode": "${MODE}"}
JSON
  echo
done

echo "Готово. Полные траектории H — в JSON внутри runs/ (bind-mount на хост)."
