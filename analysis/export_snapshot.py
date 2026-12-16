"""export_snapshot.py — экспорт-снапшот БД для анализа Главы 4 (бриф §0, §5).

Первый шаг анализа: результаты сеточного исследования выгружаются из
PostgreSQL в файлы (parquet/CSV) в ``results/snapshot/``; весь дальнейший
анализ (ноутбук ``chapter4_analysis.ipynb``) идёт ПОВЕРХ снапшота — для
воспроизводимости и приложения диссертации.

Строго локальный DSN (без remote-first из data/db.py — см. ловушку там),
только SELECT. Запуск из корня репозитория:

    .auref/bin/python analysis/export_snapshot.py --output /tmp/new-snapshot [--dsn DSN]

Артефакты (results/snapshot/):
    items.parquet         — элементы экспериментов (все статусы) с полями
                            config/result, развёрнутыми в колонки;
    trajectories.parquet  — по-итерационные записи fb=true прогонов
                            (БЕЗ текстов рефератов — только числа/метки);
    experiments.csv       — эксперименты (конфигурация как JSON-строка);
    studies.csv           — исследования (факторные переборы);
    publications.csv      — публикации корпуса '480' (без текстов);
    manifest.json         — время, git-коммит, счётчики, sha256 профилей.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = ROOT / "analysis" / "results" / "snapshot"
PROFILES_DIR = ROOT / "modules" / "TSM" / "profiles"

DEFAULT_DSN = "postgresql://user:1234@localhost:5534/articles"

# Метки режимов — как в portal/src/study.py (_MODE_PRESETS).
MODE_PRESETS = {
    (False, False, False): "E1", (True, False, False): "E2",
    (False, True, False): "E3", (True, True, False): "E4",
    (True, True, True): "E5",
}


def mode_label(kw, fb, rev) -> str:
    key = (bool(kw), bool(fb), bool(rev))
    return MODE_PRESETS.get(key, f"kw{int(key[0])}/fb{int(key[1])}/rev{int(key[2])}")


# ── Запросы ──────────────────────────────────────────────────────────────

ITEMS_SQL = """
SELECT
    i.id                                    AS run_id,
    i.parent_id                             AS exp_id,
    e.parent_id                             AS study_id,
    i.publication_id,
    i.status,
    i.error,
    i.created_at, i.started_at, i.finished_at,
    i.config::text AS config_json,
    jsonb_build_object('resolved', i.result->'resolved', 'model', i.result->'model',
       'encoder', i.result->'encoder', 'profile_id', i.result->'profile_id',
       'profile_revision', i.result->'profile_revision', 'policy_version', i.result->'policy_version',
       'selection_strategy', i.result->'selection_strategy',
       'accounting', jsonb_build_object('seed_base', i.result#>'{accounting,seed_base}',
                                        'request_limit', i.result#>'{accounting,request_limit}'))::text AS context_json,
    (i.config->>'think')::boolean AS think,
    (i.config->>'num_ctx')::int AS num_ctx,
    (i.config->>'max_generation_requests')::int AS max_generation_requests,
    (i.config->'theta0')::text AS theta0_json,
    (i.config->'prompts')::text AS prompts_json,
    -- config →
    i.config->>'model'                      AS model,
    i.config->>'backend'                    AS backend,
    (i.config->>'use_keywords')::boolean    AS use_keywords,
    (i.config->>'use_feedback')::boolean    AS use_feedback,
    (i.config->>'revise')::boolean          AS revise,
    (i.config->>'t_max')::int               AS t_max,
    i.config->>'profile_id'                 AS profile_id,
    (i.config->>'repeat')::int AS repeat_index,
    (i.result#>>'{accounting,seed_base}')::bigint AS seed_base,
    i.config#>>'{terms,method}'             AS terms_method,
    (i.config#>>'{terms,top_k}')::int       AS terms_top_k,
    -- result →
    (i.result->>'q')::float                 AS q,
    i.result->>'class'                      AS class,
    (i.result#>>'{z,lex}')::float           AS z_lex,
    (i.result#>>'{z,sem}')::float           AS z_sem,
    (i.result#>>'{z,comp}')::float          AS z_comp,
    (i.result->>'iterations')::int          AS iterations,
    i.result->>'stop_reason'                AS stop_reason,
    (i.result->>'reached_target')::boolean  AS reached_target,
    i.result->>'policy_version' AS policy_version,
    i.result->>'selection_strategy' AS selection_strategy,
    i.result->>'profile_revision' AS profile_revision,
    (i.result->>'best_iteration')::int AS best_iteration,
    (i.result->>'best_q')::float AS best_q,
    (i.result->>'selected_iteration')::int AS selected_iteration,
    (i.result->>'selected_q')::float AS selected_q,
    i.result->>'selected_class' AS selected_class,
    i.result->>'last_class' AS last_class,
    (i.result->>'ever_reached_target')::boolean AS ever_reached_target,
    (i.result#>>'{accounting,generation_requests}')::int AS generation_requests,
    (i.result#>>'{accounting,service_requests}')::int AS service_requests,
    (i.result->'accounting')::text AS accounting_json,
    (i.result->>'abstract_id')::int         AS abstract_id,
    i.result->>'model'                      AS model_resolved,
    CASE WHEN jsonb_typeof(i.result->'keywords')='array'
         THEN jsonb_array_length(i.result->'keywords') END AS n_keywords,
    (i.result#>>'{timings,extract_s}')::float  AS extract_s,
    (i.result#>>'{timings,generate_s}')::float AS generate_s,
    (i.result#>>'{timings,total_s}')::float    AS total_s,
    length(i.result->>'summary')            AS summary_chars
FROM portal_runs i
LEFT JOIN portal_runs e ON e.id = i.parent_id
WHERE i.kind = 'experiment_item'
ORDER BY i.id
"""

# Траектории: по-итерационные записи БЕЗ текстов (summary_text отбрасывается).
TRAJ_SQL = """
SELECT
    i.id                                    AS run_id,
    (rec->>'iteration')::int                AS iteration,
    (rec->>'q')::float                      AS q,
    rec->>'class'                           AS class,
    (rec#>>'{z,lex}')::float                AS z_lex,
    (rec#>>'{z,sem}')::float                AS z_sem,
    (rec#>>'{z,comp}')::float               AS z_comp,
    (rec->>'seconds')::float                AS seconds,
    (rec->>'gen_seconds')::float            AS gen_seconds,
    (rec->>'diag_seconds')::float           AS diag_seconds,
    (rec->>'theta_changed')::boolean AS theta_changed,
    (rec->>'request_changed')::boolean AS request_changed,
    rec->>'action'                          AS action,
    (rec#>>'{theta,k}')::int                AS theta_k,
    rec#>>'{theta,fmt}'                     AS theta_fmt,
    rec#>>'{theta,instruction}'             AS theta_instruction,
    (rec#>>'{theta,temperature}')::float    AS theta_temperature,
    (rec#>>'{theta,target_words}')::int     AS theta_target_words,
    length(rec->>'summary_text')            AS summary_chars
FROM portal_runs i,
     jsonb_array_elements(i.result->'trajectory') AS rec
WHERE i.kind = 'experiment_item'
  AND i.status = 'done'
  AND jsonb_typeof(i.result->'trajectory') = 'array'
ORDER BY i.id, (rec->>'iteration')::int
"""

EXPERIMENTS_SQL = """
SELECT e.id AS exp_id, e.parent_id AS study_id, e.status,
       e.created_at, e.finished_at,
       e.config::text AS config_json,
       (SELECT count(*) FROM portal_runs i
        WHERE i.parent_id = e.id AND i.kind='experiment_item') AS n_items
FROM portal_runs e
WHERE e.kind = 'experiment'
ORDER BY e.id
"""

STUDIES_SQL = """
SELECT s.id AS study_id, s.status, s.created_at, s.finished_at,
       s.config::text AS config_json,
       (SELECT count(*) FROM portal_runs e
        WHERE e.parent_id = s.id AND e.kind='experiment') AS n_experiments
FROM portal_runs s
WHERE s.kind = 'study'
ORDER BY s.id
"""

# Сырые базовые метрики рефератов прогонов (пишет TSM при /diagnose):
# нужны для верификации, каким профилем считался арм (μ/σ-сверка, §3/блок 6).
RAW_METRICS_SQL = """
SELECT DISTINCT ON (sm.abstract_id, sm.metric_name) sm.abstract_id, sm.metric_name, sm.metric_value
FROM similarity_metrics sm
WHERE sm.comparison_type = 'text_vs_machine'
  AND sm.metric_name IN ('BERTScore-F1', 'ROUGE-L-P', 'compression_ratio_chars', 'compression_ratio_words')
ORDER BY sm.abstract_id, sm.metric_name, sm.calculated_at DESC NULLS LAST, sm.id DESC
"""

PUBLICATIONS_SQL = """
SELECT p.id, p.source, p.tag,
       length(coalesce(p.clean_text, p.full_text)) AS chars,
       (p.clean_text IS NOT NULL) AS has_clean,
       EXISTS (SELECT 1 FROM abstracts a
               WHERE a.publication_id = p.id
                 AND a.abstract_type = 'author') AS has_author_abstract
FROM publications p
WHERE p.source = '480'
ORDER BY p.id
"""

OVERVIEW_SQL = """
SELECT kind, status, count(*) AS n
FROM portal_runs GROUP BY kind, status ORDER BY kind, status
"""


def fetch_df(conn, sql: str) -> pd.DataFrame:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql)
        return pd.DataFrame(cur.fetchall())


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def profile_hashes() -> dict[str, str]:
    out = {}
    for p in sorted(PROFILES_DIR.glob("*.json")):
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def attach_conditions(items):
    # Same pure canonicalizer as the portal. Do not copy summaries into the grouping key.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from portal.src.conditions import describe
    source = (dict(parent_id=r.exp_id, status=r.status, config=json.loads(r.config_json),
                   result=json.loads(r.context_json)) for r in items.itertuples())
    meta = [m for _, _, m in describe(source)]
    for key in ("condition_id", "condition_json", "repeat_index"):
        items[key] = [row[key] for row in meta]
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=DEFAULT_DSN,
                    help="строка подключения (строго; по умолчанию localhost)")
    ap.add_argument("--output", type=Path, required=True, help="Новый каталог для снимка")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    conn = psycopg.connect(args.dsn)
    try:
        print(f"Подключено: {args.dsn.split('@')[-1]}")

        items = attach_conditions(fetch_df(conn, ITEMS_SQL))
        items["mode"] = [
            mode_label(kw, fb, rv) for kw, fb, rv in
            zip(items["use_keywords"], items["use_feedback"], items["revise"])]
        items.to_parquet(args.output / "items.parquet", index=False)
        print(f"items.parquet: {len(items)} строк")

        traj = fetch_df(conn, TRAJ_SQL)
        traj.to_parquet(args.output / "trajectories.parquet", index=False)
        print(f"trajectories.parquet: {len(traj)} строк "
              f"({traj['run_id'].nunique()} прогонов)")

        raw = fetch_df(conn, RAW_METRICS_SQL)
        raw = (raw.pivot_table(index="abstract_id", columns="metric_name",
                               values="metric_value", aggfunc="first")
               .rename(columns={"BERTScore-F1": "s_sem", "ROUGE-L-P": "s_lex",
                                "compression_ratio_chars": "s_comp", "compression_ratio_words": "s_comp_words"})
               .reset_index())
        raw.to_parquet(args.output / "raw_metrics.parquet", index=False)
        print(f"raw_metrics.parquet: {len(raw)} рефератов")

        experiments = fetch_df(conn, EXPERIMENTS_SQL)
        experiments.to_csv(args.output / "experiments.csv", index=False)
        studies = fetch_df(conn, STUDIES_SQL)
        studies.to_csv(args.output / "studies.csv", index=False)
        pubs = fetch_df(conn, PUBLICATIONS_SQL)
        pubs.to_csv(args.output / "publications.csv", index=False)
        print(f"experiments: {len(experiments)}, studies: {len(studies)}, "
              f"publications(480): {len(pubs)}")

        overview = fetch_df(conn, OVERVIEW_SQL)

        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dsn_host": args.dsn.split("@")[-1],
            "git_commit": git_commit(),
            "counts": {
                "items": int(len(items)),
                "items_done": int((items["status"] == "done").sum()),
                "items_error": int((items["status"] == "error").sum()),
                "trajectory_rows": int(len(traj)),
                "raw_metrics_abstracts": int(len(raw)),
                "experiments": int(len(experiments)),
                "studies": int(len(studies)),
                "publications_480": int(len(pubs)),
            },
            "portal_runs_overview": overview.to_dict(orient="records"),
            "profile_files_sha256_16": profile_hashes(),
            "versions": {
                "pandas": pd.__version__,
                "psycopg": psycopg.__version__,
            },
            "notes": [
                "Только SELECT; запись в БД не производилась.",
                "trajectories.parquet не содержит текстов рефератов "
                "(только длины summary_chars).",
                "items.parquet содержит все статусы experiment_item "
                "(done/error/interrupted) — фильтрация в анализе.",
            ],
        }
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"manifest.json записан → {args.output}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
