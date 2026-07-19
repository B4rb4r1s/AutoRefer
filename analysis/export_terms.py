"""export_terms.py — фактически поданные наборы ключевых терминов (§4.4.3, арт.5).

Для каждого источника терминов и документа выгружает НАБОР, который реально
подавался в запросы E2/E4 канонического среза (профиль calib-480-v15-rRl),
плюс флаг дословного присутствия термина в тексте документа.

Источник терминов (по приоритету):
    1) result->'keywords' прогонов E2 (то, что фактически ушло в LLM) —
       детерминировано по (метод, документ); берём один набор на пару;
    2) для rutermextract result.keywords НЕ сохранён — реконструируем набор
       как топ-k по весу из publication_keywords (source='extracted');
       помечаем source_of_terms='pubkw'.

Строго локальный DSN, только SELECT. Результат:
    analysis/results/snapshot/terms_fed.parquet
    (terms_method, publication_id, rank, term, score, n_words, in_text,
     source_of_terms)
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "results" / "snapshot" / "terms_fed.parquet"
DEFAULT_DSN = "postgresql://user:1234@localhost:5534/articles"

CANON_PROFILE = "calib-480-v15-rRl"
MODELS = ["yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest",
          "forzer/GigaChat3-10B-A1.8B:latest", "qwen3:4b-fp16",
          "qwen3:8b-fp16", "qwen2.5:7b-instruct"]
SOURCES = ["dep_tree", "tfidf", "spacy", "keybert", "textrank", "rutermextract"]
TOP_K = 15
_WORD = re.compile(r"[^\s]+")


def _words(term: str) -> int:
    return len(_WORD.findall(term.strip()))


def fetch_result_keywords(cur) -> pd.DataFrame:
    """Один набор result.keywords на (метод, документ) — по минимальному run_id."""
    cur.execute("""
        SELECT DISTINCT ON (tm, publication_id)
               tm, publication_id, kw FROM (
          SELECT config#>>'{terms,method}' tm, publication_id, id,
                 result->'keywords' kw
          FROM portal_runs
          WHERE kind='experiment_item' AND status='done'
            AND config->>'profile_id'=%s
            AND config->>'use_keywords'='true'
            AND config->>'model' = ANY(%s)
            AND jsonb_array_length(result->'keywords') > 0
        ) t ORDER BY tm, publication_id, id
    """, [CANON_PROFILE, MODELS])
    rows = []
    for r in cur.fetchall():
        for rank, kw in enumerate(r["kw"], 1):
            term = (kw.get("term") or "").strip()
            if term:
                rows.append({"terms_method": r["tm"],
                             "publication_id": r["publication_id"],
                             "rank": rank, "term": term,
                             "score": kw.get("score"),
                             "source_of_terms": "result"})
    return pd.DataFrame(rows)


def fetch_pubkw_topk(cur, method: str, pub_ids: list[int]) -> pd.DataFrame:
    """Реконструкция набора: топ-k по весу из publication_keywords."""
    cur.execute("""
        SELECT p.id publication_id, k.word term, pk.weight score,
               row_number() OVER (PARTITION BY p.id
                                  ORDER BY pk.weight DESC NULLS LAST) rank
        FROM publication_keywords pk
        JOIN extraction_methods em ON em.id=pk.extraction_method_id
        JOIN keywords k ON k.id=pk.keyword_id
        JOIN publications p ON p.id=pk.publication_id AND p.source='480'
        WHERE em.name=%s AND pk.source='extracted'
          AND p.id = ANY(%s)
    """, [method, pub_ids])
    rows = [{"terms_method": method, "publication_id": r["publication_id"],
             "rank": int(r["rank"]), "term": (r["term"] or "").strip(),
             "score": r["score"], "source_of_terms": "pubkw"}
            for r in cur.fetchall() if r["rank"] <= TOP_K and r["term"]]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    args = ap.parse_args()

    with psycopg.connect(args.dsn, row_factory=dict_row) as conn:
        cur = conn.cursor()
        df = fetch_result_keywords(cur)
        have = set(df["terms_method"].unique())
        print(f"result.keywords: {len(df)} терминов, источники {sorted(have)}")

        # Документы канона (по dep_tree — эталонная выборка)
        pub_ids = sorted(df.loc[df["terms_method"] == "dep_tree",
                                "publication_id"].unique().tolist())

        # Источники без result.keywords → реконструкция из publication_keywords
        for m in SOURCES:
            if m not in have:
                rec = fetch_pubkw_topk(cur, m, pub_ids)
                print(f"  {m}: реконструкция top-{TOP_K} из publication_keywords "
                      f"— {rec['publication_id'].nunique()} докум., {len(rec)} терм.")
                df = pd.concat([df, rec], ignore_index=True)

        # Тексты для флага дословного присутствия
        cur.execute("SELECT id, lower(coalesce(clean_text, full_text)) txt "
                    "FROM publications WHERE source='480'")
        texts = {r["id"]: (r["txt"] or "") for r in cur.fetchall()}

    df["n_words"] = df["term"].map(_words)
    df["in_text"] = [
        (t.lower() in texts.get(p, "")) if t else False
        for t, p in zip(df["term"], df["publication_id"])]
    df = df[df["terms_method"].isin(SOURCES)].reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\nterms_fed.parquet: {len(df)} строк, "
          f"{df['publication_id'].nunique()} докум., "
          f"{df['terms_method'].nunique()} источников → {OUT}")
    print(df.groupby("terms_method").agg(
        наборов=("publication_id", "nunique"),
        терминов=("term", "size"),
        ср_длина_слов=("n_words", "mean"),
        доля_в_тексте=("in_text", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
