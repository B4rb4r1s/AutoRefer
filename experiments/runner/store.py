"""Файловое хранилище результатов прогонов (идемпотентность + возобновляемость).

Раскладка:
    <results>/runs/<run_hash>/meta.json       — разрешённый RunSpec + провенанс
    <results>/runs/<run_hash>/results.jsonl    — по строке на документ (RunResult)
    <results>/runs/index.jsonl                 — сводный индекс прогонов

Идемпотентность: прогон+документ пропускается, если его doc_id уже есть в
results.jsonl. Возобновляемость: после прерывания читаем уже посчитанные doc_id
и продолжаем с недостающих. Битые/недописанные строки JSONL пропускаются.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class FileStore:
    def __init__(self, results_dir: str | Path):
        self.root = Path(results_dir)
        self.runs_dir = self.root / "runs"
        self.index_path = self.runs_dir / "index.jsonl"

    def run_dir(self, run_hash: str) -> Path:
        return self.runs_dir / run_hash

    def _results_path(self, run_hash: str) -> Path:
        return self.run_dir(run_hash) / "results.jsonl"

    def _meta_path(self, run_hash: str) -> Path:
        return self.run_dir(run_hash) / "meta.json"

    def meta_exists(self, run_hash: str) -> bool:
        return self._meta_path(run_hash).exists()

    def write_meta(self, run_hash: str, meta: dict[str, Any]) -> None:
        d = self.run_dir(run_hash)
        d.mkdir(parents=True, exist_ok=True)
        first_time = not self._meta_path(run_hash).exists()
        self._meta_path(run_hash).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        if first_time:
            self._append_index({"run_hash": run_hash, **{
                k: meta.get("spec", {}).get(k)
                for k in ("mode", "model", "keyword_source")
            }})

    def existing_doc_ids(self, run_hash: str) -> set[str]:
        p = self._results_path(run_hash)
        if not p.exists():
            return set()
        ids: set[str] = set()
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ids.add(json.loads(line)["doc_id"])
                except Exception:  # noqa: BLE001 — пропускаем битую/недописанную строку
                    continue
        return ids

    def has_doc(self, run_hash: str, doc_id: str) -> bool:
        return doc_id in self.existing_doc_ids(run_hash)

    def clear_run(self, run_hash: str) -> None:
        """Удаляет results.jsonl прогона (для принудительного перезапуска, force)."""
        p = self._results_path(run_hash)
        if p.exists():
            p.unlink()

    def append_result(self, run_hash: str, result: dict[str, Any]) -> None:
        d = self.run_dir(run_hash)
        d.mkdir(parents=True, exist_ok=True)
        with open(self._results_path(run_hash), "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    def read_results(self, run_hash: str) -> list[dict[str, Any]]:
        p = self._results_path(run_hash)
        if not p.exists():
            return []
        out: list[dict[str, Any]] = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:  # noqa: BLE001
                        continue
        return out

    def _append_index(self, entry: dict[str, Any]) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
