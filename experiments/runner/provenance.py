"""Снимок окружения для провенанса прогона (регенерируемость, Фаза 3)."""
from __future__ import annotations

import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

# Библиотеки, версии которых влияют на воспроизводимость метрик/генерации.
_TRACKED = [
    "numpy", "pandas", "scipy", "torch", "transformers", "bert-score",
    "rouge", "sacrebleu", "nltk", "stanza", "pymorphy3", "fastapi", "pydantic",
]


def _pkg_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in _TRACKED:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "—"
    return out


def _git_commit(repo_root: Path) -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root), capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def env_snapshot(repo_root: Path) -> dict[str, Any]:
    """Полный снимок окружения для записи в meta прогона."""
    return {
        "captured_at": int(time.time()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": _git_commit(repo_root),
        "packages": _pkg_versions(),
    }
