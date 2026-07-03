"""export_openapi.py — выгрузить OpenAPI-схему портала в docs/api/portal.openapi.json.

Запуск (из любого каталога):
    ./.auref/bin/python portal/scripts/export_openapi.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

# Экспорт схемы не должен зависеть от окружения/БД.
os.environ.setdefault("PORTAL_KWE_DUMMY", "true")
os.environ.setdefault("PORTAL_KGS_DUMMY", "true")
os.environ.setdefault("PORTAL_TSM_DUMMY", "true")

from src.api import app  # noqa: E402


def main() -> None:
    out_dir = _PORTAL_ROOT / "docs" / "api"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "portal.openapi.json"
    out_path.write_text(
        json.dumps(app.openapi(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths = sorted(app.openapi()["paths"].keys())
    print(f"OpenAPI экспортирован: {out_path}")
    print(f"Операций (paths): {len(paths)}")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
