"""export_openapi.py — выгрузить OpenAPI-схему сервиса в docs/api/tsm.openapi.json.

Запуск (из любого каталога):
    ./.auref/bin/python modules/TSM/scripts/export_openapi.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_TSM_ROOT = Path(__file__).resolve().parents[1]  # modules/TSM
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from src.api import app  # noqa: E402


def main() -> None:
    out_dir = _TSM_ROOT / "docs" / "api"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tsm.openapi.json"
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
