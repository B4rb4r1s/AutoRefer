"""Запуск дашборда: python -m dashboard  (Dash на :8050)."""

from __future__ import annotations

import os

from dashboard.app import app


def main() -> None:
    port = int(os.environ.get("TSM_DASH_PORT", "8050"))
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()
